"""Hybrid retrieval chosen in E3 (Week 9): BGE-M3 dense + BM25, fused, then re-ranked.

Dense candidates come from the Week 8 baseline (Qdrant); BM25 runs in memory on the
same corpus file; both top-20 lists are merged with reciprocal rank fusion, and the
cross-encoder BAAI/bge-reranker-v2-m3 re-orders the merged candidates. The mode
filter (folk / rap) applies to both rankers. See docs/week9/rag.md.
"""
import json
import math
import re
import unicodedata
from collections import Counter

from src.rag.baseline import DEFAULT_DATA, BaselineRetriever

RERANKER_ID = "BAAI/bge-reranker-v2-m3"
POOL = 20      # candidates taken from each ranker before fusion / re-ranking
RRF_K = 60     # reciprocal rank fusion constant
FOLD = str.maketrans("ăâîșțşţ", "aaistst")

RHYME_WORD = re.compile(r"\b(?:rim[aăe]|rhyme|scheme|schem[aă])\b", re.IGNORECASE)
RHYME_SCHEME = re.compile(r"\b(?:AABB|ABAB|ABBA|AAAA)\b", re.IGNORECASE)


def requested_rhyme_scheme(query):
    """Recognize one explicit quatrain scheme in a rhyme-related request."""
    schemes = {match.upper() for match in RHYME_SCHEME.findall(query)}
    if len(schemes) == 1 and RHYME_WORD.search(query):
        return schemes.pop()
    return None


def tokens(text):
    """Lowercase, fold Romanian diacritics, keep words of 3+ letters cut to 5 letters
    (a light stemmer, so that pădure / pădurea / pădurile match)."""
    text = unicodedata.normalize("NFC", text.lower()).translate(FOLD)
    return [word[:5] for word in re.findall(r"[a-z]+", text) if len(word) > 2]


class BM25:
    """Okapi BM25 over the corpus texts (k1=1.5, b=0.75)."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.ids = [c["id"] for c in chunks]
        self.docs = [Counter(tokens(c["text"])) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def rank(self, query, allowed=None, limit=POOL):
        q = tokens(query)
        scored = []
        for cid, doc, length in zip(self.ids, self.docs, self.lengths):
            if allowed is not None and cid not in allowed:
                continue
            s = sum(self.idf.get(t, 0) * doc[t] * (self.k1 + 1)
                    / (doc[t] + self.k1 * (1 - self.b + self.b * length / self.avg))
                    for t in q if t in doc)
            if s > 0:
                scored.append((s, cid))
        return [cid for _, cid in sorted(scored, key=lambda x: (-x[0], x[1]))[:limit]]


def rrf(*rankings, k=RRF_K):
    """Reciprocal rank fusion: sum of 1 / (k + rank) over the rankings."""
    scores = Counter()
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] += 1 / (k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def load_reranker():
    """The cross-encoder, on the GPU when one is available."""
    from sentence_transformers import CrossEncoder
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    try:
        return CrossEncoder(RERANKER_ID, device=device, max_length=512, local_files_only=True)
    except OSError:
        return CrossEncoder(RERANKER_ID, device=device, max_length=512)


class HybridRetriever(BaselineRetriever):
    """Drop-in replacement for BaselineRetriever.retrieve with the E3 best setup."""

    pool = POOL
    rrf_k = RRF_K

    def __init__(self, data_path=DEFAULT_DATA, url="http://localhost:6333", rerank=True, reranker=None):
        super().__init__(data_path, url)
        chunks = [json.loads(line) for line in self.data.decode("utf-8").splitlines() if line.strip()]
        self.chunks = {c["id"]: c for c in chunks}
        self.bm25 = BM25(chunks)
        self.rerank = rerank
        self.reranker = reranker

    def retrieve(self, query, *, mode=None, limit=5):
        if not query.strip() or limit < 1:
            raise ValueError("Provide a nonempty query and a positive limit.")
        if mode is not None and mode not in ("folk", "rap"):
            raise ValueError("Mode must be folk, rap or None.")
        if not self.client.collection_exists(self.collection):
            raise RuntimeError("Ingest this corpus before running retrieval.")
        vector = self._encode(query)
        return self.rank(query, vector, mode=mode)[:limit]

    def candidates(self, query, vector, *, mode=None, dialect_only=False, rhyme_filter=True, pool=POOL):
        """Return dense and lexical rankings with identical metadata filters."""
        vector = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        conditions = (("dialect_evidence", True),) if dialect_only else ()
        scheme = requested_rhyme_scheme(query) if rhyme_filter and not dialect_only else None
        if scheme:
            conditions += (("rhyme_scheme", scheme), ("rhyme_scheme_needs_review", False))
        lexical_conditions = conditions if mode is None else (("mode", mode), *conditions)
        allowed = {cid for cid, chunk in self.chunks.items()
                   if all(chunk.get(key) == value for key, value in lexical_conditions)}
        dense = [hit["id"] for hit in self._search(vector, mode=mode, limit=pool, conditions=conditions)]
        return dense, self.bm25.rank(query, allowed, limit=pool)

    def rank(self, query, vector, *, mode=None, dialect_only=False, rhyme_filter=True):
        dense, lexical = self.candidates(query, vector, mode=mode, dialect_only=dialect_only,
                                         rhyme_filter=rhyme_filter, pool=self.pool)
        ranking = rrf(dense, lexical, k=self.rrf_k)[:self.pool]
        if self.rerank and ranking:
            if self.reranker is None:
                self.reranker = load_reranker()
            scores = self.reranker.predict([(query, self.chunks[cid]["text"]) for cid in ranking])
            ordered = sorted(zip(scores, ranking), key=lambda x: -x[0])
            return [{**self.chunks[cid], "score": float(score)} for score, cid in ordered]
        return [{**self.chunks[cid], "score": None} for cid in ranking]


class Week11Retriever(HybridRetriever):
    """Best pre-reranking dev Recall@5, breaking ties by MRR@10."""

    pool = 40
    rrf_k = 1

    def __init__(self, data_path=DEFAULT_DATA, url="http://localhost:6333"):
        super().__init__(data_path, url, rerank=False)
