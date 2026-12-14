import json

import pytest
from qdrant_client import QdrantClient

from src.rag import baseline, hybrid

retrieval = __import__("mcp_server.retrieve_context", fromlist=["retrieve_context"])


class Vector(list):
    def tolist(self):
        return list(self)


class FakeReranker:
    """Scores by how many times 'dor' occurs: deterministic stand-in for the cross-encoder."""
    def predict(self, pairs):
        return [text.count("dor") for _, text in pairs]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    chunks = [
        {"id": "folk-1", "text": "Frunză verde, mare dor", "mode": "folk",
         "rhyme_scheme": "AABB", "rhyme_scheme_needs_review": False},
        {"id": "folk-2", "text": "Mi-e dor și dor de mândra mea", "mode": "folk",
         "rhyme_scheme": "ABAB", "rhyme_scheme_needs_review": False},
        {"id": "folk-3", "text": "Plugul ară câmpul", "mode": "folk",
         "rhyme_scheme": "AABB", "rhyme_scheme_needs_review": True},
        {"id": "rap-1", "text": "Mi-e dor de cartier", "mode": "rap",
         "rhyme_scheme": "AABB", "rhyme_scheme_needs_review": False},
    ]
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks), encoding="utf-8")
    client = QdrantClient(":memory:")
    monkeypatch.setattr(baseline, "QdrantClient", lambda **kwargs: client)
    monkeypatch.setattr(baseline.BaselineRetriever, "_encode", lambda self, texts: (
        [Vector([1.0] + [0.0] * 1023) for _ in texts] if isinstance(texts, list) else Vector([1.0] + [0.0] * 1023)))
    yield path
    client.close()


def test_hybrid_filters_by_mode_and_reranks(corpus):
    retriever = hybrid.HybridRetriever(corpus, reranker=FakeReranker())
    retriever.ingest()
    hits = retriever.retrieve("dor", mode="folk", limit=2)
    assert [h["id"] for h in hits] == ["folk-2", "folk-1"]  # 'dor' twice beats once
    assert all(h["mode"] == "folk" for h in hits) and hits[0]["score"] == 2.0
    assert [h["id"] for h in retriever.retrieve("dor", mode="rap")] == ["rap-1"]


def test_hybrid_without_reranker_uses_fusion_order(corpus):
    retriever = hybrid.HybridRetriever(corpus, rerank=False)
    retriever.ingest()
    hits = retriever.retrieve("dor", limit=3)
    assert len(hits) == 3 and all(h["score"] is None for h in hits)


def test_hybrid_requires_ingest(corpus):
    with pytest.raises(RuntimeError, match="Ingest"):
        hybrid.HybridRetriever(corpus, reranker=FakeReranker()).retrieve("dor")


def test_hybrid_rhyme_filter_intersects_mode_and_review_status(corpus):
    retriever = hybrid.HybridRetriever(corpus, reranker=FakeReranker())
    retriever.ingest()
    query = "Găsește un exemplu de dor cu rimă (aabb)."
    assert [hit["id"] for hit in retriever.retrieve(query, mode="folk")] == ["folk-1"]
    assert [hit["id"] for hit in retriever.retrieve(query, mode="rap")] == ["rap-1"]
    assert retriever.retrieve("Caut o rimă ABBA.", mode="folk") == []


@pytest.mark.parametrize(("query", "expected"), [
    ("Find an ABAB rhyme scheme.", "ABAB"),
    ("Caut o schemă aaaa.", "AAAA"),
    ("Ce înseamnă AABB?", None),
    ("Caut rimă AABB sau ABAB.", None),
])
def test_requested_rhyme_scheme(query, expected):
    assert hybrid.requested_rhyme_scheme(query) == expected


def test_retrieve_context_selects_hybrid_by_environment(corpus, monkeypatch):
    retrieval._get_retriever.cache_clear()
    monkeypatch.setenv("RAG_METHOD", "hybrid")
    monkeypatch.setenv("RAG_DATA_PATH", str(corpus))
    try:
        assert isinstance(retrieval._get_retriever(), hybrid.HybridRetriever)
    finally:
        retrieval._get_retriever.cache_clear()

def test_week11_mcp_selection(corpus, monkeypatch):
    retrieval._get_retriever.cache_clear()
    monkeypatch.setenv("RAG_METHOD", "week11")
    monkeypatch.setenv("RAG_DATA_PATH", str(corpus))
    try:
        retriever = retrieval._get_retriever()
        assert (retriever.pool, retriever.rrf_k, retriever.rerank) == (40, 1, False)
        retriever.ingest()
        hits = retrieval.retrieve_context("dor rhyme AABB", mode="folk")["chunks"]
        assert [hit["id"] for hit in hits] == ["folk-1"]
        assert hits[0]["score"] is None
    finally:
        retrieval._get_retriever.cache_clear()
