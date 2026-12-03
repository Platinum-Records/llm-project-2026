import hashlib

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.rag import baseline
from src.rag import evaluate_e3 as e3


def test_tokens_fold_diacritics_and_stem():
    assert e3.tokens("Pădurea, PĂDURILE și un dor") == ["padur", "padur", "dor"]


def test_bm25_ranks_matching_text_first_and_respects_allowed():
    chunks = [{"id": "a", "text": "Frunză verde de pădure"}, {"id": "b", "text": "Mama coace pâine"},
              {"id": "c", "text": "Pâine caldă și pită"}]
    bm25 = e3.BM25(chunks)
    assert bm25.rank("pâine")[:2] == ["b", "c"] or bm25.rank("pâine")[:2] == ["c", "b"]
    assert bm25.rank("pâine", allowed={"c"}) == ["c"]
    assert bm25.rank("munte") == []


def test_rrf_rewards_items_ranked_by_both():
    fused = e3.rrf(["a", "b", "c"], ["c", "b", "d"])
    assert set(fused[:2]) == {"b", "c"} and set(fused[2:]) == {"a", "d"}


def test_filters():
    assert e3.filter_for({"task": "retrieval", "mode": "rap"}) == ("mode", "rap")
    assert e3.filter_for({"task": "dialect_qa", "mode": None}) == ("dialect_evidence", True)


def test_score_query():
    row = e3.score_query({"id": "g", "task": "retrieval", "mode": "folk", "expected_chunks": ["x", "y"]},
                         ["a", "x", "b", "c", "d", "y"])
    assert row["recall_at_5"] == 0.5 and row["rr_at_10"] == 0.5 and row["hit_at_5"] == 1


class FakeReranker:
    """Prefers shorter texts, deterministically; stands in for the cross-encoder."""
    def predict(self, pairs):
        return [-len(text) for _, text in pairs]


def fake_encode(self, texts):
    single = isinstance(texts, str)
    out = []
    for t in [texts] if single else texts:
        rng = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
        v = rng.normal(size=baseline.VECTOR_SIZE)
        out.append(v / np.linalg.norm(v))
    return out[0] if single else np.array(out)


def test_end_to_end_on_real_corpus(monkeypatch):
    monkeypatch.setattr(baseline, "QdrantClient", lambda url: QdrantClient(":memory:"))
    monkeypatch.setattr(baseline.BaselineRetriever, "_encode", fake_encode)
    chunks = e3.read_jsonl(baseline.DEFAULT_DATA)
    queries = e3.load_queries([c["id"] for c in chunks])
    retriever = baseline.BaselineRetriever()
    retriever.ingest()
    results = e3.run(retriever, chunks, queries, FakeReranker())
    assert set(results) == set(e3.CONFIGS)
    by_id = {c["id"]: c for c in chunks}
    for name, result in results.items():
        assert result["summary"]["all"]["query_count"] == len(queries)
        if result["config"]["filter"]:
            for row in result["queries"]:
                key, value = e3.filter_for(row)
                assert all(by_id[c][key] == value for c in row["top_ids"]), (name, row["id"])
    assert "| dense | retrieval |" in e3.markdown(results)


def test_load_queries_uses_only_validated_dev_items():
    chunks = e3.read_jsonl(baseline.DEFAULT_DATA)
    queries = e3.load_queries([c["id"] for c in chunks])
    assert all(q["split"] == "dev" and q["status"] == "validated" and q["expected_chunks"] for q in queries)
    ids = {q["id"] for q in queries}
    assert "g-002" in ids      # expected chunks added on 2026-12-03 (second folk pass)
    assert "g-021" in ids      # validated on 2026-12-02 (rap-original-021 approved for retrieval)
