"""Week 11 retrieval selection on validated dev queries only."""
import hashlib
import json
from itertools import product
from pathlib import Path

from src.rag.baseline import DEFAULT_DATA, MODEL_ID, MODEL_REVISION
from src.rag.evaluate_e3 import GOLDEN, groups, load_queries, score_query
from src.rag.hybrid import HybridRetriever, rrf

GRID = list(product((10, 20, 40), (1, 10, 60)))


def strategies(dense, lexical):
    yield "dense", dense
    yield "bm25", lexical
    for pool, k in GRID:
        yield f"hybrid-{pool}-{k}", rrf(dense[:pool], lexical[:pool], k=k)[:pool]


def evaluate(retriever, queries):
    rows = {}
    vectors = retriever._encode([q["prompt"] for q in queries])
    for q, vector in zip(queries, vectors, strict=True):
        dialect = q["task"] == "dialect_qa"
        pair = retriever.candidates(q["prompt"], vector, mode=None if dialect else q["mode"],
                                    dialect_only=dialect, pool=max(p for p, _ in GRID))
        for name, ids in strategies(*pair):
            rows.setdefault(name, []).append(score_query(q, ids))
    return {name: groups(items) for name, items in rows.items()}


def main():
    retriever = HybridRetriever(url=":memory:", rerank=False)
    try:
        queries = load_queries(retriever.chunks)
        retriever.ingest()
        results = evaluate(retriever, queries)
    finally:
        retriever.client.close()
    report = {
        "split": "dev", "chunk_count": len(retriever.chunks), "rerank": False,
        "dense_model": MODEL_ID, "dense_revision": MODEL_REVISION,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DEFAULT_DATA, GOLDEN)},
        "results": results,
    }
    output = Path("eval/week11/rag_retrieval.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
