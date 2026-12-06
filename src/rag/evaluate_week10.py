"""Compare dense and hybrid retrieval with and without explicit rhyme filtering."""

import argparse
import hashlib
import json
from pathlib import Path

from src.rag.baseline import DEFAULT_DATA, MODEL_ID, MODEL_REVISION
from src.rag.evaluate_e3 import GOLDEN, groups, load_queries, markdown, score_query
from src.rag.hybrid import HybridRetriever, POOL, RERANKER_ID, RRF_K, requested_rhyme_scheme


def evaluate(retriever, queries):
    rows = {name: [] for name in ("dense+filter", "hybrid+filter", "hybrid+filter+rhyme")}
    vectors = retriever._encode([query["prompt"] for query in queries])
    for query, vector in zip(queries, vectors, strict=True):
        prompt = query["prompt"]
        dialect_only = query["task"] == "dialect_qa"
        mode = None if dialect_only else query["mode"]
        conditions = (("dialect_evidence", True),) if dialect_only else ()
        dense = retriever._search(vector.tolist(), mode=mode, limit=POOL, conditions=conditions)
        rows["dense+filter"].append(score_query(query, [hit["id"] for hit in dense]))

        baseline = retriever.rank(prompt, vector, mode=mode, dialect_only=dialect_only,
                                  rhyme_filter=False)
        rows["hybrid+filter"].append(score_query(query, [hit["id"] for hit in baseline]))
        scheme = None if dialect_only else requested_rhyme_scheme(prompt)
        filtered = retriever.rank(prompt, vector, mode=mode, dialect_only=dialect_only) if scheme else baseline
        rows["hybrid+filter+rhyme"].append({
            **score_query(query, [hit["id"] for hit in filtered]), "rhyme_scheme": scheme,
        })
    return {name: {"summary": groups(scores), "queries": scores} for name, scores in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default=":memory:", help="Qdrant URL or :memory: (default)")
    parser.add_argument("--rerank", action="store_true", help="Rerank the two hybrid configurations.")
    args = parser.parse_args()

    retriever = HybridRetriever(url=args.url, rerank=args.rerank)
    try:
        queries = load_queries(retriever.chunks)
        retriever.ingest()
        results = evaluate(retriever, queries)
    finally:
        retriever.client.close()
    report = {
        "settings": {
            "split": "dev", "query_count": len(queries), "chunk_count": len(retriever.chunks),
            "dense_model": MODEL_ID, "dense_revision": MODEL_REVISION,
            "reranker": RERANKER_ID if args.rerank else None, "pool": POOL, "rrf_k": RRF_K,
            "corpus_sha256": hashlib.sha256(DEFAULT_DATA.read_bytes()).hexdigest(),
            "golden_sha256": hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(markdown(results))


if __name__ == "__main__":
    main()
