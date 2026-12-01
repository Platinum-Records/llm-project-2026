"""E3 (Week 9): mode filtering, hybrid search and re-ranking on the Golden Dataset.

Compares seven retrieval configurations on the validated dev items that have
expected chunks (retrieval and dialect questions), with the metrics of
docs/evaluation-criteria.md: Recall@5 (primary), MRR@10, Hit@5, Precision@5.

    python -m src.rag.evaluate_e3 --output eval/week9/e3_retrieval.json

Needs Qdrant on port 6333 (as for src.rag.baseline). The first run downloads
the re-ranker (BAAI/bge-reranker-v2-m3, about 2.3 GB).
"""
import argparse
import hashlib
import json
from pathlib import Path

from qdrant_client import models

from src.rag.baseline import DEFAULT_DATA, MODEL_ID, MODEL_REVISION, BaselineRetriever
from src.rag.hybrid import BM25, POOL, RERANKER_ID, RRF_K, rrf, tokens  # noqa: F401 (shared with the agent)

GOLDEN = DEFAULT_DATA.parents[1] / "eval/golden_v1.jsonl"
TOP_K = 5
CONFIGS = {
    "dense": {"method": "dense", "filter": False, "rerank": False},
    "bm25": {"method": "bm25", "filter": False, "rerank": False},
    "dense+filter": {"method": "dense", "filter": True, "rerank": False},
    "hybrid": {"method": "hybrid", "filter": False, "rerank": False},
    "hybrid+filter": {"method": "hybrid", "filter": True, "rerank": False},
    "dense+filter+rerank": {"method": "dense", "filter": True, "rerank": True},
    "hybrid+filter+rerank": {"method": "hybrid", "filter": True, "rerank": True},
}
def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_queries(chunk_ids, golden=GOLDEN):
    """Validated dev items with expected chunks; the test split is never used."""
    rows = [row for row in read_jsonl(golden)
            if row["split"] == "dev" and row["status"] == "validated"
            and row["task"] in ("retrieval", "dialect_qa") and row["expected_chunks"]]
    missing = {c for row in rows for c in row["expected_chunks"]} - set(chunk_ids)
    if not rows or missing:
        raise ValueError(f"Expected labelled dev queries whose chunks exist; missing: {sorted(missing)}")
    return rows


def filter_for(query):
    """Retrieval queries: same mode. Dialect questions: only genuine folk evidence."""
    if query["task"] == "retrieval":
        return ("mode", query["mode"])
    return ("dialect_evidence", True)


def dense_rank(retriever, vector, condition=None, limit=POOL):
    query_filter = None
    if condition:
        key, value = condition
        query_filter = models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))])
    hits = retriever.client.query_points(retriever.collection, query=vector.tolist() if hasattr(vector, 'tolist') else list(vector),
                                         query_filter=query_filter, limit=limit,
                                         with_payload=["id"]).points
    return [hit.payload["id"] for hit in hits]


def score_query(query, ranking):
    expected = set(query["expected_chunks"])
    top5 = ranking[:TOP_K]
    found = [rank for rank, cid in enumerate(top5, 1) if cid in expected]
    first10 = next((rank for rank, cid in enumerate(ranking[:10], 1) if cid in expected), None)
    return {"id": query["id"], "task": query["task"], "mode": query["mode"],
            "expected_ids": sorted(expected), "top_ids": top5,
            "hit_at_5": int(bool(found)), "recall_at_5": len(found) / len(expected),
            "precision_at_5": len(found) / TOP_K, "rr_at_10": 1 / first10 if first10 else 0.0}


def summarize(rows):
    mean = lambda key: round(sum(r[key] for r in rows) / len(rows), 4)
    return {"query_count": len(rows), "recall_at_5": mean("recall_at_5"),
            "mrr_at_10": mean("rr_at_10"), "hit_rate_at_5": mean("hit_at_5"),
            "precision_at_5": mean("precision_at_5")}


def groups(rows):
    out = {"all": rows}
    for row in rows:
        out.setdefault(row["task"], []).append(row)
        if row["task"] == "retrieval":
            out.setdefault(f"retrieval/{row['mode']}", []).append(row)
    return {name: summarize(group) for name, group in out.items()}


def load_reranker():
    from sentence_transformers import CrossEncoder
    try:
        model = CrossEncoder(RERANKER_ID, device="cpu", max_length=512, local_files_only=True)
    except OSError:
        model = CrossEncoder(RERANKER_ID, device="cpu", max_length=512)
    try:
        from huggingface_hub import model_info
        revision = model_info(RERANKER_ID).sha
    except Exception:  # offline: the revision is then not recorded
        revision = None
    return model, revision


def run(retriever, chunks, queries, reranker=None):
    """Rank every query with every configuration; returns per-configuration results."""
    text = {c["id"]: c["text"] for c in chunks}
    by_key = {c["id"]: c for c in chunks}
    bm25 = BM25(chunks)
    vectors = retriever._encode([q["prompt"] for q in queries])
    results = {}
    for name, cfg in CONFIGS.items():
        if cfg["rerank"] and reranker is None:
            continue
        rows = []
        for query, vector in zip(queries, vectors):
            condition = filter_for(query) if cfg["filter"] else None
            allowed = ({cid for cid, c in by_key.items() if c.get(condition[0]) == condition[1]}
                       if condition else None)
            dense = dense_rank(retriever, vector, condition) if cfg["method"] != "bm25" else []
            lexical = bm25.rank(query["prompt"], allowed) if cfg["method"] != "dense" else []
            if cfg["method"] == "dense":
                ranking = dense
            elif cfg["method"] == "bm25":
                ranking = lexical
            else:
                ranking = rrf(dense, lexical)
            ranking = ranking[:POOL]
            if cfg["rerank"]:
                scores = reranker.predict([(query["prompt"], text[cid]) for cid in ranking])
                ranking = [cid for _, cid in sorted(zip(scores, ranking), key=lambda x: -x[0])]
            rows.append(score_query(query, ranking))
        results[name] = {"config": cfg, "summary": groups(rows), "queries": rows}
    return results


def markdown(results):
    lines = ["| Configuration | Group | Queries | Recall@5 | MRR@10 | Hit@5 | P@5 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        for group in ("retrieval", "retrieval/folk", "retrieval/rap", "dialect_qa", "all"):
            s = result["summary"].get(group)
            if s:
                lines.append(f"| {name} | {group} | {s['query_count']} | {s['recall_at_5']:.1%} | "
                             f"{s['mrr_at_10']:.3f} | {s['hit_rate_at_5']:.1%} | {s['precision_at_5']:.1%} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-rerank", action="store_true", help="Skip the re-ranking configurations.")
    args = parser.parse_args()

    chunks = read_jsonl(DEFAULT_DATA)
    queries = load_queries([c["id"] for c in chunks])
    retriever = BaselineRetriever()
    retriever.ingest()
    reranker, reranker_revision = (None, None) if args.no_rerank else load_reranker()
    results = run(retriever, chunks, queries, reranker)
    report = {
        "settings": {
            "split": "dev", "query_count": len(queries), "top_k": TOP_K, "pool": POOL, "rrf_k": RRF_K,
            "dense_model": MODEL_ID, "dense_revision": MODEL_REVISION,
            "reranker": None if reranker is None else RERANKER_ID, "reranker_revision": reranker_revision,
            "bm25": "k1=1.5, b=0.75; lowercase, folded diacritics, words of 3+ letters cut to 5 letters",
            "filter": "retrieval: same mode; dialect_qa: dialect_evidence = true",
            "corpus_sha256": hashlib.sha256(DEFAULT_DATA.read_bytes()).hexdigest(),
            "golden_sha256": hashlib.sha256(GOLDEN.read_bytes()).hexdigest(),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table = markdown(results)
    args.output.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
