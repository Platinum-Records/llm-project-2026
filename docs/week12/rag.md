# Week 12 — RAG Lead: RAG Implementation and Results on GitHub

**Deliverable (timeline, Week 12):** Qdrant configuration, retrieval pipeline, chunking experiment, and retrieval evaluation results committed and reproducible from GitHub.

## What is in the repository

| Part | Files |
|---|---|
| Qdrant & dense baseline | [`src/rag/baseline.py`](../../src/rag/baseline.py) (BGE-M3 `5617a9f61b028005a4858fdac845db406aefb181`, 1024-dim Cosine, deterministic UUIDv5 point IDs, corpus-digest collection name `week8_bge_m3_<sha256[:16]>`, local server `http://localhost:6333` or `:memory:`) |
| Hybrid & Week 11 retrieval | [`src/rag/hybrid.py`](../../src/rag/hybrid.py) (`BM25`, reciprocal rank fusion `rrf`, explicit rhyme-scheme filter, `HybridRetriever` with optional `BAAI/bge-reranker-v2-m3`, and selected `Week11Retriever`: pool 40, RRF `k = 1`, no cross-encoder) |
| MCP retrieval adapter | [`mcp_server/retrieve_context.py`](../../mcp_server/retrieve_context.py) (selects `RAG_METHOD=dense \| hybrid \| week11`, `QDRANT_URL`, `RAG_DATA_PATH`) |
| Chunking experiment (E2) | [`src/rag/evaluate_chunking.py`](../../src/rag/evaluate_chunking.py), [`eval/week8/e2_chunking.json`](../../eval/week8/e2_chunking.json) |
| Retrieval experiments | E1: [`notebooks/week7_rag_retrieval.ipynb`](../../notebooks/week7_rag_retrieval.ipynb), [`eval/week7/`](../../eval/week7/) · E3: [`src/rag/evaluate_e3.py`](../../src/rag/evaluate_e3.py), [`eval/week9/e3_retrieval.json`](../../eval/week9/e3_retrieval.json) · Week 10: [`src/rag/evaluate_week10.py`](../../src/rag/evaluate_week10.py), [`eval/week10/rag_retrieval.json`](../../eval/week10/rag_retrieval.json) · Week 11: [`src/rag/evaluate_week11.py`](../../src/rag/evaluate_week11.py), [`eval/week11/rag_retrieval.json`](../../eval/week11/rag_retrieval.json) · E5 test: [`eval/week11/e5/rag_test.json`](../../eval/week11/e5/rag_test.json) |
| Tests (offline, no server needed) | [`tests/test_hybrid.py`](../../tests/test_hybrid.py), [`tests/test_e3.py`](../../tests/test_e3.py), [`tests/test_week11_rag.py`](../../tests/test_week11_rag.py), [`tests/test_week8_tools.py`](../../tests/test_week8_tools.py) |
| Weekly reports | [Week 7 setup](../week7/rag-setup.md) · [Week 7 E1](../week7/rag-report.md) · [Week 8 baseline & E2](../week8/rag.md) · [Week 9 E3](../week9/rag.md) · [Week 10 rhyme filter](../week10/rag.md) · [Week 11 selection](../week11/rag.md) |

## Selected RAG configuration

| Setting | Value |
|---|---|
| Corpus | `data/processed/chunks.jsonl` (109 fragments: 80 folk, 21 rap, 8 glossary; intact verse excerpts kept from E2) |
| Dense encoder | `BAAI/bge-m3`, pinned revision `5617a9f61b028005a4858fdac845db406aefb181`, normalized 1024-dim vectors |
| Vector store | Qdrant (`Cosine` distance; `http://localhost:6333` for MCP/CLI or `:memory:` for reproducible evaluation) |
| Lexical ranker | In-memory Okapi BM25 (`k1 = 1.5`, `b = 0.75`, Romanian diacritic folding + 5-char prefix stemming) |
| Fusion & filters | Reciprocal rank fusion (`pool = 40`, `RRF k = 1`, no cross-encoder), mode filter (`folk` / `rap`), reviewed `rhyme_scheme` filter when explicitly requested, `dialect_evidence = true` for dialect Q&A |
| Activation in MCP | `$env:RAG_METHOD = "week11"` (PowerShell) or `RAG_METHOD=week11` (bash) |

## Experiment results summary

| Experiment | Split (queries) | Key result | Artifact |
|---|---|---|---|
| **E1** (Week 7) | Initial set | Selected `BAAI/bge-m3` over `multilingual-e5-base` | [`eval/week7/metrics.json`](../../eval/week7/metrics.json) |
| **E2** (Week 8) | `dev` (21: 12 retrieval, 9 dialect) | Kept intact verse excerpts over 16-word windows (retrieval Recall@5 **45.8%** vs 43.8%) | [`eval/week8/e2_chunking.json`](../../eval/week8/e2_chunking.json) |
| **E3** (Week 9) | `dev` (21, 66 chunks) | Mode filtering + hybrid + cross-encoder raised overall Recall@5 from **57.5%** to **78.6%** (MRR@10 0.905) | [`eval/week9/e3_retrieval.json`](../../eval/week9/e3_retrieval.json) |
| **Week 10** | `dev` (28, 109 chunks) | Added reviewed `rhyme_scheme` metadata filter; hybrid Recall@5 **68.0%** vs dense 64.9% | [`eval/week10/rag_retrieval.json`](../../eval/week10/rag_retrieval.json) |
| **Week 11** | `dev` (28, 109 chunks) | 11-strategy sweep selected hybrid `pool = 40, k = 1` (Recall@5 **68.04%**, MRR@10 **0.7063**, no reranker overhead) | [`eval/week11/rag_retrieval.json`](../../eval/week11/rag_retrieval.json) |
| **E5** (Week 11) | Locked `test` (12: 6 retrieval, 6 dialect) | Selected hybrid generalized strongly: overall Recall@5 **72.22%** vs dense 55.56%; dialect grounding **83.33%** | [`eval/week11/e5/rag_test.json`](../../eval/week11/e5/rag_test.json) |

## Reproduce and verify

**Offline unit tests (no Qdrant server or GPU required):**

```sh
python -m pytest -q tests/test_hybrid.py tests/test_e3.py tests/test_week11_rag.py tests/test_week8_tools.py
```

Verified on **2027-01-02**: **46 passed**.

**Re-run ingestion and retrieval with a local Qdrant instance (`http://localhost:6333`):**

```powershell
python -m src.rag.baseline ingest
python -m src.rag.baseline search "dor și dragoste" --mode folk
$env:RAG_METHOD = "week11"
python -m src.rag.evaluate_week11   # runs in-memory Qdrant, no server needed
```
