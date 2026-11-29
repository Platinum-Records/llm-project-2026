# Week 9 — RAG Lead: Experiment E3 (mode filtering, hybrid search, re-ranking)

**Task (timeline, Week 9):** evaluate retrieval results, compare mode-filtered and baseline retrieval, and prepare retrieval experiment observations; experiment E3 (RAG Lead with the Evaluation Lead).
**Date:** 2026-11-29. **Prepared by:** Evaluation & Documentation Lead (Luiza), on behalf of the RAG Lead.
**Corpus:** Week 9 version (66 records, after the data quality review). **Queries:** the 21 validated dev items of `data/eval/golden_v1.jsonl` with expected chunks: 12 retrieval (7 folk, 5 rap) and 9 dialect questions. The test split is not used.

## Configurations

| Configuration | What it does |
|---|---|
| dense | BGE-M3 dense vectors, cosine similarity in Qdrant (the Week 8 baseline) |
| bm25 | Keyword search only (BM25; lowercase, folded diacritics, words cut to 5 letters as a light stemmer) |
| + filter | Retrieval queries: only chunks of the query's mode (folk / rap). Dialect questions: only genuine folk texts (`dialect_evidence = true`, new in Week 9) |
| hybrid | Dense and BM25 top-20 merged with reciprocal rank fusion (k = 60) |
| + rerank | The top-20 candidates re-ordered by the cross-encoder `BAAI/bge-reranker-v2-m3` |

Metrics follow `docs/evaluation-criteria.md`; Recall@5 on the retrieval items is the primary metric.

## Results

| Configuration | Retrieval (12): Recall@5 | MRR@10 | Dialect (9): Recall@5 | MRR@10 | All (21): Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 45.8% | 0.592 | 73.2% | 0.587 | 57.5% | 0.590 |
| bm25 | 27.1% | 0.389 | 70.4% | 0.722 | 45.6% | 0.532 |
| dense+filter | 56.2% | 0.681 | 75.0% | 0.630 | 64.3% | 0.659 |
| hybrid | 54.2% | 0.654 | 84.3% | 0.796 | 67.1% | 0.715 |
| hybrid+filter | 56.2% | 0.688 | 88.0% | 0.852 | 69.8% | 0.758 |
| dense+filter+rerank | 68.1% | 0.868 | 81.5% | 0.833 | 73.8% | 0.853 |
| hybrid+filter+rerank | 68.1% | 0.875 | 92.6% | 0.944 | 78.6% | 0.905 |

By mode (retrieval items):

| Configuration | Folk (7): Recall@5 | Rap (5): Recall@5 |
|---|---:|---:|
| dense | 40.5% | 53.3% |
| bm25 | 33.3% | 18.3% |
| dense+filter | 40.5% | 78.3% |
| hybrid | 51.2% | 58.3% |
| hybrid+filter | 54.8% | 58.3% |
| dense+filter+rerank | 64.3% | 73.3% |
| hybrid+filter+rerank | 64.3% | 73.3% |

The dense baseline reproduces the Week 8 E2 result on retrieval items (Recall@5 45.8%), so the runs are comparable. Full results, per-query rankings and settings: [e3_retrieval.json](../../eval/week9/e3_retrieval.json).

## Observations

1. **Re-ranking gives the largest gain.** On the retrieval items, Recall@5 rises from 56.2% to 68.1% and MRR@10 from 0.68–0.69 to 0.87, with either dense or hybrid candidates.
2. **Mode filtering helps rap, not folk.** For rap queries Recall@5 rises from 53.3% to 78.3% (the unfiltered search returned folk texts for rap themes); folk is unchanged at 40.5%, because folk texts already dominate the corpus.
3. **Hybrid search helps folk and dialect, but hurts rap.** BM25 matches the rare words of folk texts and dialect terms (dialect Recall@5 73.2% → 84.3%), but rap queries describe themes rather than words, and BM25 alone finds only 18.3% for rap.
4. **Best overall: hybrid + filter + rerank** (Recall@5 78.6% on all 21 queries, MRR@10 0.905; dialect questions 92.6%). On the retrieval items it ties with dense + filter + rerank (68.1%).
5. **Queries that still fail are about form or very broad themes.** g-019 (AABB rhyme scheme) is not found by any configuration with re-ranking; g-016 (family and home), g-017 (love and longing) and g-092 (poem structured as a dialogue) stay at or below 0.33. A metadata filter on `rhyme_scheme` would answer g-019 directly; form and broad themes need more examples in the corpus.
6. **The `dialect_evidence` filter works as intended.** Dialect questions no longer retrieve the AI rap draft `rap-original-021`, and with hybrid search and re-ranking 7 of 9 dialect questions find all their expected chunks in the top 5 (g-001 and g-013 are partial).

## Recommendation

- Use **hybrid + filter + rerank** as the retrieval setup for the agent: it is best on dialect questions and ties for best on retrieval. The MCP `retrieve_context` tool currently uses dense + mode filter; switching it is a change for the MCP Lead.
- For rap-only retrieval, dense + filter (+ rerank) is enough; BM25 adds little there.
- Add a `rhyme_scheme` metadata filter for structural requests, and test `theme_group` filters once the agent can map a request to a theme.

## Limitations

- Small query set: 12 retrieval and 9 dialect queries. One query changes Recall@5 by about 8 points (retrieval) or 11 points (dialect), so small differences are not meaningful.
- The re-ranker revision was not recorded in this run (fixed in the script for future runs). Latency was not measured; re-ranking 20 candidates per query runs on CPU.
- BM25 parameters and the 5-letter stemmer were not tuned.

## How to run

With Qdrant running and the project environment active:

```powershell
python -m src.rag.evaluate_e3 --output eval/week9/e3_retrieval.json
```

`--no-rerank` skips the two re-ranking configurations. Tests: `python -m pytest -q tests/test_e3.py`.
