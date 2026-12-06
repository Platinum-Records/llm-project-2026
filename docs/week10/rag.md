# Week 10 — RAG Lead: Hybrid Retrieval and Rhyme Filtering

Week 9's [E3 experiment](../week9/rag.md) found that hybrid search improved dialect retrieval, while the evaluated configurations still missed the explicit AABB request `g-019` after re-ranking. Week 10 adds a metadata filter for this kind of structural request and measures its impact on the current corpus.

## Retrieval change

The hybrid retriever recognizes a single explicit `AABB`, `ABAB`, `ABBA` or `AAAA` pattern in a rhyme-related query. It restricts both Qdrant and BM25 candidates to chunks with the requested `rhyme_scheme` and `rhyme_scheme_needs_review = false` before reciprocal rank fusion. An existing mode filter intersects with the rhyme filter. Alternate schemes in the same prompt leave ranking unconstrained by rhyme. When the metadata has no qualifying matches, the retriever returns an empty list.

The MCP tool can use the updated retriever with `RAG_METHOD=hybrid`. See the [MCP configuration](../mcp-server.md#retrieve_context) for indexing and startup.

## Evaluation

The comparison uses validated Golden v1 development queries with expected chunks. Each configuration runs on the same corpus snapshot, BGE-M3 embeddings and mode or dialect-evidence filters. The two hybrid configurations differ only in rhyme filtering. This run measures the candidate rankings before cross-encoder re-ranking. The primary metric is Recall@5. The [machine-readable results](../../eval/week10/rag_retrieval.json) include configuration settings, input hashes, scores by query group and the top five retrieved IDs for each query.

The evaluation covers 28 queries and 109 corpus chunks. Each cell below reports Recall@5.

| Group | Queries | Dense + filter | Hybrid + filter | Hybrid + filter + rhyme |
|---|---:|---:|---:|---:|
| All | 28 | 64.9% | 68.0% | 68.0% |
| Retrieval | 14 | 55.3% | 53.3% | 53.3% |
| Folk retrieval | 8 | 35.4% | 44.4% | 44.4% |
| Rap retrieval | 6 | 81.9% | 65.3% | 65.3% |
| Dialect questions | 14 | 74.4% | 82.7% | 82.7% |

Hybrid improved overall MRR@10 from 0.687 to 0.700. Gains on folk and dialect queries drove the overall improvement. The six rap queries favored dense retrieval, in line with Week 9's observation. The small groups and updated corpus and labels limit comparisons with the historical Week 9 scores.

All 21 rap chunks have a reviewed AABB label, so the AABB constraint on `g-019` leaves every rap candidate eligible. Hybrid fusion moved `rap-original-011` from rank 5 to rank 1, but Recall@5 stayed at 25% across all three configurations. The other three expected IDs remained outside the top five. The results show that rhyme filtering enforces a structural requirement where the metadata varies. Regression tests exercise a mixed-scheme corpus, the combination with mode filtering, and requests with zero eligible candidates.

## Reproduce

With the project's Python environment active, run from the repo root:

```powershell
python -m src.rag.evaluate_week10 --output eval/week10/rag_retrieval.json
python -m pytest -q tests/test_hybrid.py tests/test_e3.py
```

The evaluator uses in-memory Qdrant by default and loads the pinned BGE-M3 model. Use `--url http://localhost:6333` to use a running Qdrant instance. Add `--rerank` and choose a separate output path to repeat the comparison with the BGE cross-encoder on both hybrid configurations.
