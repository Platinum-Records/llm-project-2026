# Week 11 RAG selection

Set `$env:RAG_METHOD = "week11"` before starting MCP with the [indexed corpus](../mcp-server.md#retrieve_context). This selects BGE-M3 and BM25 with up to 40 candidates each, reciprocal rank fusion with k = 1, and no cross-encoder. Results are ordered by fusion rank and score is null. The dense default and the Week 9 hybrid reranker remain available.

## Selection

We compared 11 strategies on the same 28 validated Golden v1 dev queries and 109 chunks. Each query uses a single embedding. We truncate both ranked lists before fusion and keep up to the pool size after fusion. All methods share mode and reviewed rhyme filters where applicable. For dialect QA the evaluator uses the labelled task to restrict candidates to dialect evidence. MCP retrieve_context has no task argument, so these scores describe retrieval with known routing. The test split was excluded.

| Strategy | Pool | RRF k | Recall@5 | MRR@10 |
|---|---:|---:|---:|---:|
| Dense | 40 | - | .6486 | .6872 |
| BM25 | 40 | - | .5287 | .5357 |
| Hybrid | 10 | 1 | .6673 | .7212 |
| Hybrid | 10 | 10 | .6673 | .7122 |
| Hybrid | 10 | 60 | .6673 | .7122 |
| Hybrid | 20 | 1 | .6804 | .7033 |
| Hybrid | 20 | 10 | .6804 | .6997 |
| Hybrid (Week 10) | 20 | 60 | .6804 | .6997 |
| **Hybrid (selected)** | **40** | **1** | **.6804** | **.7063** |
| Hybrid | 40 | 10 | .6804 | .7015 |
| Hybrid | 40 | 60 | .6804 | .7045 |

Six settings tied on primary Recall@5. The selected setting had the highest MRR@10 among them, up 0.0066 over Week 10 at unchanged recall. Pool 10 with k = 1 had the highest overall MRR but lost 1.31 percentage points of recall.

Compared with dense search, dialect Recall@5 rose from 74.40% to 82.74%, while general retrieval fell from 55.32% to 53.35% (14 queries each). The small dev sample limits confidence in the tie-break. This sweep does not measure cross-encoder quality or end-to-end generation.

## Reproduce

Run `python -m src.rag.evaluate_week11` from the repository root with the embedding dependencies installed. Qdrant runs in memory. The [results](../../eval/week11/rag_retrieval.json) include input hashes, model revision, Hit@5, Precision@5 and breakdowns by task and mode.
