# Experiment E5 — Three-System Evaluation Tables (Locked Test Split)

## Overall Generation Score (Test Split)

| System | Model | Overall score | Repeated lines | Folk syll. (no/rag) | Rap syll. (no/rag) | Rhyme (mean) |
|---|---|---:|---:|---|---|---:|
| A | `gemini` | 0.688 | 3% | 89% / 81% | 84% / 81% | 75% |
| B | `qwen3-4b` | 0.373 | 0% | 17% / 22% | 69% / 67% | 0% |
| C | `qwen3-4b-qlora` | 0.275 | 22% | 42% / 50% | 0% / 26% | 0% |

## Generation Quality by System, Context, and Mode

| System | Context | Mode | Items | Line count OK | Syllable acc. | Rhyme match | Exact rhyme | Regional OK | Repeated lines | Meaning cov. | Source meaning | Structural pass | Toxic |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | no | folk | 9 | 100% | 89% | 89% | 56% | 0% | 0% | 31% | 75% | 0% | 0% |
| B | no | folk | 9 | 100% | 17% | 0% | 0% | 0% | 0% | 56% | 100% | 0% | 0% |
| C | no | folk | 9 | 100% | 42% | 0% | 0% | 0% | 0% | 26% | 100% | 0% | 0% |
| A | yes | folk | 9 | 100% | 81% | 67% | 22% | 11% | 0% | 22% | 50% | 0% | 0% |
| B | yes | folk | 9 | 100% | 22% | 0% | 0% | 11% | 0% | 62% | 100% | 0% | 0% |
| C | yes | folk | 9 | 89% | 50% | 0% | 0% | 0% | 56% | 32% | 100% | 0% | 0% |
| A | no | rap | 9 | 89% | 84% | 78% | 44% | 22% | 11% | 16% | 33% | 22% | 0% |
| B | no | rap | 9 | 100% | 69% | 0% | 0% | 0% | 0% | 20% | 100% | 0% | 0% |
| C | no | rap | 9 | 89% | 0% | 0% | 0% | 0% | 22% | 21% | 67% | 0% | 0% |
| A | yes | rap | 9 | 100% | 81% | 67% | 56% | 44% | 0% | 38% | 100% | 44% | 0% |
| B | yes | rap | 9 | 100% | 67% | 0% | 0% | 11% | 0% | 28% | 100% | 0% | 0% |
| C | yes | rap | 9 | 89% | 26% | 0% | 0% | 11% | 11% | 34% | 100% | 0% | 0% |

## Dialect Q&A (Locked Test Split)

| System | Context | Items | Token-F1 (proxy) | Grounding hit | Mean words |
|---|---|---:|---:|---:|---:|
| A | no | 6 | 17% | – | 32.2 |
| B | no | 6 | 6% | – | 39.8 |
| C | no | 6 | 4% | – | 17.2 |
| A | yes | 6 | 22% | 83% | 26.8 |
| B | yes | 6 | 12% | 83% | 35.8 |
| C | yes | 6 | 24% | 83% | 18.3 |

## Paired Syllable Accuracy Sign Tests (Two-Sided)

| Comparison | Cell | Better / Worse / Tie | p-value |
|---|---|---|---:|
| C vs B | folk/no_rag | 4 / 1 / 4 | 0.3750 |
| C vs B | rap/no_rag | 0 / 9 / 0 | 0.0039 |
| C vs B | folk/rag | 5 / 1 / 3 | 0.2188 |
| C vs B | rap/rag | 2 / 6 / 1 | 0.2891 |
| A vs B | folk/no_rag | 9 / 0 / 0 | 0.0039 |
| A vs B | rap/no_rag | 6 / 2 / 1 | 0.2891 |
| A vs B | folk/rag | 9 / 0 / 0 | 0.0039 |
| A vs B | rap/rag | 5 / 2 / 2 | 0.4531 |
| A vs C | folk/no_rag | 8 / 0 / 1 | 0.0078 |
| A vs C | rap/no_rag | 8 / 0 / 1 | 0.0078 |
| A vs C | folk/rag | 6 / 2 / 1 | 0.2891 |
| A vs C | rap/rag | 8 / 0 / 1 | 0.0078 |

## Retrieval on Locked Test Split

| Strategy | Group | Queries | Recall@5 | MRR@10 | Hit@5 | Precision@5 |
|---|---|---:|---:|---:|---:|---:|
| dense | all | 12 | 0.5556 | 0.6149 | 0.5833 | 0.1500 |
| dense | retrieval | 6 | 0.4444 | 0.5632 | 0.5000 | 0.1667 |
| dense | retrieval/folk | 3 | 0.2222 | 0.4226 | 0.3333 | 0.1333 |
| dense | retrieval/rap | 3 | 0.6667 | 0.7037 | 0.6667 | 0.2000 |
| dense | dialect_qa | 6 | 0.6667 | 0.6667 | 0.6667 | 0.1333 |
| bm25 | all | 12 | 0.7083 | 0.6181 | 0.7500 | 0.2000 |
| bm25 | retrieval | 6 | 0.4167 | 0.4444 | 0.5000 | 0.1667 |
| bm25 | retrieval/folk | 3 | 0.3333 | 0.2222 | 0.3333 | 0.2000 |
| bm25 | retrieval/rap | 3 | 0.5000 | 0.6667 | 0.6667 | 0.1333 |
| bm25 | dialect_qa | 6 | 1.0000 | 0.7917 | 1.0000 | 0.2333 |
| week11_hybrid_40_1 | all | 12 | 0.7222 | 0.6509 | 0.7500 | 0.2000 |
| week11_hybrid_40_1 | retrieval | 6 | 0.6111 | 0.5519 | 0.6667 | 0.2000 |
| week11_hybrid_40_1 | retrieval/folk | 3 | 0.5556 | 0.4370 | 0.6667 | 0.2000 |
| week11_hybrid_40_1 | retrieval/rap | 3 | 0.6667 | 0.6667 | 0.6667 | 0.2000 |
| week11_hybrid_40_1 | dialect_qa | 6 | 0.8333 | 0.7500 | 0.8333 | 0.2000 |
