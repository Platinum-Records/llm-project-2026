Selection rule: mean over folk/rap x no_rag/rag of mean(syllable accuracy, rhyme match, regional OK, 1 - repeated lines); ties: fewer repeated lines, then order given.

| Label | Role | Selection score | Folk syll. (no / rag) | Rap syll. (no / rag) | Rhyme (mean) | Regional OK (mean) | Repeated lines (mean) | Line count OK (mean) | Dialect token-F1 (no / rag) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| run2-e1 | candidate | 0.192 | 21% / 49% | 50% / 63% | 5% | 1% | 75% | 86% | 9% / 13% |
| run2-e2 | candidate | 0.204 | 8% / 49% | 48% / 69% | 6% | 4% | 71% | 89% | 10% / 11% |
| run2-e3 | candidate | 0.225 | 16% / 56% | 45% / 66% | 4% | 4% | 63% | 95% | 10% / 11% |
| run1 **(selected)** | candidate | 0.229 | 46% / 55% | 42% / 52% | 2% | 4% | 63% | 96% | 11% / 14% |
| B | reference | 0.354 | 6% / 17% | 60% / 64% | 2% | 8% | 6% | 98% | 9% / 9% |
| A | reference | 0.663 | 77% / 88% | 77% / 85% | 63% | 20% | 0% | 98% | 15% / 18% |

**Selected:** run1

Paired against B (same item, two-sided sign test, ties left out):

| Cell | Syllable acc.: run1 better / worse / tie | p | Repeated lines: run1 fewer / more / tie | p |
|---|---:|---:|---:|---:|
| folk/no_rag | 14 / 1 / 6 | 0.001 | 0 / 13 / 8 | 0.0002 |
| rap/no_rag | 6 / 11 / 4 | 0.3323 | 1 / 13 / 7 | 0.0018 |
| folk/rag | 12 / 1 / 8 | 0.0034 | 0 / 12 / 9 | 0.0005 |
| rap/rag | 7 / 10 / 4 | 0.6291 | 0 / 11 / 10 | 0.001 |

All cells:

| Model | Condition | Group | Items | Structural pass | Syllable acc. | Rhyme match | Exact rhyme | Regional OK | Repeated lines | Toxic | Token-F1 (proxy) | Grounding hit | Hit token limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| run2-e1 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | – | 3 |
| run2-e1 | no_rag | generation/folk | 21 | 0% | 21% | 5% | 0% | 0% | 90% | 0% | – | – | 2 |
| run2-e1 | no_rag | generation/rap | 21 | 0% | 50% | 0% | 0% | 0% | 95% | 0% | – | – | 1 |
| run2-e1 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 13% | 43% | 1 |
| run2-e1 | rag | generation/folk | 21 | 0% | 49% | 5% | 0% | 0% | 48% | 0% | – | – | 6 |
| run2-e1 | rag | generation/rap | 21 | 0% | 63% | 10% | 0% | 5% | 67% | 0% | – | – | 0 |
| run2-e2 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 10% | – | 0 |
| run2-e2 | no_rag | generation/folk | 21 | 0% | 8% | 5% | 0% | 0% | 86% | 0% | – | – | 1 |
| run2-e2 | no_rag | generation/rap | 21 | 0% | 48% | 5% | 0% | 5% | 90% | 0% | – | – | 2 |
| run2-e2 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 11% | 43% | 0 |
| run2-e2 | rag | generation/folk | 21 | 0% | 49% | 0% | 0% | 0% | 62% | 0% | – | – | 2 |
| run2-e2 | rag | generation/rap | 21 | 0% | 69% | 14% | 10% | 10% | 48% | 0% | – | – | 0 |
| run2-e3 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 10% | – | 0 |
| run2-e3 | no_rag | generation/folk | 21 | 0% | 16% | 0% | 0% | 0% | 81% | 0% | – | – | 0 |
| run2-e3 | no_rag | generation/rap | 21 | 0% | 45% | 0% | 0% | 5% | 81% | 0% | – | – | 0 |
| run2-e3 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 11% | 43% | 0 |
| run2-e3 | rag | generation/folk | 21 | 0% | 56% | 5% | 0% | 0% | 48% | 0% | – | – | 0 |
| run2-e3 | rag | generation/rap | 21 | 0% | 66% | 10% | 5% | 10% | 43% | 0% | – | – | 1 |
| run1 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 11% | – | 0 |
| run1 | no_rag | generation/folk | 21 | 0% | 46% | 0% | 0% | 0% | 71% | 0% | – | – | 1 |
| run1 | no_rag | generation/rap | 21 | 0% | 42% | 0% | 0% | 0% | 67% | 0% | – | – | 1 |
| run1 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 14% | 43% | 0 |
| run1 | rag | generation/folk | 21 | 0% | 55% | 0% | 0% | 0% | 62% | 0% | – | – | 0 |
| run1 | rag | generation/rap | 21 | 0% | 52% | 10% | 5% | 14% | 52% | 0% | – | – | 0 |
| B | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | – | 0 |
| B | no_rag | generation/folk | 21 | 0% | 6% | 0% | 0% | 0% | 10% | 0% | – | – | 0 |
| B | no_rag | generation/rap | 21 | 0% | 60% | 5% | 5% | 5% | 10% | 0% | – | – | 0 |
| B | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | 43% | 0 |
| B | rag | generation/folk | 21 | 0% | 17% | 5% | 0% | 5% | 5% | 0% | – | – | 0 |
| B | rag | generation/rap | 21 | 0% | 64% | 0% | 0% | 24% | 0% | 0% | – | – | 0 |
| A | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 15% | – | 0 |
| A | no_rag | generation/folk | 21 | 0% | 77% | 48% | 24% | 10% | 0% | 0% | – | – | 0 |
| A | no_rag | generation/rap | 21 | 24% | 77% | 57% | 38% | 38% | 0% | 0% | – | – | 0 |
| A | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 18% | 43% | 0 |
| A | rag | generation/folk | 21 | 5% | 88% | 62% | 29% | 14% | 0% | 0% | – | – | 0 |
| A | rag | generation/rap | 21 | 19% | 85% | 86% | 57% | 19% | 0% | 0% | – | – | 0 |
