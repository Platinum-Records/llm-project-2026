Selection rule: mean over folk/rap x no_rag/rag of mean(syllable accuracy, rhyme match, regional OK, 1 - repeated lines); ties: fewer repeated lines, then order given.

| Label | Role | Selection score | Folk syll. (no / rag) | Rap syll. (no / rag) | Rhyme (mean) | Regional OK (mean) | Repeated lines (mean) | Line count OK (mean) | Dialect token-F1 (no / rag) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1+rp1.1 **(selected)** | candidate | 0.320 | 56% / 36% | 18% / 50% | 6% | 6% | 24% | 95% | 10% / 9% |
| B+rp1.1 | reference | 0.362 | 6% / 10% | 69% / 67% | 2% | 5% | 0% | 96% | 10% / 9% |
| v1 | extra | 0.229 | 46% / 55% | 42% / 52% | 2% | 4% | 63% | 96% | 11% / 14% |
| B | extra | 0.354 | 6% / 17% | 60% / 64% | 2% | 8% | 6% | 98% | 9% / 9% |

**Selected:** v1+rp1.1

Paired against B+rp1.1 (same item, two-sided sign test, ties left out):

| Cell | Syllable acc.: v1+rp1.1 better / worse / tie | p | Repeated lines: v1+rp1.1 fewer / more / tie | p |
|---|---:|---:|---:|---:|
| folk/no_rag | 16 / 1 / 4 | 0.0003 | 0 / 7 / 14 | 0.0156 |
| rap/no_rag | 2 / 17 / 2 | 0.0007 | 0 / 6 / 15 | 0.0312 |
| folk/rag | 12 / 3 / 6 | 0.0352 | 0 / 4 / 17 | 0.125 |
| rap/rag | 5 / 11 / 5 | 0.2101 | 0 / 3 / 18 | 0.25 |

All cells:

| Model | Condition | Group | Items | Structural pass | Syllable acc. | Rhyme match | Exact rhyme | Regional OK | Repeated lines | Toxic | Token-F1 (proxy) | Grounding hit | Hit token limit |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1+rp1.1 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 10% | – | 0 |
| v1+rp1.1 | no_rag | generation/folk | 21 | 0% | 56% | 5% | 0% | 0% | 33% | 0% | – | – | 0 |
| v1+rp1.1 | no_rag | generation/rap | 21 | 0% | 18% | 5% | 0% | 5% | 29% | 0% | – | – | 0 |
| v1+rp1.1 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | 43% | 0 |
| v1+rp1.1 | rag | generation/folk | 21 | 0% | 36% | 10% | 0% | 0% | 19% | 0% | – | – | 0 |
| v1+rp1.1 | rag | generation/rap | 21 | 0% | 50% | 5% | 5% | 19% | 14% | 0% | – | – | 0 |
| B+rp1.1 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 10% | – | 0 |
| B+rp1.1 | no_rag | generation/folk | 21 | 0% | 6% | 5% | 5% | 0% | 0% | 0% | – | – | 0 |
| B+rp1.1 | no_rag | generation/rap | 21 | 0% | 69% | 0% | 0% | 0% | 0% | 0% | – | – | 0 |
| B+rp1.1 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | 43% | 0 |
| B+rp1.1 | rag | generation/folk | 21 | 0% | 10% | 5% | 0% | 0% | 0% | 0% | – | – | 0 |
| B+rp1.1 | rag | generation/rap | 21 | 0% | 67% | 0% | 0% | 19% | 0% | 0% | – | – | 0 |
| v1 | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 11% | – | 0 |
| v1 | no_rag | generation/folk | 21 | 0% | 46% | 0% | 0% | 0% | 71% | 0% | – | – | 1 |
| v1 | no_rag | generation/rap | 21 | 0% | 42% | 0% | 0% | 0% | 67% | 0% | – | – | 1 |
| v1 | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 14% | 43% | 0 |
| v1 | rag | generation/folk | 21 | 0% | 55% | 0% | 0% | 0% | 62% | 0% | – | – | 0 |
| v1 | rag | generation/rap | 21 | 0% | 52% | 10% | 5% | 14% | 52% | 0% | – | – | 0 |
| B | no_rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | – | 0 |
| B | no_rag | generation/folk | 21 | 0% | 6% | 0% | 0% | 0% | 10% | 0% | – | – | 0 |
| B | no_rag | generation/rap | 21 | 0% | 60% | 5% | 5% | 5% | 10% | 0% | – | – | 0 |
| B | rag | dialect_qa | 14 | – | – | – | – | – | – | – | 9% | 43% | 0 |
| B | rag | generation/folk | 21 | 0% | 17% | 5% | 0% | 5% | 5% | 0% | – | – | 0 |
| B | rag | generation/rap | 21 | 0% | 64% | 0% | 0% | 24% | 0% | 0% | – | – | 0 |
