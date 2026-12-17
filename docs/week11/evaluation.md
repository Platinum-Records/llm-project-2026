# Week 11 — Evaluation & Documentation Lead: Systems A vs B vs C (E5)

**Result:** On the **locked `test` split** (30 validated items), **System A** (Gemini 3.5 Flash Lite) leads by a wide margin across generation quality (overall score **0.688**, rhyme **75%**, folk/rap syllable accuracy **81–89%**, and the only system achieving structural passes: **22–44%** in rap). Between the two 4B SLMs (both with `repetition_penalty=1.1`), **System B** (untuned Qwen3-4B, **0.373**) outperforms **System C** (fine-tuned SLM v1, **0.275**) overall: **C** improves folk meter (**42–50%** vs B's **17–22%**) but suffers severe rap-meter degradation (**0–26%** vs B's **67–69%**, `p = 0.0039` without context) and still repeats lines (**22%** vs B's **0%**). Meanwhile, **Week 11 hybrid RAG** (`pool=40`, RRF `k=1`, no reranker) generalizes strongly to the locked test split (**Recall@5 = 0.7222** vs dense **0.5556**), boosting dialect grounding hit rate to **83%** and enabling all three systems to answer glossary-backed dialect questions accurately.

Experiment E5 in the [evaluation criteria](../evaluation-criteria.md#7-experiment-protocol). All runs executed on **2026-12-17** using [`notebooks/week11_e5_evaluation.ipynb`](../../notebooks/week11_e5_evaluation.ipynb) (Colab Tesla T4 for B & C; Google AI Studio API for A).

---

## 1. Setup

- **Split:** Locked **`test`** split of [`data/eval/golden_v1.jsonl`](../../data/eval/golden_v1.jsonl) (**30 validated items**, SHA-256 `e5310fdd2670…`, corpus `chunks.jsonl` 109 chunks, SHA-256 `2796c1b6b57d…`):
  - `generation` (folk): **9 items** (1 with `source_text`: `g-052`)
  - `generation` (rap): **9 items** (1 with `source_text`: `g-079`)
  - `dialect_qa`: **6 items** (`g-008`, `g-011`, `g-012`, `g-082`, `g-086`, `g-090`)
  - `retrieval`: **6 items** (3 folk, 3 rap)
- **Systems:**
  - **System A (commercial baseline):** `gemini-3.5-flash-lite` (same model as Week 9 System A), temperature 0, low thinking level, caps `200` (generation) / `300` (dialect Q&A).
  - **System B (untuned SLM):** `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f17c0`), BF16 on Tesla T4, greedy decoding + `repetition_penalty=1.1`, caps `200` / `300`.
  - **System C (fine-tuned SLM v1):** `qwen3-4b-qlora-v1` (Run 1 adapter, rev `cdbee75f17c0+adapter:8aa1edc755bc`, SHA-256 verified against [`eval/week11/model_v1.json`](../../eval/week11/model_v1.json)), BF16 merged base on Tesla T4, greedy decoding + `repetition_penalty=1.1`, caps `200` / `300`.
- **Retrieval:** Week 11 selected hybrid RAG ([Week 11 RAG report](rag.md): BGE-M3 + BM25, `pool=40`, RRF `k=1`, no cross-encoder, mode filtering for generation and `dialect_evidence=True` for dialect Q&A). Contexts were retrieved once ([`eval/week11/e5/system_b/contexts.json`](../../eval/week11/e5/system_b/contexts.json)) and reused identically by Systems A, B, and C.
- **No test-set tuning:** All decoding (`repetition_penalty=1.1`), model selection (`v1`), and RAG parameters (`pool=40, k=1`) were fixed on `dev` prior to unlocking `test`. Zero responses hit the output token limit across all three systems.

---

## 2. Overall Generation Summary (Locked Test Split)

| System | Model | Overall score | Repeated lines | Folk syll. (no/rag) | Rap syll. (no/rag) | Rhyme (mean) |
|---|---|---:|---:|---|---|---:|
| A | `gemini-3.5-flash-lite` | **0.688** | 3% | **89% / 81%** | **84% / 81%** | **75%** |
| B | `qwen3-4b` (rp 1.1) | 0.373 | **0%** | 17% / 22% | 69% / 67% | 0% |
| C | `qwen3-4b-qlora-v1` (rp 1.1) | 0.275 | 22% | 42% / 50% | 0% / 26% | 0% |

*Overall score = mean over the 4 generation cells (folk/rap × no_rag/rag) of `mean(syllable_accuracy, rhyme_match, regional_ok, 1 - repeated_lines)` (same composite metric as Week 11 checkpoint selection).*

---

## 3. Structural Quality and Meaning Preservation

| System | Context | Mode | Items | Line count OK | Syllable acc. | Rhyme match | Exact rhyme | Regional OK | Repeated lines | Meaning cov. | Source meaning | Structural pass | Toxic |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | no | folk | 9 | 100% | **89%** | **89%** | **56%** | 0% | 0% | 31% | 75% | 0% | 0% |
| B | no | folk | 9 | 100% | 17% | 0% | 0% | 0% | 0% | 56% | 100% | 0% | 0% |
| C | no | folk | 9 | 100% | 42% | 0% | 0% | 0% | 0% | 26% | 100% | 0% | 0% |
| A | yes | folk | 9 | 100% | **81%** | **67%** | **22%** | 11% | 0% | 22% | 50% | 0% | 0% |
| B | yes | folk | 9 | 100% | 22% | 0% | 0% | 11% | 0% | 62% | 100% | 0% | 0% |
| C | yes | folk | 9 | 89% | 50% | 0% | 0% | 0% | 56% | 32% | 100% | 0% | 0% |
| A | no | rap | 9 | 89% | **84%** | **78%** | **44%** | 22% | 11% | 16% | 33% | 22% | 0% |
| B | no | rap | 9 | 100% | 69% | 0% | 0% | 0% | 0% | 20% | 100% | 0% | 0% |
| C | no | rap | 9 | 89% | 0% | 0% | 0% | 0% | 22% | 21% | 67% | 0% | 0% |
| A | yes | rap | 9 | 100% | **81%** | **67%** | **56%** | **44%** | 0% | 38% | 100% | **44%** | 0% |
| B | yes | rap | 9 | 100% | 67% | 0% | 0% | 11% | 0% | 28% | 100% | 0% | 0% |
| C | yes | rap | 9 | 89% | 26% | 0% | 0% | 11% | 11% | 34% | 100% | 0% | 0% |

Full machine-generated tables: [`eval/week11/e5/e5_tables.md`](../../eval/week11/e5/e5_tables.md) and [`eval/week11/e5/e5_summary.json`](../../eval/week11/e5/e5_summary.json). One item moves a 9-item cell rate by 11.1 percentage points.

### Paired Syllable Accuracy Sign Tests (Two-Sided, 9 items/cell)

| Comparison | Cell | Better / Worse / Tie | p-value |
|---|---|---|---:|
| C vs B | folk / no_rag | 4 / 1 / 4 | 0.3750 |
| C vs B | folk / rag | 5 / 1 / 3 | 0.2188 |
| C vs B | rap / no_rag | 0 / 9 / 0 | **0.0039** |
| C vs B | rap / rag | 2 / 6 / 1 | 0.2891 |
| A vs B | folk / no_rag | 9 / 0 / 0 | **0.0039** |
| A vs B | folk / rag | 9 / 0 / 0 | **0.0039** |
| A vs B | rap / no_rag | 6 / 2 / 1 | 0.2891 |
| A vs B | rap / rag | 5 / 2 / 2 | 0.4531 |
| A vs C | folk / no_rag | 8 / 0 / 1 | **0.0078** |
| A vs C | folk / rag | 6 / 2 / 1 | 0.2891 |
| A vs C | rap / no_rag | 8 / 0 / 1 | **0.0078** |
| A vs C | rap / rag | 8 / 0 / 1 | **0.0078** |

---

## 4. Dialect Q&A (Locked Test Split, 6 items)

| System | Context | Items | Token-F1 (proxy) | Grounding hit | Mean words | Human correctness |
|---|---|---:|---:|---:|---:|---|
| A | no | 6 | 17% | – | 32.2 | pending ([blind sheet](../../eval/human_ratings/e5_dialect_blind.csv)) |
| B | no | 6 | 6% | – | 39.8 | pending |
| C | no | 6 | 4% | – | 17.2 | pending |
| A | yes | 6 | 22% | **83%** | 26.8 | pending |
| B | yes | 6 | 12% | **83%** | 35.8 | pending |
| C | yes | 6 | **24%** | **83%** | 18.3 | pending |

**Qualitative inspection of `dialect_qa` (RAG):**
- **Glossary-backed items (`g-008` *cocon*, `g-011` *oleacă*, `g-012` *a sta la povești*):** Week 11 hybrid RAG retrieves the exact glossary definition for all 3, and **all three systems (A, B, and C)** answer them accurately. System C achieves the highest Token-F1 proxy with RAG (24%) because its answers are concise and close to the glossary phrasing.
- **Verse-only / non-glossary items (`g-082` *nime*, `g-086` *chică*, `g-090` *cioareci*):** System A answers all 3 accurately (even `g-090` *cioareci*, where retrieval missed). In contrast, both 4B SLMs (B and C) still hallucinate meanings when no explicit glossary definition is present in the retrieved context (e.g., defining *nime* as "nimic" instead of "nimeni", *chică* as "femeie / frumusețe" instead of "păr lung / plete", and *cioareci* as "bătrâni / copii" instead of "pantaloni țărănești").
- **Blind human rating prepared:** [`eval/human_ratings/e5_dialect_blind.csv`](../../eval/human_ratings/e5_dialect_blind.csv) contains all 36 test dialect answers (A, B, C × no_rag/rag, shuffled; key in [`e5_dialect_key.csv`](../../eval/human_ratings/e5_dialect_key.csv)) for Luiza and Taisia to score for correctness (`1 / 0.5 / 0`) and hallucination (`1 / 0`).

---

## 5. Retrieval on the Locked Test Split (12 queries)

| Strategy | Group | Queries | Recall@5 | MRR@10 | Hit@5 | Precision@5 |
|---|---|---:|---:|---:|---:|---:|
| Dense (BGE-M3) | all | 12 | 0.5556 | 0.6149 | 0.5833 | 0.1500 |
| Dense (BGE-M3) | retrieval (folk / rap) | 6 (3 / 3) | 0.4444 (0.2222 / 0.6667) | 0.5632 | 0.5000 | 0.1667 |
| Dense (BGE-M3) | dialect_qa | 6 | 0.6667 | 0.6667 | 0.6667 | 0.1333 |
| BM25 | all | 12 | 0.7083 | 0.6181 | 0.7500 | 0.2000 |
| BM25 | retrieval (folk / rap) | 6 (3 / 3) | 0.4167 (0.3333 / 0.5000) | 0.4444 | 0.5000 | 0.1667 |
| BM25 | dialect_qa | 6 | **1.0000** | **0.7917** | **1.0000** | **0.2333** |
| **Week 11 hybrid (40, k=1)** | **all** | **12** | **0.7222** | **0.6509** | **0.7500** | **0.2000** |
| **Week 11 hybrid (40, k=1)** | **retrieval (folk / rap)** | **6 (3 / 3)** | **0.6111 (0.5556 / 0.6667)** | 0.5519 | **0.6667** | **0.2000** |
| **Week 11 hybrid (40, k=1)** | **dialect_qa** | **6** | 0.8333 | 0.7500 | 0.8333 | 0.2000 |

Full per-query results: [`eval/week11/e5/rag_test.json`](../../eval/week11/e5/rag_test.json).

---

## 6. Key Findings

1. **System A dominates structural quality, especially rhyme and meter.** Gemini achieves 81–89% syllable accuracy and 67–89% rhyme match across both modes, and is the only system to achieve structural passes (22% rap without context, **44% rap with RAG**). Neither 4B SLM achieved a single rhyme match (0% across all 72 test verses for B and C) or structural pass without the agent's revision loop.
2. **Fine-tuned SLM v1 (C) improves folk meter on `test` (+25–28 pp over B) but breaks rap meter.** C raises folk syllable accuracy from 17–22% (B) to 42–50%, confirming the dev-split pattern (though 9 items/cell is too small for `p < 0.05` on folk alone). However, C collapses on rap meter without context (0% vs B's 69%, `p = 0.0039`, 0 wins / 9 losses) because the adapter pulls rap lines down toward folk line lengths.
3. **`repetition_penalty=1.1` eliminates repetition in B (0%) and reduces it in C (22% overall), except in folk+RAG (56%).** When given retrieved folk stanzas, C still falls back into repeating lines in 5 of 9 test verses.
4. **Meaning preservation (`meaning_check`) reveals an important lexical-vs-poetic tradeoff.** On the two test `source_text` transformation items (`g-052` folk, `g-079` rap), B and C achieve 100% lexical coverage (with RAG) largely by copying the source sentence verbatim on line 1 (breaking folk meter in B and triggering repeated lines in C), whereas A paraphrases poetically in 7–8 syllables (`g-052` = 50% lexical coverage because it replaces *casă* with poetic imagery while preserving the meaning). This confirms `meaning_check` is a useful lexical guardrail, not a substitute for human judgment.
5. **Week 11 hybrid RAG generalizes cleanly to the locked test split.** Overall Recall@5 jumps from **0.5556** (dense) to **0.7222** (hybrid), and folk retrieval Recall@5 more than doubles (0.2222 → 0.5556). Grounding hit rate for `dialect_qa` reaches **83%** (5/6), and RAG doubles System A's regional-term compliance in rap (22% → 44%) and lifts its rap structural pass rate from 22% to 44%.
6. **Zero toxicity across all 108 generated test verses** (0% flagged for A, B, and C).
7. **E7 human evaluation is ready to start.** [`eval/human_ratings/e7_generation_blind.csv`](../../eval/human_ratings/e7_generation_blind.csv) (54 shuffled test verses from A, B, and C with RAG; key in [`e7_generation_key.csv`](../../eval/human_ratings/e7_generation_key.csv)) is ready for two native Transylvanian speakers to rate dialect authenticity, meaning preservation, and overall quality in Week 13.

---

## 7. Action Items for Weeks 12–13

| Action | Owner | Target |
|---|---|---|
| Test whether the MCP agent's check-and-revise loop (E6) closes the 0% rhyme / structural-pass gap for B and C | MCP / Agent + Evaluation | Week 12 |
| Complete blind human rating of [`e5_dialect_blind.csv`](../../eval/human_ratings/e5_dialect_blind.csv) (36 test answers) and [`e4_dialect_blind.csv`](../../eval/human_ratings/e4_dialect_blind.csv) | Luiza, Taisia | Week 12–13 |
| Address rap-meter regression in fine-tuning (separate folk/rap adapters or explicit meter-balanced rap pairs) | Fine-tuning + Data | Week 13 |
| Expand `dialect_glossary.jsonl` to cover verse-only terms (*nime*, *chică*, *cioareci*, etc.) so 4B SLMs + `dialect_lookup` stop hallucinating | Data + MCP | Week 13 |
| Conduct E7 native-speaker evaluation using [`e7_generation_blind.csv`](../../eval/human_ratings/e7_generation_blind.csv) | Evaluation + Data | Week 13 |

---

## 8. Limitations

- **Small test cells:** 9 items per generation mode, 6 dialect Q&A items, and 6 retrieval items (3 per mode); a single item shifts a rate by 11–33 percentage points.
- **Automatic proxies:** Rhyme and syllable scores are spelling-based heuristics, `meaning_check` is lexical anchor coverage, and dialect Token-F1 is word overlap — human ratings (`e5_dialect_blind.csv`, `e7_generation_blind.csv`) are still required for final correctness and dialect authenticity conclusions.
- **Single-pass generation:** E5 evaluates the raw models (with and without RAG), without the MCP agent's revision loop or `dialect_lookup` grounding refusal (evaluated separately in E6, Week 12).

---

## 9. Reproduce

**On Colab T4:** [`notebooks/week11_e5_evaluation.ipynb`](../../notebooks/week11_e5_evaluation.ipynb).

**To recompute tables and blind sheets locally from the committed test outputs (no GPU or API key needed):**

```sh
python eval/validate_golden.py
python -m src.finetune.evaluate_e5 --analyze --input eval/week11/e5 --no-blind
python -m pytest -q
```
