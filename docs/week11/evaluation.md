# Week 11 — Evaluation & Documentation Lead: Systems A vs B vs C (E5)

**Status:** Protocol, evaluation pipeline, unit tests, and Colab notebook ready; awaiting the Colab T4 + Gemini API run on the locked `test` split to populate live results.

This document defines and records **Experiment E5** ([evaluation criteria](../evaluation-criteria.md#7-experiment-protocol)): the three-system comparison of **System A** (commercial baseline), **System B** (untuned SLM), and **System C** (fine-tuned SLM v1) on the **locked `test` split** of Golden Dataset v1.

---

## 1. Pre-registered E5 Setup (fixed before running on `test`)

- **Split:** `test` split of [`data/eval/golden_v1.jsonl`](../../data/eval/golden_v1.jsonl) (**30 validated items** — never used for training, chunking, RAG tuning, or checkpoint selection):
  - `generation` (folk): **9 items**
  - `generation` (rap): **9 items**
  - `dialect_qa`: **6 items**
  - `retrieval`: **6 items** (3 folk, 3 rap)
- **Systems:**
  - **System A (commercial baseline):** Gemini (`gemini-3.8-flash` via Google AI Studio API, temperature 0, low thinking level).
  - **System B (untuned SLM):** `Qwen/Qwen3-4B-Instruct-2507` (BF16, greedy decoding, `repetition_penalty=1.1`).
  - **System C (fine-tuned SLM v1):** `qwen3-4b-qlora-v1` (Run 1 adapter selected in [Week 11 Fine-tuning Lead report](finetuning-lead.md), SHA-256 verified against [`eval/week11/model_v1.json`](../../eval/week11/model_v1.json); BF16 merged base, greedy decoding, `repetition_penalty=1.1`).
- **Decoding decision:** Per the Fine-tuning Lead's Week 11 handoff, `repetition_penalty=1.1` is applied identically to both Hugging Face models (B and C) to mitigate repeated lines without tuning on `test`. System A uses temperature 0 (Gemini has no equivalent `repetition_penalty` parameter). Token caps remain fixed at `200` (generation) and `300` (dialect Q&A).
- **Retrieval configuration:** Week 11 selected hybrid RAG ([Week 11 RAG report](rag.md): BGE-M3 + BM25, pool 40, RRF `k = 1`, no cross-encoder, mode filtering for generation and `dialect_evidence=True` for dialect Q&A). Contexts are retrieved once (`eval/week11/e5/system_b/contexts.json`) and reused verbatim by Systems A, B, and C so every model sees identical inputs.
- **Scoring:**
  - **Structural quality:** line count, syllable accuracy (`syllable_counter`), approximate & exact rhyme (`rhyme_checker`, identical lines excluded), validated regional terms (`DIALECT_TERMS`), repeated lines, toxicity (`toxicity_check`), and combined structural pass.
  - **Meaning preservation:** Week 11 `meaning_check` lexical anchor coverage on `constraints.source_text` (for transformation items) and on the prompt, supplemented by human review.
  - **Dialect Q&A:** token-F1 proxy, grounding hit, mean answer length, plus **blind human correctness & hallucination rating** (`eval/human_ratings/e5_dialect_blind.csv`, generated automatically by `evaluate_e5.py`).
  - **Retrieval (test split):** Recall@5 (primary), MRR@10, Hit@5, and Precision@5 comparing Week 11 hybrid (`40, k=1`) against dense and BM25 baselines.
  - **E7 preparation:** `evaluate_e5.py` also generates `eval/human_ratings/e7_generation_blind.csv` (shuffled test verses from A, B, C with RAG) for Week 13 native-speaker dialect authenticity rating.

---

## 2. Results (Locked Test Split)

> **Pending Colab run:** Run [`notebooks/week11_e5_evaluation.ipynb`](../../notebooks/week11_e5_evaluation.ipynb) on a Colab T4 GPU with `GEMINI_API_KEY` and the `qwen3-4b-qlora-v1` adapter, then commit `eval/week11/e5/` and copy the generated tables from `eval/week11/e5/e5_tables.md` into this section.

### 2.1 Overall generation summary
*(To be populated from `eval/week11/e5/e5_tables.md`.)*

### 2.2 Structural quality and meaning preservation by mode and context
*(To be populated from `eval/week11/e5/e5_tables.md`.)*

### 2.3 Dialect Q&A (automatic + blind human correctness)
*(To be populated from `eval/week11/e5/e5_tables.md` and `eval/human_ratings/e5_dialect_blind.csv`.)*

### 2.4 Retrieval on the locked test split
*(To be populated from `eval/week11/e5/rag_test.json`.)*

### 2.5 Paired significance tests (C vs B, A vs B, A vs C)
*(To be populated from `eval/week11/e5/e5_tables.md`.)*

---

## 3. Reproduce

**On Colab T4 (recommended):** open and run [`notebooks/week11_e5_evaluation.ipynb`](../../notebooks/week11_e5_evaluation.ipynb).

**On any CUDA machine from the repository root** (with `models/qwen3-4b-qlora-v1/` and `GEMINI_API_KEY` set):

```sh
python eval/validate_golden.py
python -m pytest -q tests/test_compare_models.py tests/test_e5.py

python -m src.finetune.evaluate_e5 --retrieval-test --allow-test --output eval/week11/e5

python -m src.finetune.compare_models --models qwen3-4b \
    --split test --allow-test --retrieval week11 --repetition-penalty 1.1 \
    --output eval/week11/e5/system_b

python -m src.finetune.compare_models --models qwen3-4b-qlora \
    --adapter models/qwen3-4b-qlora-v1 \
    --split test --allow-test --repetition-penalty 1.1 \
    --contexts eval/week11/e5/system_b/contexts.json \
    --output eval/week11/e5/system_c

python -m src.finetune.compare_models --models gemini \
    --split test --allow-test \
    --contexts eval/week11/e5/system_b/contexts.json \
    --output eval/week11/e5/system_a

python -m src.finetune.evaluate_e5 --analyze --input eval/week11/e5
```
