# Week 9 — Fine-Tuning Lead: Commercial Baseline (A) vs Untuned SLM (B)

**Task (timeline, Week 9):** run the commercial baseline and the untuned SLM on the same evaluation prompts; record output quality and limitations.
**Date:** 2026-11-29. **Prepared by:** Evaluation & Documentation Lead (Luiza), on behalf of the Fine-Tuning Lead.

## Setup

| | System A: commercial baseline | System B: untuned SLM |
|---|---|---|
| Model | `gemini-3.5-flash-lite` (Gemini API, free tier) | `Qwen/Qwen3-4B-Instruct-2507` and `google/gemma-3-4b-it` (Week 8 run) |
| Run | 2026-11-29, from a laptop | 2026-11-26, Colab T4 |
| Decoding | Temperature 0; thinking level "low"; thinking tokens are not counted against the cap | Greedy, BF16 |
| Items | The same 56 validated dev items (42 generation, 14 dialect) | same |
| Context (`rag`) | **Identical** top-3 chunks: A reuses `eval/week8/model_comparison/contexts.json` | same file |
| Prompt and caps | Identical prompt text; 200 visible tokens for generation, 300 for dialect | same |
| Scoring | `src/finetune/compare_models.py`, same rules for both | same |

Gemini 3.8 Flash was tried first but allows only 20 requests per day on the free tier; Gemini 3.5 Flash-Lite allows 500. The API did not return a more specific model version than the model ID.

Results: A in `eval/week9/system_a/`, B in `eval/week8/model_comparison/`.

## Results

### Generation (21 folk and 21 rap items per row)

| System | Condition | Mode | Structural pass | Line count OK | Syllable acc. | Rhyme match | Exact rhyme | Regional OK |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A: Gemini 3.5 Flash-Lite | no_rag | folk | 0% | 90% | 77% | 48% | 24% | 10% |
| A: Gemini 3.5 Flash-Lite | rag | folk | 5% | 100% | 88% | 62% | 29% | 14% |
| B: Qwen3-4B | no_rag | folk | 0% | 100% | 6% | 0% | 0% | 0% |
| B: Qwen3-4B | rag | folk | 0% | 90% | 17% | 5% | 0% | 5% |
| B: Gemma 3 4B | no_rag | folk | 0% | 90% | 13% | 14% | 0% | 0% |
| B: Gemma 3 4B | rag | folk | 0% | 95% | 22% | 19% | 5% | 0% |
| A: Gemini 3.5 Flash-Lite | no_rag | rap | 24% | 100% | 77% | 57% | 38% | 38% |
| A: Gemini 3.5 Flash-Lite | rag | rap | 19% | 100% | 85% | 86% | 57% | 19% |
| B: Qwen3-4B | no_rag | rap | 0% | 100% | 60% | 5% | 5% | 5% |
| B: Qwen3-4B | rag | rap | 0% | 100% | 64% | 0% | 0% | 24% |
| B: Gemma 3 4B | no_rag | rap | 0% | 100% | 63% | 19% | 5% | 5% |
| B: Gemma 3 4B | rag | rap | 0% | 100% | 76% | 10% | 0% | 14% |

*Rescored on 2026-12-02 from the saved outputs: approximate rhyme now counts as rhyme (team decision, criteria §2); **Exact rhyme** gives the previous rhyme numbers.*

*Rescored on 2026-12-08: a line paired with an identical line no longer counts as rhyme (criteria §2). Only B (Qwen3-4B) no_rag folk changes (rhyme and exact rhyme 5% → 0%).*

### Dialect questions (14 items per row)

| System | Condition | Correct (AI-assisted, preliminary) | Grounding hit | Token-F1 (proxy) | Hit token limit |
|---|---|---:|---:|---:|---:|
| A: Gemini 3.5 Flash-Lite | no_rag | 14 / 14 | – | 15% | 0 |
| A: Gemini 3.5 Flash-Lite | rag | 14 / 14 | 67% | 18% | 0 |
| B: Qwen3-4B | no_rag | 2 / 14 | – | 9% | 0 |
| B: Qwen3-4B | rag | 3 / 14 | 67% | 9% | 0 |
| B: Gemma 3 4B | no_rag | 4.5 / 14 | – | 9% | 0 |
| B: Gemma 3 4B | rag | 4 / 14 | 67% | 8% | 2 |

*Correct (AI-assisted, preliminary)*: an AI-assisted reading against the reference answers (1 = correct, 0.5 = partly correct, 0 = wrong), not a human evaluation. Native-speaker ratings (Luiza and Taisia, blind) are planned with E4 in Week 10, where the base and fine-tuned answers are rated together. The B values are from the Week 8 report. Grounding hit is identical for all systems because they receive the same context.

## Findings

1. **The commercial baseline is far ahead on dialect knowledge.** A answers all 14 dialect questions correctly, with or without context; the untuned 4B models get 2–4.5 of 14 and invent meanings. The gap is knowledge, not retrieval: A is right even without context.
2. **A is much better at form, but still not reliable.** A almost always writes the requested number of lines and keeps most lines in the syllable range (77–88% vs 6–22% for folk with B). It meets the full structural check mostly for rap (19%–24%); folk verses rarely pass (0–5%), mainly because they use few validated regional words and still miss the rhyme scheme in 38–52% of cases (48%–62% rhyme match; 24%–29% exact).
3. **Retrieved context helps A on structure, not on vocabulary.** With context, A's syllable accuracy and rap rhyme match rise (rap rhyme 57% → 86%; exact 38% → 57%), but its use of validated regional words drops for rap (38% → 19%); it copies the style of the chunks rather than their vocabulary.
4. **A has its own weaknesses.** It adds an exaggerated folksy voice to plain dialect answers ("Apăi, dragule…"), invents word origins (it calls *curechi* a Hungarian loan; the word is of Latin origin), and occasionally adds notes after the verse.
5. **The target for fine-tuning (system C) is clear:** close the dialect-knowledge gap (B 2–4.5 / 14 vs A 14 / 14) and the form gap (syllables, line count); rhyme remains hard even for A and needs the agent's revision loop with `rhyme_checker`.

## Limitations

- A is a Flash-Lite model chosen for free-tier limits; a larger commercial model would likely score higher.
- 21 items per mode and 14 dialect items: one item moves a rate by 5–7 points.
- Dialect correctness is an AI-assisted preliminary reading, not a human evaluation (native-speaker ratings follow with E4).
- **Data use:** on the Gemini API free tier, Google may use requests to improve its products. Only dev items were sent. The locked **test** split must not be sent through the free tier: use a paid tier (where data is not used for training) for the final A-vs-B-vs-C comparison (E5).

## How to run

```powershell
pip install google-genai
$env:GEMINI_API_KEY = "<your key>"   # never commit the key
python -m src.finetune.compare_models --models gemini --gemini-model gemini-3.5-flash-lite --min-interval 5 `
    --contexts eval/week8/model_comparison/contexts.json --output eval/week9/system_a
```

`--rescore <folder>` recomputes the scores from saved outputs without calling any model.
