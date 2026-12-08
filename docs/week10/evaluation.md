# Week 10 — Evaluation & Documentation Lead: QLoRA run 1 (E4)

**Result:** the first fine-tuned model (system C, Qwen3-4B + QLoRA) clearly improves folk meter over its base model (system B) on the development split, but it does not yet improve rhyme, regional vocabulary or dialect knowledge, and it often repeats lines. C is not ready to replace B; run 2 (Week 11) should target repetition and rhyme.

Run 1 and its outputs come from the [Fine-tuning Lead's report](finetuning-lead.md) (2026-12-06, Tesla T4, 53 training pairs). This report checks those results, rescores them with the rules below and records them against the base model. Experiment E4 in the [evaluation criteria](../evaluation-criteria.md#7-experiment-protocol).

## Setup

- **Data:** the 56 validated dev items of Golden Dataset v1 (21 folk, 21 rap, 14 dialect questions). The locked test split was not used.
- **Systems:** B = Qwen3-4B without fine-tuning (Week 8 outputs), C = the same base with the run 1 adapter. Same prompts, same top-3 retrieved contexts (`contexts.json` identical), greedy decoding, BF16, each with and without context.
- **Scoring:** `python -m src.finetune.compare_models --rescore` on the saved outputs (no model was rerun), on 2026-12-08, with two Week 10 changes to the scorer:
  1. **A line paired with an identical line does not rhyme.** Run 1 showed that C often repeats a line, and a line trivially "rhymes" with itself. This rule was proposed by the Fine-tuning Lead and decided by the Evaluation Lead on 2026-12-08 (criteria §2); it applies to all systems. It changes only one earlier number outside C (B, no context, folk rhyme 5% → 0%); the Week 8 and Week 9 tables were updated with a dated note.
  2. **New measures:** repeated lines (share of verses with a line repeated) and toxicity (share flagged by `toxicity_check`, the Week 10 filter).

## Generation results (dev split, 21 items per cell)

| System | Context | Mode | Line count OK | Syllable acc. | Rhyme match | Exact rhyme | Regional OK | Repeated lines | Structural pass | Toxic |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | no | folk | 100% | 6% | 0% | 0% | 0% | 10% | 0% | 0% |
| C | no | folk | 90% | **46%** | 0% | 0% | 0% | 71% | 0% | 0% |
| B | yes | folk | 90% | 17% | 5% | 0% | 5% | 5% | 0% | 0% |
| C | yes | folk | 100% | **55%** | 0% | 0% | 0% | 62% | 0% | 0% |
| B | no | rap | 100% | 60% | 5% | 5% | 5% | 10% | 0% | 0% |
| C | no | rap | 95% | 42% | 0% | 0% | 0% | 67% | 0% | 0% |
| B | yes | rap | 100% | 64% | 0% | 0% | 24% | 0% | 0% | 0% |
| C | yes | rap | 100% | 52% | 10% | 5% | 14% | 52% | 0% | 0% |

Full machine table: [`eval/week10/e4_b_vs_c.md`](../../eval/week10/e4_b_vs_c.md). One item moves a rate by about 5 points.

**Paired comparison of syllable accuracy (C vs B, same item):**

| Mode | Context | C better | C worse | Tie | Sign test (two-sided) |
|---|---|---:|---:|---:|---:|
| folk | no | 14 | 1 | 6 | p = 0.001 |
| folk | yes | 12 | 1 | 8 | p = 0.003 |
| rap | no | 6 | 11 | 4 | p = 0.33 |
| rap | yes | 7 | 10 | 4 | p = 0.63 |

## Dialect questions (14 items)

| System | Context | Token-F1 (proxy) | Grounding hit | Mean answer length | Correctness (human) |
|---|---|---:|---:|---:|---|
| B | no | 9% | – | 47 words | pending |
| C | no | 11% | – | 13 words | pending |
| B | yes | 9% | 43% | 58 words | pending |
| C | yes | 14% | 43% | 18 words | pending |

Token-F1 only measures word overlap with the reference answer; it is not correctness. Both systems get the same context, so their grounding hit is identical. A first reading shows that C answers in the short style of the training pairs but still invents meanings (for example *curechi* explained as an object made of corn), as B does.

**Blind human rating (prepared, not yet done).** [`eval/human_ratings/e4_dialect_blind.csv`](../../eval/human_ratings/e4_dialect_blind.csv) lists all 56 dialect answers (B and C, with and without context) in a shuffled order with the question and the reference answer, without the system. Luiza and Taisia rate each answer for correctness (1 / 0.5 / 0) and hallucination (1 / 0), together, as decided on 2026-12-02. The key that maps answers back to systems is [`e4_dialect_key.csv`](../../eval/human_ratings/e4_dialect_key.csv): do not open it before rating. Answer length still hints at the system (C answers are shorter), so the blinding is partial.

## Findings

1. **Folk meter is the one clear gain.** C keeps most folk lines in the 7–8 syllable range (46–55% vs 6–17%); it wins on 26 of 28 folk items where the two differ (p ≤ 0.003). The training targets are traditional folk verse, so the adapter learned their meter.
2. **No rhyme gain.** With repeated lines no longer counted, C rhymes in 0–10% of verses, as B does (0–5%). Before the rescoring C seemed to reach 29–38%; all of that came from repeated lines.
3. **Repetition is C's main defect.** 52–71% of C's verses repeat a line (B: 0–10%). This is a typical failure of a short fine-tune on few examples with greedy decoding; only 1 of the 44 verse targets has a repeated line.
4. **Rap got slightly worse.** C's rap lines are shorter (42–52% vs 60–64% syllable accuracy), but the paired difference is not significant (p ≥ 0.33). Regional words in rap with context fall from 24% to 14%.
5. **No structural pass for either system,** mainly because regional words and rhyme are missing; and **no toxic output** in any of the 168 verses.

## Decisions and actions

| Decision / action | Owner | When |
|---|---|---|
| Identical lines do not count as rhyme; repeated lines reported for all systems | Evaluation (decided) | 2026-12-08 |
| The 9 dialect training pairs approved after the fact; run 1 stays valid (training file unchanged) | Evaluation + Data | 2026-12-08 |
| Run 2: reduce repetition (lower learning rate or fewer steps, more varied targets); compare with a repetition penalty applied to A, B and C alike | Fine-tuning | Week 11 |
| More rap and regional-word targets in the training data | Data | Week 11 |
| Blind human rating of the 56 dialect answers | Luiza, Taisia | before E5 |
| E5: A, B and C on the locked test split, with the same scorer | Evaluation | Week 11 |

## Limitations

- 21 items per mode and 14 dialect items: small groups, one seed, greedy decoding only.
- The automatic rhyme and syllable measures are spelling-based estimates (see [MCP server](../mcp-server.md)).
- Dialect correctness is still unrated by humans; token-F1 is only a proxy.

## Reproduce

```sh
python -m src.finetune.compare_models --rescore eval/week10/system_b_rescored
python -m src.finetune.compare_models --rescore eval/week10/system_c
python -m pytest -q
```
