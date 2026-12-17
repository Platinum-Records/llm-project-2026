# Week 11 — Fine-tuning Lead: QLoRA run 2 and fine-tuned SLM v1

**Result:** run 2 did not beat run 1. Under the selection rule fixed before the run, run 1 has the best score (0.229 against 0.225 for run 2 after epoch 3, practically a tie). It becomes the **fine-tuned SLM v1**. The cleaned training data did not reduce the repeated lines: 63–75% of the run 2 verses repeat a line, as with run 1. A decoding change works better. A repetition penalty of 1.1 cuts v1's repeated lines from 63% to 24% and raises its score to 0.320. B with the same penalty reaches 0.362. Against the base model, v1 keeps one clear gain, folk meter, and writes worse rap meter. It does not improve rhyme, regional words or dialect answers.

Run on 2026-12-17 on a Colab Tesla T4, dev split only (56 items). Plan and selection rule: committed in `bc5e7b8` before any run 2 output existed.

## Plan (fixed before the run)

**Goal (timeline, Week 11):** run a second QLoRA experiment, select the best checkpoint and compare the fine-tuned model with the base model. Deliverable: fine-tuned SLM v1 and this comparison report.

**What changes from run 1.** Only the data: `data/finetune/week11_train.jsonl` (62 pairs: 34 folk, 19 rap, 9 dialect), prepared by the Data Lead after E4. The new file drops the one target with a repeated line and adds ten original rap targets with a regional word each ([Data Lead, Week 11](data-lead.md)). Hyperparameters stay as in run 1 (r = 16, alpha 32, 3 epochs, lr 2e-4, cosine, batch 4 × 2, seed 42), so that the final checkpoint isolates the effect of the data. The adapter is saved after every epoch: the earlier checkpoints are the "fewer steps" variants proposed in E4.

**Candidates.** Run 2 after epochs 1, 2 and 3, and run 1 (Week 10). Each runs on the 56 dev items with the Week 8 contexts, greedy decoding and the Week 10 scorer, exactly as B and run 1 did in E4. The test split is not used.

**Selection rule** (`src/finetune/select_checkpoint.py`):

> score = mean over the four generation cells (folk / rap × without / with context) of the mean of syllable accuracy, rhyme match, regional OK and (1 − repeated lines). Ties go to fewer repeated lines, then to the candidate listed first (run 2 epoch 1, 2, 3, run 1).

Dialect token-F1 is reported but not used: it measures word overlap, not correctness, and the blind human rating of E4 is not done yet. Structural pass is left out because it is 0% for every C so far and cannot separate candidates. The selected candidate becomes **v1** (`models/qwen3-4b-qlora-v1`, the default adapter of `--models qwen3-4b-qlora` and of the agent's `--model qwen3-4b-qlora`).

**Repetition penalty.** E4 asked to test a decoding penalty against repeated lines, applied to all systems alike. B and v1 run once more with `repetition_penalty=1.1` (Hugging Face models only). The Gemini API has no equivalent setting, so A is not rerun; whether E5 uses the penalty is the Evaluation Lead's decision.

## Run 2 training

| | Run 2 |
|---|---|
| Data | 62 pairs; 56 train / 6 validation (stratified: 3 folk, 2 rap, 1 dialect) |
| Steps, time | 21 steps (7 per epoch), 1.4 min, peak 4.18 GiB GPU memory |
| Train loss | 2.457 |
| Validation answer loss (perplexity) | base 3.686 (39.9) → epoch 1: 2.688 (14.7), epoch 2: 2.624 (13.8), epoch 3: 2.610 (13.6) |
| Versions | transformers 5.27.1, trl 1.20.0, peft 0.22.0, bitsandbytes 0.51.0, torch 2.14.1 |

![Run 2 loss](../../eval/week11/qlora/loss.png)

The validation loss is not comparable with run 1 (3.30 → 2.40): the validation pairs are different. Full report with the split, hashes and loss history: [`eval/week11/qlora/train_report.json`](../../eval/week11/qlora/train_report.json).

## Checkpoint selection (dev split)

| Candidate | Score | Folk syllables (no / with context) | Rap syllables (no / with) | Rhyme | Regional OK | Repeated lines | Line count OK |
|---|---:|---:|---:|---:|---:|---:|---:|
| Run 2, epoch 1 | 0.192 | 21% / 49% | 50% / 63% | 5% | 1% | 75% | 86% |
| Run 2, epoch 2 | 0.204 | 8% / 49% | 48% / 69% | 6% | 4% | 71% | 89% |
| Run 2, epoch 3 | 0.225 | 16% / 56% | 45% / 66% | 4% | 4% | 63% | 95% |
| **Run 1 → v1** | **0.229** | 46% / 55% | 42% / 52% | 2% | 4% | 63% | 96% |
| *B (base, reference)* | *0.354* | 6% / 17% | 60% / 64% | 2% | 8% | 6% | 98% |
| *A (Gemini, reference)* | *0.663* | 77% / 88% | 77% / 85% | 63% | 20% | 0% | 98% |

Rhyme, regional OK, repeated lines and line count are means over the four cells; 21 items per cell. Machine tables: [`eval/week11/selection/selection.md`](../../eval/week11/selection/selection.md).

1. **The margin is within noise.** One item changes one component of one cell by about 5 points, which moves the score by about 0.003. Run 1 and run 2 epoch 3 differ by 0.004, so the rule decides a practical tie. The rule picks run 1, the adapter whose behaviour E4 has already documented.
2. **The cleaned data did not remove repetition.** Run 2 trains on targets without any repeated line, yet repeats lines as often as run 1 (63%), and more after fewer steps (75% after epoch 1). Repetition is therefore not copied from the training targets. It comes from short training on short, regular verses combined with greedy decoding, which loops once a line is complete.
3. **The ten new rap targets helped rap with context only.** Rap syllable accuracy with context went from 52% (run 1) to 66% (run 2 epoch 3), about B's 64%. Without context it stayed at 45%. Folk without context lost the meter gain (16% against run 1's 46%).

## v1 against the base model, with and without the repetition penalty

| System | Decoding | Score | Folk syllables (no / with) | Rap syllables (no / with) | Rhyme | Regional OK | Repeated lines | Dialect token-F1 (no / with) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B | greedy | 0.354 | 6% / 17% | 60% / 64% | 2% | 8% | 6% | 9% / 9% |
| v1 | greedy | 0.229 | 46% / 55% | 42% / 52% | 2% | 4% | 63% | 11% / 14% |
| B | greedy + penalty 1.1 | 0.362 | 6% / 10% | 69% / 67% | 2% | 5% | 0% | 10% / 9% |
| v1 | greedy + penalty 1.1 | 0.320 | 56% / 36% | 18% / 50% | 6% | 6% | 24% | 10% / 9% |

Paired test of v1 against B, with the penalty applied to both (same item, two-sided sign test). Full table: [`eval/week11/penalty/selection.md`](../../eval/week11/penalty/selection.md).

| Cell | Syllable accuracy: v1 better / worse / tie | p | Repeated lines: v1 fewer / more / tie | p |
|---|---:|---:|---:|---:|
| folk, no context | 16 / 1 / 4 | 0.0003 | 0 / 7 / 14 | 0.016 |
| folk, with context | 12 / 3 / 6 | 0.035 | 0 / 4 / 17 | 0.125 |
| rap, no context | 2 / 17 / 2 | 0.0007 | 0 / 6 / 15 | 0.031 |
| rap, with context | 5 / 11 / 5 | 0.21 | 0 / 3 / 18 | 0.25 |

4. **The penalty is the effective fix for repetition.** It cuts v1's repeated lines from 63% to 24% (B: 6% → 0%) and raises v1's score from 0.229 to 0.320. B changes little (0.354 → 0.362). Line count stays at 90–100%.
5. **Folk meter remains v1's one significant gain** (p = 0.0003 without context, 0.035 with). Half of the base model's folk lines have 10–13 syllables (median 11–12); half of v1's have 7–9 (median 8).
6. **Rap meter is significantly worse without context** (18% against 69%, p = 0.0007). v1 writes rap in shorter lines (median 11 syllables against 14 for B); with context the gap is not significant.
7. **No gain in rhyme, regional words or dialect answers**, for either system. Rhyme stays at 2–6% and token-F1 at 9–14%; both systems remain far below A (rhyme 63%).
8. **Toxicity:** no output of any candidate or decoding setting was flagged (0% in all cells).

## Fine-tuned SLM v1

| | |
|---|---|
| Name | `qwen3-4b-qlora-v1` = QLoRA run 1 (Week 10) |
| Base | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Adapter | LoRA r = 16, alpha 32, 7 projection modules, 33.0 M trainable parameters, 132 MB, SHA-256 `8aa1edc755bcd9ee8ee026593d29801bd05b3fdfab7f91812159e8ee30383dbc` |
| Training | [Week 10 report](../week10/finetuning-lead.md), [`eval/week10/qlora/train_report.json`](../../eval/week10/qlora/train_report.json) |
| Location | Google Drive, `MyDrive/platinum-records/qwen3-4b-qlora-v1/` (not in git, see [Week 12](../week12/finetuning-lead.md)); reference: [`eval/week11/model_v1.json`](../../eval/week11/model_v1.json) |
| Use | `python -m src.finetune.compare_models --models qwen3-4b-qlora` or `python -m src.agent.run "…" --model qwen3-4b-qlora`, with the adapter in `models/qwen3-4b-qlora-v1/` |
| Recommended decoding | greedy with `--repetition-penalty 1.1`, applied to B as well |

## Handoff and open points

| Point | Owner | Action |
|---|---|---|
| E5 (A, B, C on the locked test split) | Evaluation | Use v1. Decide whether E5 uses the penalty 1.1 for B and C (recommended); A has no equivalent setting. `compare_models` refuses the test split by design, so the Evaluation Lead adds the switch for E5 |
| v1 is worse than B on the overall score | Fine-tuning | Week 13: rap targets with explicit meter, or train rap and folk as separate adapters, and keep the penalty |
| Share the v1 folder in Drive | Fine-tuning | With Denis (agent integration) and Luiza (E5) |
| Ten new rap targets still need team editorial review | Data | Run 2 is not v1, so v1 is not affected |

## Limitations

- 21 items per cell, one seed, one validation split of 6 pairs; one item moves a rate by about 5 points.
- The selection score weighs four automatic, spelling-based measures equally; it does not cover meaning or authenticity.
- Run 2 changes the data and keeps the hyperparameters; a lower learning rate was not tried separately.
- The penalty value 1.1 was not tuned; other values may trade repetition against meter differently.

## Reproduce

Colab, T4 GPU: [`notebooks/week11_qlora.ipynb`](../../notebooks/week11_qlora.ipynb) (about 90 minutes, most of it generation). On any CUDA machine, from the repository root:

```sh
python eval/validate_finetune.py --data data/finetune/week11_train.jsonl --no-repeated-lines
python -m src.finetune.train_qlora            # run 2: models/qwen3-4b-qlora-w11/epoch-{1,2,3}
for n in 1 2 3; do
  python -m src.finetune.compare_models --models qwen3-4b-qlora --adapter models/qwen3-4b-qlora-w11/epoch-$n \
      --contexts eval/week8/model_comparison/contexts.json --output eval/week11/candidates/epoch-$n
done
python -m src.finetune.select_checkpoint \
    --candidate run2-e1=eval/week11/candidates/epoch-1 run2-e2=eval/week11/candidates/epoch-2 \
                run2-e3=eval/week11/candidates/epoch-3 run1=eval/week10/system_c \
    --reference B=eval/week10/system_b_rescored A=eval/week9/system_a --output eval/week11/selection
# v1 (run 1 adapter) in models/qwen3-4b-qlora-v1, then the penalty comparison:
python -m src.finetune.compare_models --models qwen3-4b --repetition-penalty 1.1 \
    --contexts eval/week8/model_comparison/contexts.json --output eval/week11/penalty/system_b
python -m src.finetune.compare_models --models qwen3-4b-qlora --repetition-penalty 1.1 \
    --contexts eval/week8/model_comparison/contexts.json --output eval/week11/penalty/system_c_v1
python -m src.finetune.select_checkpoint --candidate v1+rp1.1=eval/week11/penalty/system_c_v1 \
    --reference B+rp1.1=eval/week11/penalty/system_b \
    --extra v1=eval/week10/system_c B=eval/week10/system_b_rescored --output eval/week11/penalty
```

The selection tables are recomputed from the committed outputs without a GPU (`select_checkpoint` only reads the folders).
