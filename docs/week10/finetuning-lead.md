# Week 10 — Fine-Tuning Lead: First QLoRA Run (System C)

**Task (timeline, Week 10):** configure QLoRA with 4-bit quantisation and rank r = 16; run the first fine-tuning experiment on the prepared instruction pairs. **Deliverable:** first QLoRA training run and model checkpoint.
**Status:** First run complete on 2026-12-06 (Colab, Tesla T4): adapter trained, E4 outputs on the dev split scored. Results in `eval/week10/`. Blind human rating of the dialect answers (E4) pending.
**Prepared by:** Fine-Tuning Lead (Răzvan).

## Setup

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (the untuned system B); revision resolved and recorded in the run report |
| Method | QLoRA: base loaded in 4-bit NF4 with double quantization (bitsandbytes); LoRA adapter trained on top |
| LoRA | r = 16, alpha = 32, dropout 0.05, on all attention and MLP projections (`q/k/v/o_proj`, `gate/up/down_proj`) |
| Training | 3 epochs, learning rate 2e-4, cosine schedule, 10% warmup, batch 4 × gradient accumulation 2 (effective 8), paged 8-bit AdamW, gradient checkpointing, max length 512 tokens, seed 42 |
| Precision | fp16 on a T4 (no BF16 support); bf16 automatically on GPUs that support it |
| Loss | On the assistant answer only (prompt / completion format, `completion_only_loss`) |
| Data | `data/finetune/week10_train.jsonl` (Data Lead, [report](data-lead.md)): 53 pairs, 35 folk, 9 rap, 9 dialect Q&A |
| Split | Stratified, 10% per task (at least one pair): **47 train** (31 folk, 8 rap, 8 dialect), **6 validation** (4 folk, 1 rap, 1 dialect). The exact IDs are in the run report |
| Hardware | Google Colab, Tesla T4 (15 GB) |

### Prompt format

Training prompts use the same frame as the evaluation prompts in `compare_models.build_message`: the project instruction (*Ești un asistent care scrie poezie populară ardelenească…*), a blank line, the Data Lead's request, and the same closing sentence as the evaluation prompt (*Scrie doar versurile, fără explicații.* for verses, *Răspunde pe scurt, în una sau două propoziții.* for dialect questions). The tuned model thus learns the answer format it is evaluated with.

The syllable, rhyme and regional-word constraints of the evaluation prompts are **not** added to the training prompts: the source verses do not all meet them (folk: 160 of 189 lines in the 7–8 syllable range, 22 of 35 pass the rhyme check), so stating them would teach the model that the constraints may be ignored. A constraint-aware format, with the constraints measured on each target by the MCP tools, is a candidate for the second run (Week 11).

### Why these settings

- **r = 16, 4-bit:** fixed by the architecture and timeline.
- **All projections, alpha = 2r:** the usual QLoRA setting; with 47 pairs the adapter (about 33 M trainable parameters, under 1% of the model) is still small.
- **3 epochs, 2e-4:** 47 pairs give 6 optimizer steps per epoch; more epochs on so few pairs risk memorising the verses. The validation loss after every epoch shows whether the model overfits.
- **Validation pairs:** the base model's loss on them is measured before training (the LoRA update starts at zero), so base and tuned perplexity are measured on the same answers. Checkpoint choice itself uses the Golden **dev** split, as the evaluation criteria allow.

## Safeguards

- `eval/validate_finetune.py` (Data Lead) must pass first: provenance, approvals, duplicates and overlap with all 100 Golden items.
- `train_qlora.py` also refuses any pair built from a corpus record that grounds a Golden answer (`expected_chunks`).
- The adapter is saved to `models/` (ignored by git) and to Google Drive, **not** to GitHub: the folk digitization reuse terms are unconfirmed and the corpus is not cleared for public release. The run report records the adapter's SHA-256, so results stay traceable to the exact weights.
- Only the dev split is used. The test split stays locked for E5.

## How to run

**Colab (T4):** open `notebooks/week10_qlora.ipynb` and run the cells in order: validators, dry run, training, adapter copy to Drive, E4 smoke test, E4 full run, B vs C table, results zip. Unpack the zip into the repository and commit `eval/week10/`.

Commands, from the repository root (*since Week 11 the script defaults are run 2, so the run 1 arguments are spelled out*):

```sh
RUN1="--data data/finetune/week10_train.jsonl --adapter-dir models/qwen3-4b-qlora-w10 --report-dir eval/week10/qlora"
python eval/validate_finetune.py
python -m src.finetune.train_qlora $RUN1 --dry-run  # split and config, no GPU
python -m src.finetune.train_qlora $RUN1            # GPU: trains, saves models/qwen3-4b-qlora-w10/
python -m src.finetune.compare_models --models qwen3-4b-qlora --adapter models/qwen3-4b-qlora-w10 \
    --contexts eval/week8/model_comparison/contexts.json --output eval/week10/system_c
python -m src.finetune.compare_models --table eval/week8/model_comparison eval/week10/system_c \
    --models qwen3-4b qwen3-4b-qlora
```

If the dialect pairs do not get the team's editorial sign-off in time, train without them: `--tasks folk_generation rap_generation`.

The tuned model is also available to the agent for Week 11: `python -m src.agent.run "…" --model qwen3-4b-qlora` (*since Week 11 this loads v1 from `models/qwen3-4b-qlora-v1/`; see the [Week 11 report](../week11/finetuning-lead.md)*).

## Outputs

| File | Content | Committed |
|---|---|---|
| `eval/week10/qlora/train_report.json` | Data hash and split IDs, config, base and tuned validation loss / perplexity, loss per step, time, peak GPU memory, library versions, adapter SHA-256 | yes |
| `eval/week10/qlora/loss.png` | Training and validation loss curve | yes |
| `eval/week10/system_c/` | Outputs and automatic scores of system C on the 56 dev items, `no_rag` and `rag` | yes |
| `eval/week10/system_b_rescored/` | System B's Week 8 outputs (unchanged), rescored with the current Golden labels so that B and C are scored the same way | yes |
| `eval/week10/e4_b_vs_c.md` | B (rescored) and C in one table | yes |
| `models/qwen3-4b-qlora-w10/` | LoRA adapter and tokenizer | no: run 1 is in the Fine-Tuning Lead's Google Drive, `MyDrive/platinum-records/qwen3-4b-qlora-w10/` (adapter 132 MB, SHA-256 in the run report); shared with the team on request |

## Results

Run on 2026-12-06 on Google Colab (Tesla T4), commit `0d05407`. All 53 pairs were used (47 train, 6 validation), **including the 9 dialect pairs whose editorial sign-off was still pending** (see Open points).

### Training

| | Value |
|---|---|
| GPU, precision | Tesla T4; fp16 mixed precision, adapter weights in fp32 |
| Steps, training time | 18 steps (3 epochs), 1.2 minutes |
| Trainable parameters | 33,030,144 (LoRA, r = 16) |
| Final training loss | 2.45 (mean over the run; 3.52 at step 1, 1.9–2.1 in epoch 3) |
| Validation loss / perplexity: base → tuned | 3.30 / 27.1 → **2.40 / 11.0** (epoch 1: 2.49, epoch 2: 2.42) |
| Peak GPU memory | 4.2 GiB |
| Versions | torch 2.14.1, transformers 5.26.0, trl 1.19.0, peft 0.22.0, bitsandbytes 0.50.2 |
| Adapter SHA-256 | `8aa1edc755bc…` (full hash in the run report) |

The validation loss falls in every epoch and flattens in epoch 3, so the run did not overfit the 6 validation answers. Loss curve: `eval/week10/qlora/loss.png`.

**First attempt failed and was fixed:** for quantized models, `SFTTrainer` (trl 1.x) casts the trainable LoRA weights to bf16, and fp16 training on a T4 cannot unscale bf16 gradients. `train_qlora.adapter_to_fp32` returns the adapter to fp32 when the GPU has no native bf16 (504 tensors in this run).

### E4: system B (untuned) vs system C (QLoRA), dev split

Same 56 dev items (21 folk, 21 rap, 14 dialect), prompts and top-3 contexts as Week 8 (`contexts.json` identical); greedy decoding, BF16. Full table: `eval/week10/e4_b_vs_c.md`.

| System | Condition | Folk syllable acc. | Rap syllable acc. | Rhyme match (folk / rap) | Exact rhyme (folk / rap) | Regional OK (folk / rap) | Structural pass (folk / rap) | Dialect token-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B: Qwen3-4B | no_rag | 6% | 60% | 0% / 5% | 0% / 5% | 0% / 5% | 0% / 0% | 9% |
| B: Qwen3-4B | rag | 17% | 64% | 5% / 0% | 0% / 0% | 5% / 24% | 0% / 0% | 9% |
| C: Qwen3-4B + QLoRA | no_rag | **46%** | 42% | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | 11% |
| C: Qwen3-4B + QLoRA | rag | **55%** | 52% | 0% / 10% | 0% / 5% | 0% / 14% | 0% / 0% | 14% |

*Rescored on 2026-12-08 with the evaluation rule decided after finding 2: a line paired with an identical line does not count as rhyme (criteria §2). Before the rescoring, C showed 29–38% rhyme match, all from repeated lines; see the [Week 10 evaluation report](evaluation.md).* Grounding hit (dialect, rag) is 43% for both systems: they get the same context.

**B was rescored.** The Week 8 summary reports a grounding hit of 67% for B, scored with the Golden labels of 2026-12-02. The retrieval labels changed on 2026-12-03 (`2a9b228`). Rescored with the current labels (`eval/week10/system_b_rescored/`, outputs unchanged), B's grounding hit is 43%, the same as C's; all other B scores are unchanged.

### Findings

1. **The adapter learned the meter of the folk targets.** The line count was already right for B and stays so (C: 81 of 84 generation items, B: 82). Folk lines are now close to the target meter: median 8 syllables per line against 11 for B, and folk syllable accuracy rises from 6–17% to 46–55%. Rap lines got shorter (mean 12.6 syllables against 14.4), so more of them fall under the 12-syllable minimum: rap syllable accuracy drops from 60–64% to 42–52%.
2. **C often repeats a line, and this inflates the rhyme scores.** 11–15 of the 21 verses per group contain the same line twice or more (B: 0–2), for example the same line four times for g-031. A repeated line "rhymes" with itself, so the scorer counts it as a match. Without these verses, C has 0–1 matching rhyme per group, as B does: **there is no real rhyme gain yet.** The training targets do not explain it (1 of 44 has a repeated line); it is the usual degeneration of a short fine-tune on few examples under greedy decoding.
3. **No gain in regional words.** Regional OK stays at 0% for folk and falls from 24% to 14% for rap with context.
4. **Dialect knowledge is not fixed.** Token-F1 rises slightly (9% → 11–14%), but a first reading of the answers shows invented meanings (e.g. *bade* explained as "băgați", *curechi* as a corn object). This is expected: the 9 dialect training pairs use other headwords than the Golden items, by design, to avoid leakage. The blind human rating (E4) gives the actual correctness.
5. **Conclusion for run 1:** the training pipeline works and the deliverable (first QLoRA run and checkpoint) is met. C is clearly better than B on folk meter, but worse on rap line length, and its rhyme gain is an artefact and it is not ready to replace B in the agent. Run 2 should address the repetition before the three-system comparison (E5).

## Open points

| Point | Owner | Action |
|---|---|---|
| Run 1 used the 9 dialect pairs before their editorial sign-off. *Resolved 2026-12-08: the pairs were approved by Luiza Mocan; no retraining needed, the training file is unchanged.* | Data + team | — |
| C repeats lines in over half of its verses | Fine-tuning | Run 2 (Week 11): fewer steps or a lower learning rate, more varied targets; compare with a repetition penalty applied to **all** systems, so that decoding stays identical for A, B and C |
| A repeated line counts as a rhyme in the automatic score. *Resolved 2026-12-08: decided by the Evaluation Lead; identical lines no longer count as rhyme and repeated lines are reported for all systems ([evaluation report](evaluation.md)).* | Evaluation + MCP | — |
| Rap lines got shorter; regional words did not improve | Data + Fine-tuning | More rap and regional-word targets (8 rap pairs in run 1); constraint-aware prompts for run 2 |
| E4 dialect correctness needs a blind human rating | Evaluation | Rate the B and C answers together (`eval/week10/system_b_rescored/`, `eval/week10/system_c/`, dialect_qa rows) |

## Limitations

- A first run with fixed, commonly used settings; no hyperparameter search, one seed.
- 21 items per mode and 14 dialect items: one item moves a rate by 5–7 points.
- The 6 validation pairs give a noisy loss; the Golden dev split is the main comparison.
- The rap targets are AI-generated drafts reviewed by the team, so gains on rap show the target style, not authentic regional rap.
- Tests (`tests/test_train_qlora.py`) cover the data preparation, the split, the leakage guard, the TRL settings and system C in the comparison pipeline without a GPU. The training path (SFTTrainer with these settings, answer-only loss mask, evaluation before / after, adapter saving and merging) was also run on a CPU with a tiny random Qwen3 model and the real tokenizer and data (transformers 5.26, trl 1.19, peft 0.22). The 4-bit quantization, the paged 8-bit optimizer and fp16 need CUDA and are exercised only by the Colab run.
