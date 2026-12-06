# Week 10 — Fine-Tuning Lead: First QLoRA Run (System C)

**Task (timeline, Week 10):** configure QLoRA with 4-bit quantisation and rank r = 16; run the first fine-tuning experiment on the prepared instruction pairs. **Deliverable:** first QLoRA training run and model checkpoint.
**Status:** Code, notebook and tests ready. **Training run and E4 outputs pending** (Colab T4); the results sections below are filled in from `eval/week10/` after the run.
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

Commands, from the repository root:

```sh
python eval/validate_finetune.py
python -m src.finetune.train_qlora --dry-run        # split and config, no GPU
python -m src.finetune.train_qlora                  # GPU: trains, saves models/qwen3-4b-qlora-w10/
python -m src.finetune.compare_models --models qwen3-4b-qlora \
    --contexts eval/week8/model_comparison/contexts.json --output eval/week10/system_c
python -m src.finetune.compare_models --table eval/week8/model_comparison eval/week10/system_c \
    --models qwen3-4b qwen3-4b-qlora
```

If the dialect pairs do not get the team's editorial sign-off in time, train without them: `--tasks folk_generation rap_generation`.

The tuned model is also available to the agent for Week 11: `python -m src.agent.run "…" --model qwen3-4b-qlora` (adapter in `models/qwen3-4b-qlora-w10/`).

## Outputs

| File | Content | Committed |
|---|---|---|
| `eval/week10/qlora/train_report.json` | Data hash and split IDs, config, base and tuned validation loss / perplexity, loss per step, time, peak GPU memory, library versions, adapter SHA-256 | yes |
| `eval/week10/qlora/loss.png` | Training and validation loss curve | yes |
| `eval/week10/system_c/` | Outputs and automatic scores of system C on the 56 dev items, `no_rag` and `rag` | yes |
| `eval/week10/e4_b_vs_c.md` | B (Week 8 outputs, rescored 2026-12-02) and C in one table | yes |
| `models/qwen3-4b-qlora-w10/` | LoRA adapter and tokenizer | no (Drive) |

## Results

*To be filled in after the Colab run, from `eval/week10/qlora/train_report.json` and `eval/week10/e4_b_vs_c.md`.*

### Training

| | Value |
|---|---|
| GPU, precision | – |
| Steps, training time | – |
| Final training loss | – |
| Validation loss / perplexity: base → tuned | – |
| Peak GPU memory | – |

### E4: system B (untuned) vs system C (QLoRA), dev split

Same 56 dev items, prompts and top-3 contexts as Week 8; greedy decoding, BF16.

| System | Condition | Folk syllable acc. | Rap syllable acc. | Rhyme match (folk / rap) | Structural pass (folk / rap) | Dialect correct* |
|---|---|---:|---:|---:|---:|---:|
| B: Qwen3-4B | no_rag | 6% | 60% | 5% / 5% | 0% / 0% | 2 / 14 |
| B: Qwen3-4B | rag | 17% | 64% | 5% / 0% | 0% / 0% | 3 / 14 |
| C: Qwen3-4B + QLoRA | no_rag | – | – | – | – | – |
| C: Qwen3-4B + QLoRA | rag | – | – | – | – | – |

*Dialect correctness: blind rating of the B and C answers by the Evaluation and Data Leads (E4); the B values above are the preliminary AI-assisted reading from Week 8.

## Open points

| Point | Owner | Action |
|---|---|---|
| The 9 dialect pairs have technical and source checks but no team editorial sign-off yet | Data + team | Sign off before the run, or train with `--tasks folk_generation rap_generation` |
| 47 training pairs, folk-heavy (31 folk, 8 rap): little signal for rap and dialect | Data + Fine-tuning | Read E4 per task; more rap and dialect pairs for run 2 if C does not improve there |
| The training prompts do not state the evaluation constraints | Fine-tuning | Run 2 (Week 11): constraint-aware prompts measured by the MCP tools |
| E4 dialect correctness needs a blind human rating | Evaluation | Rate B and C answers together |

## Limitations

- A first run with fixed, commonly used settings; no hyperparameter search.
- The 6 validation pairs give a noisy loss; the Golden dev split is the main comparison.
- The rap targets are AI-generated drafts reviewed by the team, so gains on rap show the target style, not authentic regional rap.
- Tests (`tests/test_train_qlora.py`) cover the data preparation, the split, the leakage guard, the TRL settings and system C in the comparison pipeline without a GPU. The training path (SFTTrainer with these settings, answer-only loss mask, evaluation before / after, adapter saving and merging) was also run on a CPU with a tiny random Qwen3 model and the real tokenizer and data (transformers 5.26, trl 1.19, peft 0.22). The 4-bit quantization, the paged 8-bit optimizer and fp16 need CUDA and are exercised only by the Colab run.
