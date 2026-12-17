# Week 12 — Fine-tuning Lead: implementation and results v1 on GitHub

**Deliverable (timeline, Week 12):** the fine-tuning scripts, model configuration, training results and model v1, or an accessible reference to it, committed to GitHub. Everything below is in the repository except the adapter weights. The team decided to keep those out of git, because the training corpus is not cleared for public release. The weights are in Google Drive, and the repository holds a reference with a checksum that ties them to the reported runs.

## What is in the repository

| Part | Files |
|---|---|
| Model selection (Weeks 7–9) | [`docs/week7/finetuning-lead.md`](../week7/finetuning-lead.md) (embeddings, E1), [`docs/week8/finetuning-lead.md`](../week8/finetuning-lead.md) (Qwen3-4B against Gemma 3 4B), [`docs/week9/finetuning-lead.md`](../week9/finetuning-lead.md) (system A against B) |
| Fine-tuning code | [`src/finetune/train_qlora.py`](../../src/finetune/train_qlora.py): QLoRA training, epoch checkpoints, run report |
| Evaluation code | [`src/finetune/compare_models.py`](../../src/finetune/compare_models.py): systems A, B and C on the dev split, automatic scoring, repetition penalty. [`src/finetune/select_checkpoint.py`](../../src/finetune/select_checkpoint.py): selection rule and paired sign test |
| Tests | [`tests/test_train_qlora.py`](../../tests/test_train_qlora.py), [`tests/test_select_checkpoint.py`](../../tests/test_select_checkpoint.py), [`tests/test_compare_models.py`](../../tests/test_compare_models.py). They run without a GPU (`python -m pytest -q`) |
| Notebooks (Colab T4) | [`week8_model_comparison`](../../notebooks/week8_model_comparison.ipynb), [`week10_qlora`](../../notebooks/week10_qlora.ipynb) (run 1, E4), [`week11_qlora`](../../notebooks/week11_qlora.ipynb) (run 2, selection, penalty) |
| Model configuration | `DEFAULTS` in `train_qlora.py`, and the `config` block of each run report (below) |
| Training results | Run 1: [`eval/week10/qlora/`](../../eval/week10/qlora/) (report, loss plot). Run 2: [`eval/week11/qlora/`](../../eval/week11/qlora/) (report with the three epoch checkpoints, loss plot) |
| Generation results (dev) | B: [`eval/week8/model_comparison/`](../../eval/week8/model_comparison/), rescored in [`eval/week10/system_b_rescored/`](../../eval/week10/system_b_rescored/). A: [`eval/week9/system_a/`](../../eval/week9/system_a/). Run 1: [`eval/week10/system_c/`](../../eval/week10/system_c/). Run 2: [`eval/week11/candidates/`](../../eval/week11/candidates/). With penalty: [`eval/week11/penalty/`](../../eval/week11/penalty/) |
| Selection of v1 | [`eval/week11/selection/`](../../eval/week11/selection/), [`eval/week11/model_v1.json`](../../eval/week11/model_v1.json) |
| Reports | [Week 10: run 1 and E4 outputs](../week10/finetuning-lead.md), [Week 11: run 2, v1 and comparison with the base model](../week11/finetuning-lead.md) |

Every run report records the data file hash (line-ending independent), the exact train / validation split, the Golden Dataset hash, the base model revision, the hyperparameters, the loss history, the GPU, the library versions and the adapter SHA-256.

## Model configuration v1

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Quantization (training) | 4-bit NF4, double quantization, fp16 compute on a T4, adapter weights in fp32 |
| LoRA | r = 16, alpha 32, dropout 0.05, on `q/k/v/o_proj` and `gate/up/down_proj`; 33,030,144 trainable parameters |
| Training | 3 epochs, lr 2e-4, cosine schedule, warmup 10%, batch 4 × gradient accumulation 2, `paged_adamw_8bit`, max length 512, seed 42 |
| Loss | On the assistant answer only (prompt-completion format) |
| Data | `data/finetune/week10_train.jsonl`, 53 pairs (47 train / 6 validation), no Golden records (checked in code and by the Data Lead validator) |
| Inference | BF16 base with the adapter merged; greedy decoding, recommended `repetition_penalty=1.1`; caps of 200 (generation) and 300 (dialect) new tokens |

## Model v1: where it is and how to use it

| | |
|---|---|
| Reference | [`eval/week11/model_v1.json`](../../eval/week11/model_v1.json) |
| Weights | Google Drive of the Fine-tuning Lead, `MyDrive/platinum-records/qwen3-4b-qlora-v1/` (adapter, tokenizer, run report). Shared with the team on request |
| Checksum | `adapter_model.safetensors`, 132,187,888 bytes, SHA-256 `8aa1edc755bcd9ee8ee026593d29801bd05b3fdfab7f91812159e8ee30383dbc` (identical to run 1 in `eval/week10/qlora/train_report.json`) |
| Other adapters | Run 1: `MyDrive/platinum-records/qwen3-4b-qlora-w10/`. Run 2 epochs 1–3: `MyDrive/platinum-records/qwen3-4b-qlora-w11/` (hashes in `eval/week11/qlora/train_report.json`) |

To use v1, copy the Drive folder to `models/qwen3-4b-qlora-v1/` and check the hash:

```sh
sha256sum models/qwen3-4b-qlora-v1/adapter_model.safetensors     # must match model_v1.json
python -m src.finetune.compare_models --models qwen3-4b-qlora --repetition-penalty 1.1 \
    --contexts eval/week8/model_comparison/contexts.json --output /tmp/system_c
python -m src.agent.run "Scrie o poezie populară despre pâine." --model qwen3-4b-qlora
```

Without the folder, the weights can be retrained from the repository in about 3 minutes on a T4 (`notebooks/week10_qlora.ipynb`). With the same library versions the run reproduces the reported loss curve. The bytes of the adapter may still differ, because GPU kernels are not bit-for-bit deterministic.

## Results v1 in one table (dev split, 56 items)

| System | Folk syllable acc. | Rap syllable acc. | Rhyme | Repeated lines | Selection score |
|---|---:|---:|---:|---:|---:|
| A: Gemini (commercial) | 77–88% | 77–85% | 63% | 0% | 0.663 |
| B: Qwen3-4B, penalty 1.1 | 6–10% | 67–69% | 2% | 0% | 0.362 |
| C: v1, penalty 1.1 | 36–56% | 18–50% | 6% | 24% | 0.320 |

The ranges cover the runs without and with retrieved context. Details, significance tests and limitations: [Week 11 report](../week11/finetuning-lead.md). The final comparison on the locked test split (E5) belongs to the Evaluation Lead.

## Check the repository part without a GPU

```sh
python -m pytest -q tests/test_train_qlora.py tests/test_select_checkpoint.py tests/test_compare_models.py
python -m src.finetune.train_qlora --dry-run          # split and configuration of run 2
python -m src.finetune.select_checkpoint \
    --candidate run2-e1=eval/week11/candidates/epoch-1 run2-e2=eval/week11/candidates/epoch-2 \
                run2-e3=eval/week11/candidates/epoch-3 run1=eval/week10/system_c \
    --reference B=eval/week10/system_b_rescored     # recomputes the selection from the committed outputs
```
