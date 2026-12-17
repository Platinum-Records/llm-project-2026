# Week 11 — Fine-tuning Lead: QLoRA run 2 and fine-tuned SLM v1

*Plan committed before the run 2 outputs existed; results follow below once the Colab run is done.*

## Plan (fixed before the run)

**Goal (timeline, Week 11):** run a second QLoRA experiment, select the best checkpoint and compare the fine-tuned model with the base model. Deliverable: fine-tuned SLM v1 and this comparison report.

**What changes from run 1.** Only the data: `data/finetune/week11_train.jsonl` (62 pairs: 34 folk, 19 rap, 9 dialect), prepared by the Data Lead after E4. The new file drops the one target with a repeated line and adds ten original rap targets with a regional word each ([Data Lead, Week 11](data-lead.md)). Hyperparameters stay as in run 1 (r = 16, alpha 32, 3 epochs, lr 2e-4, cosine, batch 4 × 2, seed 42), so that the final checkpoint isolates the effect of the data. The adapter is saved after every epoch: the earlier checkpoints are the "fewer steps" variants proposed in E4.

**Candidates.** Run 2 after epochs 1, 2 and 3, and run 1 (Week 10). Each runs on the 56 dev items with the Week 8 contexts, greedy decoding and the Week 10 scorer, exactly as B and run 1 did in E4. The test split is not used.

**Selection rule** (`src/finetune/select_checkpoint.py`):

> score = mean over the four generation cells (folk / rap × without / with context) of the mean of syllable accuracy, rhyme match, regional OK and (1 − repeated lines). Ties go to fewer repeated lines, then to the candidate listed first (run 2 epoch 1, 2, 3, run 1).

Dialect token-F1 is reported but not used: it measures word overlap, not correctness, and the blind human rating of E4 is not done yet. Structural pass is left out because it is 0% for every C so far and cannot separate candidates. The selected candidate becomes **v1** (`models/qwen3-4b-qlora-v1`, the default adapter of `--models qwen3-4b-qlora` and of the agent's `--model qwen3-4b-qlora`).

**Repetition penalty.** E4 asked to test a decoding penalty against repeated lines, applied to all systems alike. B and v1 run once more with `repetition_penalty=1.1` (Hugging Face models only). The Gemini API has no equivalent setting, so A is not rerun; whether E5 uses the penalty is the Evaluation Lead's decision.

**For reference**, the rule applied to the Week 10 outputs gives B 0.354 and run 1 0.229: run 1 gains folk meter but loses more through repeated lines (63% of verses).

## Reproduce

Colab, T4 GPU: [`notebooks/week11_qlora.ipynb`](../../notebooks/week11_qlora.ipynb). On any CUDA machine, from the repository root:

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
```
