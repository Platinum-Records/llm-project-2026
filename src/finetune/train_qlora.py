"""QLoRA fine-tuning of the project's SLM (system C), Weeks 10–11.

Trains a LoRA adapter (r=16) on the 4-bit quantized Qwen3-4B-Instruct-2507 with the
Data Lead's instruction pairs (default: data/finetune/week11_train.jsonl, run 2). The
loss is computed on the assistant answer only. A small stratified validation set (10%
per task, at least one pair) gives the answer loss and perplexity of the base model
(before training) and of the adapter (after each epoch). The adapter is also saved
after every epoch (epoch-1/, epoch-2/, ...), so that the best checkpoint can be
selected on the dev split afterwards (src/finetune/select_checkpoint.py).

Needs a CUDA GPU (Colab T4 is enough) and: transformers >= 5, trl >= 1, peft, accelerate,
bitsandbytes, datasets (checked with transformers 5.26, trl 1.19, peft 0.22). Run from the
repository root:

    python eval/validate_finetune.py --data data/finetune/week11_train.jsonl --no-repeated-lines
    python -m src.finetune.train_qlora                   # run 2: train and save the adapters
    python -m src.finetune.train_qlora --dry-run         # no GPU: prints the data split and config

Run 2 (Week 11) goes to models/qwen3-4b-qlora-w11/ and eval/week11/qlora/. Run 1 (Week 10)
is reproduced with:

    python -m src.finetune.train_qlora --data data/finetune/week10_train.jsonl \
        --adapter-dir models/qwen3-4b-qlora-w10 --report-dir eval/week10/qlora \
        --experiment "Week 10 QLoRA run 1 (system C)"

Adapters are not committed: weights stay out of git, the corpus is not cleared for public
release. The run report, with the data hash, the exact split, the hyperparameters, the
loss curve, the epoch checkpoints and the library versions, is committed.

The generation outputs of the tuned model on the dev split come from compare_models with
--models qwen3-4b-qlora --adapter DIR (see docs/week11/finetuning-lead.md).
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import random
import time
from pathlib import Path

from src.finetune.compare_models import GOLDEN, INSTRUCTION, MODELS, ROOT, read_jsonl

TRAIN = ROOT / "data/finetune/week11_train.jsonl"
BASE_MODEL = "qwen3-4b"
ADAPTER_DIR = ROOT / "models/qwen3-4b-qlora-w11"
REPORT_DIR = ROOT / "eval/week11/qlora"
EXPERIMENT = "Week 11 QLoRA run 2 (system C candidates)"
TASKS = ("folk_generation", "rap_generation", "dialect_qa")

# Same closing sentences as the evaluation prompts (compare_models.build_message), so the
# tuned model sees the instruction and answer format it is later evaluated with. The
# syllable / rhyme constraints are not added: the source verses do not all meet them.
TASK_SUFFIX = {
    "folk_generation": "Scrie doar versurile, fără explicații.",
    "rap_generation": "Scrie doar versurile, fără explicații.",
    "dialect_qa": "Răspunde pe scurt, în una sau două propoziții.",
}

# The settings fixed by the timeline (QLoRA, 4-bit, r=16) and the defaults chosen for
# about 50 pairs on a T4: few steps, so a short warmup and three epochs.
DEFAULTS = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "epochs": 3,
    "learning_rate": 2e-4,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.1,
    "batch_size": 4,
    "grad_accum": 2,
    "max_length": 512,
    "val_fraction": 0.1,
    "seed": 42,
    "optimizer": "paged_adamw_8bit",
    "quantization": "4-bit NF4, double quantization",
}


def load_pairs(path=TRAIN, tasks=TASKS):
    """Instruction pairs of the requested tasks, checked for the user / assistant format."""
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    rows = [row for row in read_jsonl(path) if row["task"] in tasks]
    for row in rows:
        roles = [m["role"] for m in row["messages"]]
        if roles != ["user", "assistant"] or not all(m["content"].strip() for m in row["messages"]):
            raise ValueError(f"{row['id']}: expected one non-empty user and assistant message")
    if not rows:
        raise ValueError("No training pairs for the requested tasks.")
    return rows


def check_held_out(rows, golden=GOLDEN):
    """Refuse pairs built from corpus records that ground Golden Dataset answers.

    The full leakage check is eval/validate_finetune.py (Data Lead); this is a cheap
    guard so that a changed training file cannot silently train on held-out records.
    """
    held_out = {cid for item in read_jsonl(golden) for cid in item["expected_chunks"]}
    leaked = sorted(row["id"] for row in rows if row["provenance"].get("record_id") in held_out)
    if leaked:
        raise ValueError(f"Training pairs built from held-out Golden records: {leaked}")


def to_example(row):
    """Prompt / completion form: the trainer computes the loss on the completion only."""
    user, answer = (m["content"] for m in row["messages"])
    prompt = f"{INSTRUCTION}\n\n{user}\n{TASK_SUFFIX[row['task']]}"
    return {"id": row["id"], "task": row["task"],
            "prompt": [{"role": "user", "content": prompt}],
            "completion": [{"role": "assistant", "content": answer}]}


def split_pairs(rows, val_fraction=DEFAULTS["val_fraction"], seed=DEFAULTS["seed"]):
    """Stratified train / validation split, independent of the file order.

    Each task gives round(n * fraction) pairs, at least one, to validation; with
    val_fraction 0 everything is used for training.
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    train, val = [], []
    for task in TASKS:
        group = sorted((r for r in rows if r["task"] == task), key=lambda r: r["id"])
        if not group:
            continue
        random.Random(f"{seed}-{task}").shuffle(group)
        n_val = 0 if val_fraction == 0 else min(len(group) - 1, max(1, round(len(group) * val_fraction)))
        val += group[:n_val]
        train += group[n_val:]
    return train, val


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha256(path):
    """Hash of a text file with LF line endings, the same on a Windows (CRLF) and a Linux checkout."""
    text = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text).hexdigest()


def shown(path):
    """Repository-relative path when possible, for reports that are committed."""
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def perplexity(loss):
    return round(math.exp(loss), 4) if loss is not None else None


def _versions():
    import importlib.metadata as md
    versions = {}
    for package in ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets"):
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = None
    return versions


def trainer_args(config, output_dir, bf16, has_val):
    """Keyword arguments of trl.SFTConfig (kept apart so the test checks them against TRL)."""
    return {
        "output_dir": str(output_dir),
        "num_train_epochs": config["epochs"],
        "per_device_train_batch_size": config["batch_size"],
        "per_device_eval_batch_size": config["batch_size"],
        "gradient_accumulation_steps": config["grad_accum"],
        "learning_rate": config["learning_rate"],
        "lr_scheduler_type": config["lr_scheduler"],
        "warmup_steps": config["warmup_ratio"],   # transformers 5: a float below 1 is a ratio of all steps
        "optim": config["optimizer"],
        "fp16": not bf16, "bf16": bf16,
        "activation_checkpointing": True,         # transformers 5 name of gradient checkpointing
        "activation_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": config["max_length"],
        "completion_only_loss": True,
        "logging_steps": 1,
        "eval_strategy": "epoch" if has_val else "no",
        "save_strategy": "no",
        "report_to": "none",
        "seed": config["seed"],
        "data_seed": config["seed"],
    }


def adapter_to_fp32(model, bf16):
    """Keep the trainable LoRA weights in float32 when training with fp16 mixed precision.

    For quantized models, SFTTrainer casts the trainable adapter weights to bf16 (trl 1.x,
    sft_trainer.py). The fp16 gradient scaler used on a T4 cannot unscale bf16 gradients
    ("_amp_foreach_non_finite_check_and_unscale_cuda not implemented for 'BFloat16'"), so
    without native bf16 the adapter goes back to float32, the usual QLoRA setting.
    Returns the number of parameter tensors cast.
    """
    if bf16:
        return 0
    import torch
    cast = 0
    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
            cast += 1
    return cast


def epoch_dir(adapter_dir, epoch):
    """Folder of the adapter saved at the end of an epoch (epoch is a float in the trainer state)."""
    return Path(adapter_dir) / f"epoch-{round(epoch)}"


def checkpoint_table(saved, log_history, adapter_dir):
    """Epoch checkpoints with the validation loss logged for the same epoch and their weights hash."""
    val_loss = {round(entry["epoch"]): entry["eval_loss"] for entry in log_history
                if "eval_loss" in entry and "epoch" in entry}
    return [{**entry, "val_loss": val_loss.get(entry["epoch"]),
             "val_perplexity": perplexity(val_loss.get(entry["epoch"])),
             "adapter_sha256": sha256(epoch_dir(adapter_dir, entry["epoch"]) / "adapter_model.safetensors")}
            for entry in saved]


def epoch_saver(adapter_dir, tokenizer, saved):
    """Trainer callback that saves the adapter (and tokenizer) after every epoch into
    adapter_dir/epoch-N and appends {epoch, step, path} to the list `saved`."""
    from transformers import TrainerCallback

    class SaveEachEpoch(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            path = epoch_dir(adapter_dir, state.epoch)
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            saved.append({"epoch": round(state.epoch), "step": state.global_step, "path": shown(path)})

    return SaveEachEpoch()


def train(train_rows, val_rows, config, adapter_dir=ADAPTER_DIR):
    """Load the 4-bit base, attach LoRA, train, evaluate before / after, save the adapters."""
    import torch
    from datasets import Dataset
    from huggingface_hub import model_info
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA training needs a CUDA GPU (use the Colab notebook).")
    set_seed(config["seed"])
    model_id = MODELS[BASE_MODEL]
    revision = model_info(model_id).sha
    # Native BF16 needs Ampere (compute capability 8) or newer; a T4 (7.5) only emulates it,
    # and torch.cuda.is_bf16_supported() counts emulation, so check the capability instead.
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8

    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=compute_dtype, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["dropout"],
        target_modules=config["target_modules"], bias="none", task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()

    columns = lambda rows: [{k: v for k, v in to_example(r).items() if k in ("prompt", "completion")}
                            for r in rows]
    train_data = Dataset.from_list(columns(train_rows))
    val_data = Dataset.from_list(columns(val_rows)) if val_rows else None
    args = SFTConfig(**trainer_args(config, adapter_dir / "trainer", bf16, val_data is not None))
    saved = []
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data,
                         processing_class=tokenizer, callbacks=[epoch_saver(adapter_dir, tokenizer, saved)])
    upcast = adapter_to_fp32(trainer.model, bf16)

    # Before training the LoRA update is zero, so this is the 4-bit base model.
    base_eval = trainer.evaluate() if val_data is not None else {}
    start = time.perf_counter()
    result = trainer.train()
    minutes = round((time.perf_counter() - start) / 60, 2)
    final_eval = trainer.evaluate() if val_data is not None else {}

    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    return {
        "base_model": {"id": model_id, "revision": revision},
        "precision": "bf16" if bf16 else "fp16 mixed precision, adapter weights in fp32",
        "adapter_tensors_upcast_to_fp32": upcast,
        "trainable_parameters": trainable, "total_parameters": total,
        "train_minutes": minutes,
        "train_loss": round(result.training_loss, 4),
        "steps": result.global_step,
        "val": {
            "base_loss": base_eval.get("eval_loss"), "base_perplexity": perplexity(base_eval.get("eval_loss")),
            "tuned_loss": final_eval.get("eval_loss"), "tuned_perplexity": perplexity(final_eval.get("eval_loss")),
        },
        "checkpoints": checkpoint_table(saved, trainer.state.log_history, adapter_dir),
        "log_history": trainer.state.log_history,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "adapter_sha256": sha256(adapter_dir / "adapter_model.safetensors"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=TRAIN)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS),
                        help="Train on these tasks only (e.g. leave out dialect_qa until it is signed off).")
    parser.add_argument("--epochs", type=float, default=DEFAULTS["epochs"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--rank", type=int, default=DEFAULTS["rank"])
    parser.add_argument("--alpha", type=int, default=DEFAULTS["alpha"])
    parser.add_argument("--val-fraction", type=float, default=DEFAULTS["val_fraction"],
                        help="Share of each task held out for the loss / perplexity check; 0 trains on all.")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--experiment", default=EXPERIMENT, help="Label stored in the run report.")
    parser.add_argument("--dry-run", action="store_true", help="No GPU: print the split and config only.")
    args = parser.parse_args()

    config = {**DEFAULTS, "epochs": args.epochs, "learning_rate": args.learning_rate,
              "rank": args.rank, "alpha": args.alpha, "val_fraction": args.val_fraction, "seed": args.seed}
    rows = load_pairs(args.data, args.tasks)
    check_held_out(rows)
    train_rows, val_rows = split_pairs(rows, args.val_fraction, args.seed)
    count = lambda rs: {t: sum(r["task"] == t for r in rs) for t in TASKS if any(r["task"] == t for r in rs)}
    report = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "experiment": args.experiment,
        "data": {"path": shown(args.data), "sha256_lf": text_sha256(args.data),
                 "tasks": list(args.tasks), "train": count(train_rows), "val": count(val_rows),
                 "train_ids": [r["id"] for r in train_rows], "val_ids": [r["id"] for r in val_rows]},
        "prompt_format": "INSTRUCTION + blank line + Data Lead prompt + task suffix (see TASK_SUFFIX); "
                         "loss on the assistant answer only",
        "config": config,
        "golden_sha256_lf": text_sha256(GOLDEN),
        "dry_run": args.dry_run,
    }
    print(json.dumps({k: report[k] for k in ("data", "config")}, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("\nFirst training prompt:\n" + to_example(train_rows[0])["prompt"][0]["content"])
        return
    report.update(train(train_rows, val_rows, config, args.adapter_dir))
    report["adapter_dir"] = shown(args.adapter_dir)
    report["versions"] = _versions()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("train_loss", "val", "train_minutes", "peak_gpu_memory_gib")},
                     indent=2))


if __name__ == "__main__":
    main()
