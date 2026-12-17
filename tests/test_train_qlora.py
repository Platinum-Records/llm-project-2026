import json

import pytest

from src.finetune import compare_models as cm
from src.finetune import train_qlora as tq


def test_load_pairs_reads_all_tasks_and_filters():
    rows = tq.load_pairs()
    assert {r["task"] for r in rows} == set(tq.TASKS)
    without_dialect = tq.load_pairs(tasks=["folk_generation", "rap_generation"])
    assert without_dialect and all(r["task"] != "dialect_qa" for r in without_dialect)
    with pytest.raises(ValueError):
        tq.load_pairs(tasks=["poem"])


def test_load_pairs_rejects_wrong_roles(tmp_path):
    bad = {"id": "x", "task": "dialect_qa", "provenance": {},
           "messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]}
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="user and assistant"):
        tq.load_pairs(path)


def test_training_data_has_no_held_out_golden_records():
    tq.check_held_out(tq.load_pairs())


def test_check_held_out_refuses_golden_grounding_records():
    held = next(c for item in cm.read_jsonl(cm.GOLDEN) for c in item["expected_chunks"])
    row = {"id": "w10-x", "provenance": {"record_id": held}}
    with pytest.raises(ValueError, match="held-out"):
        tq.check_held_out([row])


def test_example_matches_evaluation_prompt_format():
    rows = {r["task"]: r for r in tq.load_pairs()}
    golden = {i["task"]: i for i in cm.load_items()}
    for task, row in rows.items():
        example = tq.to_example(row)
        prompt = example["prompt"][0]["content"]
        assert prompt.startswith(cm.INSTRUCTION) and row["messages"][0]["content"] in prompt
        assert example["completion"] == [row["messages"][1]]
        # The closing sentence is the one the evaluation prompt ends with for this kind of task.
        kind = "dialect_qa" if task == "dialect_qa" else "generation"
        assert cm.build_message(golden[kind], [])[0]["content"].endswith(tq.TASK_SUFFIX[task])


def test_split_is_stratified_disjoint_and_stable():
    rows = tq.load_pairs()
    train, val = tq.split_pairs(rows)
    ids = lambda rs: {r["id"] for r in rs}
    assert not ids(train) & ids(val) and ids(train) | ids(val) == ids(rows)
    assert {r["task"] for r in val} == set(tq.TASKS)          # at least one pair per task
    assert len(val) <= len(rows) * 0.15
    again_train, again_val = tq.split_pairs(list(reversed(rows)))
    assert ids(again_val) == ids(val)                          # independent of file order
    all_train, no_val = tq.split_pairs(rows, val_fraction=0)
    assert no_val == [] and ids(all_train) == ids(rows)


def test_trainer_args_are_accepted_by_trl(tmp_path):
    trl = pytest.importorskip("trl")
    args = tq.trainer_args(tq.DEFAULTS, tmp_path, bf16=False, has_val=True)
    assert args["fp16"] and args["completion_only_loss"] and args["eval_strategy"] == "epoch"
    # Mixed precision needs a GPU; every other setting is checked as it will run on Colab.
    config = trl.SFTConfig(**{**args, "fp16": False, "bf16": False})
    assert config.max_length == 512 and config.completion_only_loss
    assert config.gradient_accumulation_steps * config.per_device_train_batch_size == 8
    assert config.warmup_steps == 0.1 and config.activation_checkpointing
    assert config.optim == "paged_adamw_8bit" and config.lr_scheduler_type == "cosine"


def test_adapter_weights_go_back_to_fp32_for_fp16_training():
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)).to(torch.bfloat16)
    model[0].requires_grad_(False)                       # frozen base weights stay as they are
    assert tq.adapter_to_fp32(model, bf16=True) == 0     # native bf16: nothing to do
    assert tq.adapter_to_fp32(model, bf16=False) == 2    # weight and bias of the trainable layer
    assert {p.dtype for p in model[1].parameters()} == {torch.float32}
    assert {p.dtype for p in model[0].parameters()} == {torch.bfloat16}


def test_text_hash_ignores_line_endings(tmp_path):
    (tmp_path / "lf.jsonl").write_bytes(b'{"a": 1}\n{"b": 2}\n')
    (tmp_path / "crlf.jsonl").write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n')
    assert tq.text_sha256(tmp_path / "lf.jsonl") == tq.text_sha256(tmp_path / "crlf.jsonl")


def test_dry_run_prints_split_without_gpu(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["train_qlora", "--dry-run", "--tasks", "folk_generation"])
    tq.main()
    out = capsys.readouterr().out
    assert '"rank": 16' in out and '"folk_generation"' in out and cm.INSTRUCTION in out


def test_compare_models_knows_the_fine_tuned_model(tmp_path):
    assert cm.ADAPTERS["qwen3-4b-qlora"][0] in cm.MODELS
    settings = cm.model_settings("qwen3-4b-qlora")
    assert settings == {"id": cm.MODELS["qwen3-4b"], "adapter": "models/qwen3-4b-qlora-v1"}
    with pytest.raises(FileNotFoundError, match="train_qlora"):
        cm.adapter_path(tmp_path)


def test_dry_run_and_merged_table_for_system_c(tmp_path):
    cm.run(["qwen3-4b-qlora"], limit=1, dry_run=True, output=tmp_path,
           contexts_path=cm.ROOT / "eval/week8/model_comparison/contexts.json")
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["settings"]["models"]["qwen3-4b-qlora"]["adapter"] == "models/qwen3-4b-qlora-v1"
    table = cm.merged_table([cm.ROOT / "eval/week8/model_comparison", tmp_path],
                            models=["qwen3-4b", "qwen3-4b-qlora"])
    assert "| qwen3-4b | rag |" in table and "| qwen3-4b-qlora | rag |" in table
    assert "gemma3-4b" not in table


def test_defaults_train_run_2_on_the_week_11_data():
    assert tq.TRAIN.name == "week11_train.jsonl" and tq.ADAPTER_DIR.name == "qwen3-4b-qlora-w11"
    rows = tq.load_pairs()
    assert len(rows) == 62
    # The Week 11 targets have no repeated line (Data Lead, E4 action).
    for row in rows:
        if row["task"] != "dialect_qa":
            lines = [cm._plain_line(line) for line in row["messages"][1]["content"].splitlines()]
            assert len(set(lines)) == len(lines), row["id"]


def test_epoch_checkpoints_are_listed_with_their_validation_loss(tmp_path):
    for epoch in (1, 2):
        folder = tq.epoch_dir(tmp_path, float(epoch) - 1e-9)   # the trainer state holds a float
        folder.mkdir()
        (folder / "adapter_model.safetensors").write_bytes(b"weights %d" % epoch)
    saved = [{"epoch": 1, "step": 7, "path": "a/epoch-1"}, {"epoch": 2, "step": 14, "path": "a/epoch-2"}]
    history = [{"loss": 2.5, "epoch": 0.5}, {"eval_loss": 2.4, "epoch": 1.0}, {"eval_loss": 2.2, "epoch": 2.0}]
    table = tq.checkpoint_table(saved, history, tmp_path)
    assert [row["val_loss"] for row in table] == [2.4, 2.2]
    assert table[1]["adapter_sha256"] == tq.sha256(tmp_path / "epoch-2" / "adapter_model.safetensors")
    assert table[0]["val_perplexity"] == tq.perplexity(2.4)


def test_repetition_penalty_is_recorded_and_refused_for_gemini(tmp_path):
    cm.run(["qwen3-4b"], limit=1, dry_run=True, output=tmp_path, repetition_penalty=1.1,
           contexts_path=cm.ROOT / "eval/week8/model_comparison/contexts.json")
    settings = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["settings"]
    assert settings["repetition_penalty"] == 1.1 and "repetition_penalty=1.1" in settings["decoding"]
    with pytest.raises(ValueError, match="Hugging Face"):
        cm.make_generator("gemini", dry_run=True, repetition_penalty=1.1)
