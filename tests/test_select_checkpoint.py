import json
import shutil

import pytest

from src.finetune import compare_models as cm
from src.finetune import select_checkpoint as sc

CONTEXTS = cm.ROOT / "eval/week8/model_comparison/contexts.json"


def dry_run_folder(path, model="qwen3-4b-qlora"):
    cm.run([model], limit=2, dry_run=True, output=path, contexts_path=CONTEXTS)
    return path


def repeat_first_line(folder):
    """Make every verse of a result folder repeat its first line (the run 1 defect)."""
    for path in folder.glob("*__*.jsonl"):
        rows = cm.read_jsonl(path)
        for row in rows:
            if row["task"] == "generation":
                lines = row["output"].splitlines()
                row["output"] = "\n".join([lines[0], lines[0]] + lines[2:])
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_sign_test():
    assert sc.sign_test(0, 0) == 1.0
    assert sc.sign_test(14, 1) == 0.001        # same as the Week 10 evaluation report
    assert sc.sign_test(6, 11) == sc.sign_test(11, 6) == 0.3323


def test_selection_prefers_fewer_repeated_lines(tmp_path):
    clean = dry_run_folder(tmp_path / "clean")
    repeated = tmp_path / "repeated"
    shutil.copytree(clean, repeated)
    repeat_first_line(repeated)
    result = sc.evaluate([("repeated", repeated), ("clean", clean)],
                         references=[("B", dry_run_folder(tmp_path / "b", "qwen3-4b"))])
    entries = {e["label"]: e for e in result["entries"]}
    assert result["selected"] == "clean" and entries["clean"]["selected"]
    assert entries["repeated"]["repeated_lines"] == 1.0 and entries["clean"]["repeated_lines"] == 0.0
    assert entries["clean"]["score"] > entries["repeated"]["score"]
    assert entries["B"]["role"] == "reference" and not entries["B"]["selected"]
    # Same outputs as the reference: every paired item is a tie.
    assert all(f["syllable_accuracy"]["better"] == f["syllable_accuracy"]["worse"] == 0
               for f in result["paired"].values())


def test_ties_go_to_the_first_candidate(tmp_path):
    first = dry_run_folder(tmp_path / "first")
    second = tmp_path / "second"
    shutil.copytree(first, second)
    assert sc.evaluate([("first", first), ("second", second)])["selected"] == "first"
    assert sc.evaluate([("second", second), ("first", first)])["selected"] == "second"


def test_folder_with_two_models_is_refused(tmp_path):
    folder = dry_run_folder(tmp_path / "c")
    cm.run(["qwen3-4b"], limit=2, dry_run=True, output=folder, contexts_path=CONTEXTS)
    with pytest.raises(ValueError, match="expected one"):
        sc.load_outputs(folder)


def test_week10_outputs_reproduce_the_evaluation_report():
    result = sc.evaluate([("run1", cm.ROOT / "eval/week10/system_c")],
                         references=[("B", cm.ROOT / "eval/week10/system_b_rescored")])
    run1 = result["entries"][0]
    assert run1["cells"]["folk/no_rag"]["mean_syllable_accuracy"] == pytest.approx(0.46, abs=0.01)
    assert run1["cells"]["folk/no_rag"]["not_repeated_rate"] == pytest.approx(1 - 0.71, abs=0.01)
    assert result["paired"]["folk/no_rag"]["syllable_accuracy"]["p"] == 0.001


def test_model_v1_reference_matches_a_reported_training_run():
    """The committed v1 reference points to an adapter whose hash a run report records."""
    v1 = json.loads((cm.ROOT / "eval/week11/model_v1.json").read_text(encoding="utf-8"))
    run1 = json.loads((cm.ROOT / "eval/week10/qlora/train_report.json").read_text(encoding="utf-8"))
    run2 = json.loads((cm.ROOT / "eval/week11/qlora/train_report.json").read_text(encoding="utf-8"))
    reported = {run1["adapter_sha256"]} | {c["adapter_sha256"] for c in run2["checkpoints"]}
    assert v1["adapter_sha256"] in reported
    assert v1["revision"].startswith(run1["base_model"]["revision"])
    selection = json.loads((cm.ROOT / "eval/week11/selection/selection.json").read_text(encoding="utf-8"))
    assert selection["selected"] == v1["selected"]
