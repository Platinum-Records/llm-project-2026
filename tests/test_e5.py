import csv
import json

import pytest

from src.finetune import compare_models as cm
from src.finetune import evaluate_e5 as e5


def test_load_items_test_split_requires_explicit_unlock():
    with pytest.raises(ValueError, match="allow_test"):
        cm.load_items(split="test")
    items = cm.load_items(split="test", allow_test=True)
    assert len(items) == 24
    assert all(i["split"] == "test" and i["status"] == "validated" for i in items)
    assert sum(i["task"] == "generation" and i["mode"] == "folk" for i in items) == 9
    assert sum(i["task"] == "generation" and i["mode"] == "rap" for i in items) == 9
    assert sum(i["task"] == "dialect_qa" for i in items) == 6


def test_score_generation_includes_meaning_check_for_prompt_and_source_text():
    item = {
        "prompt": "Transformă propoziția în 4 versuri populare.",
        "constraints": {
            "lines": 4,
            "syllables": {"min": 7, "max": 8},
            "scheme": "AABB",
            "theme": "dor",
            "dialect_terms_min": 1,
            "source_text": "Badea a mâncat pâine caldă la drum.",
        },
    }
    verse = (
        "Badea merge pe-un drum lung\n"
        "Pită caldă-i în desag\n"
        "Mâncat-a cu mare drag\n"
        "Pân-ajunge-n sat la prag"
    )
    scores = cm.score_generation(item, verse)
    assert scores["has_source_text"] is True
    assert scores["meaning_coverage"] is not None and scores["meaning_coverage"] > 0.5
    assert scores["meaning_status"] in ("passed", "needs_review")


def test_retrieval_test_requires_allow_test_and_runs_dry(tmp_path):
    with pytest.raises(ValueError, match="allow_test"):
        e5.run_retrieval_test(output_path=tmp_path / "rag_test.json", allow_test=False, dry_run=True)

    out = tmp_path / "rag_test.json"
    report = e5.run_retrieval_test(output_path=out, allow_test=True, dry_run=True)
    assert out.exists()
    assert report["split"] == "test"
    assert report["query_count"] == 12  # 6 retrieval (3 folk, 3 rap) + 6 dialect_qa
    assert set(report["results"]) == {"dense", "bm25", "week11_hybrid_40_1"}
    assert report["results"]["week11_hybrid_40_1"]["retrieval/folk"]["query_count"] == 3
    assert report["results"]["week11_hybrid_40_1"]["retrieval/rap"]["query_count"] == 3
    assert report["results"]["week11_hybrid_40_1"]["dialect_qa"]["query_count"] == 6


def test_e5_analyze_end_to_end_on_dry_run_test_outputs(tmp_path):
    e5_dir = tmp_path / "e5"
    blind_dir = tmp_path / "human_ratings"

    e5.run_retrieval_test(output_path=e5_dir / "rag_test.json", allow_test=True, dry_run=True)

    for label, model_name in (("system_a", "gemini"), ("system_b", "qwen3-4b"), ("system_c", "qwen3-4b-qlora")):
        cm.run(
            [model_name],
            dry_run=True,
            output=e5_dir / label,
            split="test",
            allow_test=True,
            retrieval="week11",
        )

    analysis, md = e5.analyze(input_dir=e5_dir, blind_dir=blind_dir, make_blind=True)

    assert set(analysis["systems"]) == {"A", "B", "C"}
    assert set(analysis["paired_syllable"]) == {"C vs B", "A vs B", "A vs C"}
    assert (e5_dir / "e5_summary.json").exists()
    assert (e5_dir / "e5_tables.md").exists()
    assert "## Retrieval on Locked Test Split" in md
    assert "Meaning cov." in md

    # Verify blind human rating sheets have the exact expected row counts
    with (blind_dir / "e5_dialect_blind.csv").open(encoding="utf-8") as f:
        dialect_rows = list(csv.DictReader(f))
    with (blind_dir / "e5_dialect_key.csv").open(encoding="utf-8") as f:
        dialect_key_rows = list(csv.DictReader(f))
    assert len(dialect_rows) == 3 * 2 * 6  # 3 systems x 2 conditions x 6 test dialect_qa
    assert len(dialect_key_rows) == len(dialect_rows)

    with (blind_dir / "e7_generation_blind.csv").open(encoding="utf-8") as f:
        gen_rows = list(csv.DictReader(f))
    with (blind_dir / "e7_generation_key.csv").open(encoding="utf-8") as f:
        gen_key_rows = list(csv.DictReader(f))
    assert len(gen_rows) == 3 * 18  # 3 systems x 18 test generation items (rag condition)
    assert len(gen_key_rows) == len(gen_rows)


def test_e5_analyze_rejects_dev_split_outputs(tmp_path):
    cm.run(["qwen3-4b"], limit=1, dry_run=True, output=tmp_path / "system_b", split="dev")
    with pytest.raises(ValueError, match="expected 'test'"):
        e5.analyze(input_dir=tmp_path, make_blind=False)


def test_notebook_is_valid_json():
    nb = json.loads((cm.ROOT / "notebooks/week11_e5_evaluation.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10
