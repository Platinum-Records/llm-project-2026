import asyncio
import json

from src.agent import evaluate_e6 as e6
from src.agent.run import ROOT


def test_load_dev_generation_items_excludes_test_split():
    items = e6.load_dev_generation_items()
    assert len(items) == 42
    assert all(i["split"] == "dev" and i["status"] == "validated" and i["task"] == "generation" for i in items)
    assert sum(i["mode"] == "folk" for i in items) == 21
    assert sum(i["mode"] == "rap" for i in items) == 21

    limited = e6.load_dev_generation_items(limit=2)
    assert len(limited) == 4
    assert sum(i["mode"] == "folk" for i in limited) == 2
    assert sum(i["mode"] == "rap" for i in limited) == 2


def test_run_e6_dry_run_over_real_stdio_mcp(tmp_path):
    report = asyncio.run(
        e6.run_e6(
            model="qwen3-4b",
            limit=1,
            dry_run=True,
            output=tmp_path,
            retrieval="week11",
            max_revisions=2,
        )
    )
    assert report["experiment"] == "E6"
    assert report["split"] == "dev"
    assert report["items"] == 2
    assert (tmp_path / "no_revision.jsonl").exists()
    assert (tmp_path / "with_revision.jsonl").exists()
    assert (tmp_path / "e6_summary.json").exists()
    assert (tmp_path / "e6_tables.md").exists()

    no_rev = [json.loads(l) for l in (tmp_path / "no_revision.jsonl").read_text(encoding="utf-8").splitlines()]
    with_rev = [json.loads(l) for l in (tmp_path / "with_revision.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(no_rev) == 2 and len(with_rev) == 2
    assert all(r["rounds"] == 1 for r in no_rev)
    assert all(r["rounds"] >= 1 for r in with_rev)
    assert set(report["paired"]) == {"syllable_accuracy", "rhyme_match", "meaning_coverage", "structural_pass"}


def test_e6_notebook_is_valid_json():
    nb = json.loads((ROOT / "notebooks/week12_e6_revision_loop.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
