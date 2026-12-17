"""Experiment E5 (Week 11): evaluate Systems A, B, and C on the locked test split.

Supports two stages:
1. --retrieval-test --allow-test: evaluate Week 11 selected RAG (hybrid pool 40, RRF k=1)
   against dense and BM25 baselines on the locked test split retrieval and dialect_qa queries.
2. --analyze: rescore saved System A, B, and C test-split outputs, compute generation
   (structural + meaning_check), dialect_qa, retrieval tables, paired sign tests, and
   generate blind human-rating CSVs for E5 dialect correctness and E7 authenticity.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import random
from pathlib import Path

from src.finetune.compare_models import (
    CONDITIONS,
    GOLDEN,
    ROOT,
    read_jsonl,
    score_dialect,
    score_generation,
    summarize,
)
from src.finetune.select_checkpoint import cell_components, repeated_rate, selection_score, sign_test
from src.rag.baseline import DEFAULT_DATA, MODEL_ID, MODEL_REVISION
from src.rag.evaluate_e3 import groups, score_query
from src.rag.hybrid import HybridRetriever, rrf

DEFAULT_E5_DIR = ROOT / "eval/week11/e5"
DEFAULT_BLIND_DIR = ROOT / "eval/human_ratings"
MODES = ("folk", "rap")
SYSTEM_PREFIXES = {
    "A": "gemini",
    "B": "qwen3-4b",
    "C": "qwen3-4b-qlora",
}


def load_test_retrieval_queries(chunk_ids, golden=GOLDEN, allow_test=False):
    """Validated test-split retrieval and dialect_qa items with expected chunks."""
    if not allow_test:
        raise ValueError("Pass allow_test=True to access the locked test split for E5.")
    rows = [
        row for row in read_jsonl(golden)
        if row["split"] == "test"
        and row["status"] == "validated"
        and row["task"] in ("retrieval", "dialect_qa")
        and row["expected_chunks"]
    ]
    missing = {c for row in rows for c in row["expected_chunks"]} - set(chunk_ids)
    if not rows or missing:
        raise ValueError(f"Expected labelled test queries whose chunks exist; missing: {sorted(missing)}")
    return rows


def run_retrieval_test(output_path=DEFAULT_E5_DIR / "rag_test.json", allow_test=False, dry_run=False):
    """Evaluate dense, BM25, and Week 11 selected hybrid (pool=40, k=1) on the locked test split."""
    if not allow_test:
        raise ValueError("Pass allow_test=True to run retrieval evaluation on the locked test split.")
    chunks = read_jsonl(DEFAULT_DATA)
    chunk_ids = [c["id"] for c in chunks]
    queries = load_test_retrieval_queries(chunk_ids, allow_test=True)

    per_strategy_rows = {"dense": [], "bm25": [], "week11_hybrid_40_1": []}
    if dry_run:
        for q in queries:
            allowed = [c["id"] for c in chunks if q["task"] == "dialect_qa" or c["mode"] == q["mode"]]
            for name in per_strategy_rows:
                per_strategy_rows[name].append(score_query(q, allowed[:40]))
    else:
        retriever = HybridRetriever(url=":memory:", rerank=False)
        try:
            retriever.ingest()
            vectors = retriever._encode([q["prompt"] for q in queries])
            for q, vector in zip(queries, vectors, strict=True):
                dialect = q["task"] == "dialect_qa"
                dense, lexical = retriever.candidates(
                    q["prompt"], vector,
                    mode=None if dialect else q["mode"],
                    dialect_only=dialect,
                    pool=40,
                )
                fused = rrf(dense[:40], lexical[:40], k=1)[:40]
                per_strategy_rows["dense"].append(score_query(q, dense))
                per_strategy_rows["bm25"].append(score_query(q, lexical))
                per_strategy_rows["week11_hybrid_40_1"].append(score_query(q, fused))
        finally:
            retriever.client.close()

    report = {
        "experiment": "E5",
        "split": "test",
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "chunk_count": len(chunks),
        "query_count": len(queries),
        "rerank": False,
        "dense_model": MODEL_ID,
        "dense_revision": MODEL_REVISION,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DEFAULT_DATA, GOLDEN)},
        "results": {name: groups(rows) for name, rows in per_strategy_rows.items()},
        "per_query": per_strategy_rows,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _resolve_system_files(input_dir, system_dirs=None):
    """Locate (model_prefix, {condition: path}) for Systems A, B, C."""
    input_dir = Path(input_dir)
    resolved = {}
    for label, default_prefix in SYSTEM_PREFIXES.items():
        folder = Path(system_dirs[label]) if system_dirs and label in system_dirs else (
            input_dir / f"system_{label.lower()}"
            if (input_dir / f"system_{label.lower()}").is_dir()
            else input_dir
        )
        cond_files = {}
        for cond in CONDITIONS:
            direct = folder / f"{default_prefix}__{cond}.jsonl"
            if direct.exists():
                cond_files[cond] = direct
            else:
                matches = sorted(folder.glob(f"*__{cond}.jsonl"))
                if len(matches) == 1:
                    cond_files[cond] = matches[0]
        if len(cond_files) == len(CONDITIONS):
            resolved[label] = (cond_files["no_rag"].name.split("__")[0], cond_files, folder)
    if not resolved:
        raise FileNotFoundError(f"No E5 system outputs (*__no_rag.jsonl / *__rag.jsonl) found in {input_dir}")
    return resolved


def load_test_outputs(input_dir, system_dirs=None, golden=GOLDEN):
    """Load and rescore all available system outputs, verifying every item is from the test split."""
    items = {row["id"]: row for row in read_jsonl(golden)}
    resolved = _resolve_system_files(input_dir, system_dirs)
    loaded = {}
    for label, (model_name, cond_files, folder) in resolved.items():
        outputs = {}
        for cond in CONDITIONS:
            rows = []
            for row in read_jsonl(cond_files[cond]):
                item = items[row["id"]]
                if item["split"] != "test":
                    raise ValueError(f"{cond_files[cond]}: {row['id']} is in split {item['split']!r}, expected 'test'")
                scores = (
                    score_generation(item, row["output"])
                    if item["task"] == "generation"
                    else {**score_dialect(item, row["output"], row["retrieved_ids"]),
                          "correctness": row["scores"].get("correctness")}
                )
                rows.append({**row, "scores": scores})
            outputs[cond] = rows
        summary_path = folder / "summary.json"
        settings = json.loads(summary_path.read_text(encoding="utf-8"))["settings"] if summary_path.exists() else {}
        loaded[label] = {
            "model": model_name,
            "folder": str(folder),
            "outputs": outputs,
            "summaries": {cond: summarize(rows) for cond, rows in outputs.items()},
            "settings": settings,
        }
    return loaded


def paired_syllable_comparison(outputs_x, outputs_y):
    """Paired two-sided sign test comparing syllable_accuracy of X vs Y per (mode, condition)."""
    results = {}
    for cond in CONDITIONS:
        by_id_x = {r["id"]: r for r in outputs_x[cond] if r["task"] == "generation"}
        by_id_y = {r["id"]: r for r in outputs_y[cond] if r["task"] == "generation"}
        for mode in MODES:
            ids = sorted(i for i, r in by_id_x.items() if r["mode"] == mode and i in by_id_y)
            better = worse = tie = 0
            for i in ids:
                sx = by_id_x[i]["scores"]["syllable_accuracy"]
                sy = by_id_y[i]["scores"]["syllable_accuracy"]
                if sx > sy:
                    better += 1
                elif sx < sy:
                    worse += 1
                else:
                    tie += 1
            results[f"{mode}/{cond}"] = {
                "better": better, "worse": worse, "tie": tie,
                "p_value": round(sign_test(better, worse), 4),
            }
    return results


def _fmt_pct(v):
    return "–" if v is None else f"{v:.0%}"


def _fmt_num(v, decimals=1):
    return "–" if v is None else f"{v:.{decimals}f}"


def build_markdown(analysis, rag_report=None):
    lines = ["# Experiment E5 — Three-System Evaluation Tables (Locked Test Split)", ""]

    # 1. Overall summary table (selection score)
    lines += [
        "## Overall Generation Score (Test Split)",
        "",
        "| System | Model | Overall score | Repeated lines | Folk syll. (no/rag) | Rap syll. (no/rag) | Rhyme (mean) |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for label, entry in analysis["systems"].items():
        c = entry["cells"]
        rhyme_mean = sum(c[k]["rhyme_match_rate"] for k in c) / len(c)
        lines.append(
            f"| {label} | `{entry['model']}` | {entry['selection_score']:.3f} | "
            f"{_fmt_pct(entry['repeated_lines'])} | "
            f"{_fmt_pct(c['folk/no_rag']['mean_syllable_accuracy'])} / {_fmt_pct(c['folk/rag']['mean_syllable_accuracy'])} | "
            f"{_fmt_pct(c['rap/no_rag']['mean_syllable_accuracy'])} / {_fmt_pct(c['rap/rag']['mean_syllable_accuracy'])} | "
            f"{_fmt_pct(rhyme_mean)} |"
        )

    # 2. Detailed generation table
    lines += [
        "",
        "## Generation Quality by System, Context, and Mode",
        "",
        "| System | Context | Mode | Items | Line count OK | Syllable acc. | Rhyme match | Exact rhyme | "
        "Regional OK | Repeated lines | Meaning cov. | Source meaning | Structural pass | Toxic |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        for cond in CONDITIONS:
            ctx = "no" if cond == "no_rag" else "yes"
            for label, entry in analysis["systems"].items():
                s = entry["summaries"][cond][f"generation/{mode}"]
                lines.append(
                    f"| {label} | {ctx} | {mode} | {s['items']} | "
                    f"{_fmt_pct(s['line_count_ok_rate'])} | {_fmt_pct(s['mean_syllable_accuracy'])} | "
                    f"{_fmt_pct(s['rhyme_match_rate'])} | {_fmt_pct(s['rhyme_exact_rate'])} | "
                    f"{_fmt_pct(s['regional_ok_rate'])} | {_fmt_pct(s['repeated_lines_rate'])} | "
                    f"{_fmt_pct(s.get('mean_meaning_coverage'))} | {_fmt_pct(s.get('source_meaning_coverage'))} | "
                    f"{_fmt_pct(s['structural_pass_rate'])} | {_fmt_pct(s['toxicity_rate'])} |"
                )

    # 3. Dialect Q&A table
    lines += [
        "",
        "## Dialect Q&A (Locked Test Split)",
        "",
        "| System | Context | Items | Token-F1 (proxy) | Grounding hit | Mean words |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cond in CONDITIONS:
        ctx = "no" if cond == "no_rag" else "yes"
        for label, entry in analysis["systems"].items():
            s = entry["summaries"][cond]["dialect_qa"]
            lines.append(
                f"| {label} | {ctx} | {s['items']} | {_fmt_pct(s['mean_token_f1_proxy'])} | "
                f"{_fmt_pct(s['grounding_hit_rate'])} | {_fmt_num(s['mean_answer_words'])} |"
            )

    # 4. Paired sign tests
    if analysis["paired_syllable"]:
        lines += [
            "",
            "## Paired Syllable Accuracy Sign Tests (Two-Sided)",
            "",
            "| Comparison | Cell | Better / Worse / Tie | p-value |",
            "|---|---|---|---:|",
        ]
        for pair_name, cells in analysis["paired_syllable"].items():
            for cell_name, stats in cells.items():
                lines.append(
                    f"| {pair_name} | {cell_name} | "
                    f"{stats['better']} / {stats['worse']} / {stats['tie']} | {stats['p_value']:.4f} |"
                )

    # 5. Retrieval table
    if rag_report:
        lines += [
            "",
            "## Retrieval on Locked Test Split",
            "",
            "| Strategy | Group | Queries | Recall@5 | MRR@10 | Hit@5 | Precision@5 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for strat, grp_map in rag_report["results"].items():
            for grp_name in ("all", "retrieval", "retrieval/folk", "retrieval/rap", "dialect_qa"):
                if grp_name in grp_map:
                    g = grp_map[grp_name]
                    lines.append(
                        f"| {strat} | {grp_name} | {g['query_count']} | "
                        f"{g['recall_at_5']:.4f} | {g['mrr_at_10']:.4f} | "
                        f"{g['hit_rate_at_5']:.4f} | {g['precision_at_5']:.4f} |"
                    )

    return "\n".join(lines) + "\n"


def write_blind_ratings(loaded, blind_dir=DEFAULT_BLIND_DIR, golden=GOLDEN, seed=2026):
    """Create blind human-rating CSVs + keys for E5 dialect Q&A and E7 generation authenticity."""
    blind_dir = Path(blind_dir)
    blind_dir.mkdir(parents=True, exist_ok=True)
    items = {row["id"]: row for row in read_jsonl(golden)}

    # E5 dialect Q&A blind sheet (all systems, both conditions)
    dialect_entries = []
    for label, entry in sorted(loaded.items()):
        for cond in CONDITIONS:
            for row in entry["outputs"][cond]:
                if row["task"] == "dialect_qa":
                    item = items[row["id"]]
                    dialect_entries.append({
                        "system": label, "model": entry["model"], "condition": cond,
                        "item_id": row["id"], "question": item["prompt"],
                        "reference_answer": item["expected_answer"], "answer": row["output"],
                    })
    rng = random.Random(seed)
    rng.shuffle(dialect_entries)

    dialect_blind = blind_dir / "e5_dialect_blind.csv"
    dialect_key = blind_dir / "e5_dialect_key.csv"
    with dialect_blind.open("w", encoding="utf-8", newline="") as fb, \
            dialect_key.open("w", encoding="utf-8", newline="") as fk:
        wb = csv.writer(fb)
        wk = csv.writer(fk)
        wb.writerow(["answer_id", "item_id", "question", "reference_answer", "answer",
                     "correctness (1 / 0.5 / 0)", "hallucination (1 / 0)", "notes"])
        wk.writerow(["answer_id", "item_id", "system", "model", "condition"])
        for idx, rec in enumerate(dialect_entries, 1):
            aid = f"D{idx:02d}"
            wb.writerow([aid, rec["item_id"], rec["question"], rec["reference_answer"],
                         rec["answer"], "", "", ""])
            wk.writerow([aid, rec["item_id"], rec["system"], rec["model"], rec["condition"]])

    # E7 generation blind sheet (RAG condition for A, B, C on test split)
    gen_entries = []
    for label, entry in sorted(loaded.items()):
        for row in entry["outputs"]["rag"]:
            if row["task"] == "generation":
                item = items[row["id"]]
                gen_entries.append({
                    "system": label, "model": entry["model"], "condition": "rag",
                    "item_id": row["id"], "mode": item["mode"], "prompt": item["prompt"],
                    "source_text": item["constraints"].get("source_text", ""),
                    "verse": row["output"],
                })
    rng_gen = random.Random(seed + 1)
    rng_gen.shuffle(gen_entries)

    gen_blind = blind_dir / "e7_generation_blind.csv"
    gen_key = blind_dir / "e7_generation_key.csv"
    with gen_blind.open("w", encoding="utf-8", newline="") as fb, \
            gen_key.open("w", encoding="utf-8", newline="") as fk:
        wb = csv.writer(fb)
        wk = csv.writer(fk)
        wb.writerow(["verse_id", "item_id", "mode", "prompt", "source_text", "verse",
                     "dialect_authenticity (1-5)", "meaning_preservation (1-5)",
                     "overall_quality (1-5)", "notes"])
        wk.writerow(["verse_id", "item_id", "mode", "system", "model", "condition"])
        for idx, rec in enumerate(gen_entries, 1):
            vid = f"V{idx:02d}"
            wb.writerow([vid, rec["item_id"], rec["mode"], rec["prompt"], rec["source_text"],
                         rec["verse"], "", "", "", ""])
            wk.writerow([vid, rec["item_id"], rec["mode"], rec["system"], rec["model"], rec["condition"]])

    return {
        "e5_dialect_blind": str(dialect_blind),
        "e5_dialect_key": str(dialect_key),
        "e7_generation_blind": str(gen_blind),
        "e7_generation_key": str(gen_key),
    }


def analyze(input_dir=DEFAULT_E5_DIR, output_dir=None, system_dirs=None,
            rag_path=None, blind_dir=DEFAULT_BLIND_DIR, make_blind=True, golden=GOLDEN):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir or input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_test_outputs(input_dir, system_dirs=system_dirs, golden=golden)

    systems_out = {}
    for label, entry in sorted(loaded.items()):
        cells = cell_components(entry["summaries"])
        systems_out[label] = {
            "model": entry["model"],
            "folder": entry["folder"],
            "selection_score": selection_score(cells),
            "repeated_lines": repeated_rate(cells),
            "cells": cells,
            "summaries": entry["summaries"],
            "settings": entry["settings"],
        }

    paired = {}
    for x, y in (("C vs B", ("C", "B")), ("A vs B", ("A", "B")), ("A vs C", ("A", "C"))):
        if y[0] in loaded and y[1] in loaded:
            paired[x] = paired_syllable_comparison(loaded[y[0]]["outputs"], loaded[y[1]]["outputs"])

    rag_file = Path(rag_path) if rag_path else (input_dir / "rag_test.json")
    rag_report = json.loads(rag_file.read_text(encoding="utf-8")) if rag_file.exists() else None

    analysis = {
        "experiment": "E5",
        "split": "test",
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "systems": systems_out,
        "paired_syllable": paired,
        "rag_test": rag_report["results"] if rag_report else None,
    }
    if make_blind:
        analysis["blind_files"] = write_blind_ratings(loaded, blind_dir=blind_dir, golden=golden)

    (output_dir / "e5_summary.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = build_markdown(analysis, rag_report=rag_report)
    (output_dir / "e5_tables.md").write_text(md, encoding="utf-8")
    return analysis, md


def _parse_system_args(pairs):
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Expected LABEL=DIR (e.g. A=eval/week11/e5/system_a), got {pair!r}")
        label, path = pair.split("=", 1)
        out[label.strip().upper()] = Path(path.strip())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-test", action="store_true",
                        help="Run Week 11 retrieval evaluation on the locked test split.")
    parser.add_argument("--allow-test", action="store_true",
                        help="Explicitly unlock the locked test split (required for --retrieval-test).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Dry-run mode for --retrieval-test (no BGE-M3 download).")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze saved E5 test-split outputs and generate tables + blind rating CSVs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_E5_DIR,
                        help="Directory containing E5 outputs (default: eval/week11/e5).")
    parser.add_argument("--output", type=Path,
                        help="Output directory for e5_summary.json and e5_tables.md (defaults to --input).")
    parser.add_argument("--system", nargs="+", metavar="LABEL=DIR",
                        help="Optional per-system output folders, e.g. A=... B=... C=...")
    parser.add_argument("--blind-dir", type=Path, default=DEFAULT_BLIND_DIR,
                        help="Directory for blind human-rating CSVs (default: eval/human_ratings).")
    parser.add_argument("--no-blind", action="store_true",
                        help="Skip generating blind human-rating CSVs.")
    args = parser.parse_args()

    if not args.retrieval_test and not args.analyze:
        parser.error("Specify --retrieval-test and/or --analyze.")

    if args.retrieval_test:
        report = run_retrieval_test(
            output_path=(args.output or args.input) / "rag_test.json",
            allow_test=args.allow_test,
            dry_run=args.dry_run,
        )
        print(f"Saved test retrieval report ({report['query_count']} queries) to {(args.output or args.input) / 'rag_test.json'}")

    if args.analyze:
        _, md = analyze(
            input_dir=args.input,
            output_dir=args.output,
            system_dirs=_parse_system_args(args.system),
            blind_dir=args.blind_dir,
            make_blind=not args.no_blind,
        )
        print(md)


if __name__ == "__main__":
    main()
