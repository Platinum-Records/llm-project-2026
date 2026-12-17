"""Week 11: select the fine-tuned SLM v1 among candidate adapters, on the dev split only.

Each candidate is a compare_models output folder (one model, no_rag and rag) made with the
same dev items, prompts, contexts and decoding. All outputs are rescored here in memory
with the current scorer and Golden labels, without changing the folders, so that folders
scored at different times are compared alike.

Selection rule (fixed before the run 2 outputs were generated, docs/week11/finetuning-lead.md):

    score = mean over the four generation cells (folk / rap x no_rag / rag) of the mean of
            syllable accuracy, rhyme match, regional OK and (1 - repeated lines)

Ties go to fewer repeated lines, then to the candidate listed first. Dialect token-F1 is
reported but not used: it is a word-overlap proxy, correctness needs the human rating.
Reference folders (system B) and extra folders (other decoding settings) are scored and
shown in the same table but never selected.

    python -m src.finetune.select_checkpoint \
        --candidate run1=eval/week10/system_c run2-e1=eval/week11/candidates/epoch-1 \
        --reference B=eval/week10/system_b_rescored --output eval/week11/selection
"""
import argparse
import json
import math
from pathlib import Path

from src.finetune.compare_models import (CONDITIONS, GOLDEN, ROOT, markdown_table, read_jsonl,
                                         score_dialect, score_generation, summarize)

MODES = ("folk", "rap")
COMPONENTS = ("mean_syllable_accuracy", "rhyme_match_rate", "regional_ok_rate", "not_repeated_rate")
RULE = ("mean over folk/rap x no_rag/rag of mean(syllable accuracy, rhyme match, regional OK, "
        "1 - repeated lines); ties: fewer repeated lines, then order given")


def shown(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def load_outputs(directory, golden=GOLDEN):
    """Rescored rows of one result folder: (model name, {condition: rows}, settings)."""
    directory = Path(directory)
    items = {row["id"]: row for row in read_jsonl(golden)}
    outputs, models = {}, set()
    for condition in CONDITIONS:
        files = sorted(directory.glob(f"*__{condition}.jsonl"))
        if len(files) != 1:
            raise ValueError(f"{directory}: expected one *__{condition}.jsonl file, found {len(files)}")
        rows = []
        for row in read_jsonl(files[0]):
            item = items[row["id"]]
            if item["split"] != "dev":
                raise ValueError(f"{directory}: {row['id']} is not a dev item")
            scores = (score_generation(item, row["output"]) if item["task"] == "generation"
                      else score_dialect(item, row["output"], row["retrieved_ids"]))
            rows.append({**row, "scores": scores})
        outputs[condition] = rows
        models.add(files[0].name.split("__")[0])
    if len(models) != 1:
        raise ValueError(f"{directory}: outputs of several models {sorted(models)}")
    summary_path = directory / "summary.json"
    settings = json.loads(summary_path.read_text(encoding="utf-8"))["settings"] if summary_path.exists() else {}
    return models.pop(), outputs, settings


def cell_components(summaries):
    """The four selection components per generation cell, from summarize() output per condition."""
    cells = {}
    for condition in CONDITIONS:
        for mode in MODES:
            s = summaries[condition][f"generation/{mode}"]
            cells[f"{mode}/{condition}"] = {
                "mean_syllable_accuracy": s["mean_syllable_accuracy"],
                "rhyme_match_rate": s["rhyme_match_rate"],
                "regional_ok_rate": s["regional_ok_rate"],
                "not_repeated_rate": round(1 - s["repeated_lines_rate"], 4),
                "line_count_ok_rate": s["line_count_ok_rate"],
            }
    return cells


def selection_score(cells):
    return round(sum(sum(c[k] for k in COMPONENTS) / len(COMPONENTS) for c in cells.values()) / len(cells), 4)


def repeated_rate(cells):
    return round(sum(1 - c["not_repeated_rate"] for c in cells.values()) / len(cells), 4)


def select(entries):
    """Label of the best candidate (entries in the order given, each with score and repeated)."""
    order = {e["label"]: n for n, e in enumerate(entries)}
    best = max(entries, key=lambda e: (e["score"], -e["repeated_lines"], -order[e["label"]]))
    return best["label"]


def sign_test(better, worse):
    """Two-sided exact sign test p-value; ties are left out."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def paired(rows_a, rows_b, field):
    """Item-by-item comparison of a generation score: A better / worse / tie, with the sign test."""
    b = {row["id"]: row["scores"][field] for row in rows_b if row["task"] == "generation"}
    counts = {"better": 0, "worse": 0, "tie": 0}
    for row in rows_a:
        if row["task"] != "generation":
            continue
        a, other = float(row["scores"][field]), float(b[row["id"]])
        if field == "repeated_lines":  # fewer repeated lines is better
            a, other = -a, -other
        counts["better" if a > other else "worse" if a < other else "tie"] += 1
    return {**counts, "p": sign_test(counts["better"], counts["worse"])}


def compare(selected, reference):
    """Selected candidate against the reference, per mode and condition."""
    out = {}
    for condition in CONDITIONS:
        for mode in MODES:
            pick = lambda rows: [r for r in rows if r["task"] == "generation" and r["mode"] == mode]
            a, b = pick(selected[condition]), pick(reference[condition])
            out[f"{mode}/{condition}"] = {field: paired(a, b, field)
                                          for field in ("syllable_accuracy", "repeated_lines")}
    return out


def dialect_f1(summaries):
    return {condition: summaries[condition]["dialect_qa"]["mean_token_f1_proxy"] for condition in CONDITIONS}


def overview(entries):
    pct = lambda v: f"{v:.0%}"
    head = ("| Label | Role | Selection score | Folk syll. (no / rag) | Rap syll. (no / rag) | "
            "Rhyme (mean) | Regional OK (mean) | Repeated lines (mean) | Line count OK (mean) | "
            "Dialect token-F1 (no / rag) |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines = [head]
    for e in entries:
        c = e["cells"]
        mean = lambda k: sum(x[k] for x in c.values()) / len(c)
        mark = " **(selected)**" if e.get("selected") else ""
        lines.append(" | ".join([
            f"| {e['label']}{mark}", e["role"], f"{e['score']:.3f}",
            f"{pct(c['folk/no_rag']['mean_syllable_accuracy'])} / {pct(c['folk/rag']['mean_syllable_accuracy'])}",
            f"{pct(c['rap/no_rag']['mean_syllable_accuracy'])} / {pct(c['rap/rag']['mean_syllable_accuracy'])}",
            pct(mean("rhyme_match_rate")), pct(mean("regional_ok_rate")), pct(e["repeated_lines"]),
            pct(mean("line_count_ok_rate")),
            f"{pct(e['dialect_f1']['no_rag'])} / {pct(e['dialect_f1']['rag'])} |"]))
    return "\n".join(lines)


def paired_table(label, reference, comparison):
    lines = [f"| Cell | Syllable acc.: {label} better / worse / tie | p | Repeated lines: {label} fewer / more / tie | p |",
             "|---|---:|---:|---:|---:|"]
    for cell, fields in comparison.items():
        s, r = fields["syllable_accuracy"], fields["repeated_lines"]
        lines.append(f"| {cell} | {s['better']} / {s['worse']} / {s['tie']} | {s['p']} | "
                     f"{r['better']} / {r['worse']} / {r['tie']} | {r['p']} |")
    return f"Paired against {reference} (same item, two-sided sign test, ties left out):\n\n" + "\n".join(lines)


def parse_pairs(values):
    pairs = []
    for value in values or []:
        label, sep, directory = value.partition("=")
        if not sep or not label or not directory:
            raise SystemExit(f"Expected LABEL=DIR, got {value!r}")
        pairs.append((label, Path(directory)))
    return pairs


def evaluate(candidates, references=(), extras=(), golden=GOLDEN):
    """Score every folder, select among the candidates, compare the selection with the first reference."""
    entries, rows_by_label = [], {}
    for role, group in (("candidate", candidates), ("reference", references), ("extra", extras)):
        for label, directory in group:
            model, outputs, settings = load_outputs(directory, golden)
            summaries = {condition: summarize(rows) for condition, rows in outputs.items()}
            cells = cell_components(summaries)
            model_settings = settings.get("models", {}).get(model, {})
            entries.append({"label": label, "role": role, "dir": shown(directory), "model": model,
                            "adapter": model_settings.get("adapter"), "revision": model_settings.get("revision"),
                            "decoding": settings.get("decoding"), "score": selection_score(cells),
                            "repeated_lines": repeated_rate(cells), "cells": cells,
                            "dialect_f1": dialect_f1(summaries), "summaries": summaries})
            rows_by_label[label] = outputs
    chosen = select([e for e in entries if e["role"] == "candidate"])
    for e in entries:
        e["selected"] = e["label"] == chosen
    result = {"rule": RULE, "split": "dev", "selected": chosen, "entries": entries}
    if references:
        ref = references[0][0]
        result["paired_against"] = ref
        result["paired"] = compare(rows_by_label[chosen], rows_by_label[ref])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", nargs="+", required=True, metavar="LABEL=DIR",
                        help="Candidate result folders, in order of preference for ties.")
    parser.add_argument("--reference", nargs="*", metavar="LABEL=DIR",
                        help="Folders shown for comparison, never selected; the first is used for the paired test.")
    parser.add_argument("--extra", nargs="*", metavar="LABEL=DIR",
                        help="Other folders (e.g. other decoding settings), shown but never selected.")
    parser.add_argument("--output", type=Path, help="Folder for selection.json and selection.md.")
    args = parser.parse_args()

    result = evaluate(parse_pairs(args.candidate), parse_pairs(args.reference), parse_pairs(args.extra))
    details = markdown_table({f"{e['label']}__{c}": e["summaries"][c] for e in result["entries"] for c in CONDITIONS})
    text = [f"Selection rule: {RULE}.", "", overview(result["entries"]), "",
            f"**Selected:** {result['selected']}", ""]
    if "paired" in result:
        text += [paired_table(result["selected"], result["paired_against"], result["paired"]), ""]
    text += ["All cells:", "", details]
    markdown = "\n".join(text) + "\n"
    print(markdown)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
        (args.output / "selection.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
