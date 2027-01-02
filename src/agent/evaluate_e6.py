"""Experiment E6 (Week 12): compare the MCP agent with vs without the revision loop.

Runs validated dev-split generation items (folk and rap) through the full stdio MCP
agent twice:
  - no_revision:   max_revisions=0 (single draft + MCP checks, no revision loop)
  - with_revision: max_revisions=3 (full check-and-revise loop)

Measures structural quality (line count, syllable accuracy, rhyme, regional terms,
repeated lines, toxicity, structural pass), meaning_check lexical coverage, blocked
rate, and paired two-sided sign tests. Dev split only (test split stays locked).

    python -m src.agent.evaluate_e6 --model qwen3-4b --repetition-penalty 1.1
    python -m src.agent.evaluate_e6 --dry-run --limit 2 --output eval/week12/e6_smoke
"""
import argparse
import asyncio
import datetime as dt
import json
import os
import time
from pathlib import Path

from mcp import Client, StdioServerParameters

from src.agent.agent import MAX_REVISIONS, run_agent
from src.agent.run import ROOT, server_command
from src.finetune.compare_models import (
    ADAPTERS,
    API_MODELS,
    GOLDEN,
    MODELS,
    make_generator,
    mean,
    read_jsonl,
    score_generation,
    summarize,
)
from src.finetune.select_checkpoint import sign_test

DEFAULT_OUTPUT = ROOT / "eval/week12/e6"
MODES = ("folk", "rap")


def load_dev_generation_items(limit=None, golden=GOLDEN):
    """Validated dev-split generation items only (21 folk, 21 rap)."""
    items = [
        row for row in read_jsonl(golden)
        if row["split"] == "dev" and row["status"] == "validated" and row["task"] == "generation"
    ]
    if limit:
        selected = []
        for mode in MODES:
            selected.extend([r for r in items if r["mode"] == mode][:limit])
        return selected
    return items


def paired_metric_comparison(rows_with, rows_without, metric):
    """Paired two-sided sign test comparing with_revision vs no_revision per mode."""
    by_id_w = {r["id"]: r for r in rows_with}
    by_id_wo = {r["id"]: r for r in rows_without}
    out = {}
    for mode in MODES:
        ids = sorted(i for i, r in by_id_w.items() if r["mode"] == mode and i in by_id_wo)
        better = worse = tie = 0
        for i in ids:
            vw = by_id_w[i]["scores"].get(metric)
            vwo = by_id_wo[i]["scores"].get(metric)
            if vw is None or vwo is None:
                continue
            vw, vwo = float(vw), float(vwo)
            if vw > vwo:
                better += 1
            elif vw < vwo:
                worse += 1
            else:
                tie += 1
        out[mode] = {"better": better, "worse": worse, "tie": tie, "p_value": round(sign_test(better, worse), 4)}
    return out


def summarize_condition(rows):
    """Extend compare_models.summarize with agent-specific revision & status rates."""
    base = summarize(rows)
    for mode in MODES:
        group = f"generation/{mode}"
        subset = [r for r in rows if r["mode"] == mode]
        if group in base and subset:
            base[group].update({
                "passed_rate": mean([float(r["status"] == "passed") for r in subset]),
                "blocked_rate": mean([float(r["status"] == "blocked") for r in subset]),
                "mean_rounds": mean([float(r["rounds"]) for r in subset]),
                "revised_chosen_rate": mean([float((r["chosen_round"] or 0) > 0) for r in subset]),
            })
    return base


def _fmt_pct(v):
    return "–" if v is None else f"{v:.0%}"


def build_markdown(report):
    lines = [
        "# Experiment E6 — Agent With vs Without Revision Loop (Dev Split)",
        "",
        "| Condition | Mode | Items | Line count OK | Syllable acc. | Rhyme match | Regional OK | "
        "Repeated | Meaning cov. | Structural pass | Agent passed | Blocked | Mean rounds |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        group = f"generation/{mode}"
        for cond in ("no_revision", "with_revision"):
            s = report["results"][cond].get(group)
            if not s:
                continue
            lines.append(
                f"| {cond} | {mode} | {s['items']} | {_fmt_pct(s['line_count_ok_rate'])} | "
                f"{_fmt_pct(s['mean_syllable_accuracy'])} | {_fmt_pct(s['rhyme_match_rate'])} | "
                f"{_fmt_pct(s['regional_ok_rate'])} | {_fmt_pct(s['repeated_lines_rate'])} | "
                f"{_fmt_pct(s.get('mean_meaning_coverage'))} | {_fmt_pct(s['structural_pass_rate'])} | "
                f"{_fmt_pct(s.get('passed_rate'))} | {_fmt_pct(s.get('blocked_rate'))} | "
                f"{s.get('mean_rounds', 0):.2f} |"
            )

    lines += [
        "",
        "## Paired Sign Tests (`with_revision` vs `no_revision`, Two-Sided)",
        "",
        "| Metric | Mode | Better / Worse / Tie | p-value |",
        "|---|---|---|---:|",
    ]
    for metric, by_mode in report["paired"].items():
        for mode, stats in by_mode.items():
            lines.append(
                f"| {metric} | {mode} | {stats['better']} / {stats['worse']} / {stats['tie']} | {stats['p_value']:.4f} |"
            )
    return "\n".join(lines) + "\n"


async def run_e6(
    model="qwen3-4b",
    *,
    limit=None,
    dry_run=False,
    output=DEFAULT_OUTPUT,
    retrieval="week11",
    max_revisions=MAX_REVISIONS,
    gemini_model=None,
    min_interval=6.0,
    adapter=None,
    repetition_penalty=None,
    server_log=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = Path(server_log) if server_log else (output / "mcp_server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    items = load_dev_generation_items(limit=limit)
    llm = make_generator(
        model,
        dry_run=dry_run,
        gemini_model=gemini_model,
        min_interval=min_interval,
        adapter=adapter,
        repetition_penalty=repetition_penalty,
    )
    command = server_command(log_path.resolve())
    params = StdioServerParameters(
        command=command[0],
        args=command[1:],
        cwd=ROOT,
        env={**os.environ, "RAG_METHOD": retrieval},
    )

    conditions = (("no_revision", 0), ("with_revision", max_revisions))
    all_rows = {}
    try:
        async with Client(params) as client:
            for cond_name, rev_limit in conditions:
                rows = []
                for idx, item in enumerate(items, 1):
                    start = time.perf_counter()
                    res = await run_agent(
                        item["prompt"],
                        llm,
                        client,
                        mode=item["mode"],
                        constraints=item["constraints"],
                        max_revisions=rev_limit,
                    )
                    seconds = round(time.perf_counter() - start, 2)
                    final_text = res["text"] or ""
                    scores = score_generation(item, final_text)
                    rounds = sum(1 for step in res["trace"] if step["step"] in ("draft", "revision"))
                    rows.append({
                        "id": item["id"],
                        "task": item["task"],
                        "mode": item["mode"],
                        "model": model,
                        "condition": cond_name,
                        "status": res["status"],
                        "chosen_round": res["chosen_round"],
                        "rounds": rounds,
                        "output": final_text,
                        "hit_token_limit": False,
                        "seconds": seconds,
                        "scores": scores,
                    })
                    print(f"  {cond_name}: {idx}/{len(items)} {item['id']} ({res['status']}, rounds={rounds})", flush=True)
                with (output / f"{cond_name}.jsonl").open("w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                all_rows[cond_name] = rows
    finally:
        llm.close()

    report = {
        "experiment": "E6",
        "split": "dev",
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "revision": getattr(llm, "revision", None),
        "retrieval": retrieval,
        "max_revisions": max_revisions,
        "repetition_penalty": repetition_penalty,
        "dry_run": dry_run,
        "items": len(items),
        "results": {name: summarize_condition(rows) for name, rows in all_rows.items()},
        "paired": {
            metric: paired_metric_comparison(all_rows["with_revision"], all_rows["no_revision"], metric)
            for metric in ("syllable_accuracy", "rhyme_match", "meaning_coverage", "structural_pass")
        },
    }
    (output / "e6_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = build_markdown(report)
    (output / "e6_tables.md").write_text(md, encoding="utf-8")
    print(md)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS) + sorted(ADAPTERS) + sorted(API_MODELS),
                        default="qwen3-4b")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder for qwen3-4b-qlora.")
    parser.add_argument("--repetition-penalty", type=float, help="Hugging Face repetition_penalty (e.g. 1.1).")
    parser.add_argument("--gemini-model", default=API_MODELS["gemini"])
    parser.add_argument("--min-interval", type=float, default=6.0)
    parser.add_argument("--retrieval", choices=["week11", "hybrid", "dense"], default="week11")
    parser.add_argument("--max-revisions", type=int, default=MAX_REVISIONS)
    parser.add_argument("--limit", type=int, help="Run only the first N items per mode (folk/rap).")
    parser.add_argument("--dry-run", action="store_true", help="Fixed stand-in model; no GPU or API key needed.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--server-log", type=Path)
    args = parser.parse_args()

    asyncio.run(run_e6(
        model=args.model,
        limit=args.limit,
        dry_run=args.dry_run,
        output=args.output,
        retrieval=args.retrieval,
        max_revisions=args.max_revisions,
        gemini_model=args.gemini_model,
        min_interval=args.min_interval,
        adapter=args.adapter,
        repetition_penalty=args.repetition_penalty,
        server_log=args.server_log,
    ))


if __name__ == "__main__":
    main()
