"""Validate a Data Lead training dataset from the repository root."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from unicodedata import combining, normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_server.rhyme_checker import rhyme_checker
from mcp_server.syllable_counter import syllable_counter
from mcp_server.toxicity_check import toxicity_check

TRAIN = "data/finetune/week10_train.jsonl"
ORIGINAL_RAP = "week11_original_rap"
RAW_FILES = ("folk_first_pass", "folk_second_pass", "rap_original_revised", "dialect_glossary")


# Normalize away spelling accents and punctuation for duplicate comparisons.
def key(text):
    letters = "".join(c for c in normalize("NFKD", text.casefold()) if not combining(c))
    return " ".join(re.findall(r"[^\W_]+", letters))


def jsonl(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


def csv_by(path, field):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return {row[field]: row for row in csv.DictReader(stream)}


def source_text(raw):
    return normalize("NFC", "\n".join(
        line.strip() for line in raw.get("text_modernized", raw["text"]).splitlines() if line.strip()
    ))


def near(first, second, threshold):
    matcher = SequenceMatcher(None, first, second, autojunk=False)
    return matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold


def main(path=TRAIN, *, no_repeated_lines=False):
    rows = jsonl(path)
    lexical_refs = {
        row["id"]: row["provenance"]["headword"]
        for row in rows
        if row["task"] == "dialect_qa"
    }
    catalog = csv_by("sources.csv", "source_id")
    approvals = csv_by("docs/week7/data-lead/TEAM_APPROVAL_CHECKLIST.csv", "id")
    corpus = {raw["id"]: raw for name in RAW_FILES for raw in jsonl(f"data/raw/{name}.jsonl")}
    golden = jsonl("data/eval/golden_v1.jsonl")
    held_out = {record_id for item in golden for record_id in item["expected_chunks"]}
    golden_fields = [
        (item["id"], key(value))
        for item in golden
        for value in (item["prompt"], item["expected_answer"], item["reference"],
                      item["constraints"].get("source_text"))
        if isinstance(value, str) and value.strip()
    ]
    golden_terms = {
        key(term)
        for item in golden if item["task"] == "dialect_qa"
        for term in re.findall(r"[„«]([^“»]+)[“»]", item["prompt"])
    }
    counts = Counter()
    metrics = Counter()
    errors = []
    seen = {field: set() for field in ("id", "prompt", "answer", "source")}
    normalized = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    for row in rows:
        row_id, task = row["id"], row["task"]
        counts[task] += 1
        messages = row["messages"]
        if [message["role"] for message in messages] != ["user", "assistant"]:
            errors.append(f"{row_id}: expected one user and one assistant message")
            continue
        prompt, answer = (message["content"] for message in messages)
        user_key, answer_key = key(prompt), key(answer)
        check(all(value and value == value.strip() and value == normalize("NFC", value)
                  for value in (prompt, answer)), f"{row_id}: empty or unnormalized content")
        info = row["provenance"]
        source_id = info["source_id"]
        check(source_id in catalog, f"{row_id}: source missing from inventory")
        origin = row_id if source_id == ORIGINAL_RAP else info.get("record_id", info.get("headword"))
        for field, value in zip(seen, (row_id, user_key, answer_key, origin)):
            check(value and value not in seen[field], f"{row_id}: missing or duplicate {field}")
            seen[field].add(value)

        for golden_id, reference in golden_fields:
            for value in (user_key, answer_key):
                overlap = f" {reference} " in f" {value} "
                check(not overlap and not near(value, reference, 0.84),
                      f"{row_id}: text overlap with {golden_id}")

        topic = user_key
        if task == "dialect_qa":
            check(source_id == "week10_historical_dictionary_senses" and
                  info["edition"] in {"Scriban (1939)", "CADE (1926–1931)", "Șăineanu (1929)"} and
                  info["source_url"].startswith("https://dexonline.ro/definitie/"),
                  f"{row_id}: missing historical dictionary provenance")
            check(key(info["headword"]) not in golden_terms, f"{row_id}: held-out dialect target")
        else:
            original_rap = source_id == ORIGINAL_RAP
            if original_rap:
                term = info.get("regional_term")
                check(task == "rap_generation" and "record_id" not in info,
                      f"{row_id}: original rap must be training-only")
                check(bool(term) and term == lexical_refs.get(info.get("lexical_reference")) and
                      term in re.findall(r"[^\W\d_]+", answer.casefold()) and f"«{term}»" in prompt,
                      f"{row_id}: missing or mismatched regional term and reference")
                check(info["lines"] == 4 and "12–16 silabe pe vers" in prompt and "AABB" in prompt,
                      f"{row_id}: incomplete rap target constraints")
                scheme = "AABB"
            else:
                raw = corpus.get(origin)
                if not raw or not raw["final_approved"] or approvals.get(origin, {}).get("editorial_decision") != "APPROVED":
                    errors.append(f"{row_id}: source lacks training approval")
                    continue
                check(origin not in held_out, f"{row_id}: source used for Golden grounding")
                check(source_id == raw["source"] and task == raw["mode"] + "_generation",
                      f"{row_id}: source or mode mismatch")
                check(answer == source_text(raw), f"{row_id}: answer differs from reviewed source")
                scheme = raw["rhyme_scheme"]
            lines = info["lines"]
            check(len(answer.splitlines()) == lines and f"în {lines} versuri" in prompt,
                  f"{row_id}: line count mismatch")
            repeated = len({key(line) for line in answer.splitlines()}) < lines
            if no_repeated_lines or original_rap:
                check(not repeated, f"{row_id}: repeated verse line")
            lo, hi = (7, 8) if task == "folk_generation" else (12, 16)
            verse = syllable_counter(answer)["lines"]
            in_range = sum(lo <= line["syllables"] <= hi for line in verse)
            metrics[f"{task} in-range lines"] += in_range
            metrics[f"{task} total lines"] += len(verse)
            rhyme = rhyme_checker(answer, scheme)
            metrics[f"{task} source rhyme checks passed"] += bool(rhyme["approximate_match"])
            if original_rap:
                check(in_range == 4 and rhyme["approximate_match"], f"{row_id}: rap meter or rhyme mismatch")
                check(not toxicity_check(answer)["flagged"], f"{row_id}: flagged rap target")
                metrics["original rap targets"] += 1
            for record_id in sorted(held_out & corpus.keys()):
                check(not near(answer_key, key(source_text(corpus[record_id])), 0.60),
                      f"{row_id}: verse similar to held-out {record_id}")
            topic = user_key.split(" versuri despre ", 1)[-1]
        normalized.append((row_id, task, topic, answer_key))

    for (first, task_a, topic_a, answer_a), (second, task_b, topic_b, answer_b) in combinations(normalized, 2):
        check(task_a != task_b or not near(topic_a, topic_b, 0.84),
              f"{first} / {second}: similar prompts")
        threshold = 0.60 if task_a == task_b == "folk_generation" else 0.80
        check(not near(answer_a, answer_b, threshold), f"{first} / {second}: similar answers")

    check(set(counts) == {"folk_generation", "rap_generation", "dialect_qa"},
          "expected all three training tasks")
    print(json.dumps({"examples": len(rows), "tasks": counts, "golden_checked": len(golden),
                      "structure_diagnostics": metrics, "errors": errors}, ensure_ascii=False, indent=2))
    return bool(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRAIN)
    parser.add_argument("--no-repeated-lines", action="store_true")
    args = parser.parse_args()
    raise SystemExit(main(args.data, no_repeated_lines=args.no_repeated_lines))
