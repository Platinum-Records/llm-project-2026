"""ingest_dataset (Week 10): add a new raw JSONL corpus through the ingestion pipeline.

Pipeline: validate every record with the cleaning rules (src/ingestion/clean.py),
reject ID and text duplicates against the current corpus, screen texts with the
toxicity filter, then (unless dry_run) copy the file to data/raw/, rebuild
data/processed/chunks.jsonl and, if index is true, index the new snapshot in Qdrant.
All or nothing: any invalid, duplicate or flagged record means nothing is written.
Ingesting never approves data for training: each record keeps its own final_approved.
"""

import contextlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import TypedDict

from .toxicity_check import toxicity_check

ROOT = Path(__file__).resolve().parents[1]


class Problem(TypedDict):
    line: int
    id: str | None
    error: str


class IngestResult(TypedDict):
    status: str
    dry_run: bool
    records: int
    accepted_ids: list[str]
    problems: list[Problem]
    flagged: list[Problem]
    raw_file: str | None
    corpus_records: int | None
    indexed: int | None


def _paths():
    raw = Path(os.environ.get("INGEST_RAW_DIR", ROOT / "data/raw"))
    chunks = Path(os.environ.get("RAG_DATA_PATH", ROOT / "data/processed/chunks.jsonl"))
    return raw, chunks


def _existing(raw_dir):
    from src.ingestion.clean import prepare
    ids, texts = set(), set()
    for path in sorted(raw_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                prepare(record)
            except (ValueError, json.JSONDecodeError):
                continue  # the corpus's own invalid rows are clean.py's business
            ids.add(record["id"])
            texts.add((record["mode"], record["text"].casefold()))
    return ids, texts


def ingest_dataset(path: str, name: str, dry_run: bool = True, index: bool = False,
                   accept_flagged: bool = False) -> IngestResult:
    """Validate a raw JSONL corpus file and add it to the project corpus.

    path: the JSONL file to ingest (one record per line, same fields as data/raw/*.jsonl).
    name: target file name in data/raw/ (letters, digits, '_' or '-'; no overwriting).
    dry_run (default true): only validate and report. index: also index in Qdrant.
    accept_flagged: ingest records the toxicity filter flags (after a human review).
    """
    from src.ingestion.clean import clean, prepare

    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name or ""):
        raise ValueError("Name must be 1-64 lowercase letters, digits, '_' or '-'.")
    source = Path(path).expanduser().resolve()
    if source.suffix != ".jsonl" or not source.is_file():
        raise ValueError("Path must be an existing .jsonl file.")
    raw_dir, chunks_path = _paths()
    target = raw_dir / f"{name}.jsonl"
    if target.exists():
        raise ValueError(f"data/raw/{name}.jsonl already exists; choose another name.")

    known_ids, known_texts = _existing(raw_dir)
    problems: list[Problem] = []
    flagged: list[Problem] = []
    accepted, seen_ids, seen_texts = [], set(), set()
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        record_id = None
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("Not a JSON object")
            record_id = record.get("id")
            prepare(record)
        except json.JSONDecodeError as error:
            problems.append({"line": number, "id": None, "error": f"Invalid JSON: {error.msg}"})
            continue
        except ValueError as error:
            problems.append({"line": number, "id": record_id, "error": str(error)})
            continue
        key = (record["mode"], record["text"].casefold())
        if record["id"] in known_ids or record["id"] in seen_ids:
            problems.append({"line": number, "id": record["id"], "error": "Duplicate ID"})
        elif key in known_texts or key in seen_texts:
            problems.append({"line": number, "id": record["id"], "error": "Duplicate text"})
        else:
            toxicity = toxicity_check("\n".join(t for t in (record["text"], record["text_original"]) if t))
            if toxicity["flagged"]:
                terms = ", ".join(sorted({m["term"] for m in toxicity["matches"] if m["severity"] == "severe"}))
                flagged.append({"line": number, "id": record["id"],
                                "error": f"Toxicity filter: {', '.join(toxicity['categories'])} ({terms})"})
            accepted.append(record["id"])
        seen_ids.add(record["id"])
        seen_texts.add(key)

    blocked = problems or not accepted or (flagged and not accept_flagged)
    result: IngestResult = {"status": "rejected" if blocked else "valid" if dry_run else "ingested",
                            "dry_run": dry_run, "records": len(accepted) + len(problems),
                            "accepted_ids": accepted, "problems": problems, "flagged": flagged,
                            "raw_file": None, "corpus_records": None, "indexed": None}
    if not accepted and not problems:
        result["problems"].append({"line": 0, "id": None, "error": "The file has no records."})
    if blocked or dry_run:
        return result

    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    try:
        with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP stdio protocol
            stats = clean(raw_dir, chunks_path)
    except Exception:
        target.unlink()
        raise
    result["raw_file"] = target.relative_to(ROOT).as_posix() if target.is_relative_to(ROOT) else str(target)
    result["corpus_records"] = stats["accepted"]
    if index:
        from src.rag.baseline import BaselineRetriever
        url = os.environ.get("QDRANT_URL", "http://localhost:6333")
        result["indexed"] = BaselineRetriever(data_path=chunks_path, url=url).ingest()
    from . import retrieve_context
    retrieve_context._get_retriever.cache_clear()  # the next retrieval loads the new snapshot
    return result
