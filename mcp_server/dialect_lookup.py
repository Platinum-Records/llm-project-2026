"""Look up reviewed retrieval evidence, never infer a definition from a poem."""

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, TypedDict

DEFAULT_GLOSSARY = Path(__file__).resolve().parents[1] / "data/raw/dialect_glossary.jsonl"


def plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold())
    return " ".join(re.findall(r"[^\W\d_]+", "".join(c for c in text if not unicodedata.combining(c))))


def aliases(entry: dict) -> set[str]:
    title = plain(entry["title"])
    values = {title}
    # Headword alternatives, not quoted words appearing inside the definition.
    head = entry["text"].split(":", 1)[0]
    values.update(plain(word) for word in re.findall(r"„([^”]+)”", head))
    if title.startswith("a se "):
        values.add(title[5:])
    elif title.startswith("a "):
        values.add(title[2:])
    return values


def reviewed_entries() -> list[dict]:
    path = Path(os.environ.get("DIALECT_GLOSSARY_PATH", DEFAULT_GLOSSARY))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if row.get("mode") == "glossary"
            and row.get("dialect_evidence") is True and row.get("transcription_status") == "approved"
            and all(isinstance(row.get(k), str) and row[k].strip()
                    for k in ("id", "title", "text", "source", "source_note", "license"))]


class DialectResult(TypedDict):
    term: str
    found: bool
    entries: list[dict[str, Any]]


def dialect_lookup(term: str) -> DialectResult:
    """Return exact normalized glossary matches with definitions and provenance.

    Only approved dialect evidence is eligible, including retrieval-only records.
    Unknown words return found=false; missing/malformed evidence is a tool error.
    No fuzzy matching or invented regional attribution.
    """
    if not term.strip() or not plain(term):
        raise ValueError("Provide a nonempty dialect word or expression.")
    matches = [row for row in reviewed_entries() if plain(term) in aliases(row)]
    return {"term": term, "found": bool(matches), "entries": matches}
