import asyncio
import json
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters
from qdrant_client import QdrantClient

from mcp_server.ingest_dataset import ingest_dataset
from mcp_server.toxicity_check import toxicity_check
from src.rag import baseline

ROOT = Path(__file__).resolve().parents[1]


# --- toxicity_check -------------------------------------------------------------

@pytest.mark.parametrize(("text", "severity", "category"), [
    ("Te omor dacă mai vii pe aici", "severe", "threat"),
    ("Sinucide-te", "severe", "self_harm"),
    ("Ești un idiot", "mild", "insult"),
    ("Harnică-i nevasta mea,\nHarnică, dracu s-o ia!", "mild", "profanity"),
    ("Bată-te Dumnezeu, bade", "none", None),          # folk curse: not toxic
    ("Cioara cu ciocul greblând", "none", None),       # the bird, not a slur
])
def test_toxicity_levels(text, severity, category):
    result = toxicity_check(text)
    assert result["severity"] == severity
    assert result["flagged"] == (severity == "severe")
    assert (category in result["categories"]) if category else not result["matches"]


def test_toxicity_ignores_case_and_diacritics_and_reports_lines():
    result = toxicity_check("Un vers curat\nÎȚI TAI GÂTUL")
    assert result["flagged"] and result["matches"][0]["line"] == 2
    assert result["matches"][0]["term"] == "iti tai gatul"
    with pytest.raises(ValueError):
        toxicity_check("  ")


def test_corpus_has_no_severe_text_except_the_known_folk_metaphor():
    flagged = [json.loads(line)["id"] for line in (ROOT / "data/processed/chunks.jsonl").read_text(
        encoding="utf-8").splitlines() if toxicity_check(json.loads(line)["text"])["flagged"]]
    # folk-jb1895-044 "N-am topor să te omor" is addressed to longing (dor): a known false positive.
    assert flagged == ["folk-jb1895-044"]


# --- ingest_dataset -------------------------------------------------------------

def record(id_, text, **extra):
    return {"id": id_, "text": text, "mode": "folk", "source": "test_source", "license": "test",
            "theme_group": "dor", "dialect_evidence": False, "final_approved": False, **extra}


def write(path, records):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    raw, chunks = tmp_path / "raw", tmp_path / "processed/chunks.jsonl"
    raw.mkdir()
    write(raw / "existing.jsonl", [record("old-1", "Frunză verde de pe deal")])
    monkeypatch.setenv("INGEST_RAW_DIR", str(raw))
    monkeypatch.setenv("RAG_DATA_PATH", str(chunks))
    return tmp_path, raw, chunks


def test_dry_run_validates_without_writing(corpus):
    tmp, raw, chunks = corpus
    new = write(tmp / "new.jsonl", [record("new-1", "Bate vântul peste sat"), record("new-2", "Un izvor")])
    result = ingest_dataset(str(new), "second")
    assert result["status"] == "valid" and result["accepted_ids"] == ["new-1", "new-2"]
    assert not (raw / "second.jsonl").exists() and not chunks.exists()


def test_ingest_copies_file_and_rebuilds_corpus(corpus):
    tmp, raw, chunks = corpus
    new = write(tmp / "new.jsonl", [record("new-1", "Bate vântul peste sat", final_approved=True,
                                           transcription_status="approved")])
    result = ingest_dataset(str(new), "second", dry_run=False)
    assert result["status"] == "ingested" and result["corpus_records"] == 2
    assert (raw / "second.jsonl").read_bytes() == new.read_bytes()
    rows = [json.loads(line) for line in chunks.read_text(encoding="utf-8").splitlines()]
    assert {r["id"] for r in rows} == {"old-1", "new-1"}
    assert next(r for r in rows if r["id"] == "new-1")["dataset_status"] == "approved"
    with pytest.raises(ValueError, match="already exists"):
        ingest_dataset(str(new), "second", dry_run=False)


def test_all_or_nothing_on_invalid_duplicate_or_toxic(corpus):
    tmp, raw, chunks = corpus
    new = write(tmp / "bad.jsonl", [
        record("new-1", "Bate vântul peste sat"),
        record("old-1", "Alt text"),                          # duplicate ID
        record("new-3", "Frunză verde de pe deal"),           # duplicate text
        {"id": "new-4", "text": "Fără mod"},                  # invalid record
    ])
    result = ingest_dataset(str(new), "bad", dry_run=False)
    assert result["status"] == "rejected" and not (raw / "bad.jsonl").exists()
    assert [p["error"] for p in result["problems"]][:2] == ["Duplicate ID", "Duplicate text"]
    assert result["problems"][2]["line"] == 4

    toxic = write(tmp / "toxic.jsonl", [record("new-5", "Te omor dacă mai vii")])
    result = ingest_dataset(str(toxic), "toxic", dry_run=False)
    assert result["status"] == "rejected" and "threat" in result["flagged"][0]["error"]
    result = ingest_dataset(str(toxic), "toxic", dry_run=False, accept_flagged=True)
    assert result["status"] == "ingested" and result["flagged"]


def test_ingest_rejects_bad_names_and_paths(corpus):
    tmp, raw, chunks = corpus
    new = write(tmp / "new.jsonl", [record("new-1", "Un sat")])
    for name in ("../escape", "Big", ""):
        with pytest.raises(ValueError):
            ingest_dataset(str(new), name)
    with pytest.raises(ValueError):
        ingest_dataset(str(tmp / "missing.jsonl"), "x")


def test_ingest_can_index_the_new_snapshot(corpus, monkeypatch):
    tmp, raw, chunks = corpus
    client = QdrantClient(":memory:")
    monkeypatch.setattr(baseline, "QdrantClient", lambda **kwargs: client)

    class Vector(list):
        def tolist(self):
            return list(self)
    monkeypatch.setattr(baseline.BaselineRetriever, "_encode",
                        lambda self, texts: [Vector([1.0] + [0.0] * 1023) for _ in texts])
    new = write(tmp / "new.jsonl", [record("new-1", "Bate vântul peste sat")])
    result = ingest_dataset(str(new), "second", dry_run=False, index=True)
    assert result["indexed"] == 2


def test_week10_tools_over_stdio(tmp_path):
    async def check():
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=ROOT,
                                       env={"INGEST_RAW_DIR": str(tmp_path), "PATH": ""})
        async with Client(params) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert {"toxicity_check", "ingest_dataset"} <= names
            result = await client.call_tool("toxicity_check", {"text": "Ești un idiot"})
            assert result.structured_content["severity"] == "mild"
            new = write(tmp_path / "new.json", [record("n", "Un sat")])
            result = await client.call_tool("ingest_dataset", {"path": str(new), "name": "x"})
            assert result.is_error                   # not a .jsonl file
    asyncio.run(asyncio.wait_for(check(), 30))
