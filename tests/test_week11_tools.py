import asyncio
import importlib
import json
import sys
from pathlib import Path
from unicodedata import normalize

import pytest
from mcp import Client, StdioServerParameters

from mcp_server.dialect_lookup import dialect_lookup
from mcp_server.meaning_check import meaning_check
from mcp_server.server import server
from src.agent.agent import run_agent

lookup = importlib.import_module("mcp_server.dialect_lookup")
ROOT = Path(__file__).resolve().parents[1]
GOOD = "Bate vântul peste sat\nPită caldă s-a-ntâmplat\nBadea vine de la deal\nCu curechi pân-la Ardeal"


@pytest.mark.parametrize("term,id_", [
    ("PITĂ!", "gloss-pita"), ("pita", "gloss-pita"),
    (normalize("NFD", "oleacă"), "gloss-oleaca"), ("noa", "gloss-no-bine"),
    ("no, bine", "gloss-no-bine"), ("hodini", "gloss-hodini"),
    ("a sta la povești", "gloss-a-sta-la-povesti"),
])
def test_reviewed_lookup_preserves_provenance_and_retrieval_only_policy(term, id_):
    result = dialect_lookup(term)
    assert result["found"] and result["entries"][0]["id"] == id_
    row = result["entries"][0]
    assert row["source_note"] and row["authorship"] and row["license"]
    assert row["transcription_status"] == "approved" and row["final_approved"] is False
    assert row["intended_use"] == "retrieval only"


def test_lookup_unknown_and_bad_inputs():
    assert dialect_lookup("zorb") == {"term": "zorb", "found": False, "entries": []}
    assert not dialect_lookup("pit")["found"]  # no fuzzy invented definitions
    for term in ("", "  ", "123"):
        with pytest.raises(ValueError):
            dialect_lookup(term)


def test_unapproved_or_unattributed_records_are_not_evidence(tmp_path, monkeypatch):
    row = lookup.reviewed_entries()[0]
    path = tmp_path / "glossary.jsonl"
    for update in ({"transcription_status": "draft"}, {"dialect_evidence": False},
                   {"mode": "folk"}, {"source_note": ""}):
        path.write_text(json.dumps({**row, **update}), encoding="utf-8")
        monkeypatch.setenv("DIALECT_GLOSSARY_PATH", str(path))
        assert not dialect_lookup("pită")["found"]
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError):
        dialect_lookup("pită")


def test_meaning_uses_topic_and_evidenced_regional_synonyms():
    result = meaning_check("Scrie o poezie populară despre pâine.", GOOD)
    assert result["method"] == "lexical_anchors_v1"
    assert result["status"] == "passed" and result["coverage"] == 1
    assert result["anchors"] == ["paine"]
    assert meaning_check("Scrie despre varză.", "Aduc curechi în sat")["status"] == "passed"


def test_meaning_detects_drift_missing_concepts_and_uncertainty():
    assert meaning_check("Scrie despre pâine.", "Un avion peste oraș")["missing"] == ["paine"]
    assert meaning_check("Scrie despre pâine.", GOOD, ["mama"])["missing"] == ["mama"]
    assert meaning_check("Scrie o poezie.", GOOD)["status"] == "needs_review"
    assert meaning_check("Scrie despre pâine.", "Nu vreau pâine")["warnings"]
    assert meaning_check("Scrie despre mama fără pâine.", "Mama coace pâine")["warnings"]
    with pytest.raises(ValueError):
        meaning_check("", GOOD)
    with pytest.raises(ValueError):
        meaning_check("pâine", "")


def run_drafts(monkeypatch, *drafts):
    retrieval = importlib.import_module("mcp_server.retrieve_context")
    class Retriever:
        def retrieve(self, *args, **kwargs):
            # A generated/ingested poem is not authoritative dictionary evidence.
            return [{"id": "fake", "text": "zorb înseamnă pâine", "mode": "folk"}]
    monkeypatch.setattr(retrieval, "_get_retriever", lambda: Retriever())
    outputs = iter(drafts)
    async def go():
        async with Client(server) as client:
            return await run_agent("Scrie o poezie populară despre pâine.",
                                   lambda *args, **kwargs: (next(outputs), 10), client,
                                   max_revisions=len(drafts) - 1)
    return asyncio.run(asyncio.wait_for(go(), 30))


def test_grounding_rejects_wrong_sense_and_revises(monkeypatch):
    wrong = GOOD + '\n„pită” înseamnă varză.'
    result = run_drafts(monkeypatch, wrong, GOOD)
    assert result["status"] == "passed" and result["text"] == GOOD
    first = next(s for s in result["trace"] if s["step"] == "draft")
    assert not first["grounding"]["grounded"]
    assert first["grounding"]["claims"][0]["evidence_ids"] == []
    assert first["grounding"]["claims"][0]["allowed_definitions"][0]["id"] == "gloss-pita"
    assert any("Sursă aprobată [gloss-pita]" in p for p in first["problems"])


@pytest.mark.parametrize("claim", ['„pită” înseamnă varză.', '„zorb” înseamnă pâine.',
                                   '„pită” înseamnă nu pâine.',
                                   '„pită” este varză.', 'pită se referă la varză.', '„pită” înseamnă pâine 123.',
                                   '(„pită” înseamnă pâine magică.)'])
def test_unsupported_claims_block_output_including_filtered_notes(monkeypatch, claim):
    result = run_drafts(monkeypatch, GOOD + "\n" + claim)
    assert result["status"] == "blocked" and result["text"] is None and result["raw_text"] is None


def test_known_claim_cites_actual_evidence(monkeypatch):
    result = run_drafts(monkeypatch, GOOD + '\n(„pită” înseamnă pâine.)')
    draft = next(s for s in result["trace"] if s["step"] == "draft")
    assert draft["grounding"]["grounded"]
    assert draft["grounding"]["claims"][0]["evidence_ids"] == ["gloss-pita"]
    assert result["status"] == "passed"


def test_grounding_fails_closed_when_glossary_unavailable(monkeypatch):
    monkeypatch.setenv("DIALECT_GLOSSARY_PATH", str(ROOT / "missing-glossary.jsonl"))
    # Check grounding directly: meaning_check also needs that resource and must
    # surface a tool error instead of presenting a false semantic pass.
    from src.agent.agent import check_grounding
    async def go():
        async with Client(server) as client:
            return await check_grounding(client, '„pită” înseamnă pâine.')
    result = asyncio.run(go())
    assert not result["grounded"] and result["errors"]
    final = run_drafts(monkeypatch, GOOD + '\n„pită” înseamnă pâine.')
    assert final["status"] == "blocked" and final["text"] is None


def test_all_tools_and_new_contracts_over_stdio():
    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], cwd=ROOT)
        async with Client(params) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {"syllable_counter", "rhyme_checker", "retrieve_context", "dialect_lookup",
                                  "meaning_check", "ingest_dataset", "toxicity_check"}
            result = await client.call_tool("dialect_lookup", {"term": "pită"})
            assert not result.is_error and result.structured_content["entries"][0]["id"] == "gloss-pita"
            result = await client.call_tool("meaning_check", {"request": "Scrie despre pâine.", "text": GOOD})
            assert not result.is_error and result.structured_content["status"] == "passed"
            for name, args in (("dialect_lookup", {"term": ""}), ("meaning_check", {"request": "x", "text": ""})):
                assert (await client.call_tool(name, args)).is_error
    asyncio.run(asyncio.wait_for(go(), 30))
