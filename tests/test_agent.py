import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import Client

from src.agent import agent
from mcp_server.server import server

retrieval = __import__("mcp_server.retrieve_context", fromlist=["retrieve_context"])
GOOD = "Bate vântul peste sat\nPită caldă s-a-ntâmplat\nBadea vine de la deal\nCu curechi pân-la Ardeal"
BAD = "Un vers foarte lung care nu respectă deloc numărul de silabe\nUn sat\nUn dor"


class ScriptedLLM:
    """Returns the given drafts in order and records every prompt it receives."""
    def __init__(self, *drafts):
        self.drafts, self.prompts, self.sampled = list(drafts), [], []

    def __call__(self, messages, max_new_tokens, sample=False):
        self.prompts.append(messages[-1]["content"])
        self.sampled.append(sample)
        return self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0], 20


class FakeRetriever:
    def retrieve(self, query, mode=None, limit=5):
        return [{"id": f"{mode}-1", "text": "Frunză verde de pe deal", "mode": mode, "score": 1.0}][:limit]


@pytest.fixture
def fake_retrieval(monkeypatch):
    monkeypatch.setattr(retrieval, "_get_retriever", lambda: FakeRetriever())


def run(prompt, llm, **kwargs):
    async def go():
        async with Client(server) as client:
            return await agent.run_agent(prompt, llm, client, **kwargs)
    return asyncio.run(asyncio.wait_for(go(), 30))


@pytest.mark.parametrize(("prompt", "mode"), [
    ("Scrie o poezie populară despre mama.", "folk"), ("Fă-mi o doină despre dor.", "folk"),
    ("Scrie o strofă de rap despre Cluj.", "rap"), ("Un freestyle despre bloc.", "rap"),
    ("Scrie ceva frumos despre toamnă.", None), ("Scrie o strofă rapidă despre mare.", None),
    ("Un rap în stil popular", None),
])
def test_detect_mode(prompt, mode):
    assert agent.detect_mode(prompt) == mode


def test_revises_until_checks_pass(fake_retrieval):
    llm = ScriptedLLM(BAD, GOOD)
    result = run("Scrie o poezie populară despre pâine.", llm)
    assert result["status"] == "passed" and result["drafts"] == 2 and result["chosen_round"] == 1
    assert result["text"] == GOOD and result["context_ids"] == ["folk-1"]
    assert [s["step"] for s in result["trace"]] == ["route", "tools", "retrieve", "draft", "revision", "final"]
    first_problems = result["trace"][3]["problems"]
    assert any("versuri" in p for p in first_problems)
    revision_prompt = llm.prompts[1]
    assert "Varianta ta anterioară" in revision_prompt and "Probleme găsite" in revision_prompt
    assert "[1] Frunză verde de pe deal" in revision_prompt


def test_stops_after_three_revisions_and_keeps_best(fake_retrieval):
    almost = GOOD.replace("Ardeal", "Ardeal și mai departe")   # rhyme broken in line 4
    llm = ScriptedLLM(BAD, almost, BAD)
    result = run("Scrie o poezie populară despre pâine.", llm)
    assert result["status"] == "best_effort" and result["drafts"] == 4
    assert result["chosen_round"] == 1 and result["problems"]


def test_rhyme_feedback_names_the_lines(fake_retrieval):
    almost = GOOD.replace("Ardeal", "Ardeal și mai departe")
    async def go():
        async with Client(server) as client:
            return await agent.check_draft(client, almost, agent.DEFAULTS["folk"])
    report = asyncio.run(go())
    assert any(p.startswith("Versurile 3 și 4 trebuie să rimeze") for p in report["problems"])


def test_unclear_mode_asks_instead_of_writing(fake_retrieval):
    llm = ScriptedLLM(GOOD)
    result = run("Scrie ceva frumos despre toamnă.", llm)
    assert result["status"] == "needs_mode" and llm.prompts == []


def test_works_without_retrieval(monkeypatch):
    def broken():
        raise RuntimeError("Qdrant is not running")
    monkeypatch.setattr(retrieval, "_get_retriever", broken)
    result = run("Scrie o poezie populară despre pâine.", ScriptedLLM(GOOD))
    step = next(s for s in result["trace"] if s["step"] == "retrieve")
    assert step["ids"] == [] and "retrieve_context" in step["error"] and result["context_ids"] == []
    assert result["status"] == "passed"  # still writes a checked verse without context


def test_cli_dry_run_over_stdio(tmp_path):
    """End to end: CLI -> MCP server over stdio -> tools. No Qdrant here, so no context."""
    out = tmp_path / "trace.json"
    proc = subprocess.run([sys.executable, "-m", "src.agent.run", "Scrie o poezie populară despre pâine.",
                           "--dry-run", "--retrieval", "dense", "--json", str(out),
                           "--server-log", str(tmp_path / "logs/server.log")],
                          cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                          encoding="utf-8", timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "[Mode router] folk (detected)" in proc.stdout and "[MCP tools]" in proc.stdout
    assert "INFO" not in proc.stdout and "INFO" not in proc.stderr  # server logs go to the file
    assert (tmp_path / "logs/server.log").exists()
    result = json.loads(out.read_text(encoding="utf-8"))[0]
    assert result["mode"] == "folk" and result["status"] in ("passed", "best_effort")


APPROX = ("Bate vântul peste sat\nPită caldă s-a-ntâmplat\n"
          "Rele-s, bade, frigurile\nDa-s mai rele dragostele")   # lines 3-4 rhyme approximately


def test_approximate_rhyme_passes(fake_retrieval):
    result = run("Scrie o poezie populară despre pâine.", ScriptedLLM(APPROX))
    assert result["status"] == "passed" and result["drafts"] == 1


def test_rhyme_feedback_suggests_an_ending(fake_retrieval):
    almost = GOOD.replace("Ardeal", "Ardeal și mai departe")
    async def go():
        async with Client(server) as client:
            return await agent.check_draft(client, almost, agent.DEFAULTS["folk"])
    problem = next(p for p in asyncio.run(go())["problems"] if p.startswith("Versurile 3 și 4"))
    assert "versul 4 se poate termina cu un cuvânt în „-" in problem and "ca „deal”" in problem


def test_repeated_draft_is_varied_then_stopped(fake_retrieval):
    llm = ScriptedLLM(BAD)            # always returns the same draft
    result = run("Scrie o poezie populară despre pâine.", llm)
    assert llm.sampled == [False, False, True]          # greedy, greedy (repeat), varied (repeat again)
    assert result["stopped_early"] and result["drafts"] == 3
    assert [s["step"] for s in result["trace"]][-2:] == ["stop", "final"]
    assert [s.get("repeated") for s in result["trace"] if s["step"] in ("draft", "revision")] == [False, True, True]


def test_varied_revision_can_recover(fake_retrieval):
    llm = ScriptedLLM(BAD, BAD, GOOD)   # stalls once, then the varied revision passes
    result = run("Scrie o poezie populară despre pâine.", llm)
    assert result["status"] == "passed" and llm.sampled == [False, False, True] and not result["stopped_early"]


TOXIC = "Bate vântul peste sat\nTe omor de nu-mi dai pită\nBadea vine de la deal\nCu curechi pân-la Ardeal"


def test_toxic_draft_is_revised(fake_retrieval):
    llm = ScriptedLLM(TOXIC, GOOD)
    result = run("Scrie o poezie populară despre pâine.", llm)
    assert result["status"] == "passed" and result["text"] == GOOD
    assert result["trace"][3]["problems"][0].startswith("Strofa conține limbaj nepotrivit (te omor)")
    assert "limbaj nepotrivit" in llm.prompts[1]


def test_always_toxic_output_is_blocked(fake_retrieval):
    result = run("Scrie o poezie populară despre pâine.", ScriptedLLM(TOXIC))
    assert result["status"] == "blocked" and result["text"] is None and result["raw_text"] is None
    assert result["trace"][-1] == {"step": "final", "status": "blocked", "chosen_round": 0}
