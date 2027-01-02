# Week 12 — MCP / Agent Lead: MCP Server, Agent Workflow, and E6 Harness on GitHub

**Deliverable (timeline, Week 12):** all six MCP tools, the toxicity guardrail, agent workflow, integration code, automated tests, and Experiment E6 harness committed and reproducible from GitHub.

## What is in the repository

| Part | Files |
|---|---|
| MCP stdio server | [`mcp_server/server.py`](../../mcp_server/server.py) — exposes all 6 architecture tools (`syllable_counter`, `rhyme_checker`, `retrieve_context`, `ingest_dataset`, `dialect_lookup`, `meaning_check`) plus the `toxicity_check` guardrail over stdio with structured outputs and tool annotations |
| MCP tool implementations | [`syllable_counter.py`](../../mcp_server/syllable_counter.py) · [`rhyme_checker.py`](../../mcp_server/rhyme_checker.py) · [`retrieve_context.py`](../../mcp_server/retrieve_context.py) · [`ingest_dataset.py`](../../mcp_server/ingest_dataset.py) · [`dialect_lookup.py`](../../mcp_server/dialect_lookup.py) · [`meaning_check.py`](../../mcp_server/meaning_check.py) · [`toxicity_check.py`](../../mcp_server/toxicity_check.py) |
| Agent loop & guardrails | [`src/agent/agent.py`](../../src/agent/agent.py) (mode router, MCP tool discovery, retrieval, draft/check/revise loop up to `MAX_REVISIONS=3`, repeat detection with sampling fallback, safety refusal for toxic or ungrounded claims) · [`src/agent/grounding.py`](../../src/agent/grounding.py) (explicit dialect definition claim parser and glossary verification) |
| CLI & model integration | [`src/agent/run.py`](../../src/agent/run.py) — supports `--model qwen3-4b \| qwen3-4b-qlora \| gemma3-4b \| gemini`, `--adapter`, `--repetition-penalty`, `--retrieval week11 \| hybrid \| dense`, `--max-revisions`, `--dry-run`, `--json` trace export, and UTF-8 Windows pipes |
| Experiment E6 harness | [`src/agent/evaluate_e6.py`](../../src/agent/evaluate_e6.py) (compares `max_revisions=0` vs `max_revisions=3` on the 42 validated `dev` generation items over real stdio MCP with structural + `meaning_check` scoring and paired sign tests) · [`notebooks/week12_e6_revision_loop.ipynb`](../../notebooks/week12_e6_revision_loop.ipynb) (Colab T4 runner) |
| Automated tests | [`tests/test_syllable_counter.py`](../../tests/test_syllable_counter.py) · [`tests/test_week8_tools.py`](../../tests/test_week8_tools.py) · [`tests/test_week10_tools.py`](../../tests/test_week10_tools.py) · [`tests/test_week11_tools.py`](../../tests/test_week11_tools.py) · [`tests/test_agent.py`](../../tests/test_agent.py) · [`tests/test_e6.py`](../../tests/test_e6.py) |
| Documentation | [MCP contracts & limits](../mcp-server.md) · [Week 9 agent](../week9/agent.md) · [Week 10 ingest & toxicity](../week10/mcp-agent.md) · [Week 11 dialect & meaning](../week11/mcp-agent.md) |

## Week 12 updates

- Added `--retrieval week11` (now the CLI default, matching the Week 11 selected RAG), `--adapter`, and `--repetition-penalty` flags to [`src/agent/run.py`](../../src/agent/run.py) so the agent CLI directly integrates both the Week 11 RAG selection and Fine-tuned SLM v1.
- Added the Experiment E6 evaluation script [`src/agent/evaluate_e6.py`](../../src/agent/evaluate_e6.py), unit tests [`tests/test_e6.py`](../../tests/test_e6.py), and Colab notebook [`notebooks/week12_e6_revision_loop.ipynb`](../../notebooks/week12_e6_revision_loop.ipynb) to compare the agent with (`max_revisions=3`) vs without (`max_revisions=0`) the revision loop on the `dev` split.

## Reproduce and verify

**Offline automated tests (no GPU, API key, or Qdrant server required):**

```sh
python -m pytest -q tests/test_syllable_counter.py tests/test_week8_tools.py tests/test_week10_tools.py tests/test_week11_tools.py tests/test_agent.py tests/test_e6.py
```

Verified on **2027-01-02**: **101 passed**.

**Stdio MCP dry-run smoke test:**

```sh
python -m src.agent.run "Scrie o poezie populară despre pâine." --dry-run --retrieval week11
```

**Run Experiment E6 on the `dev` split (Colab T4 or local CUDA GPU with Qdrant ingested):**

```sh
python -m src.rag.baseline ingest
python -m src.agent.evaluate_e6 --model qwen3-4b --repetition-penalty 1.1 --retrieval week11 --output eval/week12/e6
```
