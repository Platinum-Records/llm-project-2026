# Week 11 — MCP / Agent Lead

The Week 11 deliverable adds `dialect_lookup`, `meaning_check`, and dialect
grounding to the existing agent. All six architecture tools are now exposed,
plus the existing toxicity guardrail. No datasets, retrieval configuration,
training splits, or model weights were modified.

## Implementation

- `mcp_server/dialect_lookup.py`: exact normalized matching over the team's eight
  reviewed retrieval-only glossary entries, retaining provenance. Unknown terms
  remain unknown; corpus verses and retrieved model text are not definitions.
- `mcp_server/meaning_check.py`: offline lexical topic/required-concept coverage,
  including glossary synonyms, with explicit uncertainty. It is not a semantic
  judge and does not replace the Evaluation Lead's meaning-preservation scores.
- `src/agent/grounding.py` and `agent.py`: detect explicit definition claims in
  raw model output, call `dialect_lookup` through MCP, attach evidence IDs, feed
  unsupported claims and meaning drift into revision, and refuse final output
  when the selected draft still violates a safety check. Ingestion remains a
  separately requested write operation and is never executed by generation.
- CLI: UTF-8 output on Windows, so Romanian requests and traces work in pipes.

See [MCP contracts and limitations](../mcp-server.md) for arguments, evidence
eligibility, the supported claim grammar, and known linguistic limits.

## Reproduce

From the repository root, Python 3.12:

```powershell
python -m pip install "mcp>=2.2,<3" qdrant-client pytest
python -m pytest -q
python -m src.agent.run "Scrie o poezie populară despre pâine." --dry-run --retrieval dense --json eval/week11/agent_smoke.json --server-log eval/week11/mcp.log
```

The dry run exercises stdio MCP with a fixed model, not an actual SLM inference
experiment. Without an indexed Qdrant corpus, the existing retrieval fallback
writes without style context; glossary/meaning/grounding checks still run.
The existing `--model qwen3-4b-qlora` integration can use the Fine-tuning Lead's
adapter when it is available locally. No GPU or new training run is required
for these tools, and no new live-model quality claim is made here.

Tests cover normalization, unknown/unapproved evidence, provenance, topic drift,
regional synonyms, negation uncertainty, exact stdio discovery of all endpoints,
wrong/invented definitions, notes filtered out of verses, revision recovery,
missing evidence, and final refusal of unsupported claims. They use authored
examples, not the locked Golden test split.

Verified on 2026-12-10: full suite **139 passed, 2 skipped** (optional training
tests require `torch`/`trl`, which are not installed here). After adding approved
definition excerpts to revision feedback, all **41 agent/Week 11 tests** passed
again, including the stdio CLI dry run. These are deterministic integration
checks, not a fresh live-model evaluation.
