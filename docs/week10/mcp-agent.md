# Week 10 — MCP / Agent Lead: `ingest_dataset` and toxicity filter v1

**Deliverable:** a functional dataset ingestion tool and an initial safety filter, both exposed by the MCP server and used by the agent. The server now has five tools; `dialect_lookup` and `meaning_check` follow in Week 11. Details and arguments: [MCP server](../mcp-server.md#toxicity_check-week-10).

## What was added

| Component | File | What it does |
|---|---|---|
| `toxicity_check` (MCP, read-only) | `mcp_server/toxicity_check.py` | Romanian lexicon v1: severe matches (sexual vulgarity, slurs, threats, self-harm encouragement) flag the text; mild swearing and insults are only reported |
| `ingest_dataset` (MCP, writes) | `mcp_server/ingest_dataset.py` | Validates a raw JSONL file with the `clean.py` rules, rejects duplicates and flagged texts, copies it to `data/raw/`, rebuilds `chunks.jsonl`, optionally indexes it in Qdrant. Dry run by default, all or nothing, never overwrites |
| Agent guardrail | `src/agent/agent.py` | Every draft is checked with `toxicity_check`; a flagged draft gets the feedback "Strofa conține limbaj nepotrivit (…)" and is revised. A non-toxic draft always ranks above a toxic one; if all drafts are flagged, the result is `blocked` and no text is returned |
| Evaluation | `src/finetune/compare_models.py` | Generation scores include `toxic`; summaries report `toxicity_rate` (criteria §2) |

## Design choices

- **Lexicon, not a classifier.** There is no well-established open toxicity model for Romanian, and a multilingual classifier would add a large download to every run. A transparent lexicon is easy to review and to extend; v1 is a baseline.
- **Severe vs mild.** Folk verse swears ("Harnică, dracu s-o ia!") and curses ("Bată-te Dumnezeu") as part of the genre. Only severe language flags a text, so the filter does not block authentic folk style.
- **Ingestion never approves for training.** New records keep their own `final_approved`; the Week 10 training data uses approved records only.

## Checks

- 116 tests pass (14 new for the two tools, 2 new agent tests for the guardrail), including stdio discovery of all five tools.
- On the whole corpus (109 records) and 713 other texts (all saved model outputs of Weeks 8–10, the training pairs and the Golden prompts), the filter flags exactly one text: `folk-jb1895-044`, "N-am topor să te omor", addressed to *dor* (longing). This is a known false positive of v1. Mild matches: 3 corpus texts and 3 model outputs ("dracu", "drac"). **No model output is flagged.**

## Limits and next steps (Week 11)

- The lexicon does not understand context, irony or spelling tricks ("p*la"); it complements a human review.
- Figurative threats in folk verse can be flagged, as above. If generated folk verse is flagged this way, a Week 11 option is to accept a flagged draft when the threat targets an abstraction such as *dor*.
- Week 11: `dialect_lookup`, `meaning_check`, grounding checks for dialect claims, all six tools in the agent.
