# Week 9 — MCP / Agent Lead: Agent Loop with RAG and Three MCP Tools

**Task (timeline, Week 9):** integrate the three functional tools into the agent loop; implement basic generation, checking and revision. **Team deliverable:** progress-check demonstration of the agent loop with RAG and three tools.
**Date:** 2026-12-01. **Prepared by:** Evaluation & Documentation Lead (Luiza), on behalf of the MCP / Agent Lead.

## How the agent works

```mermaid
flowchart TD
    A["Request (Romanian)"] --> B{"Mode router"}
    B -- "unclear" --> Q["Ask: folk or rap?"]
    B -- "folk / rap" --> C["MCP server (stdio): discover tools"]
    C --> D["retrieve_context: 3 excerpts (hybrid + filter + re-ranking)"]
    D --> E["SLM writes a draft (Qwen3-4B)"]
    E --> F["syllable_counter + rhyme_checker"]
    F --> G{"All checks pass?"}
    G -- "yes" --> H["Return the verse"]
    G -- "no, fewer than 3 revisions" --> R["Feedback per line, e.g. 'Versul 2 are 11 silabe; trebuie 7–8'"] --> E
    G -- "no, 3 revisions done" --> K["Return the best draft"]
```

| Step | Implementation |
|---|---|
| Mode router | Keyword rules (`rap`, `hip-hop`, `freestyle`, `beat` → rap; `populară`, `doină`, `strigătură`, `baladă`, `colind`, `cântec de leagăn` → folk). Unclear or mixed requests get a question; `--mode` overrides. Routes all 60 Golden Dataset generation prompts correctly. |
| Tools | The agent starts `python -m mcp_server.server` over stdio, lists the tools and calls `retrieve_context`, `syllable_counter` and `rhyme_checker` through MCP. |
| Retrieval | `retrieve_context` with `RAG_METHOD=hybrid`: the E3 best setup (`src/rag/hybrid.py`). If retrieval fails, the agent writes without context and records the error. |
| Draft | Same prompt format as the model comparison (`build_message` in `src/finetune/compare_models.py`): instruction, excerpts, request, and the constraints (4 lines; folk 7–8 / rap 12–16 syllables; AABB; minimum regional words). |
| Checks | Line count, syllables per line (`syllable_counter`), rhyme scheme (`rhyme_checker`). Notes and preambles are removed before checking. |
| Revision | Failed checks become Romanian feedback naming the lines (e.g. *Versurile 3 și 4 trebuie să rimeze (acum se termină în „sat” și „deal”).*), sent with the previous draft. At most 3 revisions; the best draft is kept (line count, then rhyme, then syllable accuracy). |
| Language model | `--model qwen3-4b` (default, the project's SLM), `gemma3-4b`, or `gemini` (commercial baseline, backup only). The fine-tuned model replaces Qwen in Week 10–11. |
| Trace | Every step (mode, retrieved IDs, each draft with its checks and feedback, result) is printed and can be saved with `--json` (written after each request). The MCP server's own log goes to a file (`--server-log`, default `mcp_server.log`), so it does not mix with the agent's output. `--no-ask` skips the interactive question for unclear requests. |

Code: `src/agent/agent.py` (loop), `src/agent/run.py` (command line), `src/rag/hybrid.py` (retrieval), notebook `notebooks/week9_agent_demo.ipynb`. Tests: `tests/test_agent.py` (router, revision loop through the real MCP server, clarification, missing retrieval, command line over stdio) and `tests/test_hybrid.py`.

Also fixed this week: `rhyme_checker` failed on lines ending in a clitic such as *auzindu-l* (found in the Week 9 data review); it now reads all 66 corpus texts.

## How to run

**Demo with the project's SLM (Colab, T4 GPU):** open `notebooks/week9_agent_demo.ipynb` and run the cells. It starts Qdrant, loads the corpus and runs the agent on two clear requests and one unclear request.

**Laptop** (Qdrant in Docker, corpus ingested):

```powershell
python -m src.agent.run "Scrie o poezie populară despre mândra care coase o ie la fereastră." --json agent_trace.json
```

Without a GPU, use `--model gemini` (commercial baseline, needs `GEMINI_API_KEY`) or `--dry-run` (fixed stand-in model, to test the loop and tools only).

## Demo results

*Pending the Colab run of `notebooks/week9_agent_demo.ipynb`.* Record here, per request: the mode, the retrieved IDs, the number of drafts, whether the checks passed, and the final verse.

## Limitations and next steps

- The untuned SLM writes weak verses (Week 8: no draft passed all checks), so the loop often ends with its best attempt rather than a passing verse. Fine-tuning (Week 10) and the loop together are expected to raise the pass rate; E6 (Week 12) measures the loop's effect.
- `rhyme_checker` is strict: folk poetry often rhymes approximately, which it counts as no rhyme.
- Not yet checked: regional vocabulary and dialect claims (`dialect_lookup`, Week 11), meaning preservation (`meaning_check`, Week 11), toxicity (Week 10). The mode router is keyword based; refusing unsafe requests is planned with the toxicity filter.
