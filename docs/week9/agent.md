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

Run on 2026-12-01 on Google Colab (Tesla T4), with the untuned SLM `Qwen/Qwen3-4B-Instruct-2507`, hybrid retrieval, at most 3 revisions. Traces: `eval/week9/agent_demo/agent_demo.json` and `agent_demo_mode.json`.

| Request | Mode | Context (top 3) | Drafts | Result | Syllables per line: first draft → kept draft |
|---|---|---|---:|---|---|
| Scrie o poezie populară despre mândra care coase o ie la fereastră. | folk (detected) | folk-jb1895-035, folk-jb1895-026, folk-jb1895-041 | 4 | best_effort, kept round 1 | [10, 9, 8, 8] → [10, 8, 8, 8] |
| Scrie o strofă de rap despre o seară de vineri în centrul Clujului. | rap (detected) | rap-original-001, rap-original-019, rap-original-016 | 4 | best_effort, kept round 0 | [10, 14, 9, 13] → [10, 14, 9, 13] |
| Scrie ceva frumos despre toamnă. | unclear → question asked | – | 0 | needs_mode (*Vrei o poezie populară (folk) sau o strofă de rap? Alege folk sau rap.*) | – |
| Scrie ceva frumos despre toamnă. (`--mode folk`) | folk (given) | folk-jb1895-006, folk-jb1895-035, folk-jb1895-045 | 4 | best_effort, kept round 1 | [11, 9, 12, 12] → [8, 9, 12, 12] |

Final verses (the best draft of each run):

**Scrie o poezie populară despre mândra care coase o ie la fereastră.**

```text
Mândra coase ie la fereastră,
Cu mătase și cingători,
Că nu-i nime, câtu-i lumea,
Ca flori pe câmpu de iarnă!
```

Remaining problems: Versul 1 are 10 silabe; trebuie 7–8 · Versurile 1 și 2 trebuie să rimeze (acum se termină în „fereastră” și „cingători”) · Versurile 3 și 4 trebuie să rimeze (acum se termină în „lumea” și „iarnă”).

**Scrie o strofă de rap despre o seară de vineri în centrul Clujului.**

```text
Seara de vineri pe strada udă,
Ploaia cade ca o mărturie de dragoste,
Păstrăm tăcerea în hanorac,
Călătorii se întorc cu râs și cu grijă.
```

Remaining problems: Versul 1 are 10 silabe; trebuie 12–16 · Versul 3 are 9 silabe; trebuie 12–16 · Versurile 1 și 2 trebuie să rimeze (acum se termină în „udă” și „dragoste”) · Versurile 3 și 4 trebuie să rimeze (acum se termină în „hanorac” și „grijă”).

**Scrie ceva frumos despre toamnă. (`--mode folk`)**

```text
Toamna vine cu fum de câmp,
Pădurea zice: „Ia-i pălăria!”
Fragă se desface, vântul zice: „Păsări!”,
Câmpul e gol, dar în suflet e plin de dor!
```

Remaining problems: Versul 2 are 9 silabe; trebuie 7–8 · Versul 3 are 12 silabe; trebuie 7–8 · Versul 4 are 12 silabe; trebuie 7–8 · Versurile 1 și 2 trebuie să rimeze (acum se termină în „câmp” și „pălăria”) · Versurile 3 și 4 trebuie să rimeze (acum se termină în „păsări” și „dor”).

**What the demo shows**

1. **The full loop works with the project's SLM:** mode routing, tool discovery over MCP, retrieval, drafting, checking with `syllable_counter` and `rhyme_checker`, feedback and revision, and keeping the best draft.
2. **The mode router** detected folk and rap correctly and asked a question for the unclear request instead of guessing; `--mode folk` answers it.
3. **Retrieval fits the requests:** the *ie* / *mândra* request got the matching folk songs (folk-jb1895-035, -026), the Cluj request got rap drafts set in Cluj (rap-original-001).
4. **The feedback reaches the model, but the untuned SLM fixes little.** It shortened some lines (folk line 2: 9 → 8 syllables; autumn line 1: 11 → 8) and borrowed a word from the retrieved folk text (*tătăișă*, folk-jb1895-026), but it never fixed a rhyme, and no request passed all checks.
5. **Revisions stall:** with greedy decoding, the same feedback produces the same draft, so later rounds often repeat the previous one exactly (rap rounds 1–3, autumn rounds 1–3).

**Next steps for the agent**

- Stop the loop as soon as a revision repeats the previous draft, and vary the revision (for example sampling, or feedback that suggests rhyme words), so that the three rounds are used.
- Measure the loop on the dev split once the fine-tuned model is available (E6, Week 12).

**Running notes.** The standard Qdrant Linux build needs a newer system library than Colab has; the notebook uses the static "musl" build. Qdrant was stopped once while the models were loading; the notebook checks it before running the agent, and it can be restarted without loading the corpus again. The MCP server's log is written to a file so that it does not freeze the notebook output.

## Limitations and next steps

- The untuned SLM writes weak verses (Week 8: no draft passed all checks), so the loop often ends with its best attempt rather than a passing verse. Fine-tuning (Week 10) and the loop together are expected to raise the pass rate; E6 (Week 12) measures the loop's effect.
- `rhyme_checker` is strict: folk poetry often rhymes approximately, which it counts as no rhyme.
- Not yet checked: regional vocabulary and dialect claims (`dialect_lookup`, Week 11), meaning preservation (`meaning_check`, Week 11), toxicity (Week 10). The mode router is keyword based; refusing unsafe requests is planned with the toxicity filter.

## Update 2026-12-02

- **Approximate rhyme accepted.** `check_draft` uses `approximate_match` from `rhyme_checker`; only line pairs with no rhyme at all get feedback.
- **Rhyme hints.** The feedback now suggests an ending, e.g. "versul 4 se poate termina cu un cuvânt în „-eal”, ca „deal”".
- **Stalled revisions.** If a revision repeats an earlier draft, the next one is sampled (varied) instead of greedy; if that repeats too, the agent stops early (`stopped_early`, trace step `stop`) and returns the best draft.

## Update 2026-12-08 (Week 10)

- **Toxicity guardrail.** Every draft is checked with `toxicity_check` (MCP, lexicon v1). A flagged draft gets the feedback "Strofa conține limbaj nepotrivit (…)" and is revised; a non-toxic draft always ranks above a toxic one, and if every draft is flagged the result is `blocked` with no text. Details: [Week 10 MCP / Agent](../week10/mcp-agent.md).
