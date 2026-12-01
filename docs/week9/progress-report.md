# Week 9 — Progress Report and Evaluation Summary

**Team:** Platinum Records · **Date:** 2026-12-01 · **Prepared by:** Luiza Mocan (Evaluation & Documentation Lead)
**Milestone (timeline, Week 9):** demonstrate the first working agent loop with RAG and three MCP tools.

## 1. Summary

- **The Week 9 milestone is met.** The agent runs end to end with the project's SLM (Qwen3-4B-Instruct-2507, untuned): mode router → MCP tool discovery → retrieval → draft → syllable and rhyme checks → feedback → up to three revisions ([agent report](agent.md)).
- **Retrieval improved substantially.** The best E3 configuration (hybrid + filter + re-ranking) raises Recall@5 on the retrieval queries from 45.8% to 68.1% and on dialect questions from 73.2% to 92.6% ([E3](rag.md)).
- **The model is now the bottleneck.** The untuned SLMs answer 2–4.5 of 14 dialect questions correctly, against 14 / 14 for the commercial baseline, and no SLM verse passes all structural checks, before or after the agent's revisions ([A vs B](finetuning-lead.md)).
- **Critical for Week 10:** no corpus record is yet approved for training (66 of 66 provisional), and fine-tuning needs approved instruction pairs.

## 2. Progress by week

| Week | Milestone | Status | Main deliverables |
|---|---|---|---|
| 6 | Architecture and planning | ✅ | [RFC](../RFC.md), [architecture](../architecture.md), [timeline](../timeline.md) |
| 7 | Data preparation and initial infrastructure | ✅ | 60-record corpus, Qdrant + BGE-M3, E1, `syllable_counter`, Golden Dataset draft (30) |
| 8 | Baseline RAG and dataset finalisation | ✅ | Baseline retrieval, E2, `rhyme_checker` + `retrieve_context`, Golden Dataset v1 (100, frozen), model comparison (system B) |
| 9 | Progress check: agent loop with RAG and three tools | ✅ | Corpus review, E3, commercial baseline (system A), agent loop + demo, this report |
| 10 | Fine-tuning and ingestion | ▶ next | Instruction pairs, first QLoRA run, `ingest_dataset`, toxicity filter v1 |

## 3. Week 9 by role

| Role | Delivered | Report |
|---|---|---|
| Data (Taisia) | Quality review of the 66 records: spelling modernization fixed, uniform 33-field schema, `theme_group` and `dialect_evidence` added, coverage documented | [data-lead.md](data-lead.md) |
| RAG (Roxana) | E3: mode filtering, BM25 hybrid search and cross-encoder re-ranking compared on 21 dev queries; best setup available to the agent | [rag.md](rag.md) |
| Fine-tuning (Răzvan) | System A (Gemini 3.5 Flash-Lite) run on the same 56 dev prompts and contexts as system B; A vs B comparison | [finetuning-lead.md](finetuning-lead.md) |
| MCP / Agent (Denis) | Agent loop over MCP with hybrid retrieval and check-and-revise; `rhyme_checker` clitic fix; Colab demo with Qwen3-4B | [agent.md](agent.md) |
| Evaluation & Documentation (Luiza) | This report, demo plan (§6), golden labels validated (99 / 100), evaluation criteria approved | this file |

## 4. Evaluation summary

All results use the **dev split** of `data/eval/golden_v1.jsonl` (100 items: 70 dev, 30 locked test; 99 validated, g-021 waits for its reference chunk to be approved). The test split has not been used.

### 4.1 Retrieval

| Experiment | Setup | Retrieval queries: Recall@5 | Dialect questions: Recall@5 |
|---|---|---:|---:|
| E2 (Week 8) | Dense BGE-M3, existing excerpts | 45.8% | 73.1% |
| E2 (Week 8) | Dense BGE-M3, 16-word windows | 43.8% | 83.3% |
| E3 (Week 9) | Dense + mode / evidence filter | 56.2% | 75.0% |
| E3 (Week 9) | Hybrid (dense + BM25) + filter | 56.2% | 88.0% |
| **E3 (Week 9)** | **Hybrid + filter + re-ranking** | **68.1%** | **92.6%** |

12 retrieval and 9 dialect queries; one query moves Recall@5 by about 8 and 11 points. Queries about form (rhyme scheme, dialogue) still fail; `rhyme_scheme` metadata could serve them as a filter.

### 4.2 Generation and dialect answers (systems A and B)

| System | Folk syllable accuracy | Rap syllable accuracy | Rhyme match (folk / rap) | Structural pass (folk / rap) | Dialect answers correct* |
|---|---:|---:|---:|---:|---:|
| A: Gemini 3.5 Flash-Lite, with context | 88% | 85% | 29% / 57% | 0% / 10% | 14 / 14 |
| A: Gemini 3.5 Flash-Lite, no context | 77% | 77% | 24% / 38% | 0% / 19% | 14 / 14 |
| B: Qwen3-4B, with context | 17% | 64% | 0% / 0% | 0% / 0% | 3 / 14 |
| B: Qwen3-4B, no context | 6% | 60% | 5% / 5% | 0% / 0% | 2 / 14 |
| B: Gemma 3 4B, with context | 22% | 76% | 5% / 0% | 0% / 0% | 4 / 14 |
| B: Gemma 3 4B, no context | 13% | 63% | 0% / 5% | 0% / 0% | 4.5 / 14 |

21 folk and 21 rap generation items, 14 dialect items, identical prompts and retrieved context for all systems. *Preliminary single-reviewer reading; confirmation by two native speakers is pending.

### 4.3 Agent loop (demo)

Four runs with Qwen3-4B: three requests routed correctly (two detected, one given), one unclear request answered with a question. Retrieval returned matching excerpts. The model shortened some lines after feedback (e.g. 11 → 8 syllables) but fixed no rhyme; no run passed all checks, and later revisions often repeated the previous draft.

### 4.4 What the numbers say

1. Retrieval is no longer the main weakness: with re-ranking, the right excerpt is usually in the top 5.
2. The gap between A and B is dialect knowledge and form: the 4B models invent meanings and ignore meter. This is the target of fine-tuning (system C).
3. Rhyme is hard even for the commercial model (folk 24–29%), so the revision loop and better rhyme feedback remain necessary after fine-tuning. Part of the gap is the checker: folk poetry rhymes approximately, which `rhyme_checker` counts as no rhyme.

## 5. Risks and open issues

| Issue | Impact | Owner | Action |
|---|---|---|---|
| No record approved for training (folk digitization rights unconfirmed; rap drafts not reviewed) | **Blocks Week 10 fine-tuning** | Data | Clarify BCU Cluj reuse terms; team review of the rap drafts; approve the instruction pairs |
| Instruction pairs for fine-tuning do not exist yet | Blocks Week 10 | Data + Fine-tuning | Build from approved records only; check against the Golden Dataset for leakage |
| Folk corpus is 71% love songs; golden folk prompts ask for work, seasons and customs | Weak context for folk generation | Data | Add Jarník & Bârseanu sections outside love songs; Pop-Reteganul as second source |
| No dialect glossary; 8 of 20 validated terms are not in the corpus | Dialect answers cannot be grounded | Data | Independent, licensed source only (golden answers must not enter the corpus) |
| Dialect correctness is a single preliminary reading | Weak evidence for A vs B | Evaluation | Two native speakers confirm the 84 answers before E4 |
| `rhyme_checker` rejects approximate folk rhyme | Underestimates folk quality; revision feedback too strict | MCP + Evaluation | Report approximate rhyme separately; decide the folk scoring rule in the criteria |
| Agent revisions repeat the previous draft | Wasted revision rounds | MCP / Agent | Stop on repeated drafts; vary revisions (sampling, rhyme-word hints) |
| Gemini free tier may use requests for training | Test-split contamination | Fine-tuning | Run E5 on the test split only through a paid tier |
| Colab GPU availability and memory (Qdrant was stopped once while models loaded) | Demo and experiments can fail | All | Prepare the demo runtime in advance; keep saved traces as backup |


## 6. Next: Week 10

| Role | Task (timeline) | Depends on |
|---|---|---|
| Data | Prepare and validate instruction pairs; check source permissions; remove duplicates | Approval decisions (§5) |
| RAG | Improve retrieval from the Week 9 results; document the hybrid search | — |
| Fine-tuning | QLoRA, 4-bit, r = 16: first training run on the instruction pairs | Approved instruction pairs |
| MCP / Agent | `ingest_dataset` tool; toxicity filter v1 | — |
| Evaluation | Evaluate the first fine-tuned model on the dev split against the base model (E4) | First checkpoint |
