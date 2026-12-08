# Week 9 — Progress Report and Evaluation Summary

**Team:** Platinum Records · **Date:** 2026-12-01 · **Prepared by:** Luiza Mocan (Evaluation & Documentation Lead)
**Milestone (timeline, Week 9):** demonstrate the first working agent loop with RAG and three MCP tools.

## 1. Summary

- **The Week 9 milestone is met.** The agent runs end to end with the project's SLM (Qwen3-4B-Instruct-2507, untuned): mode router → MCP tool discovery → retrieval → draft → syllable and rhyme checks → feedback → up to three revisions ([agent report](agent.md)).
- **Retrieval improved substantially.** The best E3 configuration (hybrid + filter + re-ranking) raises Recall@5 on the retrieval queries from 45.8% to 68.1% and on dialect questions from 73.2% to 92.6% ([E3](rag.md)).
- **The model is now the bottleneck.** The untuned SLMs answer 2–4.5 of 14 dialect questions correctly, against 14 / 14 for the commercial baseline, and no SLM verse passes all structural checks, before or after the agent's revisions ([A vs B](finetuning-lead.md)).
- **Critical for Week 10:** no corpus record is yet approved for training (66 of 66 provisional), and fine-tuning needs approved instruction pairs. *Update 2026-12-02: resolved for the corpus: 65 of 66 corpus records approved by the team for retrieval and training on 2026-12-02 (45 folk, 20 rap); `rap-original-021` is retrieval only. The instruction pairs remain to be built.*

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

All results use the **dev split** of `data/eval/golden_v1.jsonl` (100 items: 70 dev, 30 locked test; 99 validated at the time of this report; g-021 was validated on 2026-12-02). The test split has not been used.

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

| System | Folk syllable accuracy | Rap syllable accuracy | Rhyme match (folk / rap) | Exact rhyme (folk / rap) | Structural pass (folk / rap) | Dialect answers correct* |
|---|---:|---:|---:|---:|---:|---:|
| A: Gemini 3.5 Flash-Lite, with context | 88% | 85% | 62% / 86% | 29% / 57% | 5% / 19% | 14 / 14 |
| A: Gemini 3.5 Flash-Lite, no context | 77% | 77% | 48% / 57% | 24% / 38% | 0% / 24% | 14 / 14 |
| B: Qwen3-4B, with context | 17% | 64% | 5% / 0% | 0% / 0% | 0% / 0% | 3 / 14 |
| B: Qwen3-4B, no context | 6% | 60% | 0% / 5% | 0% / 5% | 0% / 0% | 2 / 14 |
| B: Gemma 3 4B, with context | 22% | 76% | 19% / 10% | 5% / 0% | 0% / 0% | 4 / 14 |
| B: Gemma 3 4B, no context | 13% | 63% | 14% / 19% | 0% / 5% | 0% / 0% | 4.5 / 14 |

*Rescored on 2026-12-02 from the saved outputs: approximate rhyme now counts as rhyme (team decision, criteria §2); **Exact rhyme** gives the previous rhyme numbers.*

*Rescored on 2026-12-08: a line paired with an identical line no longer counts as rhyme (criteria §2). Only B (Qwen3-4B) without context, folk changes (rhyme and exact rhyme 5% → 0%).*

21 folk and 21 rap generation items, 14 dialect items, identical prompts and retrieved context for all systems. *AI-assisted preliminary reading, not a human evaluation; blind native-speaker ratings follow with E4 (Week 10).

### 4.3 Agent loop (demo)

Four runs with Qwen3-4B: three requests routed correctly (two detected, one given), one unclear request answered with a question. Retrieval returned matching excerpts. The model shortened some lines after feedback (e.g. 11 → 8 syllables) but fixed no rhyme; no run passed all checks, and later revisions often repeated the previous draft.

### 4.4 What the numbers say

1. Retrieval is no longer the main weakness: with re-ranking, the right excerpt is usually in the top 5.
2. The gap between A and B is dialect knowledge and form: the 4B models invent meanings and ignore meter. This is the target of fine-tuning (system C).
3. Rhyme is hard even for the commercial model (folk 48%–62% counting approximate rhyme, 24%–29% exact), so the revision loop and better rhyme feedback remain necessary after fine-tuning. *Since 2026-12-02 approximate rhyme counts, as is usual in folk poetry and rap; exact rhyme is reported separately.*

## 5. Risks and open issues

| Issue | Impact | Owner | Action |
|---|---|---|---|
| No record approved for training (folk digitization rights unconfirmed; rap drafts not reviewed). *Resolved 2026-12-02: 65 of 66 corpus records approved by the team for retrieval and training on 2026-12-02 (45 folk, 20 rap); `rap-original-021` is retrieval only.* | Blocked Week 10 fine-tuning | Data | Clarify BCU Cluj reuse terms; team review of the rap drafts; approve the instruction pairs |
| Instruction pairs for fine-tuning do not exist yet | Blocks Week 10 | Data + Fine-tuning | Build from approved records only; check against the Golden Dataset for leakage |
| Folk corpus is 71% love songs; golden folk prompts ask for work, seasons and customs. *Resolved 2026-12-03: 35 non-love fragments added and approved (`folk-jb1895-046` – `080`: soldier songs, homesickness, orphan songs, dance shouts, work and seasons); love songs now 32 of 80 (40%). The team stopped at 35 (target was 40); retrieval labels updated, g-002 now scored.* | Weak context for folk generation | Data | Add Jarník & Bârseanu sections outside love songs; Pop-Reteganul as second source |
| No dialect glossary; 8 of 20 validated terms are not in the corpus. *Resolved 2026-12-02: 8 glossary entries added (7 from public-domain dictionaries, 1 written by the team), retrieval only; g-005 – g-012 now have expected chunks.* | Dialect answers cannot be grounded | Data | Independent, licensed source only (golden answers must not enter the corpus) |
| Dialect correctness is an AI-assisted preliminary reading | Weak evidence for A vs B | Evaluation | Luiza and Taisia rate base and fine-tuned answers together, blind, in E4 (Week 10); system A and Gemma answers before E5 |
| `rhyme_checker` rejects approximate folk rhyme. *Resolved 2026-12-02: the checker reports approximate rhyme, which counts for folk and rap; results rescored.* | Underestimated folk quality | MCP + Evaluation | — |
| Agent revisions repeat the previous draft. *Resolved 2026-12-02: a repeated draft triggers a varied revision, a second repeat stops early; feedback suggests rhyme endings.* | Wasted revision rounds | MCP / Agent | — |
| Rap corpus is AI-generated (team-reviewed), not authentic regional rap | Rap results show the target style, not real regional usage | Data + Evaluation | For now we use the AI-generated drafts because of lack of data; state this limitation in all reports |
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
