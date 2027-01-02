# Week 12 — GitHub Progress Review & Consolidated Evaluation Report

**Owner:** Evaluation & Documentation Lead (Luiza)  
**Date:** 2027-01-02  
**Milestone:** Week 12 — GitHub Progress Review ([`docs/timeline.md`](../timeline.md#week-12--github-progress-review))

This report consolidates all components committed to GitHub across Weeks 6–12, verifies reproducibility from a clean checkout, and summarizes experiment results **E1–E6** ahead of Week 13 final improvements and human evaluation (E7).

---

## 1. GitHub Component Checklist (Week 12 Deliverable)

All major components required for the Week 12 GitHub progress review are committed, tested, and reproducible:

| Component | Owner | Status | Key Committed Files & Reports |
|---|---|---|---|
| **Data ingestion & cleaned corpus** | Taisia (Data Lead) | ✅ Committed & verified | [`src/ingestion/clean.py`](../../src/ingestion/clean.py), [`data/raw/`](../../data/raw/), [`data/processed/chunks.jsonl`](../../data/processed/chunks.jsonl) (109 chunks), [`data/finetune/`](../../data/finetune/) (53 W10 / 62 W11 pairs), [`sources.csv`](../../sources.csv), [Week 12 Data review](data-lead.md) |
| **RAG & Qdrant retrieval pipeline** | Roxana (RAG Lead) | ✅ Committed & verified | [`src/rag/baseline.py`](../../src/rag/baseline.py), [`src/rag/hybrid.py`](../../src/rag/hybrid.py) (`Week11Retriever`: BGE-M3 + BM25, pool 40, RRF `k = 1`), [`src/rag/evaluate_chunking.py`](../../src/rag/evaluate_chunking.py), [`src/rag/evaluate_e3.py`](../../src/rag/evaluate_e3.py), [`src/rag/evaluate_week10.py`](../../src/rag/evaluate_week10.py), [`src/rag/evaluate_week11.py`](../../src/rag/evaluate_week11.py), [Week 12 RAG review](rag.md) |
| **Six MCP tools + toxicity guardrail** | Denis (MCP / Agent Lead) | ✅ Committed & verified | [`mcp_server/server.py`](../../mcp_server/server.py) exposing `syllable_counter`, `rhyme_checker`, `retrieve_context`, `ingest_dataset`, `dialect_lookup`, `meaning_check`, and `toxicity_check`; contracts in [`docs/mcp-server.md`](../mcp-server.md) |
| **Agent loop, grounding & CLI** | Denis (MCP / Agent Lead) | ✅ Committed & verified | [`src/agent/agent.py`](../../src/agent/agent.py), [`src/agent/grounding.py`](../../src/agent/grounding.py), [`src/agent/run.py`](../../src/agent/run.py) (`--retrieval week11`, `--model`, `--adapter`, `--repetition-penalty`), [`src/agent/evaluate_e6.py`](../../src/agent/evaluate_e6.py), [Week 12 MCP/Agent review](mcp-agent.md) |
| **Fine-tuned SLM v1 & results v1** | Răzvan (Fine-tuning Lead) | ✅ Committed & verified | [`src/finetune/train_qlora.py`](../../src/finetune/train_qlora.py), [`src/finetune/compare_models.py`](../../src/finetune/compare_models.py), [`src/finetune/select_checkpoint.py`](../../src/finetune/select_checkpoint.py), [`eval/week11/model_v1.json`](../../eval/week11/model_v1.json) (SHA-256 reference to Drive weights), [Week 12 Fine-tuning review](finetuning-lead.md) |
| **Golden Dataset & Evaluation suite** | Luiza (Eval & Docs Lead) | ✅ Committed & verified | [`data/eval/golden_v1.jsonl`](../../data/eval/golden_v1.jsonl) (100 validated items: 70 dev / 30 locked test), [`eval/validate_golden.py`](../../eval/validate_golden.py), [`eval/validate_finetune.py`](../../eval/validate_finetune.py), [`src/finetune/evaluate_e5.py`](../../src/finetune/evaluate_e5.py), [`eval/human_ratings/`](../../eval/human_ratings/), [Week 11 E5 report](../week11/evaluation.md) |

---

## 2. Consolidated Evaluation Results (E1–E6)

| ID | Experiment | Split | Key Quantitative Result | Takeaway | Report & Data |
|---|---|---|---|---|---|
| **E1** | BGE-M3 vs multilingual-e5 embeddings | Initial set | Selected `BAAI/bge-m3` (pinned rev `5617a9f6…`) | Better Romanian folk/dialect recall; used for all subsequent RAG work | [Week 7 RAG](../week7/rag-report.md) · [`eval/week7/`](../../eval/week7/) |
| **E2** | Intact verse excerpts vs 16-word windows | `dev` (21) | Retrieval Recall@5: **45.8%** (excerpts) vs 43.8% (windows); dialect: 73.1% vs **83.3%** | Kept intact verse excerpts as corpus baseline; addressed dialect recall via hybrid search + glossary | [Week 8 RAG](../week8/rag.md) · [`eval/week8/e2_chunking.json`](../../eval/week8/e2_chunking.json) |
| **E3** | Mode filtering, hybrid search & re-ranking | `dev` (21, 66 chunks) | Overall Recall@5: dense **57.5%** → hybrid+filter **69.8%** → +rerank **78.6%** (MRR@10 0.905) | Mode filtering, `dialect_evidence` filtering, and BM25+BGE-M3 fusion deliver large gains | [Week 9 RAG](../week9/rag.md) · [`eval/week9/e3_retrieval.json`](../../eval/week9/e3_retrieval.json) |
| **W10–11 RAG** | Rhyme filter & 11-strategy parameter sweep | `dev` (28, 109 chunks) | Selected hybrid (`pool=40`, RRF `k=1`, no reranker): Recall@5 **68.04%**, MRR@10 **0.7063** (vs dense 64.86%) | Best Recall@5 with highest tie-break MRR@10 and no cross-encoder latency | [Week 10](../week10/rag.md) · [Week 11](../week11/rag.md) · [`eval/week11/rag_retrieval.json`](../../eval/week11/rag_retrieval.json) |
| **E4** | First QLoRA run (C) vs base SLM (B) | `dev` (56) | Folk syllable acc.: **46–55%** (C) vs 6–17% (B, `p ≤ 0.003`); repeated lines: **52–71%** (C) vs 0–10% (B) | Adapter learned folk meter but introduced repetition; Run 2 + `repetition_penalty=1.1` tested in Week 11 (Run 1 selected as **v1**) | [Week 10 E4](../week10/evaluation.md) · [Week 11 FT](../week11/finetuning-lead.md) |
| **E5** | Commercial (A) vs untuned SLM (B) vs tuned SLM v1 (C) | **Locked `test` (30)** | Overall score: **A = 0.688**, **B = 0.373**, **C = 0.275** (`rp=1.1` for B/C). Rhyme: A **75%**, B/C **0%**. Folk syll.: A 81–89%, **C 42–50%**, B 17–22%. Rap syll.: A 81–84%, B 67–69%, C 0–26% (`p=0.0039`). RAG Recall@5: **0.7222** (vs dense 0.5556); dialect grounding **83%**. Toxicity: **0%** | System A leads strongly on structure; C improves folk meter (+25–28 pp over B) but regresses on rap meter; Week 11 hybrid RAG generalizes cleanly to `test` and enables all 3 systems to answer glossary-backed dialect Q&A accurately | [Week 11 E5](../week11/evaluation.md) · [`eval/week11/e5/`](../../eval/week11/e5/) |
| **E6** | Agent with (`max_revisions=3`) vs without (`max_revisions=0`) revision loop | `dev` (42 generation) | Harness, unit tests, and Colab notebook committed; live GPU run pending execution via [`notebooks/week12_e6_revision_loop.ipynb`](../../notebooks/week12_e6_revision_loop.ipynb) | Ready to measure whether MCP feedback closes the 0% single-pass rhyme/structural gap of 4B SLMs | [`src/agent/evaluate_e6.py`](../../src/agent/evaluate_e6.py) · [Week 12 MCP/Agent](mcp-agent.md) |

---

## 3. Live Repository Verification (2027-01-02)

Executed on a clean checkout of `main` (`93a60ad`) without GPU, API keys, or a running Qdrant server:

| Check | Command | Result |
|---|---|---|
| Golden Dataset validator | `python eval/validate_golden.py` | **OK** — 100 validated records (70 dev, 30 locked test) |
| Week 10 fine-tune validator | `python eval/validate_finetune.py` | **OK** — 53 pairs, 0 errors, 0 Golden leakage |
| Week 11 fine-tune validator | `python eval/validate_finetune.py --data data/finetune/week11_train.jsonl --no-repeated-lines` | **OK** — 62 pairs, 0 errors, 0 repeated lines |
| Full automated test suite | `python -m pytest -q` | **161 passed**, 0 failed |
| Stdio MCP agent smoke test | `python -m src.agent.run "Scrie o poezie populară despre pâine." --dry-run --retrieval week11` | **OK** — discovered all 7 MCP endpoints and executed full check/revise loop |

---

## 4. Priorities for Week 13 (Final Evaluation & Improvements)

1. **Run Experiment E6 on Colab T4** ([`notebooks/week12_e6_revision_loop.ipynb`](../../notebooks/week12_e6_revision_loop.ipynb)) to measure how much the MCP check-and-revise loop improves 4B SLM rhyme and structural pass rates on `dev`.
2. **Conduct Experiment E7 (native-speaker human evaluation):** two native Transylvanian speakers rate the 54 shuffled test verses in [`eval/human_ratings/e7_generation_blind.csv`](../../eval/human_ratings/e7_generation_blind.csv) on dialect authenticity, meaning preservation, and overall quality (1–5 scale, inter-rater agreement within ±1 point).
3. **Complete blind dialect Q&A ratings** in [`eval/human_ratings/e5_dialect_blind.csv`](../../eval/human_ratings/e5_dialect_blind.csv) (36 test answers) and [`eval/human_ratings/e4_dialect_blind.csv`](../../eval/human_ratings/e4_dialect_blind.csv) (Luiza & Taisia).
4. **Targeted improvements based on E5 findings:**
   - **Data + MCP:** expand [`data/raw/dialect_glossary.jsonl`](../../data/raw/dialect_glossary.jsonl) to cover verse-only terms (*nime*, *chică*, *cioareci*) so 4B SLMs + `dialect_lookup` stop hallucinating ungrounded definitions.
   - **Fine-tuning:** address the rap-meter regression in `v1` (e.g., separate folk/rap adapters or meter-balanced rap pairs, keeping `repetition_penalty=1.1`).
5. **Code freeze & Week 14 presentation preparation.**
