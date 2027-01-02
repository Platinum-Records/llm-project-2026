# Transylvanian Folk & Rap Dual-Mode Creative Agent

An agent that turns ordinary prompts into **Transylvanian folk poetry** or **regional rap**, combining a small language model (SLM), hybrid retrieval-augmented generation (RAG) over a curated regional corpus, and an MCP server with six text-analysis, retrieval, ingestion, and verification tools plus a toxicity guardrail.

**Team Platinum Records:** Taisia (Data) · Roxana (RAG) · Răzvan (Fine-tuning) · Denis (MCP / Agent) · Luiza (Evaluation & Documentation)

---

## Progress

| Week | Milestone | Status | Reports |
|---|---|---|---|
| 6 | Architecture and planning | ✅ Done | [Architecture](docs/architecture.md) · [RFC](docs/RFC.md) |
| 7 | Data preparation and initial infrastructure | ✅ Done | [Data](docs/week7/data-lead/README.md) · [RAG](docs/week7/rag-report.md) · [Fine-tuning](docs/week7/finetuning-lead.md) · [MCP](docs/mcp-server.md) |
| 8 | Baseline RAG and dataset finalisation | ✅ Done | [RAG](docs/week8/rag.md) · [Model comparison](docs/week8/finetuning-lead.md) · [Golden Dataset](data/eval/README.md) · [Evaluation criteria](docs/evaluation-criteria.md) |
| 9 | Progress check: agent loop with RAG and three tools | ✅ Done | [Progress report](docs/week9/progress-report.md) · [Data](docs/week9/data-lead.md) · [RAG / E3](docs/week9/rag.md) · [System A vs B](docs/week9/finetuning-lead.md) · [Agent](docs/week9/agent.md) |
| 10 | Fine-tuning and ingestion | ✅ Done | [Data Lead dataset and validation](docs/week10/data-lead.md) · [RAG retrieval experiment](docs/week10/rag.md) · [First QLoRA run (system C)](docs/week10/finetuning-lead.md) · [`ingest_dataset` and toxicity filter](docs/week10/mcp-agent.md) · [E4 evaluation](docs/week10/evaluation.md) |
| 11 | Full toolset and model comparison | ✅ Done | [Data Lead cleaned datasets](docs/week11/data-lead.md) · [RAG selection](docs/week11/rag.md) · [MCP tools and grounding](docs/week11/mcp-agent.md) · [QLoRA run 2 and fine-tuned SLM v1](docs/week11/finetuning-lead.md) · [E5 evaluation](docs/week11/evaluation.md) |
| 12 | GitHub progress review | ✅ Done | [Progress review & consolidated evaluation](docs/week12/progress-report.md) · [Data pipeline](docs/week12/data-lead.md) · [RAG implementation](docs/week12/rag.md) · [Fine-tuning & v1](docs/week12/finetuning-lead.md) · [MCP server, agent & E6](docs/week12/mcp-agent.md) |
| 13 | Final evaluation and improvements | Planned | |
| 14 | Final presentation | Planned | |

Tasks per role and week: **[docs/timeline.md](docs/timeline.md)**

---

## Repository Structure

```text
data/
  raw/                 source texts (folk transcriptions, rap drafts, dialect glossary)
  processed/           chunks.jsonl, the cleaned 109-chunk retrieval corpus
  eval/                Golden Dataset v1 (100 validated items: 70 dev / 30 locked test)
  finetune/            Week 10 (53 pairs) and Week 11 (62 pairs) instruction datasets
docs/                  RFC, architecture, timeline, evaluation criteria, MCP contracts
  week7/–week12/       weekly reports per role and progress reviews
eval/                  validators, human rating sheets, and experiment results (E1–E5)
mcp_server/            stdio MCP server exposing 6 tools + toxicity_check guardrail:
                       syllable_counter, rhyme_checker, retrieve_context,
                       ingest_dataset, dialect_lookup, meaning_check, toxicity_check
notebooks/             Colab notebooks (RAG, model comparison, agent demo, QLoRA, E5, E6)
src/
  ingestion/           corpus cleaning and normalization (clean.py)
  rag/                 Qdrant BGE-M3 dense, BM25+RRF hybrid (Week 11), E2/E3/W10/W11 evals
  finetune/            QLoRA training, model comparison, checkpoint selection, E5 evaluator
  agent/               mode router, MCP client loop, dialect grounding, CLI, E6 evaluator
tests/                 automated pytest suite (161 tests, runs offline without GPU/Qdrant)
sources.csv            source inventory with provenance and licensing
```

### Corpus & Licensing Note

100 of the 101 corpus texts are approved by the team for retrieval and training (80 folk, 20 rap); `rap-original-021` is for retrieval only, because it contains dialect terms tested by the Golden Dataset. The corpus also holds an 8-entry dialect glossary (`data/raw/dialect_glossary.jsonl`; 7 definitions from public-domain dictionaries, 1 written by the team), used for retrieval and `dialect_lookup` grounding only (never for training). Each record's approval is in its `final_approved` field. The corpus is for internal course use and not cleared for public deployment.

**Rap corpus limitation:** the rap texts are AI-generated drafts, reviewed and approved by the team, because there is not enough openly licensed Transylvanian rap. They show the target style but are not authentic regional rap; this limits how far rap results can be read as regional authenticity.

---

## Setup and Execution

### 1. Environment, Data Rebuild & Offline Verification

Python 3.12+, from the repository root:

```sh
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/ingestion/clean.py                                                   # rebuild data/processed/chunks.jsonl
python eval/validate_golden.py                                                  # validate Golden Dataset v1
python eval/validate_finetune.py                                                # validate Week 10 training pairs
python eval/validate_finetune.py --data data/finetune/week11_train.jsonl --no-repeated-lines
python -m pytest -q                                                             # run full offline test suite (161 tests)
```

### 2. RAG & Qdrant Retrieval

With Qdrant running locally on `http://localhost:6333` (see [Week 7 Windows setup](docs/week7/rag-setup.md) or [Week 12 RAG review](docs/week12/rag.md)):

```sh
python -m src.rag.baseline ingest
python -m src.rag.baseline search "dor și dragoste" --mode folk

# Re-run Week 11 hybrid selection sweep (uses in-memory Qdrant, no server needed):
python -m src.rag.evaluate_week11
```

To enable the selected Week 11 hybrid retriever (`pool=40`, RRF `k=1`, no cross-encoder) in MCP, set `RAG_METHOD=week11` (PowerShell: `$env:RAG_METHOD = "week11"`).

### 3. MCP Server & Agent CLI

```sh
# Start the standalone stdio MCP server (7 endpoints: 6 tools + toxicity_check)
python -m mcp_server.server

# Dry-run the full stdio MCP agent loop without a GPU or API key
python -m src.agent.run "Scrie o poezie populară despre pâine." --dry-run --retrieval week11

# Run with Gemini (requires GEMINI_API_KEY)
python -m src.agent.run "Scrie o strofă de rap despre Cluj." --model gemini --gemini-model gemini-3.5-flash-lite --retrieval week11

# Run with Qwen3-4B or Fine-tuned SLM v1 (requires CUDA GPU; place v1 adapter in models/qwen3-4b-qlora-v1/)
python -m src.agent.run "Scrie o poezie populară despre fântâna satului." --model qwen3-4b-qlora --repetition-penalty 1.1 --retrieval week11
```

### 4. Fine-tuning & Experiment Evaluation

- **QLoRA training (Colab T4):** [`notebooks/week10_qlora.ipynb`](notebooks/week10_qlora.ipynb) (Run 1 = **SLM v1**) and [`notebooks/week11_qlora.ipynb`](notebooks/week11_qlora.ipynb) (Run 2 & checkpoint selection). Adapter reference and SHA-256 verification: [`eval/week11/model_v1.json`](eval/week11/model_v1.json) and [Week 12 Fine-tuning review](docs/week12/finetuning-lead.md).
- **Experiment E5 (Systems A vs B vs C on locked `test` split):** [`notebooks/week11_e5_evaluation.ipynb`](notebooks/week11_e5_evaluation.ipynb). Recompute tables offline from committed outputs:
  ```sh
  python -m src.finetune.evaluate_e5 --analyze --input eval/week11/e5 --no-blind
  ```
- **Experiment E6 (Agent with vs without revision loop on `dev` split):** [`notebooks/week12_e6_revision_loop.ipynb`](notebooks/week12_e6_revision_loop.ipynb) or locally:
  ```sh
  python -m src.agent.evaluate_e6 --dry-run --limit 2 --output eval/week12/e6_smoke
  ```

---

## Documentation

- **Project:** [RFC](docs/RFC.md) · [Architecture](docs/architecture.md) · [Timeline](docs/timeline.md) · [Architecture presentation](docs/architecture-presentation.pdf)
- **Evaluation:** [Evaluation criteria](docs/evaluation-criteria.md) · [Golden Dataset](data/eval/README.md) · [Week 11 E5 Report](docs/week11/evaluation.md) · [Week 12 Progress Review](docs/week12/progress-report.md)
- **Components:** [MCP server](docs/mcp-server.md) · [Week 12 Data](docs/week12/data-lead.md) · [Week 12 RAG](docs/week12/rag.md) · [Week 12 Fine-tuning](docs/week12/finetuning-lead.md) · [Week 12 MCP / Agent](docs/week12/mcp-agent.md)
