# Transylvanian Folk & Rap Dual-Mode Creative Agent

An agent that turns ordinary prompts into **Transylvanian folk poetry** or **regional rap**, combining a small language model (SLM), retrieval-augmented generation (RAG) over a curated regional corpus, and an MCP server with text-analysis tools (syllables, rhyme, retrieval).

**Team Platinum Records:** Taisia (Data) · Roxana (RAG) · Răzvan (Fine-tuning) · Denis (MCP / Agent) · Luiza (Evaluation & Documentation)

## Progress

| Week | Milestone | Status | Reports |
|---|---|---|---|
| 6 | Architecture and planning | ✅ Done | [Architecture](docs/architecture.md) · [RFC](docs/RFC.md) |
| 7 | Data preparation and initial infrastructure | ✅ Done | [Data](docs/week7/data-lead/README.md) · [RAG](docs/week7/rag-report.md) · [Fine-tuning](docs/week7/finetuning-lead.md) · [MCP](docs/mcp-server.md) |
| 8 | Baseline RAG and dataset finalisation | ✅ Done | [RAG](docs/week8/rag.md) · [Model comparison](docs/week8/finetuning-lead.md) · [Golden Dataset](data/eval/README.md) · [Evaluation criteria](docs/evaluation-criteria.md) |
| 9 | Progress check: agent loop with RAG and three tools | ✅ Done | [Progress report](docs/week9/progress-report.md) · [Data](docs/week9/data-lead.md) · [RAG / E3](docs/week9/rag.md) · [System A vs B](docs/week9/finetuning-lead.md) · [Agent](docs/week9/agent.md) |
| 10 | Fine-tuning and ingestion | ✅ Done | [Data Lead dataset and validation](docs/week10/data-lead.md) · [RAG retrieval experiment](docs/week10/rag.md) · [First QLoRA run (system C)](docs/week10/finetuning-lead.md) · [`ingest_dataset` and toxicity filter](docs/week10/mcp-agent.md) · [E4 evaluation](docs/week10/evaluation.md) |
| 11 | Full toolset and model comparison | ✅ Done | [Data Lead cleaned datasets](docs/week11/data-lead.md) · [RAG selection](docs/week11/rag.md) · [MCP tools and grounding](docs/week11/mcp-agent.md) · [QLoRA run 2 and fine-tuned SLM v1](docs/week11/finetuning-lead.md) · [E5 evaluation](docs/week11/evaluation.md) |
| 12 | GitHub progress review | In progress | [Data pipeline and validation](docs/week12/data-lead.md) · [RAG implementation and results](docs/week12/rag.md) · [Fine-tuning implementation and results v1](docs/week12/finetuning-lead.md) · [MCP server, agent, and E6 harness](docs/week12/mcp-agent.md) |
| 13 | Final evaluation and improvements | Planned | |
| 14 | Final presentation | Planned | |

Tasks per role and week: **[docs/timeline.md](docs/timeline.md)**

## Repository structure

```text
data/
  raw/                 source texts (folk transcriptions, rap drafts, dialect glossary)
  processed/           chunks.jsonl, the cleaned retrieval corpus
  eval/                Golden Dataset v1 (100 items, dev / locked test)
  finetune/            Week 10 and Week 11 instruction datasets for internal training
docs/                  RFC, architecture, timeline, evaluation criteria, MCP server
  week7/, week8/       weekly reports per role
eval/                  dataset validator and experiment results per week
mcp_server/            Six planned MCP tools plus the toxicity guardrail (see docs/mcp-server.md)
notebooks/             experiment notebooks (RAG retrieval, model comparison, agent demo, QLoRA)
src/                   ingestion, rag, finetune, agent
tests/                 pytest suite
sources.csv            source inventory with provenance and licensing
```

100 of the 101 corpus texts are approved by the team for retrieval and training (80 folk, 20 rap); `rap-original-021` is for retrieval only, because it contains dialect terms tested by the Golden Dataset. The corpus also holds an 8-entry dialect glossary (`data/raw/dialect_glossary.jsonl`; 7 definitions from public-domain dictionaries, 1 written by the team), used for retrieval only so that dialect questions are grounded; it is never used for training. Each record's approval is in its `final_approved` field. The corpus is not cleared for public deployment.

**Rap corpus limitation:** for now the rap texts are AI-generated drafts, reviewed and approved by the team, because there is not enough openly licensed Transylvanian rap. They show the target style but are not authentic regional rap; this limits how far the rap results can be read as regional authenticity.

## Quick start

Python 3.12, from the repository root:

```sh
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/ingestion/clean.py     # rebuild data/processed/chunks.jsonl
python eval/validate_golden.py    # check the Golden Dataset
python -m pytest -q               # run the tests
```

Retrieval needs a running Qdrant instance: see [docs/week8/rag.md](docs/week8/rag.md). The model comparison needs a GPU: see [docs/week8/finetuning-lead.md](docs/week8/finetuning-lead.md). QLoRA fine-tuning runs on a Colab T4: see [docs/week10/finetuning-lead.md](docs/week10/finetuning-lead.md) (run 1) and [docs/week11/finetuning-lead.md](docs/week11/finetuning-lead.md) (run 2, v1); what is committed and where the v1 adapter is: [docs/week12/finetuning-lead.md](docs/week12/finetuning-lead.md).

## Documentation

- **Project:** [RFC](docs/RFC.md) · [Architecture](docs/architecture.md) · [Timeline](docs/timeline.md) · [Architecture presentation](docs/architecture-presentation.pdf)
- **Evaluation:** [Evaluation criteria](docs/evaluation-criteria.md) · [Golden Dataset](data/eval/README.md)
- **Components:** [MCP server](docs/mcp-server.md) · [RAG baseline](docs/week8/rag.md) · [Week 7 RAG setup (Windows)](docs/week7/rag-setup.md)
