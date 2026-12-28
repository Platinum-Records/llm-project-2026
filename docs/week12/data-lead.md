# Week 12 - Data Lead: Data Pipeline Review

The goal is to rebuild the retrieval corpus and verify the training snapshots from a clean checkout using only tracked inputs.

## Sources and inputs

The [source inventory](../../sources.csv) records provenance, permissions and deferred sources. The four UTF-8 files in [data/raw](../../data/raw) are the starting point.

| File | Records | Source |
| --- | ---: | --- |
| `folk_first_pass.jsonl` | 45 | Team transcriptions from Jarník and Bârseanu (1895) |
| `folk_second_pass.jsonl` | 35 | Additional transcriptions from the same collection |
| `rap_original_revised.jsonl` | 21 | Team-reviewed AI-assisted drafts |
| `dialect_glossary.jsonl` | 8 | Seven historical dictionary definitions and one team definition |

Collection, transcription and editorial approval were manual. No scans or dictionary downloads are needed. The corpus is for internal course use. The glossary and `rap-original-021` are retrieval-only. See the [approval checklist](../week7/data-lead/TEAM_APPROVAL_CHECKLIST.csv) and [Week 11 review](../week11/data-lead.md) for exclusions and pending reviews.

## Rebuild and validate

Use Python 3.12 from the repository root in a clean checkout. The commands below use the standard library and local modules. They require no API keys, GPU or Qdrant service.

[clean.py](../../src/ingestion/clean.py) reads all raw JSONL files in filename order, validates fields, preserves original folk text and normalizes modernized text, diacritics and whitespace. It rejects duplicate IDs and removes exact text duplicates within each mode after case folding. Run without `--approved-only` to reproduce the full [retrieval corpus](../../data/processed/chunks.jsonl).

```sh
python src/ingestion/clean.py
git diff --ignore-cr-at-eol --exit-code HEAD -- data/processed/chunks.jsonl
python eval/validate_golden.py
python eval/validate_finetune.py
python eval/validate_finetune.py --data data/finetune/week11_train.jsonl --no-repeated-lines
python -m src.finetune.train_qlora --data data/finetune/week11_train.jsonl --dry-run
```

The first command replaces the processed file. Check the cleaner counts below and expect an empty Git diff (exit code 0). This ignores LF/CRLF differences on Windows. For a separate preview, use `python src/ingestion/clean.py --output preview.jsonl`. The validators still read the repository corpus.

[Golden v1](../../data/eval/golden_v1.jsonl) and the [Week 10](../../data/finetune/week10_train.jsonl) and [Week 11](../../data/finetune/week11_train.jsonl) training files are curated snapshots. The validators check them against the corpus. The cleaner does not generate prompts, answers or evaluation records.

## Verification results

Tested with Python 3.12.6 and site packages disabled in a temporary Git archive of `666dbf9`.

| Check | Result |
| --- | --- |
| Rebuild | 109 read and accepted, 0 invalid, 0 duplicates |
| Comparison | All 80 folk, 21 rap and 8 glossary records matched the tracked file in order after line-ending normalization |
| Golden v1 | 100 validated, 70 dev and 30 locked test |
| Week 10 | 53 pairs, 0 validation errors |
| Week 11 | 62 pairs, 0 validation errors with repeated-line checks enabled |
| Trainer dry run | 56 training and 6 validation examples |

The full pytest suite was not run because `qdrant_client` was missing from the environment.

## Optional rap re-import check

Run this Python snippet from the repository root to test [ingest_dataset](../../mcp_server/ingest_dataset.py) on a temporary copy without indexing. All 21 records were accepted and the two builds matched byte for byte.

```python
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcp_server.ingest_dataset import ingest_dataset
from src.ingestion.clean import clean

with TemporaryDirectory() as tmp:
    raw = copytree("data/raw", Path(tmp) / "raw")
    chunks = Path(tmp) / "chunks.jsonl"
    clean(raw, chunks)
    before = chunks.read_bytes()
    rap = (raw / "rap_original_revised.jsonl").rename(Path(tmp) / "rap.jsonl")
    with patch.dict(os.environ, INGEST_RAW_DIR=str(raw), RAG_DATA_PATH=str(chunks)):
        result = ingest_dataset(str(rap), "rap_original_revised", dry_run=False, index=False)
    assert result["status"] == "ingested" and len(result["accepted_ids"]) == 21
    assert chunks.read_bytes() == before
```
