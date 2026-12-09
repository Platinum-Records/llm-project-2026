# Week 11 — Data Lead: Final Cleaned Datasets

| Dataset | Final size | Location |
| --- | ---: | --- |
| Fine-tuning | 62 instruction pairs (34 folk, 19 rap, 9 dialect Q&A) | [Week 11 training JSONL](../../data/finetune/week11_train.jsonl) |
| Retrieval | 109 chunks (80 folk, 21 rap, 8 glossary) | [Processed corpus](../../data/processed/chunks.jsonl) |

## Training review

- Removed `w10-folk-jb1895-021` from the Week 11 training set because the target repeats a line. The authentic refrain remains in the retrieval corpus. The Week 10 training snapshot remains available for reproducing E4.
- Added ten original AI-assisted rap targets in response to the [E4 action item](../week10/evaluation.md#decisions-and-actions). Each uses a regional word in context, linked to one of the nine approved historical-dictionary Q&A pairs. Each prompt asks for four lines of 12–16 syllables and AABB rhyme. All ten targets have distinct lines, meet the line count, word and meter checks, and pass the project's approximate-rhyme check. These new verses are for the internal training experiment. Team editorial review of them is pending. [Source inventory](../../sources.csv)
- The eight retrieval-only glossary entries and `rap-original-021` remain excluded from training. Golden reference chunk IDs and dialect headwords are screened against training. The E5 regional-vocabulary scorer has a fixed list, so the new regional words teach contextual usage without adding entries to that scoring list.

## Retrieval review

- Corrected the modernized `rĕvare` to `revare` in `folk-jb1895-013`. The DLRLC attests this form in the same Jarník–Bârseanu verse. The original transcription is retained. [DLRLC, *răvar*](https://dexonline.ro/definitie/r%C4%83var/927171)
- Rebuilt the corpus with the existing cleaner. All 109 records pass, with zero invalid records or exact duplicates. All existing IDs are retained, including the two traditional variants `folk-jb1895-035` and `folk-jb1895-036`. Golden v1 still resolves all chunk references.
- Five first-pass folk records (`041`–`045`) are marked approved in the raw corpus and lack per-record checklist entries. They remain available for retrieval and outside the Week 11 training set. The course-use restriction on the corpus remains documented in the source inventory.

## Verify the handoff

```sh
python src/ingestion/clean.py
python eval/validate_golden.py
python eval/validate_finetune.py --data data/finetune/week11_train.jsonl --no-repeated-lines
python -m src.finetune.train_qlora --data data/finetune/week11_train.jsonl --dry-run
```

Both validators pass. The trainer dry run accepts the existing JSONL schema and creates a 56/6 train/validation split with the current defaults.
