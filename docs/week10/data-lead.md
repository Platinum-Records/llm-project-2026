# Week 10 — Data Lead: Fine-tuning Dataset

The [training dataset](../../data/finetune/week10_train.jsonl) contains 53 Romanian instruction pairs for the internal course experiment.

| Task | Pairs | Targets |
| --- | ---: | --- |
| Folk generation | 35 | Team-approved traditional verses from Jarník and Bârseanu |
| Rap generation | 9 | Team-approved AI-assisted rap drafts |
| Dialect Q&A | 9 | Newly written contextual answers checked against historical dictionary entries |

Each UTF-8 JSONL row has a stable `id`, a `task`, a two-turn `messages` list (user, assistant), and `provenance`. Use `messages` as the conversational training input. The metadata identifies the corpus record or dictionary edition and entry URL. Generation requests specify the number of lines in the reviewed target and describe its subject. The verse targets retain the source wording, using the existing modernized field where available, with NFC and whitespace normalization.

## Source permissions and exclusions

- **Folk.** The source inventory records the 1895 originals as public domain and the team's transcriptions as approved for internal training. The BCU catalogue confirms the edition. Reuse terms for its digitization remain unconfirmed, so this handoff uses the team's transcribed text for the course experiment and carries no clearance for public release. [Source inventory](../../sources.csv) · [BCU catalogue](https://dspace.bcucluj.ro/handle/123456789/78863)
- **Rap.** Included drafts have per-record training approval and a matching checklist entry. They are AI-assisted examples of rap style, with limited evidence of regional authenticity. `rap-original-021` and the eight existing glossary entries are reserved for retrieval. [Team approval checklist](../week7/data-lead/TEAM_APPROVAL_CHECKLIST.csv) · [Week 9 corpus review](../week9/data-lead.md)
- **Dialect Q&A.** New questions and paraphrased answers use independently checked senses from Scriban (1939), Candrea & Adamescu (1926–1931), and Șăineanu (1929). The nine headwords differ from the dialect targets in Golden v1. The source URLs identify the historical entries reviewed individually. The new pairs have technical and source checks. *Editorial sign-off: the nine pairs (written by Taisia) were approved by Luiza Mocan on 2026-12-08, after run 1 had already used them; the training file is unchanged, so run 1's data hash stays valid.* [Source inventory](../../sources.csv)

Of the 100 corpus verses marked training-approved, 50 appear among Golden v1 reference chunk IDs and were held out. The remaining exclusions were `folk-jb1895-013` (unresolved transcription), `folk-jb1895-035` (near-duplicate of held-out variant `folk-jb1895-036`), and `folk-jb1895-042` through `045` (approved in the raw corpus but absent from the per-record checklist). This leaves 44 verse pairs.

## Validation

Run from the repository root.

```sh
python eval/validate_finetune.py
python eval/validate_golden.py
```

The Week 10 validator checks provenance, training approvals, message roles, normalized Unicode, line counts, exact duplicate IDs/prompts/answers, and near duplicates. It compares all 100 Golden v1 records against the training text using normalized whole-field containment and a character similarity threshold of 0.84. It also checks for shared reference chunk IDs, held-out dialect headwords, and similar verses using a threshold of 0.60 for held-out corpus comparisons. The final dataset passed with zero reported errors. Golden v1 passed its own validator (70 dev, 30 locked test).

| Diagnostic | Folk | Rap |
| --- | ---: | ---: |
| Lines in the Golden syllable range for the mode | 160/189 | 36/36 |
| Examples passing the tool's approximate-rhyme check for the source label | 22/35 | 6/9 |

The rhyme and meter results describe the source targets. The generation prompts ask for the subject, mode and line count, so these diagnostics do not imply that every pair teaches a fixed meter or rhyme scheme. The dataset is small and folk-heavy, and the automated overlap checks use lexical similarity.
