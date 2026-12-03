# Week 9 — Data Lead: Corpus Quality Review and Coverage

**Task (timeline, Week 9):** verify corpus quality, fix incorrect or duplicate entries and document data coverage.
**Date:** 2026-11-29. **Prepared by:** Evaluation & Documentation Lead (Luiza), on behalf of the Data Lead.
**Result:** `data/processed/chunks.jsonl` rebuilt with `python src/ingestion/clean.py`: 66 records (45 folk, 21 rap), 0 invalid, 0 duplicates. All IDs unchanged, so Golden Dataset and E2 references remain valid.

## 1. Quality checks

| Check | Result | Action |
|---|---|---|
| Exact duplicates | 0 | – |
| Near-duplicates (text similarity > 0.6) | 1 pair: folk-jb1895-035 / -036 (0.66) | Kept: the girl's and the boy's variant of the same song, both genuine |
| Field layout | 11 different layouts across records | Fixed: every record now has the same 33 fields, in the same order (`null` when unknown); `clean.py` enforces this |
| Old spelling left in the modernized `text` | 13 words in 11 folk records (ĕ, ó, é) | Fixed 12 words; „rĕvare” (folk-jb1895-013) left and flagged in `review_notes` |
| Inconsistent elision | `te ’ncântă` next to `duce-n` | Fixed: initial elisions joined with a hyphen (`te-ncântă`, `subțire-n`) in 10 records; final elisions keep the apostrophe (`Pân’`, `min’`, `cin’`) |
| Cedilla ş/ţ, non-NFC text | 0 | – |
| Original spelling | Unchanged in `text_original` for all folk records | – |
| Rhyme-scheme labels vs MCP `rhyme_checker` | Differ in 39 of 66 records | Not changed: mostly the tool is stricter than folk rhyme (see §4); 28 labels remain `rhyme_scheme_needs_review` |

All 21 changed text lines are listed in the commit diff of `data/raw/folk_first_pass.jsonl`; the decisions were approved by the Evaluation Lead as native speaker on 2026-11-29.

## 2. New fields

| Field | Values | Purpose |
|---|---|---|
| `theme_group` | 8 groups: dragoste, dor, familie și casă, viața satului și a orașului, muncă și studiu, identitate și sine, drum, artă | Broad theme for retrieval filters; the detailed `theme` is kept |
| `dialect_evidence` | `true` for the 45 folk texts, `false` for the 21 AI-assisted rap drafts | Only genuine traditional texts may support dialect claims. This settles `rap-original-021`: it stays in the corpus and in retrieval (for golden item g-021) but is never dialect evidence |
| `quality_checked` | `2026-11-29` | Text, spelling and fields checked in this review |
| `review_notes` | text or `null` | Open questions per record (currently folk-jb1895-013) |

Status: all records remain `provisional_unapproved`. *Update 2026-12-02: 65 of 66 corpus records approved by the team for retrieval and training on 2026-12-02 (45 folk, 20 rap); `rap-original-021` is retrieval only; see `sources.csv` and the approval checklist.* This review checked text, spelling and metadata; it did **not** compare folk transcriptions against the scanned pages or clear the digitization rights, so `transcription_status` and `final_approved` are unchanged.

## 3. Coverage

| | Folk | Rap |
|---|---:|---:|
| Records | 45 | 21 |
| Source | Jarník & Bârseanu 1895, PDF pages 11–89 | Team AI-assisted drafts |
| Lines per record | 4–15 (15 records have 4 lines) | always 4 |
| Median words | 25 | 33 |
| Rhyme labels still to review | 22 | 6 |

**Theme groups**

| Group | Folk | Rap |
|---|---:|---:|
| dragoste | 32 | 0 |
| dor | 9 | 1 |
| familie și casă | 2 | 1 |
| muncă și studiu | 2 | 3 |
| viața satului și a orașului | 0 | 4 |
| identitate și sine | 0 | 7 |
| drum | 0 | 3 |
| artă | 0 | 2 |

**Against the Golden Dataset**

- Retrieval: 19 of 20 items have correct chunks in the corpus (missing: g-002, homesickness folk). *Update 2026-12-03: all 20 now have expected chunks; 5 folk items gained labels from the second pass.* 38 of 66 records are referenced by at least one golden item.
- Dialect: 12 of the 20 validated dialect terms occur in the folk texts. Missing: pită, no bine, curechi, cocon, a se hodini, fain, oleacă, a sta la povești (g-005 – g-012).
- Generation: the 30 folk prompts ask for village life, work and seasons (harvest, haymaking, shepherds, weddings, lullabies, Easter, winter, the Mureș). The folk corpus covers these with only 4 records outside love and longing, which matches the weak effect of retrieved context on folk generation in Week 8.

## 4. Findings for other roles

- **MCP (Denis):** `rhyme_checker` fails on lines ending in a clitic such as `-l` (`auzindu-l / rostindu-l` in folk-jb1895-039: "Line must end in a word containing a Romanian vowel").
- **Evaluation:** folk poetry often rhymes approximately (`frigurile / dragostele`), which `rhyme_checker` counts as no rhyme. This makes the generation rhyme score stricter than the folk tradition; the criteria should accept approximate rhyme for folk, or the tool should report it.
- **RAG / Agent (Roxana, Denis):** filter on `dialect_evidence = true` when retrieving context for dialect questions, and use `theme_group` and `rhyme_scheme` as metadata filters in E3.

## 5. Open items and next steps

1. **Corpus expansion (priority).** *Update 2026-12-03: second pass `data/raw/folk_second_pass.jsonl`, 35 fragments transcribed from the 1895 scan (Luiza Mocan 15, Taisia 20), approved by both. Folk corpus 80 texts; love songs 40% (was 71%). Taisia's texts keep the 1895 spelling; Luiza's were converted to it by Claude (ḑ not restored).* Add folk texts outside love songs: work, seasons, customs, family, shepherd and soldier songs (Jarník & Bârseanu has further sections; Pop-Reteganul is the second candidate source).
2. **Dialect glossary.** *Resolved 2026-12-02: `data/raw/dialect_glossary.jsonl` adds 8 entries (7 from public-domain dictionaries: Șăineanu 1929, Scriban 1939, CADE 1926–1931; „a sta la povești” written by the team because no public-domain source was found). Approved by Luiza Mocan and Taisia for retrieval only, not for training.* Needed for g-005 – g-012 and for grounding dialect answers. It must come from an independent, licensed source: entries written from the Golden Dataset answers would leak evaluation data into the retrieval corpus.
3. **Rhyme labels.** 28 labels still need a native-speaker review. *Update 2026-12-03: all 63 flagged labels (incl. the 35 new folk texts) relabelled with the approximate-rhyme rule (criteria §2); the 3 unclear cases (folk-jb1895-017, -024, -054) were confirmed by Luiza Mocan and Taisia. No rhyme label is flagged for review any more.*
4. **Approval.** Folk digitization rights (BCU Cluj) and the editorial review of the rap drafts are still open; no record is approved for training, which Week 10 fine-tuning needs. *Resolved 2026-12-02: 65 of 66 corpus records approved by the team for retrieval and training on 2026-12-02 (45 folk, 20 rap); `rap-original-021` is retrieval only.*
5. **„rĕvare”** in folk-jb1895-013: determine the modern form.
