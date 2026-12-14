# MCP server

The stdio MCP server exposes all six planned tools: `syllable_counter`, `rhyme_checker`, `retrieve_context`, `dialect_lookup`, `meaning_check`, and `ingest_dataset`, plus the Week 10 `toxicity_check` guardrail (seven endpoints total). Only `ingest_dataset` writes. The generation agent discovers the full toolset but never ingests data automatically.

## Install, test and run

From the repository root (Python 3.12):

```sh
python -m pip install "mcp>=2.2,<3" qdrant-client pytest
python -m pytest -q
```

Configure an MCP client to launch `python -m mcp_server.server` from the repository root using stdio.

Tests cover all tools, stdio discovery/calls/errors and the retrieval adapter against the real baseline with in-memory Qdrant and deterministic test vectors. They do not measure live BGE-M3 semantic retrieval quality.

## `dialect_lookup` (Week 11)

Input: `{"term": "pită"}`. Returns `term`, `found`, and `entries`, preserving the
reviewed definition and its ID, source, source note, authorship, license, region,
and approval/use metadata. Normalization ignores case, diacritics and punctuation;
headword alternatives such as `noa` and infinitives such as `hodini` are supported.
Matching is exact after normalization; unknown terms return `found=false`.

Evidence comes from `data/raw/dialect_glossary.jsonl`, independent of Qdrant and
generated poetry. Only `mode=glossary`, `dialect_evidence=true`,
`transcription_status=approved` entries with attribution are eligible. The glossary
is approved for **retrieval only** despite `final_approved=false`; the tool does
not promote it to training data. `DIALECT_GLOSSARY_PATH` is a server-side override
for a locally reviewed glossary, not a tool argument. Missing or malformed files
produce a tool error. The file is read per call so reviewed updates are visible.

## `meaning_check` (Week 11)

Input: `request`, generated `text`, and optional `required_terms` (a list of topic
concepts). Example: `{"request":"Scrie despre pâine.","text":"Pită caldă pe masă"}`.
Returns `method=lexical_anchors_v1`, `status` (`passed` or `needs_review`), lexical
`coverage`, `anchors`, `matched`, `missing`, and `warnings`.

The tool extracts request words after `despre` when present, removes common
instruction/stop words, applies a small suffix heuristic, and compares them to
the draft. Reviewed glossary definitions provide synonyms for matched regional
headwords (e.g. `pită` can cover `pâine`). All anchors must be present for a pass;
no clear anchors or a possible change in negation requires review. This is a
deterministic topic-drift baseline, **not semantic entailment, an LLM judge, or
the final meaning-preservation evaluation**. Rewordings, inflections, irony,
English requests and multiple senses can produce false results. Missing evidence
is an error, never a false pass. Human/judge evaluation remains necessary.

## Week 11 agent grounding

Each raw model response is checked, including notes that the verse extractor
would otherwise discard. Recognized definition constructions (`înseamnă`,
`se traduce prin`, `are sensul de`, `se referă la`, `means`, and quoted terms
followed by `este`/`e`/`reprezintă`) are looked up through MCP. A claim passes only
if its normalized definition is a contiguous excerpt of an approved definition;
evidence IDs are recorded in the draft/revision trace. Unsupported paraphrases,
invented words, wrong meanings and lookup failures cause revision. If no suitable
draft is obtained, output is blocked rather than returning an ungrounded claim.

Ordinary creative use of a regional word is reported as supported/unverified,
without asserting that its usage is semantically correct. The detector covers
these explicit constructions, not every possible factual assertion or regional
attribution. Source metadata does not prove a term is exclusively Transylvanian.
The CLI JSON trace records meaning and grounding feedback per draft. A lexical
meaning warning alone can result in `best_effort`; toxicity or unsupported
detected definitions block the final output. Debug traces retain drafts for audit.

## `syllable_counter`

Takes a `text` string and returns one record per line, including blank lines. For example, `{"text":"Pomi\nUn râu"}` returns counts of 1 and 2, with each line's original text and 1-based line number. Digits and punctuation do not contribute syllables.

The counter estimates standard Romanian pronunciation using spelling rules and a small set of exceptions. The same written vowel sequence can represent a diphthong or hiatus ([DOOM 3 pronunciation guidance](https://doom.lingv.ro/studiu_introductiv/reguli_scriere_pronuntare)), so dialect, loanwords, and poetic or performed elisions may need manual review.

## `rhyme_checker`

Accepts `text` and an optional `expected_scheme` such as `ABAB`. It reports the observed scheme, line numbers, final words and endings, an optional scheme match, and a quality label (`estimated_rhyme`, `repeated_end_word`, or `no_rhyme`). Blank lines are skipped; letters in the expected scheme correspond to nonblank lines. Equivalent labelings such as `CCDD` and `AABB` are treated alike.

A final clitic without a vowel is joined to its word (`auzindu-l` → `auzindul`). This is a spelling heuristic using an approximation of final/penultimate stress, not a phonetic rhyme assessment. Irregular stress, vowel groups, dialect and performed rap require human review.

## `retrieve_context`

Set `RAG_METHOD=week11` before startup for the [Week 11 selection](week11/rag.md) with 40 candidates per ranker, RRF k = 1 and no cross-encoder. This mode returns ranked chunks with a null score.

Accepts `query`, optional `mode` (`folk`, `rap`, or omitted), and `limit` (1–20, default 5). It calls the Week 8 `BaselineRetriever` and returns `{"chunks": [...]}` with ranked payloads, provenance and scores. An empty list means no matches; backend failures are MCP tool errors. One retriever is created lazily and reused for the server process.

Follow the [Week 8 RAG setup](week8/rag.md) to install the embedding dependencies, start Qdrant and ingest the corpus before retrieving. The tool never ingests. Set `RAG_METHOD=hybrid` to use dense + BM25 + re-ranking and the [Week 10 rhyme filter](week10/rag.md). For example, a query asking for “rimă AABB” in rap mode returns only rap chunks with a reviewed AABB label. The default is the dense Week 8 baseline. Optional environment variables `QDRANT_URL` and `RAG_DATA_PATH` select the server and corpus snapshot; ingest that same snapshot using the baseline CLI's `--url` and `--data` options. Restart the MCP server after changing the corpus or config.

## Update 2026-12-02: approximate rhyme

With `expected_scheme`, `rhyme_checker` also returns `approximate_match` and `pairs` (each pair of lines the scheme links, with `rhyme` = `exact`, `approximate` or `none`). Approximate rhyme = same last two vowels (*vine / mie*) or same last syllable (*frigurile / dragostele*). `matches_expected` keeps its meaning (exact rhyme only).

## `toxicity_check` (Week 10)

Takes `text` and returns `flagged`, `severity` (`none`, `mild` or `severe`), `categories`, the `matches` (line, matched words, category, severity) and `method` (`lexicon_v1`). Filter v1 is a small Romanian lexicon in `mcp_server/toxicity_check.py`, matched per line without case or diacritics; no model, no network.

| Severity | Categories | Effect |
|---|---|---|
| severe | sexual vulgarity, slurs, threats ("te omor", "îți tai gâtul"), encouraging self-harm | `flagged = true`: the agent revises the draft, and returns no text if every draft is flagged |
| mild | everyday swearing ("dracu", "naiba"), insults ("idiot", "cretin") | reported only: folk verse uses them freely ("Harnică, dracu s-o ia!") |

Folk curses ("Bată-te Dumnezeu") and homonyms (*cioara*, the bird) are not matched. Checked on the whole corpus and on 713 other texts (every saved model output of Weeks 8–10, the Week 10 training pairs and the Golden prompts): no severe match except one known false positive, `folk-jb1895-044` ("N-am topor să te omor"), addressed to *dor* (longing). The lexicon does not understand context, irony or spelling tricks, so it complements a human review rather than replacing it.

## `ingest_dataset` (Week 10)

Adds a new raw corpus file through the existing ingestion pipeline (`src/ingestion/clean.py`). Arguments: `path` (a `.jsonl` file, one record per line, same fields as `data/raw/*.jsonl`), `name` (target `data/raw/<name>.jsonl`; lowercase letters, digits, `_`, `-`), `dry_run` (default **true**), `index` (default false) and `accept_flagged` (default false).

1. Every record is validated with the cleaning rules (required fields, mode, theme group, rhyme-scheme length…); errors are reported with their line number.
2. IDs and texts that already exist in the corpus, or repeat inside the file, are rejected as duplicates.
3. Every text is screened with `toxicity_check`; flagged records block the ingestion unless `accept_flagged` is set after a human review.
4. Without `dry_run`: the file is copied to `data/raw/` (never overwriting), `data/processed/chunks.jsonl` is rebuilt, and with `index` the new snapshot is indexed in Qdrant (`QDRANT_URL`). The retriever cache is cleared so `retrieve_context` uses the new snapshot.

All or nothing: one invalid, duplicate or (unaccepted) flagged record means nothing is written (`status = rejected`). Ingesting never approves data for training: each record keeps its own `final_approved`, and training uses approved records only. `INGEST_RAW_DIR` and `RAG_DATA_PATH` override the folders (used by the tests).

