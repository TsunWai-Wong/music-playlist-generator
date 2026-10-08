# PL-008 — Retrieval smoke set notes

## Task

PL-008 — Create a tiny retrieval smoke set: make search changes testable
against stable, understandable examples.

## What changed

- `tests/fixtures/retrieval_smoke_cases.json` — 10 theme/mood/scenario queries
  in Traditional Chinese, each with 3–4 song IDs a person approved as good
  answers (39 distinct songs). Each song also carries its title and singers.
- `tests/unit/test_retrieval_smoke_cases.py` — 11 tests that need no database.
  They validate the file against a strict schema and keep song text out of it.
  This file was not on the card; it was added so the "validates" and "no full
  lyrics" rules are checked on every test run.

## This is a smoke set, not a benchmark

Use it to notice that a search change broke something obvious. Do not use it to
claim one search is better than another.

- About 10 queries with 3–4 expected songs each. A query has thousands of
  reasonable answers, so a missing expected song is not proof of a bad result,
  and no precision or recall figure can be computed from it.
- One reviewer made the final call.
- Candidates were found by keyword matching on lyrics, so the set leans toward
  what lexical search finds. Two cases are written as paraphrases to offset
  that (see the table), but the lean remains.
- Only songs that have a lyric can be expected. 885 of 3,549 songs (25%) have
  none, so the set says nothing about how those songs rank.
- Expected songs are examples of good answers. They are not the only good
  answers, and they are not a ranking.

## How the cases were built

1. Confirmed the database matched the PL-006 audit: 3,549 songs in
   `curated.songs`, `scripts.audit_database` exit code 0.
2. Drafted 10 queries. A first draft included "missing home" and "family
   gratitude", but few songs matched them (1–4 songs on their specific words),
   so they were replaced by themes the corpus covers. The corpus has little on
   those two topics, so a playlist request about them will have a thin pool.
3. Shortlisted songs with a read-only query on `curated.songs`: songs whose
   lyric contains at least two of a case's keywords, ranked by keyword density,
   at most one song per singer. The scratch script was not committed.
4. The repository owner reviewed the shortlist (ID, title, singers, and which
   songs were proposed or alternates) on 2026-10-08 and approved the proposed
   picks without changes. The review was by title and singer; nobody listened
   to the songs or read the full lyrics.
5. Wrote the fixture from the approved IDs, taking titles and singers from the
   database rather than retyping them.

No lyric text is stored in the fixture or in this note. Snippets were shown
only in the terminal during review.

## Cases

IDs are `curated.songs.id`, the same value the search results show as `[id=…]`.

| Case | Query | Kind | Wording | Expected songs |
|---|---|---|---|---|
| `leaving-the-past` | 放下過去重新開始 | theme | literal | 4 |
| `heartbreak` | 失戀後的心碎 | theme | paraphrase: lyrics say 分手, 離開 | 4 |
| `nostalgia` | 懷舊童年回憶 | mood | paraphrase: lyrics say 童年, 從前, 往事 | 4 |
| `perseverance` | 勵志不放棄 | mood | literal | 4 |
| `sweet-love` | 甜蜜熱戀 | mood | literal | 4 |
| `late-night-lonely` | 深夜孤單 | scenario | literal | 4 |
| `rainy-day` | 雨天心情低落 | scenario | literal | 4 |
| `graduation-farewell` | 畢業離別 | scenario | literal | 4 |
| `tired-at-work` | 打工好攰想放假 | mood | colloquial Cantonese | 4 |
| `party-night` | 派對狂歡 | scenario | literal; thin, few party songs exist | 3 |

## How to use it

For each case, run the query and look for at least one expected song in the
top 10. If a change makes several cases lose all their expected songs, look at
what changed. A single miss is a prompt to look at the results, not a verdict.

## Verification command

```text
uv run pytest tests/unit/test_retrieval_smoke_cases.py
```

The check that every ID exists in the database was a one-off read-only script
and is not committed. For every fixture entry it checked that the ID exists,
that the title and singer set match the database, and that the song has a lyric
(a yes/no check; the text itself was not read).

## Result

Run on 2026-10-08 against the local `pgvector/pgvector:pg18-trixie` container.

- Fixture tests: 11 passed. Full suite: 97 passed.
- ID check against the database: 10 cases, 39 song entries, 39 distinct IDs.
  All found; every title and singer set matched; every song has a lyric.
  Corpus size at check time: 3,549 songs, as in the fixture.
- No lyrics in the fixture: the longest string in the file is 69 characters,
  and the schema rejects any string over 120 characters, any line break, and
  any `lyric`, `lyrics`, `description_text` or `snippet` field.
- `ruff format --check` and `ruff check` are clean for the new test file, and
  mypy reports nothing for it. The repository as a whole still has findings in
  files this card did not touch (`ruff format --check`: 17 files, `ruff check`:
  12 errors in `pop_can/` and `scripts/`, `mypy`: 31 errors in `pop_can/`).

## Known limitation or follow-up

- The cases have not been run through search. Elasticsearch was not running
  and only 8 of 3,549 songs have embeddings (0.2%, per PL-006), so there was
  nothing meaningful to run. Re-check the set once `uv run python etl.py embed`
  has run and Elasticsearch is up. The later retrieval smoke card is the first
  user of this file.
- Song IDs are serial numbers. If the database is rebuilt, they may shift. The
  stored titles and singers are there to make that visible; the one-off ID check
  would need to be repeated.
- The database-side check is not part of the test suite, because the suite has
  no service-dependent tests yet.
