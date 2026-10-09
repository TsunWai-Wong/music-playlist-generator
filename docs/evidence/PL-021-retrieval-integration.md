# PL-021 — Retrieval integration evidence

## Task

PL-021 — Add a retrieval service integration test: prove all retrieval pieces
work together before adding model cost and complexity.

## What changed

- `pop_can/playlist/retrieval.py` — new `CandidateRetriever`.
  `CandidateRetriever.from_settings(settings)` builds the text search, the
  vector search (with the embedding model), hybrid fusion and the song
  repository from `Settings`; `retrieve(request)` returns the pool from
  `build_candidate_pool`.
- A song that no query found by full-text search has no passages (vector search
  cannot say which part matched), so `retrieve` gives it its full lyrics as its
  one passage. This is a deliberate, temporary choice by the repository owner.
  A song without lyrics keeps no passage. `SongCandidate.passages` in
  `models.py` documents the exception.
- `tests/integration/test_candidate_retriever.py` — 15 tests against the real
  services. They skip, naming the service and its fix, when a required service
  is not ready, so `pytest` still passes offline.

What the tests check, with every bound read from `Settings`:

| Test | Checks |
| --- | --- |
| full request | unique song ids; size between `candidate_pool_min` and `candidate_pool_max`; order by `(-pool_score, song_id)`; each `pool_score` is the sum of its hits; text, semantic and both scores occur; passages within `passage_max_count` and `passage_max_length`, except a semantic-only song's single lyric passage |
| semantic-only lyrics | semantic-only songs exist, and some carry a lyric passage |
| 10 smoke cases | the same shape checks, and at least one PL-008 expected song is in the pool |
| avoided artist | a singer taken from the pool is absent when avoided |
| preferred artist | a mid-pool singer keeps at least as many songs when preferred |
| repeat | the same request gives the same ids, order and scores |

## Verification command

```text
uv run pytest tests/integration -v
uv run pytest
```

## Result

Run on 2026-10-09 against the local `pgvector/pgvector:pg18-trixie` and
`elasticsearch:9.5.0` containers: 3,549 songs, 3,549 documents in the `lyrics`
index, 3,549 embeddings.

- Integration tests: 15 passed in 18.6 s. Full suite: 483 passed.
- With `ELASTICSEARCH_URL=http://localhost:1` all 15 skip with
  `Elasticsearch (fix: docker compose up -d elasticsearch)`.
- `ruff format --check` and `ruff check` are clean for the touched files, and
  mypy reports nothing for them (its 31 errors are in older files, as before).
- Cost: loading the embedding model takes 1.9 s. A three-query request takes
  0.9 s including the lyric lookups; a one-query request takes 0.4 to 0.5 s.

Full request (theme 放下過去重新開始, two moods, scenario 深夜; three queries):

- The pool holds 100 songs, the maximum (minimum is 30).
- 78 songs were found by two or more queries, 49 by all three. The queries
  overlap heavily, so the multi-angle bonus separates songs less than hoped.
- 22 songs have both a text and a semantic score in their best hit, 38 have
  only a text score and 40 only a semantic score.
- 40 songs are semantic-only. 30 got their lyrics as a passage (261 to 876
  characters, median 439). The other 10 have no lyric in the catalog.
- No song found by full-text search is without passages.
- A repeat run gave the same ids, the same order and scores that differ by 0.0.
- Top 5 `(song id, pool score)`: (2864, 0.0713), (3184, 0.0657), (2007, 0.0642),
  (1115, 0.0619), (1890, 0.0585).

Smoke cases (theme only, so one query each; every pool has 100 songs and
40 to 48 semantic-only songs). Ranks are positions in the pool; `-` means the
expected song is not in the pool.

| Case | Ranks of the expected songs | In the top 10 |
| --- | --- | --- |
| `leaving-the-past` | 1, 2, 7, - | 3 |
| `heartbreak` | 75, -, -, - | 0 |
| `nostalgia` | 10, 9, 19, - | 2 |
| `perseverance` | 1, 10, -, - | 2 |
| `sweet-love` | 7, -, 1, - | 2 |
| `late-night-lonely` | -, -, 3, 12 | 1 |
| `rainy-day` | 12, 9, 14, 56 | 1 |
| `graduation-farewell` | 3, 10, 2, 25 | 3 |
| `tired-at-work` | 2, -, 13, - | 1 |
| `party-night` | 34, 9, 5 | 2 |

No lyric or passage text is stored in this note or in the tests.

## Known limitation or follow-up

- **Full lyrics reach the evaluator.** About 30 of 100 pooled songs now carry a
  whole lyric (up to about 900 characters), which the project plan wanted to
  avoid. PL-031 (batching) must cap passage characters, or this should be
  replaced by a short description or a lyric excerpt.
- **One query per lyric lookup.** `retrieve` calls `SongRepository.get_song`
  once per semantic-only song, opening a connection each time. It is fine on a
  local database; one query for all ids would be needed for a remote one.
- **A weak case.** `heartbreak` (a paraphrase case) finds one of four expected
  songs, at rank 75. The test only requires one expected song anywhere in the
  pool, so it passes; the ranking is still weak for paraphrased themes.
- **The smoke set is not a benchmark** (see PL-008): a missing expected song is
  a prompt to look, not a verdict.
- The integration tests run in the default `pytest` whenever the services are
  up. A registered `integration` marker would make them opt-in.
