# PL-006 — Database inventory evidence

## Task

PL-006 — Add a safe database inventory command: learn whether the current
database is usable without exposing lyric content.

## What changed

- `scripts/audit_database.py` — a read-only command that reports table
  existence, row counts, null and blank counts for important `curated.songs`
  fields, the distinct singer count, embedding coverage per model, and the
  latest ETL runs.
- `tests/unit/test_audit_database.py` — six tests using a fake database.

How it stays safe:

- The session is a read-only transaction (`conn.read_only = True`, set before
  the first statement), so PostgreSQL itself rejects any write.
- Every statement is a `SELECT` returning aggregates or `etl_runs` columns.
  Song text appears only inside `count(*) FILTER (WHERE …)`, and a unit test
  fails if any statement reads `lyric` or `description_text` outside one.
- Exit codes: `0` all expected tables exist, `1` connected but a table is
  missing, `2` could not connect. Connection errors are passed through
  `redact_text` (PL-005) and stop after a 5-second connect timeout.

## Verification command

```text
uv run python -m scripts.audit_database
uv run pytest tests/unit/test_audit_database.py
```

Run it as a module from the repository root: `pop_can` is not installed, so
`python scripts/audit_database.py` cannot import it.

## Result

Run on 2026-10-08 against the local `pgvector/pgvector:pg18-trixie` container
(PostgreSQL 18.4).

- Unit tests: 6 passed. `ruff check`, `ruff format --check` and `mypy` report
  nothing for the new files.
- Ready database: exit code `0`, nothing on stderr. Two consecutive runs
  produced identical output.
- Read-only: an `UPDATE` sent through the same kind of session was rejected
  with `cannot execute UPDATE in a read-only transaction`.
- Unavailable database: with `DATABASE_URL` pointing at a closed port the
  command exits `2`, prints nothing on stdout, and writes this to stderr; the
  password in the URL is not shown:

  ```text
  error: cannot connect to the database: connection failed: connection to server at "127.0.0.1", port 1 failed: could not receive data from server: Connection refused
  hint: start it with `docker compose up -d db`, or check DATABASE_URL (or the PG* variables).
  ```

Output against the ready database (counts only):

```text
Database inventory (read-only, counts only)

Tables
  etl_runs                              11
  raw.songs                          3,549
  raw.chinese_chart_issues             193
  raw.chinese_chart_items            3,860
  curated.songs                      3,549
  curated.artists                    3,878
  curated.roles                          7
  curated.songs_artists_roles       22,389
  curated.chinese_chart_issues         193
  curated.chinese_chart_items        3,860
  curated.song_embeddings                8

curated.songs: missing values
  3,549 songs, 3,549 with text to embed
  field                   null   blank
  song_name                  0       0
  publish_time               0       -
  description_text         390       0
  lyric                    885       0
  article_id_903             0       -
  song_id_903                0       -

Singers
  1,234 distinct artists with role 'singer'

Embedding coverage
  embeddinggemma-300m: 8 songs (0.2% of all songs, 0.2% of those with text)
  Counts vectors present; it cannot tell whether one is out of date.

Latest ETL runs
  #25 embed completed, finished 2026-08-12 10:14:38+0000
  #24 embed completed, finished 2026-08-12 10:14:34+0000
  #23 embed completed, finished 2026-08-11 20:35:33+0000
  #22 embed completed, finished 2026-08-11 20:35:19+0000
  #21 transform completed, finished 2026-08-11 08:22:19+0000
```

What this says about the data:

- The catalog is usable: 3,549 songs, every one has a name, a publish time and
  at least a description or a lyric.
- 885 songs (25%) have no lyric and 390 (11%) have no description, so lyric
  search and the lyric-reading tools will cover only part of the catalog.
- **Semantic search is not ready.** Only 8 of 3,549 songs have a vector
  (0.2%). The full `embed` stage has to run before any task that depends on
  vector similarity.

## Known limitation or follow-up

- Embedding coverage counts vectors present. Staleness is decided by comparing
  a SHA-256 digest computed in Python, which SQL cannot do, so an out-of-date
  vector is still counted as covered.
- Write proof is by design plus the checks above. A before-and-after read of
  PostgreSQL's own write counters was inconclusive: the counters read 0 both
  times, even though the tables hold thousands of rows, so they had been reset
  when the container was recreated.
- Only PostgreSQL is audited. Elasticsearch and the embedding model files are
  PL-007.
- The command reads `DATABASE_URL` through the existing `Database` class, not
  the typed `Settings` from PL-004.
- Follow-up: run `uv run python etl.py embed` to bring embedding coverage up,
  then re-run this audit.
