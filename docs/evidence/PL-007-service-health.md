# PL-007 — Local service health evidence

## Task

PL-007 — Add a local service health command: let a junior developer answer
"is my environment ready?" before debugging application code.

## What changed

- `scripts/check_services.py` — a read-only command that checks PostgreSQL
  connectivity, the pgvector extension, the Elasticsearch cluster and the
  `lyrics` index, the embedding model files, and (optionally) Phoenix.
- `tests/unit/test_check_services.py` — 26 tests using fakes; no service,
  Docker or network is needed.

What each check decides:

| Check | Required | OK when | Otherwise | The one fix it prints |
| --- | --- | --- | --- | --- |
| Configuration | yes | `Settings` loads | `FAIL` naming the variable | correct the variables in `.env` |
| PostgreSQL | yes | a connection opens | `FAIL` (also if `DATABASE_URL` is malformed) | `docker compose up -d db`, or correct `DATABASE_URL` |
| pgvector | yes | `pg_extension` has `vector` | `FAIL`; `SKIP` if PostgreSQL is down | `uv run python etl.py init` |
| Elasticsearch | yes | cluster `green` | `yellow` is `WARN`; `red` or unreachable is `FAIL` | `docker compose up -d elasticsearch`, or `docker compose logs --tail 50 elasticsearch` |
| Elasticsearch index | yes | the configured index exists and holds documents | `FAIL` if missing or empty; `SKIP` if Elasticsearch is down | a `python -c` one-liner calling `TextSearch().build_index(Database())` |
| Embedding model | yes | `tokenizer.json`, `model.onnx` and `model.onnx_data` exist and are not empty | `FAIL` naming each missing or empty file | `uv run python -m scripts.download_embedding_model` |
| Phoenix | no | the endpoint answers with an HTTP status below 500 | `WARN` | start Phoenix (tracing is skipped without it) |

Every `WARN` and `FAIL` is printed with exactly one `fix:` line, and the
`CheckResult` type refuses to be built otherwise. A `SKIP` means a prerequisite
failed (pgvector without PostgreSQL, the index without Elasticsearch), so one
broken service is named once instead of twice.

Exit codes: `0` when no required check failed (warnings are allowed), `1` when
at least one did.

How it stays safe:

- The PostgreSQL session is read-only (`conn.read_only = True`, set before the
  first statement) and runs two `SELECT`s that return a version string. A test
  fails if any statement is not a `SELECT` or runs outside a read-only session.
- Elasticsearch gets `cluster.health`, `indices.exists` and `count`; Phoenix
  gets one `GET`; the model check lists files. No song text is read or printed.
- Settings come from the typed `Settings` (PL-004), not from `os.environ`. Every
  error detail is reduced to its first line and passed through `redact_text`
  (PL-005). A malformed `DATABASE_URL` is reported with a fixed message, because
  libpq echoes the bad string back and it may be a password.
- Every network call has a timeout (`--timeout`, default 5 seconds) and
  Elasticsearch is not retried, so a dead host fails fast instead of hanging.

## Verification command

```text
uv run python -m scripts.check_services
uv run pytest tests/unit/test_check_services.py
```

Run it as a module from the repository root: `pop_can` is not installed, so
`python scripts/check_services.py` cannot import it. Options: `--timeout SECONDS`
and `--model-dir PATH`.

## Result

Run on 2026-10-08 against the local `pgvector/pgvector:pg18-trixie` container
(PostgreSQL 18.4) and `elasticsearch:9.5.0`.

- Unit tests: 26 passed in `tests/unit/test_check_services.py`; the whole suite
  is 86 passed. `ruff check`, `ruff format --check` and `mypy` report nothing
  for the two new files. Repository-wide, `ruff` and `mypy` still report problems
  in older files (`mypy`: 31 errors in 11 files, the same count with and without
  these files); none was touched here.
- Environment used: the checks above ran on Python 3.14.7 in a separate
  environment built with `uv sync --frozen`. The repository's own `.venv` was
  built on Python 3.14.0rc1, where `pydantic` 2.13.4 fails to import
  (`typing._eval_type() got an unexpected keyword argument 'prefer_fwd_module'`),
  so there `tests/unit/test_config.py` and this command fail before they run.
  Rebuilding `.venv` on 3.14.7 fixes it; that was not part of this task.
- Required service down: with Elasticsearch stopped the command exits `1` and
  names it with one fix (first sample below).
- Ready: with Elasticsearch running and the `lyrics` index holding 3,549
  documents (the same as `curated.songs`) the command exits `0` (second
  sample). Phoenix is not running here, so it stays a warning.
- The index fix was run exactly as printed. It re-indexed all 3,549 songs and the
  document count stayed 3,549, so the suggested command works.
- No leak: with `DATABASE_URL=postgresql://u:s3cret-pw@127.0.0.1:1/x` the command
  exits `1` and the password appears nowhere on stdout or stderr. With
  `DATABASE_URL=s3cret-pw` (malformed) it exits `1` with a fixed message and the
  string is not echoed.
- Invalid settings: `CANDIDATE_POOL_MIN=50 CANDIDATE_POOL_MAX=10` exits `1` with
  one `Configuration` failure and no traceback.

Output with Elasticsearch stopped (exit code `1`):

```text
Service health (read-only)

[ OK ] PostgreSQL                    connected, server 18.4
[ OK ] pgvector                      extension 0.8.6
[FAIL] Elasticsearch                 cannot reach http://localhost:9200: Connection error
       fix: docker compose up -d elasticsearch
[SKIP] Elasticsearch index 'lyrics'  needs a reachable Elasticsearch
[ OK ] Embedding model               tokenizer.json, model.onnx, model.onnx_data in pop_can/search/models/onnx-community/embeddinggemma-300m-ONNX
[WARN] Phoenix (optional)            cannot reach http://localhost:6006: [Errno 61] Connection refused
       fix: optional, traces are skipped without it: docker run -d -p 6006:6006 arizephoenix/phoenix

Not ready: required checks failed: Elasticsearch
```

Output with every required service ready (exit code `0`):

```text
Service health (read-only)

[ OK ] PostgreSQL                    connected, server 18.4
[ OK ] pgvector                      extension 0.8.6
[ OK ] Elasticsearch                 cluster status green
[ OK ] Elasticsearch index 'lyrics'  3,549 documents
[ OK ] Embedding model               tokenizer.json, model.onnx, model.onnx_data in pop_can/search/models/onnx-community/embeddinggemma-300m-ONNX
[WARN] Phoenix (optional)            cannot reach http://localhost:6006: [Errno 61] Connection refused
       fix: optional, traces are skipped without it: docker run -d -p 6006:6006 arizephoenix/phoenix

Ready: every required check passed. Warnings: 1.
```

## Known limitation or follow-up

- The model files are checked for presence and a non-zero size, not for being
  loadable. Loading the 1.2 GB model would make a health check slow; a corrupt
  but non-empty file passes.
- There is no command that builds the Elasticsearch index: `TextSearch.build_index`
  has no caller. The fix for a missing index is therefore a `python -c` one-liner
  that uses the default URL and index name, so it is wrong if `ELASTICSEARCH_URL`
  or `ELASTICSEARCH_INDEX` are changed. The bootstrap command planned in PL-052
  should replace it.
- The Phoenix hint named the `arizephoenix/phoenix` image because Compose had no
  Phoenix service. PL-038 added one behind the `tracing` profile, and the hint
  now names it (`docker compose --profile tracing up -d phoenix`). The output
  captured above is from before that change.
- Only presence is checked: the command does not say whether embeddings cover the
  catalog (see `scripts/audit_database.py`, which reported 8 of 3,549 songs in
  PL-006), and it does not check the Python interpreter, so an unusable `.venv`
  fails at import before it can report anything.
- A `yellow` cluster is a warning and an empty index is a failure; both are
  judgement calls, and both are covered by tests if they should change.
