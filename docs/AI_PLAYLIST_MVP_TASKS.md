# AI Playlist Generator MVP — 45-Minute Task Plan

This plan turns the current `pop-can` data/search repository into the workflow-based AI playlist generator described in the project scope.

Each task is designed as one focused session of about 45 minutes for a junior developer working with a coding agent. If a task reaches its timebox before it is complete, stop at a clean point, archive the blocker and the next concrete step, and make a follow-up task. Do not silently stretch one card into a multi-hour task.

To keep the list from becoming overwhelming, work on only the next numbered card:

1. Spend about 5 minutes reading the card and the named files.
2. Give the coding agent that card only, including its archive and verification requirements.
3. Spend about 30 minutes implementing with the agent.
4. Reserve the last 10 minutes for verification and the evidence note.
5. Stop after the card. Do not bundle “one more quick task” into the same change.

A useful agent prompt is: `Implement PL-XXX only. Preserve unrelated and pre-existing changes. Run the card's verification, then summarize the archived artifacts and any blocker.` One card should normally become one small commit or PR, but never mix the repository owner’s pre-existing uncommitted changes into it.

## What already exists

The repository already provides a strong data and retrieval base:

- PostgreSQL schemas for raw and curated songs, artists, credits, chart data, and 768-dimensional song embeddings.
- An ETL flow that fetches, transforms, and embeds song data.
- Elasticsearch full-text search using a CJK analyzer.
- pgvector semantic search using `embeddinggemma-300m`.
- Reciprocal Rank Fusion (RRF) hybrid search.
- Basic song-search and lyric-reading tool wrappers.
- OpenTelemetry/Phoenix tracing helpers.

The main missing pieces are tests, stable application-facing data models, preference-aware retrieval, the evaluation/composition workflow, an API, a web page, and an evaluation/release process.

There is uncommitted work in the repository as of 2026-10-07. Preserve it. Do not reset or overwrite it while starting this plan.

## MVP technical choices

- **Backend:** Python 3.14 and FastAPI.
- **Frontend:** HTML/CSS plus small vanilla JavaScript files served by FastAPI. This avoids adding a separate Node build for the MVP.
- **Data:** Keep PostgreSQL/pgvector and Elasticsearch as they are.
- **Workflow:** Explicit Python steps: retrieve, evaluate, compose (which keeps the matches and ranks them), validate in code, and try once more at a lower standard.
- **AI provider boundary:** A small provider-neutral interface with structured Pydantic output.
- **Jev:** Treat Jev as an evaluator behind that interface. Its API contract is not present in the repository or scope, so the workflow must also run with a fake evaluator until credentials and the exact Jev contract are supplied.
- **Harness reuse:** Reuse/adapt only the provider-neutral message, retry, fallback, and structured-output patterns from `/Users/sunnywong/sandbox_try`. Do not bring over its autonomous agent loop, memory, scheduler, browser, sandbox, or sub-agent system for the MVP.
- **Job execution:** An in-memory background job store is enough for a single-process MVP. Durable queues and multi-worker deployment are later work.

## How the whole system works

```mermaid
flowchart TB
    subgraph DATA["1. Data preparation — run when song data changes"]
        Source["903 song and chart source"]
        Fetch["ETL fetch"]
        Raw[("PostgreSQL raw tables")]
        Transform["ETL transform"]
        Catalog[("PostgreSQL curated song catalog")]
        Embed["Embed song descriptions and lyrics"]
        Vectors[("pgvector song embeddings")]
        Index["Build or refresh text index"]
        Elasticsearch[("Elasticsearch CJK index")]

        Source --> Fetch --> Raw --> Transform --> Catalog
        Catalog --> Embed --> Vectors
        Catalog --> Index --> Elasticsearch
    end

    subgraph WEB["2. User and API"]
        User["User"]
        Browser["Playlist form and results page"]
        CreateJob["POST /api/playlists"]
        Poll["GET /api/playlists/{job_id}"]
        JobStore[("In-memory job status and result")]
        Worker["FastAPI background job"]

        User --> Browser --> CreateJob --> JobStore
        JobStore --> Worker
        Browser --> Poll --> JobStore
        JobStore -->|"stage, error, or final playlist"| Browser
    end

    subgraph FLOW["3. PlaylistWorkflow — one bounded workflow per request"]
        Normalize["Validate and normalize requirements"]
        QueryPlan["Build theme, mood, scenario, and artist queries"]
        Retrieve["CandidateRetriever"]
        TextSearch["Lexical and lyric search"]
        SemanticSearch["Semantic vector search"]
        SongRepo["Song and artist lookup"]
        Pool["Merge, deduplicate, filter, and cap 30–100 candidates"]
        Evaluate["Evaluate candidates in bounded batches"]
        Scores["Structured theme, mood, scenario, and preference scores"]
        Compose["Keep the matches, rank them, and compose the playlist in code"]
        Check{"Validator: playlist complete?"}
        Lower["Second attempt, once: lower the match standard and evaluate more of the pool"]
        Final["Final typed playlist"]
        Failed["Safe workflow failure"]

        Worker --> Normalize --> QueryPlan --> Retrieve
        Retrieve --> TextSearch --> Elasticsearch
        Retrieve --> SemanticSearch --> Vectors
        Retrieve --> SongRepo --> Catalog
        Elasticsearch --> Pool
        Vectors --> Pool
        Catalog --> Pool
        Pool --> Evaluate --> Scores --> Compose --> Check
        Check -->|"yes"| Final
        Check -->|"no, attempt left"| Lower
        Lower -->|"maximum one extra attempt"| Retrieve
        Check -->|"no, attempts used"| Failed
        Final --> JobStore
        Failed --> JobStore
    end

    subgraph AI["4. AI boundary"]
        Gateway["Provider-neutral structured-output gateway"]
        Model["Jev or configured hosted/local model"]
        Gateway --> Model
    end

    Evaluate -. "uses with short lyric passages" .-> Gateway

    Telemetry["Phoenix traces and structured logs"]
    CreateJob -. "request and job events" .-> Telemetry
    Retrieve -. "queries, ranks, and counts" .-> Telemetry
    Evaluate -. "latency, retries, and token usage" .-> Telemetry
    Check -. "validation and second-attempt result" .-> Telemetry
```

Read the graph from top to bottom:

1. The ETL process fetches and cleans song data, then creates both the Elasticsearch text index and pgvector embeddings.
2. The browser submits a structured playlist request. FastAPI immediately creates a job so the browser can show progress instead of waiting on one long request.
3. The workflow normalizes the request and searches the catalog from several angles. Hybrid retrieval merges lexical, lyric, and semantic results; each search leaves out avoided artists and lifts the songs of preferred artists.
4. Only the bounded candidate pool and short relevant lyric passages go to the evaluator. Full lyrics for every candidate are not sent to an expensive model.
5. The compose step keeps the songs that match, ranks them by their structured evaluation scores, and builds the playlist. It is plain code and calls no model.
6. A validator, also plain code, checks that the playlist is complete. If too few songs matched, the workflow tries once more with a lower standard: songs may score a little lower on each dimension and more of the pool is evaluated, but the qualification limit and the request itself do not change. It never tries more than once, so it cannot loop indefinitely.
7. The final playlist or a safe failure is saved in the job store. Browser polling displays the result, while traces and structured logs record how the workflow behaved.

## What “archive” means in each task

Archive the named code, tests, documentation, or small evidence report in Git or in the task/PR record. Use `docs/evidence/PL-XXX.md` when evidence needs to live in the repository. A useful evidence note contains:

```text
Task:
What changed:
Verification command:
Result:
Known limitation or follow-up:
```

Never archive API keys, `.env` files, full lyric dumps, database dumps containing lyrics, model binaries, or large generated logs. Record counts, IDs, hashes, timings, and short redacted examples instead.

## Phase 0 — Make the work safe and repeatable

### PL-001 — Record the starting point

- **Purpose:** Protect the existing uncommitted work and give the team a shared starting point.
- **Do:** Record the branch name, `git status --short`, `git diff --stat`, Python version, and top-level services. Note that the current changes belong to the repository owner and must not be discarded.
- **Files to amend/create:** `docs/evidence/PL-001-baseline.md` only.
- **Archive:** `docs/evidence/PL-001-baseline.md`; do not archive secrets or a full data dump.
- **Verify:** Another developer can read the note and identify the branch, dirty files, runtime version, and services without running the project.

### PL-002 — Write the architecture and reuse decision

- **Purpose:** Prevent the project from accidentally turning into a fully autonomous agent before the workflow MVP works.
- **Do:** Add an ADR that records the MVP choices above. List the exact `sandbox_try` provider files worth adapting and the components explicitly excluded.
- **Files to amend/create:** `docs/adr/0001-playlist-workflow-and-harness-reuse.md`.
- **Archive:** `docs/adr/0001-playlist-workflow-and-harness-reuse.md`.
- **Verify:** The ADR answers “workflow or agent?”, “which frontend?”, “where does Jev fit?”, and “what is reused?” in one page.

### PL-003 — Add a developer test toolchain

- **Purpose:** Give every later task one fast way to catch mistakes.
- **Do:** Add `pytest`, `pytest-cov`, `ruff`, and `mypy` as development dependencies. Add simple commands in `Makefile` or `pyproject.toml` for format check, lint, type check, and tests.
- **Files to amend/create:** `pyproject.toml`, `Makefile`, and `tests/test_imports.py`.
- **Archive:** Dependency and command changes plus `tests/test_imports.py`.
- **Verify:** The documented lint and test commands run; the import test can import `pop_can` without contacting PostgreSQL, Elasticsearch, or an AI provider.

### PL-004 — Create typed application settings

- **Purpose:** Keep URLs, model names, limits, and secrets out of workflow code.
- **Do:** Add a settings model for database URL, Elasticsearch URL/index, evaluator provider/model, composer provider/model, candidate limits, revision limit, and tracing endpoint. Update `.env.example` with names but no real secrets.
- **Files to amend/create:** `pop_can/config.py`, `.env.example`, and `tests/unit/test_config.py`.
- **Archive:** `pop_can/config.py`, settings tests, and `.env.example` changes.
- **Verify:** Tests show defaults load, environment values override them, missing required production values produce a clear error, and secret values are not printed.

### PL-005 — Standardize application logging

- **Purpose:** Make one playlist request traceable across the API and workflow.
- **Do:** Reuse the existing logging style and add a request/job ID field. Provide one setup function that can be called by the API and command-line tools.
- **Files to amend/create:** `pop_can/monitoring/logging.py`, `pop_can/monitoring/__init__.py`, `pop_can/etl/etl_logging.py`, and `tests/unit/test_logging.py`.
- **Archive:** Logging helper changes and a unit test that captures one structured log line.
- **Verify:** The captured line contains event name, level, and request/job ID, and does not contain lyrics or API keys.

### PL-006 — Add a safe database inventory command

- **Purpose:** Learn whether the current database is usable without exposing lyric content.
- **Do:** Add a read-only command that reports table existence, row counts, null counts for important song fields, distinct singer count, embedding coverage, and latest ETL runs.
- **Files to amend/create:** `scripts/audit_database.py`, `tests/unit/test_audit_database.py`, and `docs/evidence/PL-006-database-audit.md`.
- **Archive:** `scripts/audit_database.py` and `docs/evidence/PL-006-database-audit.md` with counts only.
- **Verify:** The command exits zero against a ready database, never changes a row, and gives a clear connection error when the database is unavailable.

### PL-007 — Add a local service health command

- **Purpose:** Let a junior developer answer “is my environment ready?” before debugging application code.
- **Do:** Check PostgreSQL connectivity, pgvector extension, Elasticsearch cluster/index state, embedding model files, and optional Phoenix reachability.
- **Files to amend/create:** `scripts/check_services.py`, `tests/unit/test_check_services.py`, and `docs/evidence/PL-007-service-health.md`.
- **Archive:** `scripts/check_services.py`, tests using mocks, and a short sample output.
- **Verify:** Each failed dependency is named with one suggested fix; the process returns non-zero if a required service is unavailable.

### PL-008 — Create a tiny retrieval smoke set

- **Purpose:** Make search changes testable against stable, understandable examples.
- **Do:** Write 8–10 theme/mood queries in Cantonese and/or the language used by the corpus. For each, record a few expected song IDs or artists after a quick human check.
- **Files to amend/create:** `tests/fixtures/retrieval_smoke_cases.json` and `docs/evidence/PL-008-smoke-set-notes.md`.
- **Archive:** `tests/fixtures/retrieval_smoke_cases.json` and a note explaining that it is a smoke set, not a statistically valid benchmark.
- **Verify:** The JSON validates, every referenced song ID exists in the audited database, and no full lyrics are stored in the fixture.

## Phase 1 — Turn search code into playlist retrieval capabilities

### PL-009 — Model playlist input

- **Purpose:** Give the API and workflow one shared definition of a valid request.
- **Do:** Create `PlaylistRequest` with theme, song count, mood list, scenario, preferred artists, avoid artists/terms, and variability from 0 to 1. Add friendly validation messages and safe limits such as 1–50 songs.
- **Files to amend/create:** `pop_can/playlist/__init__.py`, `pop_can/playlist/models.py`, and `tests/unit/playlist/test_request_models.py`.
- **Archive:** `pop_can/playlist/models.py` and focused validation tests.
- **Verify:** Tests accept the example request from the scope and reject blank themes, invalid counts, and variability outside 0–1.

### PL-010 — Model candidates, scores, and playlist output

- **Purpose:** Stop passing loose dictionaries between workflow stages.
- **Do:** Add models for song summary, lyric passage, retrieval signals, evaluated candidate, playlist track, validation result, and final playlist.
- **Files to amend/create:** `pop_can/playlist/models.py` and `tests/unit/playlist/test_output_models.py`.
- **Archive:** Model code plus serialization tests with one small fictional example.
- **Verify:** A final playlist round-trips through JSON without losing IDs, ordering, scores, or explanations.

### PL-011 — Add `get_song` to a repository layer

- **Purpose:** Retrieve complete information for one selected song without giving an AI model raw database access.
- **Do:** Create a `SongRepository` that joins curated song and credit tables and returns one typed song by ID. Make “not found” explicit.
- **Files to amend/create:** `pop_can/catalog/__init__.py`, `pop_can/catalog/song_repository.py`, and `tests/unit/catalog/test_song_repository.py`.
- **Archive:** `pop_can/catalog/song_repository.py` and unit tests with a fake database cursor.
- **Verify:** The query is parameterized, returns singers and metadata once, and a missing ID has a tested result.

### PL-012 — Add artist lookup and name resolution

- **Purpose:** Convert user-entered artist names into stable IDs for filters and preference scoring.
- **Do:** Add exact normalized lookup first, followed by a small list of suggestions for near matches. Do not silently replace an ambiguous name.
- **Files to amend/create:** `pop_can/catalog/song_repository.py` and `tests/unit/catalog/test_artist_lookup.py`.
- **Archive:** Repository methods and tests for exact, case/spacing-normalized, missing, and ambiguous names.
- **Verify:** A known artist resolves to one ID; ambiguous or missing inputs return clear suggestions instead of a random match.

### PL-013 — Return typed text-search hits

- **Purpose:** Preserve Elasticsearch scores and metadata for later ranking.
- **Do:** Replace the application-facing loose dictionaries with `SongCandidate`/signal models while keeping a narrow compatibility wrapper if current callers need it.
- **Files to amend/create:** `pop_can/search/text_search.py`, `pop_can/playlist/models.py`, and `tests/unit/search/test_text_search.py`.
- **Archive:** Text-search changes and mocked Elasticsearch tests.
- **Verify:** A test hit retains song ID, title, singers, text score, and display metadata; lyrics are not returned by default.

### PL-014 — Return relevant lyric passages

- **Purpose:** Evaluate a song using the matching part of its lyrics instead of sending every full lyric to the model.
- **Do:** Add Elasticsearch highlighting for lyrics and description, strip highlight markup into safe short passages, and cap passage count and characters.
- **Files to amend/create:** `pop_can/search/text_search.py`, `pop_can/playlist/models.py`, and `tests/unit/search/test_lyric_passages.py`.
- **Archive:** Search query changes, passage-cleaning helper, and tests for empty/multiple highlights.
- **Verify:** A query returns bounded plain-text passages, falls back to a short description when no highlight exists, and never exceeds the configured limit.

### PL-015 — Add artist filters to text search

- **Purpose:** Support preferred and avoided artists during candidate retrieval.
- **Do:** Add optional include/exclude singer IDs or normalized names to the Elasticsearch bool query without changing unfiltered behavior.
- **Files to amend/create:** `pop_can/search/text_search.py` and `tests/unit/search/test_text_search_filters.py`.
- **Archive:** Search method changes and query-shape tests.
- **Verify:** Tests show include and exclude clauses are correct, and the existing unfiltered query still works.

### PL-016 — Preserve semantic-search scores and filters

- **Purpose:** Let downstream ranking understand why a vector result was retrieved.
- **Do:** Return a typed semantic signal with cosine score. Add optional artist include/exclude filtering in the SQL before the result limit.
- **Files to amend/create:** `pop_can/search/vector_search.py`, `pop_can/playlist/models.py`, and `tests/unit/search/test_vector_search.py`.
- **Archive:** `vector_search.py` changes and SQL-facing tests.
- **Verify:** The SQL remains parameterized, model name remains scoped, filter behavior is tested, and an unfiltered call keeps its old result order.

### PL-017 — Make hybrid fusion explainable

- **Purpose:** Keep lexical rank, semantic rank, and RRF score instead of discarding how a candidate was found.
- **Do:** Update RRF fusion to attach component ranks/scores, use a deterministic tie-breaker, and deduplicate by song ID.
- **Files to amend/create:** `pop_can/search/hybrid_search.py`, `pop_can/playlist/models.py`, and `tests/unit/search/test_hybrid_search.py`.
- **Archive:** Hybrid-search changes and small pure unit tests using hand-written ranked lists.
- **Verify:** Tests calculate known RRF results, duplicate IDs appear once, ties are stable, and neither source list is mutated.

### PL-018 — Add `get_similar_songs`

- **Purpose:** Give the workflow an optional way to fill a thin candidate pool from a strong seed song.
- **Do:** Read the stored embedding for a song ID and retrieve nearest neighbors, excluding the seed and any avoided artists.
- **Files to amend/create:** `pop_can/search/vector_search.py`, `pop_can/catalog/song_repository.py`, and `tests/unit/search/test_similar_songs.py`.
- **Archive:** Repository/search method and tests for found, missing, and unembedded seeds.
- **Verify:** The seed never appears in its own results and a missing embedding returns a clear empty/typed outcome.

### PL-019 — Build retrieval queries from a playlist request

- **Purpose:** Search several useful angles instead of stuffing every requirement into one weak query.
- **Do:** Deterministically create a small query plan: theme, theme+mood, theme+scenario, and optional preferred-artist query. Cap it at a configured number.
- **Files to amend/create:** `pop_can/playlist/retrieval.py` and `tests/unit/playlist/test_query_plan.py`.
- **Archive:** `pop_can/playlist/retrieval.py` query builder and table-driven tests.
- **Verify:** The scope’s example produces predictable, non-empty, deduplicated queries and does not invent absent preferences.

### PL-020 — Build and cap the candidate pool

- **Purpose:** Favor recall while keeping model evaluation bounded.
- **Do:** Run the query plan, merge by song ID, combine retrieval signals/passages, and cap the pool at a configured 30–100 candidates using a stable rule.
- **Files to amend/create:** `pop_can/playlist/retrieval.py` and `tests/unit/playlist/test_candidate_pool.py`.
- **Archive:** Candidate-pool builder and fake-search tests.
- **Verify:** Overlapping searches produce one candidate per song, all signals survive, and the cap is always honored.

### PL-021 — Add a retrieval service integration test

- **Purpose:** Prove all retrieval pieces work together before adding model cost and complexity.
- **Do:** Wire repositories, text search, vector search, hybrid fusion, query planning, filtering, and pooling behind `CandidateRetriever`.
- **Files to amend/create:** `pop_can/playlist/retrieval.py`, `tests/integration/test_candidate_retriever.py`, and `docs/evidence/PL-021-retrieval-integration.md`.
- **Archive:** `tests/integration/test_candidate_retriever.py` and a redacted evidence note with IDs/scores only.
- **Verify:** Against local services, one smoke query returns a unique, bounded pool with passages and component scores; rerunning it is stable enough to diagnose changes.

## Phase 2 — Build the evaluation and playlist workflow

### PL-022 — Define the model gateway contract

- **Purpose:** Keep the workflow independent from Jev, Gemini, OpenAI, or a local OpenAI-compatible server.
- **Do:** Define a small interface for structured generation with system text, user text, a Pydantic response model, model name, timeout, and usage metadata.
- **Files to amend/create:** `pop_can/ai/__init__.py`, `pop_can/ai/base.py`, and `tests/unit/ai/test_gateway_contract.py`.
- **Archive:** `pop_can/ai/base.py` and a contract test using a tiny fake implementation.
- **Verify:** Workflow code can request a typed response without importing a vendor SDK.

### PL-023 — Adapt the provider-neutral response types

- **Purpose:** Reuse proven harness ideas without copying the full agent framework.
- **Do:** Adapt only the needed message, response, usage, and provider protocol concepts from `/Users/sunnywong/sandbox_try/agent/providers/base.py`. Simplify them for single-turn structured workflow calls.
- **Files to amend/create:** `pop_can/ai/types.py`, `tests/unit/ai/test_types.py`, and `docs/adr/0001-playlist-workflow-and-harness-reuse.md`.
- **Archive:** `pop_can/ai/types.py`, tests, and an ADR note naming the source file and deliberate simplifications.
- **Verify:** Types serialize cleanly and contain no imports from `sandbox_try` or its agent loop.

### PL-024 — Add one real structured-output provider

- **Purpose:** Let the MVP call the selected hosted model through the gateway.
- **Do:** Adapt either the Gemini provider already used by this repo’s dependencies or the provider selected by the team. Support Pydantic structured output, timeouts, and usage extraction only.
- **Files to amend/create:** `pop_can/ai/providers/__init__.py`, `pop_can/ai/providers/gemini.py` (or one selected-provider equivalent), `tests/unit/ai/test_provider.py`, `.env.example`, and `pyproject.toml` only if a missing SDK dependency is required.
- **Archive:** One provider adapter, mocked SDK tests, and required environment variable names.
- **Verify:** A mocked valid response becomes the requested Pydantic model; invalid structured output raises a clear typed error.

### PL-025 — Add retry and fallback policy

- **Purpose:** Handle temporary model failures without hiding permanent prompt/schema bugs.
- **Do:** Adapt the small useful portion of `sandbox_try/agent/llm_service.py`: bounded retries with backoff for retryable failures and optional provider/model fallback. Keep total attempt and timeout limits explicit.
- **Files to amend/create:** `pop_can/ai/service.py`, `pop_can/ai/errors.py`, and `tests/unit/ai/test_service.py`.
- **Archive:** `pop_can/ai/service.py` and tests for retryable, non-retryable, fallback, and exhausted cases.
- **Verify:** Tests prove the maximum number of calls, no retry on validation errors, and preserved usage/error details.

### PL-026 — Add a fake model gateway

- **Purpose:** Make almost all workflow and API tests fast, free, and deterministic.
- **Do:** Create a configurable fake that returns queued typed responses and records requests.
- **Files to amend/create:** `tests/fakes/__init__.py`, `tests/fakes/fake_model_gateway.py`, and `tests/unit/ai/test_fake_model_gateway.py`.
- **Archive:** `tests/fakes/fake_model_gateway.py` and its unit tests.
- **Verify:** A test can assert exact prompt inputs, return a typed object, and simulate timeout or malformed output without a network call.

### PL-027 — Normalize structured form input

- **Purpose:** Avoid spending an LLM call when the frontend already sends structured fields.
- **Do:** Normalize whitespace, split/deduplicate artist names and moods, map the variability slider (whole numbers from 1 to the length of `form_variability_levels`), and produce a validated `PlaylistRequest` deterministically from a `PlaylistFormInput`. `PlaylistRequest` stays the one downstream request type.
- **Files to amend/create:** `pop_can/playlist/normalizer.py`, `pop_can/playlist/models.py`, `pop_can/config.py`, `config.toml`, and `tests/unit/playlist/test_normalizer.py`.
- **Archive:** Normalizer code and table-driven tests.
- **Verify:** The project-scope example normalizes exactly as documented, duplicates disappear, and empty optional fields become consistent empty values.

### PL-028 — Parse a natural-language request

- **Purpose:** Support the future single-text input described in the scope without changing downstream workflow types.
- **Do:** Add a structured-output prompt that extracts the same `PlaylistRequest` model. Include current defaults and limits in the prompt, and keep this path separate from form normalization.
- **Files to amend/create:** `pop_can/playlist/parser.py`, `pop_can/playlist/prompts/requirement_parser.txt`, and `tests/unit/playlist/test_parser.py`.
- **Archive:** Parser, prompt text, and fake-gateway tests using three example sentences.
- **Verify:** Tests correctly extract theme, moods, scenario, count, artists, avoid rules, and variability; missing details use documented defaults.

### PL-029 — Define song-evaluation output and prompt

- **Purpose:** Make “good match” measurable and machine-readable.
- **Do:** Define what the Strands decider is sent and returns for one song. The request is sent as `state` (the request, the song and its passages) with one guiding question each for theme, mood and scenario, each rated against five levels of agreement (a `score` question); the answer is where the song falls between the levels, which code turns into a 0–1 score (0 is the lowest level, 1 the highest). A fourth, always-asked question, `qualification`, is a yes/no (`noul`) question whose wording holds the criteria for disqualifying a song (unsuitable content; clearly unrelated to or the opposite of the request); its answer is the probability of yes. There is no `overall` score. The artist preference is computed in code from the singers and does not decide the match. Code, not the model, derives `match` from the scores with `match_min_qualification` and `match_min_dimension` in `config.toml`, so the limits can change without evaluating again. The decider returns no reason or evidence IDs, so `EvaluatedCandidate` has neither; the candidate keeps the passages that were shown.
- **Files to amend/create:** `pop_can/agent/decider.py` (the decider's wire format), `pop_can/playlist/evaluation.py` (state, questions and answers to `EvaluatedCandidate`), `pop_can/playlist/models.py`, `pop_can/playlist/prompts/__init__.py`, `pop_can/playlist/prompts/song_evaluator.toml`, `pop_can/config.py`, `config.toml`, `tests/unit/test_config.py`, `tests/unit/agent/test_decider.py`, `tests/unit/playlist/test_evaluation.py`, `tests/unit/playlist/test_evaluation_models.py`, and `tests/unit/playlist/test_output_models.py`.
- **Archive:** Decider wire types, the playlist evaluation module, the questions file, the match rule, and tests for score ranges, answers that do not match the questions asked, and match boundaries.
- **Verify:** Scores outside 0–1 and answers that do not match the questions asked are rejected; the documented response shape parses; the same answers match or not depending only on the configured limits.

### PL-030 — Implement the Jev evaluator adapter

- **Purpose:** Isolate the unknown/external Jev contract from the rest of the system.
- **Do:** Implement `SongEvaluator` over the Strands decider's HTTP API (`POST /v1/systemone`), which a local `strands-decider serve` and a hosted Jev-style service share. `pop_can/agent/decider.py` holds the generic `Decider` protocol, `DeciderError` and `HttpDecider`; `pop_can/playlist/evaluator.py` joins them to `evaluation.py` and turns every failure into an `EvaluatorError` with a `retryable` flag. Reuse `classify_error`. Changing to the hosted API should need only `DECIDER_URL`, `DECIDER_API_KEY` and `EVALUATOR_MODEL`; archive what is still unverified about it as blockers.
- **Files to amend/create:** `pop_can/agent/decider.py`, `pop_can/playlist/evaluator.py`, `pop_can/config.py`, `config.toml`, `.env.example`, `tests/unit/agent/test_decider.py`, `tests/unit/playlist/test_evaluator.py`, `tests/integration/test_song_evaluator.py`, `tests/unit/test_config.py`, and `docs/evidence/PL-030-jev-contract.md`.
- **Archive:** The adapter, its tests, and `docs/evidence/PL-030-jev-contract.md` with the verified contract, the open Jev items and the measurements, and no credentials.
- **Verify:** One candidate plus its passages returns a typed score from a real decider; a timeout, a refused connection, an error status or an unreadable reply becomes a `DeciderError` and then an `EvaluatorError`, and no URL, key or reply body appears in a message or traceback.

### PL-031 — Limit and run candidate evaluation

- **Purpose:** Evaluate enough candidates without runaway requests, and without waiting on a decider that is down.
- **Do:** Add `SongEvaluator.evaluate_many(request, candidates)`, a sequential loop over `evaluate`. It evaluates at most `ceil(song_count × evaluator_candidates_per_song)` candidates from the front of the pool (best first), never more than the pool holds. A song that fails is listed with its `retryable` flag and does not stop the rest; `evaluator_max_consecutive_failures` failures in a row stop the batch. It returns a `BatchEvaluation` (results and failures in pool order, plus how many candidates were skipped). A missing guiding question is a setup error and is raised. Left out on purpose: batching (one decider call scores one song), a passage or character cap (retrieval already limits passages; only a song found by semantic search alone carries full lyrics), usage totals (PL-038 adds up each result's usage) and concurrency (PL-030 measured no speedup on the local decider; `HttpDecider` is safe to call from threads, so it can be added to `evaluate_many` after re-measuring on the target setup).
- **Files to amend/create:** `pop_can/playlist/evaluator.py`, `pop_can/config.py`, `config.toml`, `tests/unit/test_config.py` and `tests/unit/playlist/test_evaluator.py` (which already holds the fake decider and helpers).
- **Archive:** `evaluate_many`, the two settings (`evaluator_candidates_per_song` = 1.5, at least 1; `evaluator_max_consecutive_failures` = 3; both uncalibrated), and tests for the limit, order, partial failure and total failure.
- **Verify:** With 10 songs asked for and 40 candidates exactly 15 are evaluated and 25 skipped; results keep pool order and song ids; a failed song carries its `retryable` flag; three failures in a row stop the batch; fewer candidates than the limit are all evaluated.

### PL-032 — Add configurable score weighting

- **Purpose:** Rank candidates without burying experimental weights in code.
- **Do:** Rank matched songs only (the caller filters out non-matches) by the weighted average of the theme, mood and scenario scores. Two sets of named weights in `config.toml`, one for the lowest and one for the highest request variability, are interpolated by where the request's variability lies in its range, so a higher variability puts more weight on mood. A mood or scenario the request did not ask about drops out and the other weights share its place. The qualification and artist preference are not part of the total. Weights are non-negative (theme above 0) and need not add up to 1, because the average divides by their sum. Equal scores are ordered by song id. Replacing the evaluator's `overall` question with the yes/no `qualification` question (see PL-029) was done here too.
- **Files to amend/create:** `pop_can/playlist/ranking.py`, `pop_can/config.py`, `config.toml` (tuning values live there, not in `.env.example`), `pop_can/playlist/models.py`, `pop_can/playlist/evaluation.py`, `pop_can/playlist/prompts/song_evaluator.toml`, `tests/unit/playlist/test_ranking.py`, `tests/unit/test_config.py`, and the evaluation, evaluator and output-model tests that mentioned `overall`.
- **Archive:** `pop_can/playlist/ranking.py`, the six `ranking_weight_*` settings and `match_min_qualification`, arithmetic tests, and the `noul` note in `docs/evidence/PL-030-jev-contract.md`.
- **Verify:** Hand-calculated examples match the code, tie-breaking is stable, changing one configured weight changes only the scores it takes part in, and a request's variability shifts weight from theme to mood.

### PL-033 — Create the deterministic playlist composer

- **Purpose:** Choose, order and describe the final playlist in plain code, so the same ranked songs always give the same playlist, at no model cost. This is the composer the workflow uses; there is no model-written composer.
- **Do:** Add `PlaylistComposer(settings).compose(request, ranked)`, which takes the matched, ranked songs (PL-032) and returns a `PlaylistDraft` (title, description and tracks). The workflow validates the draft and wraps it in a `FinalPlaylist`. Left out on purpose: any model call, album, style or similarity diversity, any ordering of the tracks (order does not matter in the MVP, so they stay in the order they were chosen), and checking the result (PL-034).
  - **Select:** Choose `song_count` songs one at a time, each time the song with the highest adjusted score: its ranking score minus a repeat penalty times the number of songs already chosen by its most-represented singer. The penalty is interpolated by the request's variability like the ranking weights (`variability_position`): none at the lowest variability, so a familiar request gets the best-scoring songs, and the most at the highest, so a surprising request prefers a new artist to a better-scored repeat.
  - **Cap and avoid:** An artist may have at most `artist_cap(song_count, settings)` songs, which is `max(1, floor(song_count × playlist_artist_max_share))`; a song counts toward each of its singers. A song by an avoided artist (names compared case-insensitively) is skipped however high it scores, although retrieval already leaves such artists out. `artist_cap` is public so that PL-034 checks against the same number.
  - **Text:** The title is the theme. The description states the song count and the requested theme, moods and scenario. Each explanation gives the percentage the song scored for each dimension the request asked about and names the singer if they are a preferred artist. All three come from fixed templates in English.
  - **Same input, same output:** Equal scores go to the lower song id, and the order the ranked songs arrive in does not matter.
  - **Too few songs:** If fewer than `song_count` songs can be chosen, because too few songs matched or too many are by the same artists, raise `NotEnoughCandidatesError` carrying `requested`, `available`, `matched` and `artist_cap` and a message that names the cap. A short playlist is never returned.
- **Files to amend/create:** `pop_can/playlist/composer.py`, `pop_can/playlist/models.py` (`PlaylistDraft`), `pop_can/config.py`, `config.toml`, `tests/unit/test_config.py`, `tests/unit/playlist/test_output_models.py` and `tests/unit/playlist/test_composer.py`.
- **Archive:** `PlaylistComposer`, `artist_cap`, `NotEnoughCandidatesError`, `PlaylistDraft`, the three settings in `config.toml` (`playlist_artist_max_share` = 0.3, above 0 and at most 1; `playlist_artist_repeat_penalty_at_min_variability` = 0.0 and `playlist_artist_repeat_penalty_at_max_variability` = 0.15, both at least 0; all uncalibrated, so recheck them with the first human-reviewed baseline, PL-055), and the tests.
- **Verify:** With enough songs it returns exactly `song_count` unique songs and no artist has more than the cap; an avoided artist's top-scoring song is never chosen; the lowest variability picks the top songs by score and the highest prefers a new artist to a better-scored repeat; every permutation of the input gives the same playlist; fewer choosable songs than asked for raises `NotEnoughCandidatesError` with both counts; every explanation is non-blank; the module imports nothing but the standard library and three project modules (config, models, ranking), so it calls no model or network.

### PL-034 — Add the playlist validator

- **Purpose:** Decide in code, without calling a decider or a model, whether the composed playlist can be handed back. This card also replaces the old model review (PL-035) and the old revision module (PL-036).
- **Do:** Add `PlaylistValidator.validate(request, draft)`, which answers ok or not ok and nothing else. A draft with exactly `song_count` tracks is ok. A missing draft (the composer could not fill the playlist) or a draft with another number of tracks gives one `WRONG_SONG_COUNT` issue. The validator decides nothing about what happens next; the workflow does (PL-037). `FinalPlaylist` gets `standards_lowered`, so the page can say that the standard was lowered. Left out on purpose: checks for duplicate songs, extra songs, avoided artists, the artist cap, pool membership and required fields, because the deterministic composer guarantees them by construction and its tests prove it, so they could never fail; any decider or model call; and any method that revises the request. The unused `IssueCode` members from PL-010 are left in place.
- **Files to amend/create:** `pop_can/playlist/validator.py`, `pop_can/playlist/models.py`, `tests/unit/playlist/test_validator.py`, and `tests/unit/playlist/test_output_models.py`.
- **Archive:** `pop_can/playlist/validator.py` and its tests.
- **Verify:** A complete draft passes; a missing draft and a draft with too few or too many tracks each give one `WRONG_SONG_COUNT` issue; the module imports only the standard library and `pop_can.playlist.models`.

### PL-035 — Dropped: playlist-level model evaluation

- **Why:** The validator calls no decider or model (PL-034), so there is no reviewer, no reviewer prompt and no `playlist_min_acceptance` setting. The number is kept so that later cards do not move.

### PL-036 — Dropped as a separate card: one bounded revision pass

- **Why:** The second attempt is orchestration, not validation, so the workflow owns it (PL-037). A reviewer's "drop these songs" fixes are gone too, because the deterministic composer cannot produce duplicate or extra songs. The number is kept so that later cards do not move.

### PL-037 — Assemble `PlaylistWorkflow`

- **Purpose:** Provide one application service that runs a validated request through retrieve, evaluate and compose, checks the result, and tries once more at a lower standard if the playlist is not complete.
- **Do:** The workflow is an ordered list of stages over one immutable state, so a part is added or removed by editing the list.
  - **The tray and the stations (`stages.py`):** `WorkflowState` holds `request`, `pool`, `evaluated` (by song id, kept from one attempt to the next), `draft` and `compose_error`. Each `Stage` names the slots it `requires` and `provides` and returns a changed copy of the state. `RetrieveStage` finds the pool. `EvaluateStage` sends only the songs not yet scored to the decider, then judges `match` again for every scored song with its own settings. `ComposeStage` keeps the matches, ranks them (`rank_candidates`) and composes; when the composer cannot fill the playlist it leaves no draft and keeps the composer's message. What each stage needs from outside is a small protocol (`Retriever`, `Evaluator`, `Composer`), so tests plug in fakes.
  - **The foreman (`workflow.py`):** `PlaylistWorkflow(build_stages, validator, settings)` builds the stage list from a function of the settings and checks it (`check_assembly`): unique names, known slots, every `requires` provided by an earlier stage, and a `draft` at the end. `run(request)` runs the stages, asks the validator, and returns a `FinalPlaylist` or raises `WorkflowFailed` (a code, a safe message and a `retryable` flag). `PlaylistWorkflow.from_settings` assembles the standard list on the real services, sharing one retriever and one decider connection.
  - **The second attempt:** if the validator says not ok and `revision_limit` (0 or 1) allows it, `lowered_standards(settings)` gives a copy of the settings with `match_min_dimension` replaced by `revision_match_min_dimension` (0.3) and `evaluator_candidates_per_song` by `revision_candidates_per_song` (3.0). The stages are built again from it and run again, keeping the songs already scored. The qualification limit and the request are not changed. Both new settings are in `config.toml`, validated so that the standard can only go down and the look can only go wider, and uncalibrated: recheck them with PL-055.
  - **Left out on purpose:** the form normalizer (the API runs it before the workflow), tracing and progress (PL-038 and PL-042 hook in at the stage loop), decider usage totals, a model review, and an export from `pop_can/playlist/__init__.py`, which would import the search and database code with every import of the package. The workflow runs without a validator too: any composed draft is then accepted, and a missing draft still gets the second attempt.
- **Files to amend/create:** `pop_can/playlist/stages.py`, `pop_can/playlist/workflow.py`, `pop_can/config.py`, `config.toml`, `tests/unit/test_config.py`, `tests/unit/playlist/test_stages.py`, `tests/unit/playlist/test_workflow.py`, and `tests/integration/test_playlist_workflow.py` (skipped when the services are not running).
- **Archive:** `stages.py`, `workflow.py`, the two settings, and the unit and integration tests.
- **Verify:** With the real stages, evaluator, composer and validator over a fake retriever and a scripted fake decider: a request whose songs meet the usual standard is accepted at once; a request with too few matches succeeds on the second attempt, the songs scored in the first attempt are not sent to the decider again, and the qualification limit still keeps out a disqualified song; a request that is still short after the second attempt raises `WorkflowFailed` carrying the composer's message, after exactly two composer calls; `revision_limit = 0` allows one attempt; a validator that always rejects is asked at most twice; a decider that is down fails at once without a second attempt; the same request gives the same playlist; a stage added to the list changes the result without any change to the workflow; and a removed or misordered stage is reported when the workflow is built.

### PL-038 — Trace workflow stages and usage

- **Purpose:** Make retrieval quality, latency, calls, retries, and cost diagnosable.
- **Do:** Trace one run as a `workflow` span with a child span for every stage and for every validator check, named after the stage and tagged with the attempt, so a stage added to the list is traced without further work. Phoenix is only where the spans are shown: the code uses OpenTelemetry and OpenInference through `get_tracer`, so tests need no Phoenix.
  - **Workflow and stage spans:** the `workflow` span holds the request id (when one is bound), song count, variability, outcome, whether the standard was lowered and, on failure, the failure code and `retryable` flag. `retrieve` holds the pool size, `evaluate` the songs reused, scored, failed and skipped and the summed input and output tokens, `compose` the matched songs and the tracks, and `validate` whether it passed and the issue codes. Duration is the span's own.
  - **Decider call spans:** each decider call is an `llm` span under `evaluate` with the model, prompt and completion tokens (`llm.token_count.*`, which Phoenix adds up the tree), the decider's own latency and the song id. The decider's answers (the score and legend for each dimension and the qualification) are the span's output as JSON, so Phoenix shows each song's scores beside its call. A rate-limited wait is an event on the call, so the number of retries is the number of events. The request sent to the decider (the state and the guiding questions, exactly the body of the HTTP call; the API key travels in a header and is not in it) is the span's input as JSON, so Phoenix shows the prompt beside the answers. The state holds the lyric passages, so a decider call span is the one place lyric text enters a trace; every other span holds counts, ids and codes. A song found only by semantic search carries its full lyrics, so its call span is large. Recording the input was chosen on 2026-10-19; if traces ever leave this machine, put it behind an off-by-default setting in `.env` first. The stage totals use their own names (`evaluate.input_tokens`) so that Phoenix does not count a call's tokens twice.
  - **Exporter fix:** `setup_tracing` now exports in batches and over HTTP. `register()` otherwise ignores the port in `PHOENIX_COLLECTOR_ENDPOINT` and sends gRPC to port 4317, which a Phoenix that publishes only 6006 never receives; and it exports every span synchronously, which a slow Phoenix would turn into a slow workflow.
  - **Phoenix in Compose and the example command:** `docker-compose.yml` has a `phoenix` service (image pinned to `version-20.21.2`, UI and trace endpoint on `127.0.0.1:6006`, a `phoenix_data` volume, a health check that runs the image's own Python because it has no shell) behind the `tracing` profile, so `docker compose up -d` does not start it; start it with `docker compose --profile tracing up -d phoenix`. `scripts/run_workflow.py` runs the real workflow once from the command line (the example is in its docstring) and prints the playlist, the request id and where the trace is. The `check_services` hint now names the Compose command. PL-051 still owns the API service.
  - **Left out on purpose:** workflow-level token totals (Phoenix adds up the call spans), cost (the local decider has no price; set a price per model in Phoenix once a hosted model is chosen), a span for each attempt, and moving the project name out of `tracing.py` (PL-039 calls `setup_tracing`).
- **Files to amend/create:** `pop_can/playlist/workflow.py`, `pop_can/playlist/stages.py`, `pop_can/playlist/evaluator.py`, `pop_can/agent/decider.py`, `pop_can/monitoring/tracing.py`, `docker-compose.yml`, `scripts/run_workflow.py`, `scripts/check_services.py`, `.env.example`, `pyproject.toml` (mypy must name test files from the repository root, because one test module imports the fakes of another), and `tests/unit/monitoring/test_workflow_tracing.py`.
- **Archive:** The tracing changes and a test over an in-memory span exporter with the tracers replaced, so no global provider is touched.
- **Verify:** Over the fake retriever and a metered fake decider: one root `workflow` span with a child for each stage and check, and a decider call span under `evaluate` for every call; the counts and summed tokens match; a second attempt has its own spans and reuses the songs already scored; a decider that is down and a run that is still short end in an error status with the failure code; a rate-limited call records its wait; and the lyric text the fake decider is shown appears in the input of every decider call span and in no other span. Checked on 2026-10-19 against Phoenix 20.21.2 with the real retriever and the local decider (`song_count` 2): 23 spans in one trace, the searches nested under `retrieve` and three `llm` call spans under `evaluate`; the stage totals equal the sum of the calls, and Phoenix's cumulative counts on the `workflow` span (2,627 prompt, 12 completion) match them, so nothing is counted twice.

## Phase 3 — Expose the workflow as a small web application

### PL-039 — Create the FastAPI application factory

- **Purpose:** Start an API without constructing heavy models during import or tests.
- **Do:** Add an app factory with dependency wiring, lifespan setup, exception handlers, `/health/live`, and `/health/ready`.
- **Files to amend/create:** `pop_can/api/__init__.py`, `pop_can/api/app.py`, `pop_can/api/dependencies.py`, `pyproject.toml`, and `tests/unit/api/test_health.py`.
- **Archive:** `pop_can/api/app.py`, package files, and health endpoint tests.
- **Verify:** The app imports without loading the embedding model; liveness returns 200; readiness reports each required dependency truthfully.

### PL-040 — Define the API contract

- **Purpose:** Give frontend and backend developers stable request, job, and result shapes.
- **Do:** Define create-job, job-status, failure, and playlist-result response models and document status values.
- **Files to amend/create:** `pop_can/api/models.py`, `docs/api.md`, and `tests/unit/api/test_openapi.py`.
- **Archive:** `pop_can/api/models.py`, OpenAPI assertions, and one example payload in `docs/api.md`.
- **Verify:** FastAPI’s generated OpenAPI contains all fields, enums, limits, and response codes expected by the examples.

### PL-041 — Add an in-memory job store

- **Purpose:** Let the browser show progress while a playlist is generated.
- **Do:** Store job ID, status, current stage, timestamps, result, and a safe error summary behind a lock. Document that it is single-process and non-durable.
- **Files to amend/create:** `pop_can/api/jobs.py` and `tests/unit/api/test_jobs.py`.
- **Archive:** `pop_can/api/jobs.py` and unit tests for create, update, complete, fail, and missing ID.
- **Verify:** State transitions are validated and two test threads cannot corrupt the same job.

### PL-042 — Run playlist generation in the background

- **Purpose:** Return quickly from form submission while the workflow continues.
- **Do:** Add `POST /api/playlists` that validates input, creates a job, starts the workflow with FastAPI background execution, and updates stage/status.
- **Files to amend/create:** `pop_can/api/routes.py`, `pop_can/api/app.py`, `pop_can/api/dependencies.py`, and `tests/unit/api/test_create_playlist.py`.
- **Archive:** Route code and API tests using a fake workflow.
- **Verify:** The endpoint returns `202` and a job ID, invalid input returns `422`, and a fake completion updates the stored result.

### PL-043 — Add status and result endpoints

- **Purpose:** Let the frontend poll safely and show useful failures.
- **Do:** Add `GET /api/playlists/{job_id}` with pending/running/completed/failed responses and `404` for unknown IDs. Keep internal exception details out of the response.
- **Files to amend/create:** `pop_can/api/routes.py`, `pop_can/api/models.py`, and `tests/unit/api/test_playlist_status.py`.
- **Archive:** Route code and tests for every status.
- **Verify:** Completed jobs return the typed playlist, failed jobs return a safe message plus request ID, and unknown jobs return `404`.

### PL-044 — Build the basic playlist form

- **Purpose:** Give a user the smallest usable interface early.
- **Do:** Add a server-rendered/static page with theme, mood, scenario, song count, preferred artists, avoid, and variability fields. Use real labels and short examples.
- **Files to amend/create:** `pop_can/web/index.html`, `pop_can/web/styles.css`, `pop_can/api/app.py`, and `docs/evidence/PL-044-form.png`.
- **Archive:** `pop_can/web/index.html`, CSS, and a screenshot in `docs/evidence/PL-044-form.png`.
- **Verify:** Every scope field is present, required fields are marked, labels focus their inputs, and the page works without JavaScript up to the point of submission guidance.

### PL-045 — Add client-side input help

- **Purpose:** Catch easy mistakes before a request reaches the server.
- **Do:** Add accessible validation for blank theme/count bounds, explain comma-separated artists/avoid values, display the variability meaning, and keep server validation authoritative.
- **Files to amend/create:** `pop_can/web/index.html`, `pop_can/web/styles.css`, `pop_can/web/app.js`, and `docs/evidence/PL-045-client-validation.md`.
- **Archive:** Frontend script/CSS changes and small DOM tests if a JS test setup already exists; otherwise archive manual cases.
- **Verify:** Keyboard-only checks can reach every field, invalid values show beside the right input, and valid data matches the API request shape.

### PL-046 — Submit and poll for progress

- **Purpose:** Connect the form to the background job API.
- **Do:** Submit JSON, prevent duplicate submits, poll with a bounded interval, show the current workflow stage, and stop polling on complete/fail or after a client timeout.
- **Files to amend/create:** `pop_can/web/app.js`, `pop_can/web/index.html`, and `docs/evidence/PL-046-progress.md`.
- **Archive:** Frontend JavaScript and `docs/evidence/PL-046-progress.md` with tested state transitions.
- **Verify:** Mocked API responses show pending, running, completed, failed, and network-error states without duplicate jobs or endless polling.

### PL-047 — Render the final playlist

- **Purpose:** Display the product promised by the scope, not raw workflow JSON.
- **Do:** Render title, description, numbered songs, artists, artwork when available, safe YouTube links when available, and “why it fits” text. Treat all returned text as text, not HTML.
- **Files to amend/create:** `pop_can/web/app.js`, `pop_can/web/index.html`, `pop_can/web/styles.css`, and `docs/evidence/PL-047-playlist.png`.
- **Archive:** Rendering code/styles and a screenshot using fictional/fake data.
- **Verify:** Exactly N tracks render in order, missing image/link fields degrade cleanly, and injected HTML in a title is displayed harmlessly as text.

### PL-048 — Polish loading, error, mobile, and accessibility states

- **Purpose:** Make the MVP pleasant and understandable outside the happy path.
- **Do:** Add a visible focus state, status announcements, retry button, empty-state copy, mobile layout, reduced-motion behavior, and color contrast checks.
- **Files to amend/create:** `pop_can/web/index.html`, `pop_can/web/styles.css`, `pop_can/web/app.js`, and `docs/evidence/PL-048-accessibility.md` plus screenshots.
- **Archive:** CSS/HTML changes plus desktop/mobile screenshots and a short accessibility checklist.
- **Verify:** The full flow is usable by keyboard at narrow and desktop widths, failures offer a next action, and automated accessibility scanning has no serious violations.

### PL-049 — Add API-to-workflow integration tests

- **Purpose:** Catch wiring mistakes between HTTP, jobs, and the real workflow service.
- **Do:** Use real workflow orchestration with the real composer and fake retrieval and evaluator dependencies. Test success, success at the lowered standard, not-enough-candidates after the second attempt, and evaluator failure.
- **Files to amend/create:** `tests/integration/test_playlist_api.py`, `tests/fakes/fake_retriever.py`, and any shared fixtures in `tests/conftest.py`.
- **Archive:** `tests/integration/test_playlist_api.py`.
- **Verify:** Tests assert response codes, job terminal states, result shape, and safe errors without calling external services.

### PL-050 — Add one browser smoke test

- **Purpose:** Prove a user can complete the main journey in a real browser.
- **Do:** Add one Playwright test (or the team’s chosen browser tool) that fills the form, submits, observes progress, and sees the expected fake playlist.
- **Files to amend/create:** `tests/e2e/test_playlist_journey.py`, `tests/e2e/conftest.py`, `pyproject.toml`, and `.gitignore` for generated browser artifacts.
- **Archive:** Browser test, fixture server setup, and a failure screenshot configuration.
- **Verify:** The test passes headlessly from a clean checkout and fails with a useful screenshot/trace when a required result element is removed.

## Phase 4 — Evaluate, package, and hand off the MVP

### PL-051 — Add app and Phoenix services to Compose

- **Purpose:** Start the database, search, tracing UI, and web app consistently.
- **Do:** Add the API service, health checks, environment wiring, and dependency order. Keep ETL as a one-shot profile. The optional Phoenix service already exists (PL-038, `tracing` profile); wire the API to it.
- **Files to amend/create:** `docker-compose.yml`, `Dockerfile`, `.dockerignore`, `.env.example`, and `docs/evidence/PL-051-compose-config.md`.
- **Archive:** Compose/Dockerfile changes and redacted `docker compose config` evidence.
- **Verify:** `docker compose config` succeeds; required services become healthy; the API container does not contain secrets baked into its image.

### PL-052 — Add one bootstrap command

- **Purpose:** Replace tribal setup knowledge with one repeatable readiness path.
- **Do:** Add a command that initializes schemas, reports whether ETL data is present, embeds missing songs, builds/refreshes the Elasticsearch index, and runs health checks. Make expensive steps explicit and resumable.
- **Files to amend/create:** `scripts/bootstrap.py`, `Makefile`, `etl.py`, and `docs/evidence/PL-052-bootstrap.md`.
- **Archive:** Script/Make target, help text, and a redacted successful run summary.
- **Verify:** Running it twice is safe; the second run skips unchanged embeddings and does not duplicate songs or search documents.

### PL-053 — Define the evaluation dataset format

- **Purpose:** Measure playlist quality consistently instead of relying only on demos.
- **Do:** Define JSONL records for request, optional must/should-not song IDs or artists, human notes, and language. Add 10 varied requests covering theme, mood, scenario, artist preference, avoid, and variability.
- **Files to amend/create:** `evaluation/__init__.py`, `evaluation/models.py`, `evaluation/requests.jsonl`, and `tests/unit/evaluation/test_dataset.py`.
- **Archive:** `evaluation/requests.jsonl`, schema/model, and validation tests. Do not include full lyrics.
- **Verify:** All 10 records validate and collectively cover every input feature at least once.

### PL-054 — Build the offline evaluation runner

- **Purpose:** Compare workflow changes using repeatable metrics.
- **Do:** Run selected requests and report exact song count, avoided-artist violations, preferred-artist inclusion, duplicate rate, artist diversity, failures, latency, calls, tokens, and estimated cost when pricing is configured.
- **Files to amend/create:** `evaluation/run.py`, `evaluation/metrics.py`, `tests/unit/evaluation/test_metrics.py`, and `.gitignore` for generated evaluation output if needed.
- **Archive:** `evaluation/run.py`, metric tests, and machine-readable output format.
- **Verify:** A fake set produces hand-checkable metric values and the runner can resume/skip already completed request IDs.

### PL-055 — Record the first human-reviewed baseline

- **Purpose:** Establish whether the MVP is useful before tuning weights and prompts.
- **Do:** Run the 10-request set, manually rate song relevance and playlist quality, and note obvious failure patterns. Do not tune during this task.
- **Files to amend/create:** `evaluation/baselines/mvp-001-summary.md` and `evaluation/baselines/mvp-001-results.json`.
- **Archive:** `evaluation/baselines/mvp-001-summary.md` plus machine-readable results containing IDs/scores, not full lyrics or secrets.
- **Verify:** The report includes configuration/commit, completion rate, constraint violations, average human ratings, latency/cost, and the top three next improvements.

### PL-056 — Add operational limits and safe failures

- **Purpose:** Prevent accidental high cost, overload, or oversized model prompts.
- **Do:** Enforce request size, song count, candidate count, passage characters, model attempts, per-stage timeout, one revision, and safe external-error messages. Add basic API rate limiting if this will be internet-accessible.
- **Files to amend/create:** `pop_can/config.py`, `pop_can/playlist/workflow.py`, `pop_can/playlist/evaluator.py`, `pop_can/api/app.py`, `pop_can/api/routes.py`, `tests/unit/test_operational_limits.py`, and `docs/operations.md`.
- **Archive:** Settings/code/tests and a limits table in operations docs.
- **Verify:** One test trips each limit, no test causes an unbounded call loop, and user-facing errors contain a request ID but no secret or raw provider body.

### PL-057 — Add continuous integration

- **Purpose:** Run cheap quality checks on every change.
- **Do:** Configure CI for formatting/lint, type checks, and unit tests. Keep service-heavy, model, and browser tests in a documented separate job or local command until their dependencies are stable.
- **Files to amend/create:** `.github/workflows/ci.yml`, `pyproject.toml`, `Makefile`, and `README.md`.
- **Archive:** CI configuration and status badge/link in the README if appropriate.
- **Verify:** CI passes on the branch and intentionally introducing a lint or unit-test failure makes the correct job fail.

### PL-058 — Expand the README into a real runbook

- **Purpose:** Let a new junior developer run and understand the project without oral instructions.
- **Do:** Document architecture, prerequisites, environment variables, startup, data audit, bootstrap/indexing, tests, web use, tracing, evaluation, common errors, and the single-process job-store limitation.
- **Files to amend/create:** `README.md` and, if a separate diagram improves clarity, `docs/architecture.md`.
- **Archive:** `README.md` and any small linked diagrams. Preserve useful existing logging notes.
- **Verify:** A developer following only the README can reach a healthy API and knows which commands are expensive or require credentials.

### PL-059 — Perform and archive the MVP release smoke test

- **Purpose:** Confirm the deliverable works as one product, not only as isolated tests.
- **Do:** From a clean environment, start services, run readiness/bootstrap, generate two playlists (one basic and one using optional fields), inspect traces, and run the automated suites.
- **Files to amend/create:** `docs/evidence/PL-059-mvp-smoke.md` and two screenshots under `docs/evidence/`.
- **Archive:** `docs/evidence/PL-059-mvp-smoke.md`, two UI screenshots, tested commit/config identifiers, timings, and any accepted limitations. Do not archive lyrics or secrets.
- **Verify:** Both playlists have the requested number of unique songs, obey avoid rules, include explanations, render in the browser, and have traceable workflow stages; all required automated checks pass.

## MVP completion line

The product is an MVP when PL-001 through PL-059 are complete and the release smoke test passes. The first usable vertical slice arrives earlier, after PL-043 with fake dependencies; after PL-050 it is testable through a browser; PL-051 through PL-059 make it reproducible and measurable.

At 45 minutes per card, the full plan is about 44 focused developer-hours. That is a planning estimate, not a deadline. External access problems (Jev credentials/contract, model quota, missing database contents, model download, or Docker resources) should become explicit blocker/follow-up cards rather than making one card grow indefinitely.

## Deliberately deferred work

Do not add these until the workflow baseline is measured:

- Autonomous agent loop or model-decided search iteration.
- Memory, user profiles, accounts, or long-term personalization.
- Scheduler, browser-control tools, sub-agents, or shell sandbox from `sandbox_try`.
- Spotify/Apple Music integration or playback.
- Durable distributed job queue and multi-worker deployment.
- A separate React/Next.js frontend.
- Fine-tuning or training a recommendation model.
- Large HNSW tuning work unless the measured corpus/query latency needs it.

When an agent experiment is eventually started, expose the already-built `CandidateRetriever`, `SongEvaluator`, `PlaylistComposer`, and `PlaylistValidator` through a small tool registry. That experiment should compare against the archived workflow baseline rather than replace it blindly.
