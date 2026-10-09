# ADR 0001: Use a workflow MVP and selectively adapt the existing harness

- **Status:** Accepted
- **Date:** 2026-10-08

## Context

The project already has a useful data and retrieval foundation: ETL into raw and curated PostgreSQL tables, normalized song and artist data, pgvector song embeddings, Elasticsearch CJK text search, hybrid rank fusion, bounded lyric-reading tools, and Phoenix-compatible tracing. The next goal is to turn these capabilities into a web application that generates a coherent playlist from a theme, mood, scenario, artist preferences, avoid rules, variability, and requested song count.

The product scope describes a predictable sequence: normalize the request, retrieve candidates, evaluate them, rank them, compose a playlist, validate the result, and optionally revise it. It also asks that the underlying capabilities remain usable by a future autonomous agent.

A separate repository at `/Users/sunnywong/sandbox_try` contains a general agent harness with provider adapters, retries, a tool registry, an autonomous tool-calling loop, middleware, session history, memory, browser control, sandbox execution, scheduling, and sub-agents. Reusing all of it would make the first playlist release harder to understand and test. Reimplementing its proven provider boundary and failure-handling ideas from scratch would also be wasteful.

The exact Jev request, response, authentication, and error contract is not present in this repository. The architecture must allow development and testing to continue without pretending that contract is known.

## Decision

### Workflow boundary

The MVP will use a deterministic `PlaylistWorkflow` with these ordered stages:

```text
normalize request
  -> retrieve candidates
  -> evaluate candidates
  -> rank candidates
  -> compose playlist
  -> validate playlist
  -> revise at most once
  -> return the final playlist or a safe failure
```

Each stage will be a typed Python service with explicit inputs and outputs. Dependencies will be injected so search, evaluation, composition, and review can be replaced by fakes in tests. Hard constraints such as count, unique IDs, avoided artists, candidate membership, and revision limits will be enforced in code. Models may judge softer qualities such as theme relevance, mood, scenario fit, diversity, explanation quality, and flow.

The workflow will not let a model choose arbitrary database operations, repeat searches indefinitely, or control termination. This keeps latency, retries, and model cost bounded and makes failures attributable to a named stage. The component interfaces should nevertheless be narrow enough to expose as tools in a later workflow-versus-agent experiment.

### Application stack

The backend will use FastAPI and Pydantic. PostgreSQL/pgvector remains the curated catalog and semantic-search store; Elasticsearch remains the lexical and lyric-passage index. Existing tracing will be extended across workflow stages.

The MVP frontend will be server-served HTML and CSS with small vanilla JavaScript files for submission, progress polling, and result rendering. A separate Node or React application is not needed for the first release.

Playlist generation will run as a FastAPI background job. A locked in-memory job store will hold status, current stage, safe error information, and the final result. This is acceptable for a single-process MVP, but it is not a durable or multi-worker queue and must be documented as such.

### AI evaluator boundary

Jev will be treated as one possible implementation of a `SongEvaluator`, not as the workflow itself. Evaluation and composition will call a small provider-neutral structured-output gateway. That gateway will accept instructions, input text, a Pydantic response type, model selection, and timeout, and will return the typed value plus usage metadata.

Until Jev's verified contract is available, the system will use a deterministic fake evaluator in tests and may use another configured model adapter for local development. A Jev adapter can be added without changing retrieval, ranking, composition, validation, the API, or the frontend. Candidate evaluation will receive bounded song metadata and short relevant lyric passages rather than unrestricted database access or every full lyric.

### Harness reuse matrix

“Adapt” means copy only the minimum useful concept into the `pop_can` package, rewrite imports and tests for this project, and remove agent-only behavior. Production code must not import `/Users/sunnywong/sandbox_try` at runtime.

| Harness source | Decision | Scope |
|---|---|---|
| `agent/providers/base.py` | Adapt concepts | Provider protocol, normalized response, usage data, structured-output typing, and typed provider errors. Simplify for single-turn workflow calls. |
| `agent/providers/gemini_provider.py` | Adapt selectively | Pydantic structured-output translation, timeout handling, and usage extraction. This is the first candidate because `google-genai` is already a project dependency. |
| `agent/providers/openai_provider.py` | Defer | Retain as a reference if an OpenAI-compatible provider is selected later; do not add it only for theoretical flexibility. |
| `agent/providers/model_registry.py` | Adapt only if needed | Use a small explicit provider lookup when more than one configured provider exists. Do not add discovery or plugin behavior. |
| `agent/llm_service.py` | Adapt selectively | Bounded retries, retryable-error classification, optional fallback, total timeout limits, and usage aggregation. |
| `agent/tool_registry.py` | Defer | The workflow will call typed services directly. A slim registry may expose those same services during a later agent experiment. |
| `agent/agent.py` | Exclude | Do not adopt the autonomous tool-call loop, session history, pause/resume flow, or model-controlled termination for the MVP. |
| Memory, middleware, scheduler, browser, command sandbox, and sub-agents | Exclude | These systems do not improve the first playlist workflow and add unrelated state, policy, and test surfaces. |

### Provider-neutral types (PL-023)

The source is `agent/providers/base.py`. The adapted form is `pop_can/agent/models.py`, which imports only Pydantic and the standard library. The deliberate simplifications for single-turn structured calls are:

- `Provider.chat(messages, system, tools, text_format, model)` becomes `ModelGateway.generate(system, prompt, response_model, *, model, timeout)`: one prompt string instead of message history, no tools, a required response model, and `model` and `timeout` per call instead of per adapter.
- `ChatResponse` becomes `StructuredResponse[T]` with only `output`, `model`, and `usage`. The `text`, `tool_calls`, and `parsed: Any` fields are dropped, as is `raw`, the untouched vendor response, which would tie callers to a vendor SDK.
- `Usage` keeps its three counts but they are required and non-negative. A provider that reports nothing returns `usage=None`.
- `Message`, `ToolCall`, `ToolResult`, `Attachment`, and `UnsupportedFile` are not adapted, because a single-turn call has no history, tools, or attachments.
- `DEFAULT_TIMEOUT` is not adapted. The caller passes the timeout on every call, taken from configuration.
- Typed provider errors are not part of this step; they arrive with the retry and fallback policy.

## Consequences

### Benefits

- Retrieval quality, evaluator quality, ranking, and composition can be tested independently.
- Fake evaluators and composers make most tests deterministic, fast, and free.
- Search attempts, candidate counts, model calls, retries, revisions, and cost remain bounded.
- Existing database, search, embedding, and tracing work remains the foundation instead of being wrapped in a second architecture.
- Jev or another provider can be replaced at one boundary.
- The same capabilities can later become agent tools without rewriting their business logic.

### Tradeoffs

- The workflow cannot autonomously invent extra searches or change strategy beyond its configured query plan.
- A server-served vanilla frontend provides less framework structure than a separate frontend application.
- In-memory jobs are lost on restart and prevent safe multi-worker deployment.
- Vendor adapters still require provider-specific contract tests even though the workflow is provider-neutral.
- Selective adaptation requires careful removal of assumptions from the general harness rather than copying files wholesale.

## Deferred work

The MVP will not include an autonomous agent loop, model-managed search iteration, general tool registry, persistent conversation history, memory, middleware stack, scheduler, browser automation, command sandbox, sub-agents, durable job queue, multi-worker execution, or a separate React/Next.js frontend.

After the workflow has a human-reviewed evaluation baseline, the team may compare it with an autonomous agent that uses the existing retriever, evaluator, composer, and validator as bounded tools. That experiment must use the same evaluation set and operational limits so any improvement can be measured rather than assumed.
