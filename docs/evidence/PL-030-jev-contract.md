# PL-030 — Evaluator adapter and decider contract evidence

## Task

PL-030 — Implement the Jev evaluator adapter: isolate the external evaluator
contract from the rest of the system.

The evaluator is the Strands decider, run as a local `strands-decider serve`
and reached over HTTP. The same client could reach a hosted service that follows
the Jev API; that is not set up or verified. No credentials appear in this file.

## What changed

- `pop_can/agent/decider.py` — the `Decider` protocol, `DeciderError`
  (kind, `retryable`, `rate_limited`, optional HTTP status, fixed message text),
  `HttpDecider` and `RetryingDecider`. `HttpDecider` makes one `requests.post`
  per call and shares nothing between calls, so it is safe to call from several
  threads. It reuses `classify_error` from `pop_can/agent/providers/errors.py`,
  the only place that knows what a status means: a call is retryable when the
  error is `TRANSIENT` (timeouts, dropped connections, 408/500/502/503/504) or
  `RATE_LIMITED` (429 and 529). `RetryingDecider` wraps any decider and asks
  again, after a doubling wait with jitter, only when `rate_limited` is set. A
  timeout is not asked again: the request may still be running on the decider.
- `pop_can/agent/providers/errors.py` — a new `ErrorClass.RATE_LIMITED` for 429,
  529 and the SDK's `RateLimitError`. `LLMService` treats it exactly like
  `UNAVAILABLE` (step down to the next model), so the Gemini composer behaves as
  before.
- `pop_can/playlist/evaluator.py` — `SongEvaluator`, `EvaluationResult` and
  `EvaluatorError` (song id, `retryable`, safe message). It adds no request or
  answer logic of its own; those stay in `pop_can/playlist/evaluation.py`.
- `pop_can/config.py`, `config.toml`, `.env.example` — `DECIDER_URL`,
  `DECIDER_API_KEY` (secret), `evaluator_timeout_seconds`,
  `evaluator_max_attempts` and `evaluator_backoff_seconds` (uncalibrated: the
  local decider never rate limits). There is no
  evaluator provider setting: the evaluator is the local decider, and there is
  no offline fake. Production requires an explicit `DECIDER_URL`.
  `EVALUATOR_MODEL` is sent as the request's `model` when set.
- `tests/unit/agent/test_decider.py`, `tests/unit/playlist/test_evaluator.py`,
  `tests/integration/test_song_evaluator.py`, and the config tests.

## The contract, as verified

Verified against the installed `strands_decider` package (`schema.py`,
`server.py`) and against a real local server:

| Item | Value |
| --- | --- |
| Endpoint | `POST {DECIDER_URL}/v1/systemone`; `GET {DECIDER_URL}/health` |
| Request | `{"state": ..., "questions": {name: {type, instructions, criteria?}}, "model"?: str}` |
| Question types | `noul` (yes/no), `choice`, `score` (2–10 ordered levels); this project uses `score` for theme, mood and scenario and `noul` for the qualification (added in PL-032) |
| Response | `{"model", "answers": {name: {...}}, "usage": {input_tokens, output_tokens}, "latency_ms"}`; `latency_ms` is added by the server |
| Score answer | `score` is the expected level index (0 to L−1) with a `legend`; this project divides by L−1 |
| Caller error | HTTP 422 with a `detail` text (for example a question with too many options) |
| Context window | 4,096 tokens for the served checkpoint (`/health`, `max_length`); a longer state is truncated unless the server runs with `--strict-window`, which gives 422 |
| Authorization | none for the local server |

## Switching to the hosted Jev API

The library's docstring says its server follows the public Jev API
documentation and that compatibility with Jev itself is not verified. The
official TypeSafe reference was not reachable, so this section rests on what
providers of the hosted API document, read on 2026-10-11:
[DigitalOcean's System One API page](https://docs.digitalocean.com/products/inference/how-to/use-system-one-api/)
and [Zuplo's Jev gateway page](https://zuplo.com/docs/ai-gateway/jev.md). Third-party guides give the direct
TypeSafe base URL as `https://api.typesafe.ai`; treat that and the model names
below as unconfirmed until checked in the TypeSafe console.

| Item | Hosted API, as documented | This project |
| --- | --- | --- |
| Path | `POST /v1/systemone` under the provider's base URL | appended to `DECIDER_URL` |
| Auth | `Authorization: Bearer <key>` | sent when `DECIDER_API_KEY` is set |
| `model` | listed in every example; Zuplo says to include it always | sent when `EVALUATOR_MODEL` is set, so it must be set |
| `score` criteria | array of level labels, lowest first | the same |
| Response | `model`, `answers`, `usage`; score answers have `score`, `legend`, `probabilities`, `confidence` | the same fields are read; `latency_ms` is optional |
| Errors | 401, 422, 429 and 529 pass through | 429 and 529 are rate limited and asked again after a wait, 401 and 422 are not |
| Limits | 64K tokens per request, 32K for the state plus the longest question | far above the local 4,096-token window |

So moving to a hosted service should need only `.env` changes: `DECIDER_URL`,
`DECIDER_API_KEY` and `EVALUATOR_MODEL`. Model names differ by provider
(`jev-latest` direct, `typesafe-jev-1.13.0` on DigitalOcean, `jev/jev-latest`
on Zuplo). Still unverified: that a real request succeeds against any hosted
service, the error body format, `Retry-After`, and rate limits. The
match limits in `config.toml` were set for the local 2B model and must be
calibrated again for a different model. Third-party guides also report that
TypeSafe paused new sign-ups in late September 2026; DigitalOcean, OpenRouter
and Vercel are reported as other routes to the same model.

### The `noul` qualification question (PL-032)

Checked offline on 2026-10-15 against the installed package: the request this
project builds (three `score` questions and the `noul` qualification) validates
as a `strands_decider.schema.SystemOneRequest`, and a `NoulAnswer` serialized by
the package (`{"type": "noul", "noul": 0.83}`) is read by `DeciderResponse`.
**Not yet verified:** a real model's answer to the qualification question. No
decider was running, so neither the answer quality (a 2B model's yes/no
probabilities may cluster near 0 or 1, which makes `match_min_qualification`
hard to set) nor the added latency has been measured. Run
`tests/integration/test_song_evaluator.py` against a running decider and
record the numbers here. The measurements below were taken with four score
questions per call, before the `overall` question was replaced.

## Measurements

Local decider (`StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`, MLX) on a
machine with 8 GB of memory that was already using most of its swap, so these
numbers say little about the model's real speed. Four score questions per call.

| Case | Input tokens | Result |
| --- | --- | --- |
| 1 request at a time, short lyric | 630 | about 41 s per request |
| 1 request at a time, 2,000 characters | 1,790 | about 34 s per request |
| 1 request at a time, 8,000 characters | 4,417 (over the window) | about 44 s per request |
| 4 requests, 2 at a time | 630 | 269 s in total (sequential: 163 s) |
| 4 requests, 4 at a time | 630 | 192 s in total |

Latency barely changed with the state length, and concurrency did not help. The
server held about 5.2 GB. Re-measure on the target machine before adding
concurrency to `evaluate_many` (PL-031 runs sequentially). The integration test took 33 s for one candidate.

## Full lyrics

A candidate's passages are sent as they are, with no cap. This is the current
decision. Lyrics longer than about 4,000 tokens are truncated silently by the
server; `usage.input_tokens` above the window signals it. PL-031 adds no cap: retrieval
already limits passages, and only a song found by semantic search alone carries full lyrics.

## Verification commands

```text
uv run pytest tests/unit
strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --device mlx
uv run pytest tests/integration/test_song_evaluator.py -v
```

Without a server the integration test is skipped, naming the fix.
