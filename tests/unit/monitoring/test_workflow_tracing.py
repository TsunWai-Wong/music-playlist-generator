"""Tests for the spans one workflow run records.

The workflow, the stages and the evaluator are the real code, run over the fakes
of ``test_workflow.py`` (a fake retriever and a decider that rates fictional
songs). Their tracers are replaced by one that keeps finished spans in memory,
so no global tracer provider is touched and nothing needs Phoenix.
"""

import json
from collections.abc import Iterator, Sequence

import pytest
from openinference.instrumentation import OITracer, TraceConfig
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

from pop_can.agent.decider import (
    DeciderError,
    DeciderErrorKind,
    DeciderRequest,
    DeciderResponse,
    DeciderUsage,
    RetryingDecider,
)
from pop_can.monitoring import bind_request_id
from pop_can.playlist import evaluator as evaluator_module
from pop_can.playlist import workflow as workflow_module
from pop_can.playlist.evaluation import load_questions
from pop_can.playlist.evaluator import SongEvaluator
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    PlaylistRequest,
    QueryPlan,
    SongCandidate,
)
from pop_can.playlist.stages import WorkflowFailed
from tests.unit.playlist.test_workflow import (
    LEVELS,
    FakeDecider,
    FakeRetriever,
    World,
    make_pool,
    make_request,
    make_settings,
)

INPUT_TOKENS = 100
OUTPUT_TOKENS = 2
LATENCY_MS = 12.5
LYRIC_SENTINEL = "zebra-moonlight-sentinel"


class MeteredDecider(FakeDecider):
    """The fake decider, but every answer reports its usage and latency."""

    def __init__(self, down: bool = False) -> None:
        """Start with no requests recorded.

        Args:
            down: If true, every call times out.
        """
        super().__init__(down=down)
        self.states: list[str] = []

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Record what was sent and answer with usage and latency added.

        Args:
            request: The state and questions.

        Returns:
            The answers.
        """
        self.states.append(request.state)
        response = super().ask(request)
        return response.model_copy(
            update={
                "usage": DeciderUsage(
                    input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS
                ),
                "latency_ms": LATENCY_MS,
            }
        )


class RateLimitedOnceDecider(MeteredDecider):
    """A metered decider that refuses its first call with a rate limit."""

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Refuse the first call and answer every later one.

        Args:
            request: The state and questions.

        Returns:
            The answers.

        Raises:
            DeciderError: On the first call.
        """
        if not self.states:
            self.states.append(request.state)
            raise DeciderError(
                DeciderErrorKind.HTTP_STATUS,
                "The decider refused the request with status 429.",
                retryable=True,
                rate_limited=True,
                status_code=429,
            )
        return super().ask(request)


class LyricRetriever(FakeRetriever):
    """A retriever whose candidates each carry a passage holding a sentinel."""

    def retrieve(
        self, request: PlaylistRequest, plan: QueryPlan
    ) -> list[SongCandidate]:
        """Return the pool with a passage on every candidate.

        Args:
            request: The playlist request.
            plan: The search texts to run.

        Returns:
            The candidates, each with one lyric passage.
        """
        pool = super().retrieve(request, plan)
        passage = LyricPassage(
            passage_id="p1", source=PassageSource.LYRIC, text=LYRIC_SENTINEL
        )
        return [
            candidate.model_copy(update={"passages": [passage]}) for candidate in pool
        ]


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """Send the workflow's and the evaluator's spans to memory.

    Args:
        monkeypatch: Replaces the two modules' tracers for one test.

    Yields:
        The exporter that holds the finished spans.
    """
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    tracer = OITracer(provider.get_tracer("test"), config=TraceConfig())
    monkeypatch.setattr(workflow_module, "tracer", tracer)
    monkeypatch.setattr(evaluator_module, "tracer", tracer)
    yield memory
    provider.shutdown()


def named(spans: Sequence[ReadableSpan], name: str) -> list[ReadableSpan]:
    """Pick the spans with one name, in the order they started.

    Args:
        spans: The finished spans.
        name: The span name.

    Returns:
        The matching spans, earliest first.
    """
    found = [span for span in spans if span.name == name]
    return sorted(found, key=lambda span: span.start_time or 0)


def attributes(span: ReadableSpan) -> dict[str, object]:
    """Read a span's attributes.

    Args:
        span: A finished span.

    Returns:
        The attributes as a plain dict.
    """
    return dict(span.attributes or {})


def parent_id(span: ReadableSpan) -> int | None:
    """Give the span id of a span's parent.

    Args:
        span: A finished span.

    Returns:
        The parent's span id, or ``None`` for a root span.
    """
    return span.parent.span_id if span.parent else None


def test_a_run_is_one_workflow_span_with_a_span_for_each_stage(
    exporter: InMemorySpanExporter,
) -> None:
    """The stage spans hang under the workflow and carry the counts."""
    world = World()
    world.decider = MeteredDecider()
    request = make_request(3)

    world.workflow().run(request)

    spans = exporter.get_finished_spans()
    [root] = [span for span in spans if parent_id(span) is None]
    assert root.name == "workflow"
    assert attributes(root) == {
        "openinference.span.kind": "CHAIN",
        "workflow.song_count": 3,
        "workflow.variability": request.variability,
        "workflow.outcome": "completed",
        "workflow.standards_lowered": False,
    }
    stages = [span for span in spans if parent_id(span) == root.context.span_id]
    assert sorted(span.name for span in stages) == [
        "compose",
        "evaluate",
        "plan",
        "retrieve",
        "validate",
    ]
    assert all(attributes(span)["workflow.attempt"] == 1 for span in stages)
    [retrieve] = named(spans, "retrieve")
    [evaluate] = named(spans, "evaluate")
    [compose] = named(spans, "compose")
    [validate] = named(spans, "validate")
    assert attributes(retrieve)["retrieve.pool_size"] == 14
    assert (
        attributes(evaluate).items()
        >= {
            "evaluate.reused": 0,
            "evaluate.scored": 5,
            "evaluate.failed": 0,
            "evaluate.skipped": 0,
            "evaluate.input_tokens": 5 * INPUT_TOKENS,
            "evaluate.output_tokens": 5 * OUTPUT_TOKENS,
        }.items()
    )
    assert attributes(compose)["compose.matched"] == 3
    assert attributes(compose)["compose.tracks"] == 3
    assert attributes(validate)["validate.passed"] is True
    assert attributes(validate)["validate.issue_codes"] == ()


def test_every_decider_call_is_a_span_under_the_evaluate_stage(
    exporter: InMemorySpanExporter,
) -> None:
    """A call records what was sent, the model, tokens, latency and the answers."""
    world = World()
    world.decider = MeteredDecider()

    world.workflow().run(make_request(3))

    spans = exporter.get_finished_spans()
    [evaluate] = named(spans, "evaluate")
    calls = named(spans, "decider_call")
    assert [attributes(call)["decider.song_id"] for call in calls] == [1, 2, 3, 4, 5]
    assert all(parent_id(call) == evaluate.context.span_id for call in calls)
    first = attributes(calls[0])
    sent = json.loads(str(first.pop("input.value")))
    answers = json.loads(str(first.pop("output.value")))["answers"]
    assert first == {
        "openinference.span.kind": "LLM",
        "decider.song_id": 1,
        "llm.model_name": "fake-decider",
        "llm.token_count.prompt": INPUT_TOKENS,
        "llm.token_count.completion": OUTPUT_TOKENS,
        "decider.latency_ms": LATENCY_MS,
        "input.mime_type": "application/json",
        "output.mime_type": "application/json",
    }
    assert "Song: Song 1," in sent["state"]
    assert set(sent["questions"]) == set(answers)
    assert answers["theme"]["score"] == pytest.approx(0.8 * LEVELS)
    assert answers["qualification"] == {"type": "noul", "noul": 0.9}


def test_calls_made_in_parallel_are_still_spans_under_the_evaluate_stage(
    exporter: InMemorySpanExporter,
) -> None:
    """Worker threads do not start traces of their own."""
    world = World(evaluator_max_workers=3)
    world.decider = MeteredDecider()

    world.workflow().run(make_request(3))

    spans = exporter.get_finished_spans()
    [evaluate] = named(spans, "evaluate")
    calls = named(spans, "decider_call")
    song_ids = [attributes(call)["decider.song_id"] for call in calls]
    assert sorted(song_ids) == [1, 2, 3, 4, 5]
    assert all(parent_id(call) == evaluate.context.span_id for call in calls)


def test_the_request_id_is_recorded_when_one_is_bound(
    exporter: InMemorySpanExporter,
) -> None:
    """Traces can be matched with log lines through the request id."""
    world = World()

    with bind_request_id("request-42"):
        world.workflow().run(make_request(3))

    [root] = named(exporter.get_finished_spans(), "workflow")
    assert attributes(root)["request_id"] == "request-42"


def test_a_second_attempt_has_its_own_spans_and_reuses_the_scored_songs(
    exporter: InMemorySpanExporter,
) -> None:
    """The first attempt is one song short; the second scores only new songs."""
    world = World()
    world.decider = MeteredDecider()

    world.workflow().run(make_request(6))

    spans = exporter.get_finished_spans()
    [root] = named(spans, "workflow")
    assert attributes(root)["workflow.standards_lowered"] is True
    for name in ("plan", "retrieve", "evaluate", "compose", "validate"):
        attempts = [attributes(span)["workflow.attempt"] for span in named(spans, name)]
        assert attempts == [1, 2]
    first, second = named(spans, "evaluate")
    assert attributes(first)["evaluate.scored"] == 9
    assert attributes(first)["evaluate.reused"] == 0
    assert attributes(second)["evaluate.scored"] == 5
    assert attributes(second)["evaluate.reused"] == 9
    first_check, second_check = named(spans, "validate")
    assert attributes(first_check)["validate.passed"] is False
    assert attributes(first_check)["validate.issue_codes"] == ("wrong_song_count",)
    assert attributes(second_check)["validate.passed"] is True


def test_a_decider_that_is_down_is_an_error_all_the_way_up(
    exporter: InMemorySpanExporter,
) -> None:
    """The failed calls, the stage and the workflow all end in an error status."""
    world = World()
    world.decider = MeteredDecider(down=True)

    with pytest.raises(WorkflowFailed):
        world.workflow().run(make_request(3))

    spans = exporter.get_finished_spans()
    [root] = named(spans, "workflow")
    assert root.status.status_code is StatusCode.ERROR
    assert (
        attributes(root).items()
        >= {
            "workflow.outcome": "failed",
            "workflow.failure_code": "evaluator_unavailable",
            "workflow.retryable": True,
        }.items()
    )
    [evaluate] = named(spans, "evaluate")
    assert evaluate.status.status_code is StatusCode.ERROR
    assert attributes(evaluate)["evaluate.failed"] == 3
    calls = named(spans, "decider_call")
    assert len(calls) == 3
    assert all(call.status.status_code is StatusCode.ERROR for call in calls)
    assert named(spans, "validate") == []


def test_still_too_few_songs_after_the_second_attempt_is_a_failed_workflow(
    exporter: InMemorySpanExporter,
) -> None:
    """The workflow span says why the run gave up and that retrying will not help."""
    world = World(evaluator_candidates_per_song=1.0, revision_candidates_per_song=1.0)

    with pytest.raises(WorkflowFailed):
        world.workflow().run(make_request(6))

    [root] = named(exporter.get_finished_spans(), "workflow")
    assert root.status.status_code is StatusCode.ERROR
    assert attributes(root)["workflow.outcome"] == "failed"
    assert attributes(root)["workflow.failure_code"] == "not_enough_songs"
    assert attributes(root)["workflow.retryable"] is False


def test_a_rate_limited_call_records_each_wait_as_an_event(
    exporter: InMemorySpanExporter,
) -> None:
    """The retry shows up on the call it belongs to, with the wait."""
    waits: list[float] = []
    decider = RetryingDecider(RateLimitedOnceDecider(), 3, 4.0, waits.append)
    evaluator = SongEvaluator(decider, load_questions(), make_settings())

    evaluator.evaluate(make_request(3), make_pool()[0])

    [call] = named(exporter.get_finished_spans(), "decider_call")
    [event] = call.events
    assert event.name == "rate_limited"
    assert event.attributes == {"attempt": 1, "wait_seconds": waits[0]}
    assert call.status.status_code is not StatusCode.ERROR


def test_lyric_text_is_only_in_the_input_of_the_decider_calls(
    exporter: InMemorySpanExporter,
) -> None:
    """The decider is sent the passages; no other span holds them."""
    world = World()
    decider = MeteredDecider()
    world.decider = decider
    world.retriever = LyricRetriever()

    world.workflow().run(make_request(6))

    assert any(LYRIC_SENTINEL in state for state in decider.states)
    spans = exporter.get_finished_spans()
    holding = [span for span in spans if LYRIC_SENTINEL in span.to_json()]
    assert holding
    assert {span.name for span in holding} == {"decider_call"}
    assert len(holding) == len(named(spans, "decider_call"))
