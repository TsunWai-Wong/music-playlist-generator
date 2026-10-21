"""Evaluate one candidate song with the Strands decider.

``SongEvaluator`` is the only thing the rest of the workflow sees of the
decider. It sends a candidate through three steps that live elsewhere:
``evaluation.py`` builds the request and reads the answers, and a ``Decider``
(see ``pop_can.agent.decider``) carries the request. This module adds what is
left: the result, and turning every failure into an ``EvaluatorError`` that
says whether trying again may help and carries no secret. ``evaluate_many``
runs it over a pool, several candidates at a time: how many it evaluates depends
on how many songs the request asks for.
"""

import math
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from decimal import Decimal
from itertools import islice
from typing import Self

from openinference.semconv.trace import SpanAttributes
from pydantic import Field

from pop_can.agent.decider import (
    Decider,
    DeciderError,
    DeciderQuestion,
    DeciderUsage,
    HttpDecider,
    RetryingDecider,
)
from pop_can.config import Settings
from pop_can.monitoring import get_tracer
from pop_can.playlist.evaluation import (
    build_decider_request,
    evaluated_from_response,
    load_questions,
)
from pop_can.playlist.models import (
    EvaluatedCandidate,
    PlaylistRequest,
    SongCandidate,
    StrictModel,
)

tracer = get_tracer(__name__)


class EvaluationResult(StrictModel):
    """An evaluated candidate and what the call cost.

    Attributes:
        evaluated: The candidate with its scores and match.
        model: The decider model that answered.
        usage: Token counts, if the decider reported them.
        latency_ms: How long the decider took, if it reported it.
    """

    evaluated: EvaluatedCandidate
    model: str
    usage: DeciderUsage | None = None
    latency_ms: float | None = None


class EvaluationFailure(StrictModel):
    """One song that could not be evaluated.

    Attributes:
        song_id: The song that could not be evaluated.
        message: What went wrong, without secrets.
        retryable: Whether trying again later may succeed.
    """

    song_id: int
    message: str
    retryable: bool


class BatchEvaluation(StrictModel):
    """What came of evaluating a pool of candidates for one request.

    Attributes:
        results: The evaluated candidates, in the order the pool gave them.
        failures: The songs that could not be evaluated, in the same order.
        skipped: How many candidates were never asked about: those past the
            limit, and those left when evaluation stopped after repeated
            failures.
    """

    results: list[EvaluationResult]
    failures: list[EvaluationFailure]
    skipped: int = Field(ge=0)


class EvaluatorError(Exception):
    """One song could not be evaluated.

    The message is safe to show or log: it never holds the decider's URL, key
    or reply.

    Attributes:
        song_id: The song that could not be evaluated.
        retryable: Whether trying again later may succeed.
    """

    def __init__(self, song_id: int, message: str, *, retryable: bool) -> None:
        """Describe the failure.

        Args:
            song_id: The song that could not be evaluated.
            message: What went wrong, without secrets.
            retryable: Whether trying again later may succeed.
        """
        super().__init__(message)
        self.song_id = song_id
        self.retryable = retryable


class SongEvaluator:
    """Score candidate songs against a playlist request with the decider."""

    def __init__(
        self,
        decider: Decider,
        questions: Mapping[str, DeciderQuestion],
        settings: Settings,
    ) -> None:
        """Set what to ask and how to ask it.

        Args:
            decider: Carries each request to the decider.
            questions: The guiding questions by name, from ``load_questions``.
            settings: Settings that hold the match limits.
        """
        self.decider = decider
        self.questions = questions
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build an evaluator that asks the decider named in the settings.

        Args:
            settings: Settings that hold the decider's URL, key, model,
                timeout and retry limits, and the match limits.

        Returns:
            The evaluator.
        """
        http_decider = HttpDecider(
            base_url=settings.decider_url,
            timeout=settings.evaluator_timeout_seconds,
            model=settings.evaluator_model,
            api_key=settings.decider_api_key,
            api=settings.decider_api,
            gateway_id=settings.decider_gateway_id,
        )
        decider = RetryingDecider(
            http_decider,
            max_attempts=settings.evaluator_max_attempts,
            backoff_seconds=settings.evaluator_backoff_seconds,
        )
        return cls(decider, load_questions(), settings)

    def evaluate(
        self, request: PlaylistRequest, candidate: SongCandidate
    ) -> EvaluationResult:
        """Evaluate one candidate for a request.

        Args:
            request: The playlist request.
            candidate: The song to evaluate, with its passages.

        Returns:
            The evaluated candidate and what the call cost.

        Raises:
            EvaluatorError: If the decider could not be asked, or its answers do
                not match the questions asked.
            ValueError: If a question the request needs is missing from the
                questions this evaluator was given, which is a setup mistake.
        """
        song_id = candidate.song.song_id
        sent = build_decider_request(request, candidate, self.questions)
        with tracer.start_as_current_span(
            "decider_call", openinference_span_kind="llm"
        ) as span:
            span.set_attribute("decider.song_id", song_id)
            span.set_input(sent.model_dump_json(), mime_type="application/json")
            try:
                response = self.decider.ask(sent)
            except DeciderError as error:
                raise EvaluatorError(
                    song_id, str(error), retryable=error.retryable
                ) from error
            span.set_attribute(SpanAttributes.LLM_MODEL_NAME, response.model)
            span.set_output(
                response.model_dump_json(include={"answers"}),
                mime_type="application/json",
            )
            if response.usage is not None:
                span.set_attributes(
                    {
                        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: response.usage.input_tokens,
                        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: response.usage.output_tokens,
                    }
                )
            if response.latency_ms is not None:
                span.set_attribute("decider.latency_ms", response.latency_ms)
        try:
            evaluated = evaluated_from_response(
                response, request, candidate, self.settings
            )
        except ValueError as error:
            raise EvaluatorError(
                song_id,
                "The decider's answers did not match the questions asked.",
                retryable=False,
            ) from error
        return EvaluationResult(
            evaluated=evaluated,
            model=response.model,
            usage=response.usage,
            latency_ms=response.latency_ms,
        )

    def candidate_limit(self, request: PlaylistRequest) -> int:
        """Say how many candidates to evaluate for a request.

        Args:
            request: The playlist request.

        Returns:
            The number of songs the request asks for times
            ``evaluator_candidates_per_song``, rounded up.
        """
        factor = Decimal(str(self.settings.evaluator_candidates_per_song))
        return math.ceil(factor * request.song_count)

    def evaluate_many(
        self, request: PlaylistRequest, candidates: Sequence[SongCandidate]
    ) -> BatchEvaluation:
        """Evaluate the front of a pool, several candidates at a time.

        At most ``candidate_limit`` candidates are evaluated, taken in the order
        the pool gives them (best first), with up to ``evaluator_max_workers``
        asked about at once. Outcomes are read in pool order. A song that fails
        does not stop the rest, but ``evaluator_max_consecutive_failures``
        failures in a row do: the decider is probably down, and each further
        call could wait out the whole timeout. No new candidate is started after
        that, but the ones already being asked about are finished and kept.

        Args:
            request: The playlist request.
            candidates: The candidate pool, best first.

        Returns:
            The results and failures in pool order, and how many candidates
            were not asked about.

        Raises:
            ValueError: If a question the request needs is missing from the
                questions this evaluator was given, which is a setup mistake.
        """
        window = candidates[: self.candidate_limit(request)]
        workers = max(1, min(self.settings.evaluator_max_workers, len(window)))
        results: list[EvaluationResult] = []
        failures: list[EvaluationFailure] = []
        in_a_row = 0
        stopped = False
        with ThreadPoolExecutor(max_workers=workers) as pool:

            def submit(candidate: SongCandidate) -> Future[EvaluationResult]:
                """Start evaluating a candidate with the caller's trace and request id."""
                return pool.submit(
                    copy_context().run, self.evaluate, request, candidate
                )

            upcoming = iter(window)
            pending = deque(
                submit(candidate) for candidate in islice(upcoming, workers)
            )
            while pending:
                try:
                    results.append(pending.popleft().result())
                except EvaluatorError as error:
                    failures.append(
                        EvaluationFailure(
                            song_id=error.song_id,
                            message=str(error),
                            retryable=error.retryable,
                        )
                    )
                    in_a_row += 1
                    stopped = stopped or (
                        in_a_row == self.settings.evaluator_max_consecutive_failures
                    )
                else:
                    in_a_row = 0
                next_candidate = None if stopped else next(upcoming, None)
                if next_candidate is not None:
                    pending.append(submit(next_candidate))
        return BatchEvaluation(
            results=results,
            failures=failures,
            skipped=len(candidates) - len(results) - len(failures),
        )
