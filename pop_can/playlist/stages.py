"""The tray and the stations of the playlist workflow.

A workflow run carries one ``WorkflowState`` from station to station. Each
station is a ``Stage``: it says which slots of the state it reads (``requires``)
and which it fills in (``provides``), and ``run`` returns a new state with its
slots filled. A stage never edits the state it is given, so a test can compare
the state before and after.

The three stations are ``RetrieveStage`` (find the candidate songs),
``EvaluateStage`` (score them) and ``ComposeStage`` (rank the matches and build
the playlist). What each one needs from the outside world is a small protocol
(``Retriever``, ``Evaluator``, ``Composer``), so tests plug in fakes.
``pop_can.playlist.workflow`` puts stations in order and runs them.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import StrEnum
from typing import ClassVar, Protocol, Self

from opentelemetry import trace
from pydantic import ConfigDict, Field

from pop_can.config import Settings
from pop_can.playlist.composer import NotEnoughCandidatesError
from pop_can.playlist.evaluator import BatchEvaluation
from pop_can.playlist.models import (
    EvaluatedCandidate,
    PlaylistDraft,
    PlaylistRequest,
    QueryPlan,
    SongCandidate,
    StrictModel,
)
from pop_can.playlist.ranking import RankedCandidate, rank_candidates


class WorkflowFailureCode(StrEnum):
    """Why a workflow run ended without a playlist."""

    EVALUATOR_UNAVAILABLE = "evaluator_unavailable"
    NOT_ENOUGH_SONGS = "not_enough_songs"


class WorkflowFailed(Exception):
    """A workflow run could not produce a playlist.

    The message is safe to show or log: it never holds a URL, key or reply.

    Attributes:
        code: Why the run failed.
        retryable: Whether trying the same request again later may succeed.
    """

    def __init__(
        self, code: WorkflowFailureCode, message: str, *, retryable: bool
    ) -> None:
        """Describe the failure.

        Args:
            code: Why the run failed.
            message: What went wrong, without secrets.
            retryable: Whether trying again later may succeed.
        """
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class WorkflowState(StrictModel):
    """What one workflow run has found out so far.

    The state is immutable: a stage returns a changed copy.

    Attributes:
        request: The playlist request. It never changes during a run.
        pool: The candidate songs, best first. Filled by ``RetrieveStage``.
        evaluated: The evaluated songs by song id. It is kept from one attempt
            to the next, so a song is sent to the decider once. Filled by
            ``EvaluateStage``.
        draft: The composed playlist, or ``None`` if the composer could not
            fill one. Filled by ``ComposeStage``.
        compose_error: Why the composer could not fill the playlist, if it
            could not.
    """

    model_config = ConfigDict(frozen=True)

    request: PlaylistRequest
    pool: list[SongCandidate] = Field(default_factory=list)
    evaluated: dict[int, EvaluatedCandidate] = Field(default_factory=dict)
    draft: PlaylistDraft | None = None
    compose_error: str | None = None

    def next_attempt(self) -> Self:
        """Prepare the state for another attempt.

        Returns:
            A copy that keeps the request and the evaluated songs and forgets
            the pool, the draft and the composer's error.
        """
        return self.model_copy(
            update={"pool": [], "draft": None, "compose_error": None}
        )


class Retriever(Protocol):
    """What ``RetrieveStage`` needs: the candidate pool for a request."""

    def retrieve(
        self, request: PlaylistRequest, plan: QueryPlan | None = None
    ) -> list[SongCandidate]:
        """Retrieve the candidate pool for a request.

        Args:
            request: The playlist request.
            plan: The search texts to run; without one the retriever builds the
                deterministic fallback plan.

        Returns:
            The candidates, best first.
        """
        ...


class Evaluator(Protocol):
    """What ``EvaluateStage`` needs: a limit and a way to score a batch."""

    def candidate_limit(self, request: PlaylistRequest) -> int:
        """Say how many candidates to evaluate for a request.

        Args:
            request: The playlist request.

        Returns:
            The most candidates to evaluate.
        """
        ...

    def evaluate_many(
        self, request: PlaylistRequest, candidates: Sequence[SongCandidate]
    ) -> BatchEvaluation:
        """Evaluate candidates, several at a time.

        Args:
            request: The playlist request.
            candidates: The candidates to evaluate, best first.

        Returns:
            The results and failures in the order the candidates came.
        """
        ...


class Composer(Protocol):
    """What ``ComposeStage`` needs: a playlist from the ranked songs."""

    def compose(
        self, request: PlaylistRequest, ranked: Sequence[RankedCandidate]
    ) -> PlaylistDraft:
        """Choose and describe the playlist.

        Args:
            request: The playlist request.
            ranked: The matched, ranked songs.

        Returns:
            The playlist.

        Raises:
            NotEnoughCandidatesError: If fewer songs than asked for can be
                chosen.
        """
        ...


class Stage(ABC):
    """One station of the workflow.

    A subclass sets the three class attributes and implements ``run``.

    Attributes:
        name: A short name that is unique within a workflow.
        requires: The ``WorkflowState`` slots the stage reads.
        provides: The ``WorkflowState`` slots the stage fills in.
    """

    name: ClassVar[str]
    requires: ClassVar[frozenset[str]]
    provides: ClassVar[frozenset[str]]

    @abstractmethod
    def run(self, state: WorkflowState) -> WorkflowState:
        """Do this station's work.

        Args:
            state: The state so far.

        Returns:
            A copy of the state with the slots in ``provides`` filled in.
        """


class RetrieveStage(Stage):
    """Find the candidate songs for the request."""

    name = "retrieve"
    requires = frozenset({"request"})
    provides = frozenset({"pool"})

    def __init__(self, retriever: Retriever) -> None:
        """Keep the retriever.

        Args:
            retriever: Finds the candidates for a request.
        """
        self.retriever = retriever

    def run(self, state: WorkflowState) -> WorkflowState:
        """Retrieve the pool.

        Args:
            state: The state holding the request.

        Returns:
            The state with the pool filled in.
        """
        pool = self.retriever.retrieve(state.request)
        trace.get_current_span().set_attribute("retrieve.pool_size", len(pool))
        return state.model_copy(update={"pool": pool})


class EvaluateStage(Stage):
    """Score the front of the pool and judge every scored song's match.

    Songs already in ``evaluated`` are not sent to the decider again. Whether
    each song is a match is decided afresh with this stage's settings, so a
    lowered standard re-judges the songs scored under the usual one.
    """

    name = "evaluate"
    requires = frozenset({"request", "pool"})
    provides = frozenset({"evaluated"})

    def __init__(self, evaluator: Evaluator, settings: Settings) -> None:
        """Keep the evaluator and the match standard.

        Args:
            evaluator: Scores candidates; its settings set how many.
            settings: Settings that hold the match limits.
        """
        self.evaluator = evaluator
        self.settings = settings

    def run(self, state: WorkflowState) -> WorkflowState:
        """Evaluate the songs that have not been scored yet.

        Args:
            state: The state holding the request and the pool.

        Returns:
            The state with every scored song in ``evaluated`` and its match
            judged.

        Raises:
            WorkflowFailed: If no song has a score and the decider failed for
                every one it was asked about.
        """
        window = state.pool[: self.evaluator.candidate_limit(state.request)]
        fresh = [
            candidate
            for candidate in window
            if candidate.song.song_id not in state.evaluated
        ]
        batch = self.evaluator.evaluate_many(state.request, fresh)
        usages = [result.usage for result in batch.results if result.usage is not None]
        trace.get_current_span().set_attributes(
            {
                "evaluate.reused": len(window) - len(fresh),
                "evaluate.scored": len(batch.results),
                "evaluate.failed": len(batch.failures),
                "evaluate.skipped": batch.skipped,
                "evaluate.input_tokens": sum(usage.input_tokens for usage in usages),
                "evaluate.output_tokens": sum(usage.output_tokens for usage in usages),
            }
        )

        scored = dict(state.evaluated)
        for result in batch.results:
            scored[result.evaluated.candidate.song.song_id] = result.evaluated
        if not scored and batch.failures:
            raise WorkflowFailed(
                WorkflowFailureCode.EVALUATOR_UNAVAILABLE,
                f"No song could be evaluated: {batch.failures[0].message}",
                retryable=any(failure.retryable for failure in batch.failures),
            )

        judged = {
            song_id: item.model_copy(
                update={"match": item.scores.is_match(self.settings)}
            )
            for song_id, item in scored.items()
        }
        return state.model_copy(update={"evaluated": judged})


class ComposeStage(Stage):
    """Rank the matched songs and compose the playlist from them."""

    name = "compose"
    requires = frozenset({"request", "evaluated"})
    provides = frozenset({"draft", "compose_error"})

    def __init__(self, composer: Composer, settings: Settings) -> None:
        """Keep the composer and the ranking weights.

        Args:
            composer: Builds the playlist from the ranked songs.
            settings: Settings that hold the ranking weights.
        """
        self.composer = composer
        self.settings = settings

    def run(self, state: WorkflowState) -> WorkflowState:
        """Compose the playlist from the songs that match.

        Args:
            state: The state holding the request and the evaluated songs.

        Returns:
            The state with the draft filled in. If the composer cannot fill the
            playlist, the draft is ``None`` and ``compose_error`` says why.
        """
        matched = [item for item in state.evaluated.values() if item.match]
        ranked = rank_candidates(state.request, matched, self.settings)
        span = trace.get_current_span()
        span.set_attribute("compose.matched", len(matched))
        try:
            draft = self.composer.compose(state.request, ranked)
        except NotEnoughCandidatesError as error:
            return state.model_copy(update={"draft": None, "compose_error": str(error)})
        span.set_attribute("compose.tracks", len(draft.tracks))
        return state.model_copy(update={"draft": draft, "compose_error": None})
