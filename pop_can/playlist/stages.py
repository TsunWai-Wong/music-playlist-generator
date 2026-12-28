"""The tray and the stations of the playlist workflow.

A workflow run carries one ``WorkflowState`` from station to station. Each
station is a ``Stage``: it says which slots of the state it reads (``requires``)
and which it fills in (``provides``), and ``run`` returns a new state with its
slots filled. A stage never edits the state it is given, so a test can compare
the state before and after.

The four stations are ``PlanStage`` (check the request and plan its searches),
``RetrieveStage`` (find the candidate songs), ``EvaluateStage`` (score them) and
``ComposeStage`` (rank the matches and build the playlist). What each one needs
from the outside world is a small protocol (``Planner``, ``Retriever``,
``Evaluator``, ``Composer``), so tests plug in fakes.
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
    PlanningAction,
    PlanningResult,
    PlaylistDraft,
    PlaylistRequest,
    QueryPlan,
    SongCandidate,
    StrictModel,
)
from pop_can.playlist.planning import (
    GuardrailError,
    GuardrailFailure,
    QueryPlanUnavailable,
)
from pop_can.playlist.ranking import (
    RankedCandidate,
    rank_candidates,
    variability_position,
)


class WorkflowFailureCode(StrEnum):
    """Why a workflow run ended without a playlist."""

    EVALUATOR_UNAVAILABLE = "evaluator_unavailable"
    NOT_ENOUGH_SONGS = "not_enough_songs"
    GUARDRAIL_UNAVAILABLE = "guardrail_unavailable"
    GUARDRAIL_INVALID_RESPONSE = "guardrail_invalid_response"
    REQUEST_REJECTED = "request_rejected"
    QUERY_REWRITER_UNAVAILABLE = "query_rewriter_unavailable"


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
        planning: The guardrail's decision and the search plan. It is made once
            per run and kept from one attempt to the next, so neither model is
            asked again. Filled by ``PlanStage``.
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
    planning: PlanningResult | None = None
    pool: list[SongCandidate] = Field(default_factory=list)
    evaluated: dict[int, EvaluatedCandidate] = Field(default_factory=dict)
    draft: PlaylistDraft | None = None
    compose_error: str | None = None

    def next_attempt(self) -> Self:
        """Prepare the state for another attempt.

        Returns:
            A copy that keeps the request, the planning result and the evaluated
            songs and forgets the pool, the draft and the composer's error.
        """
        return self.model_copy(
            update={"pool": [], "draft": None, "compose_error": None}
        )


class Planner(Protocol):
    """What ``PlanStage`` needs: a decision and a search plan for a request."""

    def plan(self, request: PlaylistRequest) -> PlanningResult:
        """Decide whether a request may proceed and plan its searches.

        Args:
            request: The playlist request.

        Returns:
            A rejection, or an allowed result with its query plan.

        Raises:
            GuardrailError: If the request could not be checked.
            QueryPlanUnavailable: If no search queries could be made.
        """
        ...


class Retriever(Protocol):
    """What ``RetrieveStage`` needs: the candidate pool for a request."""

    def retrieve(
        self, request: PlaylistRequest, plan: QueryPlan
    ) -> list[SongCandidate]:
        """Retrieve the candidate pool for a request.

        Args:
            request: The playlist request.
            plan: The search texts to run.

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


class PlanStage(Stage):
    """Check the request once and plan the searches for it.

    A rejected request, or one that could not be checked, ends the run before
    any search. A request that was planned in an earlier attempt keeps its plan:
    the guardrail and the rewriter are not asked again.
    """

    name = "plan"
    requires = frozenset({"request"})
    provides = frozenset({"planning"})

    def __init__(self, planner: Planner) -> None:
        """Keep the planner.

        Args:
            planner: Checks a request and plans its searches.
        """
        self.planner = planner

    def run(self, state: WorkflowState) -> WorkflowState:
        """Plan the request, unless an earlier attempt already did.

        Args:
            state: The state holding the request.

        Returns:
            The state with the planning result filled in, or unchanged if it
            already held one.

        Raises:
            WorkflowFailed: If the request was rejected, the guardrail could not
                decide, or no search queries could be made. The messages are
                fixed text that never holds the request.
        """
        if state.planning is not None:
            return state
        try:
            planning = self.planner.plan(state.request)
        except GuardrailError as error:
            if error.failure is GuardrailFailure.UNAVAILABLE:
                code = WorkflowFailureCode.GUARDRAIL_UNAVAILABLE
            else:
                code = WorkflowFailureCode.GUARDRAIL_INVALID_RESPONSE
            raise WorkflowFailed(code, str(error), retryable=error.retryable) from error
        except QueryPlanUnavailable as error:
            raise WorkflowFailed(
                WorkflowFailureCode.QUERY_REWRITER_UNAVAILABLE,
                str(error),
                retryable=False,
            ) from error
        if planning.action is PlanningAction.REJECT:
            raise WorkflowFailed(
                WorkflowFailureCode.REQUEST_REJECTED,
                "This request cannot be used to make a playlist.",
                retryable=False,
            )
        return state.model_copy(update={"planning": planning})


class RetrieveStage(Stage):
    """Find the candidate songs for the request, searching the planned queries."""

    name = "retrieve"
    requires = frozenset({"request", "planning"})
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
            state: The state holding the request and the planning result.

        Returns:
            The state with the pool filled in.

        Raises:
            ValueError: If the state holds no plan, which a workflow that passed
                ``check_assembly`` never gives this stage.
        """
        planning = state.planning
        if planning is None or planning.query_plan is None:
            raise ValueError("Retrieval needs an allowed planning result.")
        pool = self.retriever.retrieve(state.request, planning.query_plan)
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

        position = variability_position(state.request, self.settings)
        judged = {
            song_id: item.model_copy(
                update={"match": item.scores.is_match(self.settings, position)}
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
