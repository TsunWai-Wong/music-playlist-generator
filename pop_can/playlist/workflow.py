"""Run a playlist request through the stages and check the result.

``PlaylistWorkflow`` is the foreman. It owns the order of the stages (see
``pop_can.playlist.stages``), asks the validator whether the playlist is ok, and
decides what happens when it is not: it tries once more with a lower standard,
then gives up with a clear failure. The validator only answers ok or not ok.

The first stage checks the request and plans its searches. The plan is kept for
the second attempt, so the guardrail and the rewriter run once per request.

The lower standard is a copy of the settings (``lowered_standards``): a song
counts as a match when each dimension scores at least
``revision_match_min_dimension``, and more of the pool is evaluated
(``revision_candidates_per_song``). The qualification limit and the request
itself are not changed. The stages are built again from the lowered settings,
so no stage knows about attempts. The songs scored in the first attempt are
kept, so the decider is not asked about them twice.

A workflow is assembled from a function that builds the stage list for a given
set of settings. To add or remove a part, change that list; the constructor
checks that every stage has what it needs from the stages before it.
"""

from collections.abc import Callable, Sequence
from typing import Protocol, Self

from pop_can.config import Settings
from pop_can.monitoring import get_request_id, get_tracer
from pop_can.playlist.composer import PlaylistComposer
from pop_can.playlist.evaluator import SongEvaluator
from pop_can.playlist.models import (
    FinalPlaylist,
    IssueCode,
    PlaylistDraft,
    PlaylistRequest,
    ValidationIssue,
    ValidationResult,
)
from pop_can.playlist.planning import (
    LlmQueryRewriter,
    PlanningService,
    RequestGuard,
    load_guardrail_prompt,
)
from pop_can.playlist.retrieval import CandidateRetriever
from pop_can.playlist.stages import (
    ComposeStage,
    EvaluateStage,
    PlanStage,
    RetrieveStage,
    Stage,
    WorkflowFailed,
    WorkflowFailureCode,
    WorkflowState,
)
from pop_can.playlist.validator import PlaylistValidator

StageFactory = Callable[[Settings], Sequence[Stage]]

tracer = get_tracer(__name__)


class Validator(Protocol):
    """What the workflow needs to decide whether a playlist is ok."""

    def validate(
        self, request: PlaylistRequest, draft: PlaylistDraft | None
    ) -> ValidationResult:
        """Check a composed playlist.

        Args:
            request: The playlist request.
            draft: The composed playlist, or ``None`` if none could be made.

        Returns:
            A result without issues if the playlist is ok.
        """
        ...


def lowered_standards(settings: Settings) -> Settings:
    """Give the settings for an extra attempt, with a lower standard.

    Only two settings change: the lowest score a dimension may have for a song to
    count as a match, and how many candidates are evaluated for each requested
    song. Everything else, the qualification limit included, stays as it is.

    Args:
        settings: The settings of the first attempt.

    Returns:
        A copy with ``match_min_dimension`` and ``evaluator_candidates_per_song``
        replaced by their ``revision_`` counterparts. ``settings`` is not
        changed.
    """
    return settings.model_copy(
        update={
            "match_min_dimension": settings.revision_match_min_dimension,
            "evaluator_candidates_per_song": settings.revision_candidates_per_song,
        }
    )


def check_assembly(stages: Sequence[Stage]) -> None:
    """Check that a stage list can run from a bare request to a draft.

    Args:
        stages: The stages in the order they run.

    Raises:
        ValueError: If two stages share a name, a stage names a slot the state
            does not have, a stage needs a slot that no earlier stage fills in,
            or no stage fills in the draft.
    """
    slots = set(WorkflowState.model_fields)
    available = {
        name
        for name, field in WorkflowState.model_fields.items()
        if field.is_required()
    }
    names: set[str] = set()
    for stage in stages:
        if stage.name in names:
            raise ValueError(f"Two stages are named {stage.name!r}")
        names.add(stage.name)
        unknown = (stage.requires | stage.provides) - slots
        if unknown:
            raise ValueError(
                f"Stage {stage.name!r} names unknown slots: {sorted(unknown)}"
            )
        missing = stage.requires - available
        if missing:
            raise ValueError(
                f"Stage {stage.name!r} needs {sorted(missing)}, "
                "which no earlier stage provides"
            )
        available |= stage.provides
    if "draft" not in available:
        raise ValueError("No stage provides 'draft'")


class PlaylistWorkflow:
    """Turn a playlist request into a checked playlist, or a clear failure."""

    def __init__(
        self,
        build_stages: StageFactory,
        validator: Validator | None,
        settings: Settings,
    ) -> None:
        """Assemble the workflow.

        Args:
            build_stages: Builds the stages, in running order, for a set of
                settings. It is called with ``settings`` for the first attempt
                and, if ``revision_limit`` allows another, with
                ``lowered_standards(settings)``.
            validator: Says whether a composed playlist is ok. Without one, any
                composed playlist is ok; a missing draft still counts as not ok.
            settings: Settings that hold the revision limit and the lowered
                standard.

        Raises:
            ValueError: If a stage list cannot run (see ``check_assembly``).
        """
        self.validator = validator
        self.attempts: list[list[Stage]] = [list(build_stages(settings))]
        if settings.revision_limit > 0:
            lowered = list(build_stages(lowered_standards(settings)))
            self.attempts += [lowered] * settings.revision_limit
        for stages in self.attempts:
            check_assembly(stages)

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Assemble the standard workflow on the services ``settings`` names.

        Loads the embedding model, so build one workflow and reuse it. Every
        attempt shares the retriever, the planner and the decider connection,
        which the guardrail and the song evaluator both use. The planner has a
        query rewriter only while ``settings.query_rewriting_enabled`` is true.

        Args:
            settings: The application settings.

        Returns:
            A workflow of plan, retrieve, evaluate and compose stages, with the
            validator.

        Raises:
            ValueError: If query rewriting is enabled and the Gemini API key or
                ``QUERY_REWRITER_MODEL`` is not set, which the rewriter needs.
        """
        retriever = CandidateRetriever.from_settings(settings)
        evaluator = SongEvaluator.from_settings(settings)
        rewriter = (
            LlmQueryRewriter.from_settings(settings)
            if settings.query_rewriting_enabled
            else None
        )
        planner = PlanningService(
            RequestGuard(evaluator.decider, load_guardrail_prompt(), settings),
            rewriter,
            settings,
        )

        def build_stages(attempt_settings: Settings) -> list[Stage]:
            """Build the four stages for one attempt, sharing the connections.

            Args:
                attempt_settings: The settings of this attempt.

            Returns:
                The plan, retrieve, evaluate and compose stages.
            """
            attempt_evaluator = SongEvaluator(
                evaluator.decider, evaluator.questions, attempt_settings
            )
            return [
                PlanStage(planner),
                RetrieveStage(retriever),
                EvaluateStage(attempt_evaluator, attempt_settings),
                ComposeStage(PlaylistComposer(attempt_settings), attempt_settings),
            ]

        return cls(build_stages, PlaylistValidator(), settings)

    def run(self, request: PlaylistRequest) -> FinalPlaylist:
        """Generate a playlist for a request.

        The stages run in order and the validator checks the result. If it is
        not ok and an attempt is left, the stages run again under the lowered
        standard, keeping the songs already scored.

        The run is traced as one ``workflow`` span with a child span for every
        stage and every check. These spans hold counts, ids and codes. Lyric
        text appears only in the input of a decider call span.

        Args:
            request: The validated playlist request.

        Returns:
            The playlist. ``standards_lowered`` says whether it took an extra
            attempt.

        Raises:
            WorkflowFailed: If the request was rejected or could not be checked,
                no search queries could be made, the song evaluator could not be
                used, or the playlist was still not ok after the last attempt.
        """
        with tracer.start_as_current_span(
            "workflow", openinference_span_kind="chain"
        ) as workflow_span:
            workflow_span.set_attributes(
                {
                    "workflow.song_count": request.song_count,
                    "workflow.variability": request.variability,
                }
            )
            request_id = get_request_id()
            if request_id:
                workflow_span.set_attribute("request_id", request_id)
            state = WorkflowState(request=request)
            reason = ""
            try:
                for attempt, stages in enumerate(self.attempts):
                    for stage in stages:
                        with tracer.start_as_current_span(
                            stage.name, openinference_span_kind="chain"
                        ) as stage_span:
                            stage_span.set_attribute("workflow.attempt", attempt + 1)
                            state = stage.run(state)
                    with tracer.start_as_current_span(
                        "validate", openinference_span_kind="chain"
                    ) as validate_span:
                        result = self.check(state)
                        validate_span.set_attributes(
                            {
                                "workflow.attempt": attempt + 1,
                                "validate.passed": result.passed,
                                "validate.issue_codes": [
                                    issue.code.value for issue in result.issues
                                ],
                            }
                        )
                    draft = state.draft
                    if result.passed and draft is not None:
                        workflow_span.set_attributes(
                            {
                                "workflow.outcome": "completed",
                                "workflow.standards_lowered": attempt > 0,
                            }
                        )
                        return FinalPlaylist(
                            title=draft.title,
                            description=draft.description,
                            tracks=draft.tracks,
                            validation=result,
                            standards_lowered=attempt > 0,
                        )
                    reason = state.compose_error or "; ".join(
                        issue.message for issue in result.issues
                    )
                    state = state.next_attempt()
                raise WorkflowFailed(
                    WorkflowFailureCode.NOT_ENOUGH_SONGS,
                    reason or "No playlist could be composed.",
                    retryable=False,
                )
            except WorkflowFailed as failure:
                workflow_span.set_attributes(
                    {
                        "workflow.outcome": "failed",
                        "workflow.failure_code": failure.code.value,
                        "workflow.retryable": failure.retryable,
                    }
                )
                raise

    def check(self, state: WorkflowState) -> ValidationResult:
        """Ask whether the playlist in the state is ok.

        Args:
            state: The state after the last stage.

        Returns:
            The validator's result. Without a validator, a result that is ok
            exactly when a playlist was composed.
        """
        if self.validator is not None:
            return self.validator.validate(state.request, state.draft)
        if state.draft is None:
            message = state.compose_error or "No playlist was composed."
            return ValidationResult(
                issues=[
                    ValidationIssue(code=IssueCode.WRONG_SONG_COUNT, message=message)
                ]
            )
        return ValidationResult()
