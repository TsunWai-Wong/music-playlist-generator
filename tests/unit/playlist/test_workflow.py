"""Tests for ``PlaylistWorkflow``.

The retriever and the decider are fakes; the stages, the evaluator, the ranking,
the composer and the validator are the real code. The decider answers from a
table of fictional songs, so every number below can be checked by hand.

The usual standard is a qualification of at least 0.5 and every dimension at
least 0.4; the lowered one is 0.3 per dimension and a wider look into the pool
(1.5 and 3 candidates per requested song). The ranking weights are pinned to
theme 0.4, mood 0.4 and scenario 0.2, and the artist cap and repeat penalty are
out of the way, because every song has its own artist.
"""

import re
from collections.abc import Sequence

import pytest

from pop_can.agent.decider import (
    DeciderError,
    DeciderErrorKind,
    DeciderRequest,
    DeciderResponse,
)
from pop_can.config import Settings
from pop_can.playlist.composer import PlaylistComposer
from pop_can.playlist.evaluation import load_questions
from pop_can.playlist.evaluator import SongEvaluator
from pop_can.playlist.models import (
    IssueCode,
    PlaylistDraft,
    PlaylistRequest,
    QueryPlan,
    SongCandidate,
    SongSummary,
    ValidationIssue,
    ValidationResult,
)
from pop_can.playlist.planning import (
    GuardrailError,
    GuardrailFailure,
    LlmQueryRewriter,
    PlanningService,
    RequestGuard,
)
from pop_can.playlist.ranking import RankedCandidate
from pop_can.playlist.retrieval import CandidateRetriever
from pop_can.playlist.stages import (
    ComposeStage,
    EvaluateStage,
    Planner,
    PlanStage,
    RetrieveStage,
    Stage,
    WorkflowFailed,
    WorkflowFailureCode,
    WorkflowState,
)
from pop_can.playlist.validator import PlaylistValidator
from pop_can.playlist.workflow import (
    PlaylistWorkflow,
    Validator,
    check_assembly,
    lowered_standards,
)
from tests.unit.playlist.test_planning import ALLOW as GUARD_ALLOWS
from tests.unit.playlist.test_planning import REJECT as GUARD_REJECTS
from tests.unit.playlist.test_planning import FakeGuard, FakeRewriter
from tests.unit.playlist.test_stages import ALLOWED, PLAN, FakePlanner

PINNED_SETTINGS = {
    "match_min_qualification": 0.5,
    "match_min_dimension": 0.4,
    "revision_limit": 1,
    "revision_match_min_dimension": 0.3,
    "evaluator_candidates_per_song": 1.5,
    "evaluator_candidates_min": 1,
    "revision_candidates_per_song": 3.0,
    "evaluator_max_consecutive_failures": 3,
    "evaluator_max_workers": 1,
    "ranking_weight_theme_at_min_variability": 0.4,
    "ranking_weight_mood_at_min_variability": 0.4,
    "ranking_weight_scenario_at_min_variability": 0.2,
    "ranking_weight_theme_at_max_variability": 0.4,
    "ranking_weight_mood_at_max_variability": 0.4,
    "ranking_weight_scenario_at_max_variability": 0.2,
    "playlist_artist_max_share": 0.5,
    "playlist_artist_repeat_penalty_at_min_variability": 0.0,
    "playlist_artist_repeat_penalty_at_max_variability": 0.0,
}

STRONG = (0.8, 0.7, 0.6, 0.9)
WEAK = (0.1, 0.1, 0.1, 0.9)

# Each song's theme, mood, scenario and qualification, as the decider rates it.
# Songs 1 to 14 are the pool, best first.
RATINGS: dict[int, tuple[float, float, float, float]] = {
    1: STRONG,
    2: STRONG,
    3: STRONG,
    4: (0.8, 0.35, 0.6, 0.9),  # mood below the usual bar, above the lowered one
    5: (0.8, 0.7, 0.32, 0.9),  # scenario below the usual bar, above the lowered one
    6: (0.25, 0.7, 0.6, 0.9),  # theme below even the lowered bar
    7: STRONG,
    8: STRONG,
    9: (0.95, 0.9, 0.9, 0.3),  # unsuitable: the qualification is too low
    10: WEAK,
    11: WEAK,
    12: WEAK,
    13: WEAK,
    14: WEAK,
}

LEGEND = {"0": "lowest", "1": "low", "2": "middle", "3": "high", "4": "highest"}
LEVELS = len(LEGEND) - 1
TIMED_OUT = DeciderError(
    DeciderErrorKind.TIMEOUT, "The decider did not answer in time.", retryable=True
)


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the workflow settings pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        The settings.
    """
    return Settings(_env_file=None, **(PINNED_SETTINGS | overrides))  # type: ignore[arg-type]


def make_request(song_count: int, variability: float = 0.0) -> PlaylistRequest:
    """Build a request that asks about the theme, mood and scenario.

    By default its variability is the lowest, where the theme limit is the usual
    one and no associative queries are asked for.

    Args:
        song_count: How many songs to ask for.
        variability: How far the request strays from familiar picks.

    Returns:
        The validated request.
    """
    return PlaylistRequest.model_validate(
        {
            "theme": "starting over",
            "song_count": song_count,
            "mood": ["calm"],
            "scenario": "late-night driving",
            "variability": variability,
        },
        context=make_settings(),
    )


def make_pool() -> list[SongCandidate]:
    """Build the fictional pool: fourteen songs, each by its own artist.

    Returns:
        The candidates, song 1 first.
    """
    return [
        SongCandidate(
            song=SongSummary(
                song_id=song_id, title=f"Song {song_id}", singers=[f"Artist {song_id}"]
            )
        )
        for song_id in RATINGS
    ]


class FakeRetriever:
    """A retriever that returns the same pool every time."""

    def __init__(self) -> None:
        """Start with no requests recorded."""
        self.requests: list[PlaylistRequest] = []
        self.plans: list[QueryPlan] = []

    def retrieve(
        self, request: PlaylistRequest, plan: QueryPlan
    ) -> list[SongCandidate]:
        """Record the request and the plan, and return the pool.

        Args:
            request: The playlist request.
            plan: The search texts to run.

        Returns:
            The fictional pool.
        """
        self.requests.append(request)
        self.plans.append(plan)
        return make_pool()


class FakeDecider:
    """A decider that rates songs from ``RATINGS`` and records who it was asked about."""

    def __init__(self, down: bool = False) -> None:
        """Set whether the decider answers.

        Args:
            down: If true, every call times out.
        """
        self.down = down
        self.asked: list[int] = []

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Answer each question from the rating of the song in the state.

        Args:
            request: The state and questions.

        Returns:
            The answers.

        Raises:
            DeciderError: If the decider is set to be down.
        """
        match = re.search(r"Song: Song (\d+),", request.state)
        assert match is not None
        song_id = int(match.group(1))
        self.asked.append(song_id)
        if self.down:
            raise TIMED_OUT
        theme, mood, scenario, qualification = RATINGS[song_id]
        fractions = {
            "theme": theme,
            "mood": mood,
            "scenario": scenario,
            "qualification": qualification,
        }
        return DeciderResponse.model_validate(
            {
                "model": "fake-decider",
                "answers": {
                    name: (
                        {"type": "noul", "noul": fractions[name]}
                        if name == "qualification"
                        else {
                            "type": "score",
                            "score": fractions[name] * LEVELS,
                            "legend": LEGEND,
                        }
                    )
                    for name in request.questions
                },
            }
        )


class RejectingValidator:
    """A validator that never accepts a playlist."""

    def __init__(self) -> None:
        """Start with no calls recorded."""
        self.calls = 0

    def validate(
        self, request: PlaylistRequest, draft: PlaylistDraft | None
    ) -> ValidationResult:
        """Reject the playlist.

        Args:
            request: The playlist request, unused.
            draft: The composed playlist, unused.

        Returns:
            A result with one issue.
        """
        self.calls += 1
        return ValidationResult(
            issues=[
                ValidationIssue(
                    code=IssueCode.WRONG_SONG_COUNT, message="Not good enough."
                )
            ]
        )


class RemoveSongStage(Stage):
    """A stage added for the test: it drops one song from the evaluated songs."""

    name = "remove_song"
    requires = frozenset({"evaluated"})
    provides = frozenset({"evaluated"})

    def __init__(self, song_id: int) -> None:
        """Set the song to drop.

        Args:
            song_id: The id of the song to drop.
        """
        self.song_id = song_id

    def run(self, state: WorkflowState) -> WorkflowState:
        """Drop the song.

        Args:
            state: The state holding the evaluated songs.

        Returns:
            The state without that song.
        """
        kept = {
            song_id: item
            for song_id, item in state.evaluated.items()
            if song_id != self.song_id
        }
        return state.model_copy(update={"evaluated": kept})


class UnknownSlotStage(Stage):
    """A stage that reads a slot the state does not have."""

    name = "unknown_slot"
    requires = frozenset({"colour"})
    provides = frozenset[str]()

    def run(self, state: WorkflowState) -> WorkflowState:
        """Do nothing.

        Args:
            state: The state.

        Returns:
            The state, unchanged.
        """
        return state


class CountingComposer:
    """A composer that counts how often the real one is asked."""

    def __init__(self, inner: PlaylistComposer, world: World) -> None:
        """Wrap the real composer.

        Args:
            inner: The real composer.
            world: The world whose counter to add to.
        """
        self.inner = inner
        self.world = world

    def compose(
        self, request: PlaylistRequest, ranked: Sequence[RankedCandidate]
    ) -> PlaylistDraft:
        """Count the call and compose.

        Args:
            request: The playlist request.
            ranked: The matched, ranked songs.

        Returns:
            The playlist.
        """
        self.world.composer_calls += 1
        return self.inner.compose(request, ranked)


class World:
    """The fakes a workflow runs against and the counters that watch them."""

    def __init__(self, down: bool = False, **settings: object) -> None:
        """Build the settings and the fakes.

        Args:
            down: If true, the decider times out on every call.
            settings: Settings that replace the pinned ones.
        """
        self.settings = make_settings(**settings)
        self.decider = FakeDecider(down=down)
        self.retriever = FakeRetriever()
        self.planner: Planner = FakePlanner(ALLOWED)
        self.composer_calls = 0

    def build_stages(
        self, settings: Settings, extra: Sequence[Stage] = ()
    ) -> list[Stage]:
        """Build plan, retrieve, evaluate, any extra stages, and compose.

        Args:
            settings: The settings of one attempt.
            extra: Stages to run between evaluate and compose.

        Returns:
            The stages in running order.
        """
        evaluator = SongEvaluator(self.decider, load_questions(), settings)
        composer = CountingComposer(PlaylistComposer(settings), self)
        return [
            PlanStage(self.planner),
            RetrieveStage(self.retriever),
            EvaluateStage(evaluator, settings),
            *extra,
            ComposeStage(composer, settings),
        ]

    def workflow(
        self,
        validator: Validator | None = None,
        extra: Sequence[Stage] = (),
    ) -> PlaylistWorkflow:
        """Assemble a workflow over the fakes.

        Args:
            validator: The validator; the real one if omitted.
            extra: Stages to run between evaluate and compose.

        Returns:
            The workflow.
        """
        return PlaylistWorkflow(
            lambda settings: self.build_stages(settings, extra),
            PlaylistValidator() if validator is None else validator,
            self.settings,
        )


def song_ids(playlist_tracks: Sequence[object]) -> list[int]:
    """List the song ids of a playlist's tracks.

    Args:
        playlist_tracks: The tracks of a final playlist.

    Returns:
        The ids, in track order.
    """
    return [track.song.song_id for track in playlist_tracks]  # type: ignore[attr-defined]


def test_a_full_playlist_on_the_first_attempt_is_accepted() -> None:
    """Songs 1 to 3 match the usual standard, so no second attempt is needed."""
    world = World()

    playlist = world.workflow().run(make_request(3))

    assert song_ids(playlist.tracks) == [1, 2, 3]
    assert playlist.standards_lowered is False
    assert playlist.validation.passed
    assert world.decider.asked == [1, 2, 3, 4, 5]
    assert len(world.retriever.requests) == 1
    assert world.composer_calls == 1
    assert all(track.explanation for track in playlist.tracks)


def test_too_few_matches_lead_to_a_second_attempt_at_a_lower_standard() -> None:
    """Six songs are wanted; only five meet the usual standard, seven the lowered one."""
    world = World()
    request = make_request(6)

    playlist = world.workflow().run(request)

    assert song_ids(playlist.tracks) == [1, 2, 3, 7, 8, 5]
    assert playlist.standards_lowered is True
    assert playlist.validation.passed
    borderline = playlist.tracks[-1]
    assert borderline.scores.scenario == pytest.approx(0.32)
    assert world.retriever.requests == [request, request]
    assert world.composer_calls == 2


def test_the_second_attempt_asks_the_decider_only_about_new_songs() -> None:
    """Songs 4 and 5 are admitted by the lower standard without another call."""
    world = World()

    world.workflow().run(make_request(6))

    assert world.decider.asked == [*range(1, 10), *range(10, 15)]


def test_a_wider_look_finds_songs_that_the_lower_bar_alone_would_miss() -> None:
    """The first six songs hold only five matches even at the lowered bar."""
    world = World(evaluator_candidates_per_song=1.0, revision_candidates_per_song=3.0)

    playlist = world.workflow().run(make_request(6))

    assert song_ids(playlist.tracks) == [1, 2, 3, 7, 8, 5]
    assert playlist.standards_lowered is True


def test_without_the_wider_look_the_lower_bar_alone_is_not_enough_here() -> None:
    """The same request fails when the second attempt looks no further."""
    world = World(evaluator_candidates_per_song=1.0, revision_candidates_per_song=1.0)

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow().run(make_request(6))

    assert "only 5 could be chosen" in str(caught.value)


def test_the_qualification_limit_is_not_lowered() -> None:
    """Song 9 is rated highly on every dimension but is disqualified."""
    world = World()

    playlist = world.workflow().run(make_request(6))

    assert 9 not in song_ids(playlist.tracks)


def test_still_too_few_songs_after_the_second_attempt_is_a_clear_failure() -> None:
    """Ten songs are wanted, but only seven meet even the lowered standard."""
    world = World()

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow().run(make_request(10))

    assert caught.value.code is WorkflowFailureCode.NOT_ENOUGH_SONGS
    assert caught.value.retryable is False
    assert "only 7 could be chosen" in str(caught.value)
    assert "at most 5 per artist" in str(caught.value)
    assert world.composer_calls == 2
    assert len(world.retriever.requests) == 2
    assert world.decider.asked == list(range(1, 15))


def test_a_revision_limit_of_zero_allows_only_one_attempt() -> None:
    """With no extra attempt allowed, five matches for six songs is a failure."""
    world = World(revision_limit=0)

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow().run(make_request(6))

    assert "only 5 could be chosen" in str(caught.value)
    assert world.composer_calls == 1
    assert len(world.retriever.requests) == 1
    assert world.decider.asked == list(range(1, 10))


def test_a_validator_that_always_rejects_is_asked_at_most_twice() -> None:
    """The loop is bounded by the revision limit, not by the validator."""
    world = World()
    validator = RejectingValidator()

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow(validator=validator).run(make_request(3))

    assert validator.calls == 2
    assert caught.value.code is WorkflowFailureCode.NOT_ENOUGH_SONGS
    assert str(caught.value) == "Not good enough."
    assert world.composer_calls == 2
    assert len(world.retriever.requests) == 2


def test_without_a_validator_a_composed_playlist_is_accepted() -> None:
    """The validator is a plug-in: leave it out and a full draft is enough."""
    world = World()
    workflow = PlaylistWorkflow(world.build_stages, None, world.settings)

    playlist = workflow.run(make_request(3))

    assert song_ids(playlist.tracks) == [1, 2, 3]
    assert playlist.standards_lowered is False


def test_without_a_validator_a_missing_draft_still_gets_the_second_attempt() -> None:
    """No draft is never accepted, with or without a validator."""
    world = World()
    workflow = PlaylistWorkflow(world.build_stages, None, world.settings)

    playlist = workflow.run(make_request(6))

    assert playlist.standards_lowered is True
    assert len(playlist.tracks) == 6


def test_a_decider_that_is_down_fails_at_once_without_a_second_attempt() -> None:
    """Lowering the standard cannot fix an unreachable decider."""
    world = World(down=True)

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow().run(make_request(3))

    assert caught.value.code is WorkflowFailureCode.EVALUATOR_UNAVAILABLE
    assert caught.value.retryable is True
    assert "The decider did not answer in time." in str(caught.value)
    assert world.decider.asked == [1, 2, 3]
    assert len(world.retriever.requests) == 1
    assert world.composer_calls == 0


def test_the_same_request_gives_the_same_playlist() -> None:
    """Nothing is carried from one run to the next."""
    world = World()
    workflow = world.workflow()

    first = workflow.run(make_request(6))
    second = World().workflow().run(make_request(6))
    again = workflow.run(make_request(6))

    assert first == second == again


def test_a_stage_added_to_the_list_changes_the_result_without_changing_the_workflow() -> (
    None
):
    """Dropping song 1 between evaluate and compose leaves songs 2 and 3."""
    world = World()

    playlist = world.workflow(extra=[RemoveSongStage(1)]).run(make_request(2))

    assert song_ids(playlist.tracks) == [2, 3]


def test_lowered_standards_changes_only_the_match_limit_and_the_evaluation_width() -> (
    None
):
    """The qualification limit and everything else stay as they were."""
    settings = make_settings()

    lowered = lowered_standards(settings)

    assert lowered.match_min_dimension == 0.3
    assert lowered.evaluator_candidates_per_song == 3.0
    assert lowered.match_min_qualification == settings.match_min_qualification
    changed = {"match_min_dimension", "evaluator_candidates_per_song"}
    assert lowered.model_dump(exclude=changed) == settings.model_dump(exclude=changed)
    assert settings.match_min_dimension == 0.4
    assert settings.evaluator_candidates_per_song == 1.5


def test_a_stage_list_in_the_right_order_passes_the_assembly_check() -> None:
    """Plan, retrieve, evaluate and compose run from a bare request to a draft."""
    world = World()

    check_assembly(world.build_stages(world.settings))


@pytest.mark.parametrize(
    ("drop", "message"),
    [
        (0, r"Stage 'retrieve' needs \['planning'\], which no earlier stage provides"),
        (1, r"Stage 'evaluate' needs \['pool'\], which no earlier stage provides"),
        (2, r"Stage 'compose' needs \['evaluated'\], which no earlier stage provides"),
        (3, "No stage provides 'draft'"),
    ],
)
def test_removing_a_stage_that_a_later_one_needs_is_reported(
    drop: int, message: str
) -> None:
    """The constructor names the stage that lost what it needs."""
    world = World()
    stages = world.build_stages(world.settings)
    del stages[drop]

    with pytest.raises(ValueError, match=message):
        check_assembly(stages)


def test_stages_in_the_wrong_order_are_reported() -> None:
    """Compose before evaluate has nothing to compose from."""
    world = World()
    plan, retrieve, evaluate, compose = world.build_stages(world.settings)

    with pytest.raises(ValueError, match="Stage 'compose' needs"):
        check_assembly([plan, retrieve, compose, evaluate])


def test_searching_before_planning_is_reported() -> None:
    """Retrieve needs the plan, so the plan stage must come first."""
    world = World()
    plan, retrieve, evaluate, compose = world.build_stages(world.settings)

    with pytest.raises(ValueError, match=r"Stage 'retrieve' needs \['planning'\]"):
        check_assembly([retrieve, plan, evaluate, compose])


def test_two_stages_with_one_name_are_reported() -> None:
    """Names identify stages, so they must be unique."""
    world = World()
    stages = world.build_stages(world.settings, extra=[RemoveSongStage(1)])
    stages.insert(3, RemoveSongStage(2))

    with pytest.raises(ValueError, match="Two stages are named 'remove_song'"):
        check_assembly(stages)


def test_a_stage_that_names_an_unknown_slot_is_reported() -> None:
    """A misspelled slot fails when the workflow is built, not in the middle of a run."""
    world = World()
    stages = world.build_stages(world.settings, extra=[UnknownSlotStage()])

    with pytest.raises(ValueError, match=r"unknown slots: \['colour'\]"):
        check_assembly(stages)


def test_building_a_workflow_from_a_bad_stage_list_fails_at_once() -> None:
    """The workflow checks every stage list it is given."""
    world = World()

    with pytest.raises(ValueError, match="No stage provides 'draft'"):
        PlaylistWorkflow(
            lambda settings: world.build_stages(settings)[:3],
            PlaylistValidator(),
            world.settings,
        )


def test_the_plan_reaches_the_retriever_on_every_attempt() -> None:
    """The plan is made once and searched again when the standard is lowered."""
    world = World()

    world.workflow().run(make_request(6))

    assert world.composer_calls == 2
    assert world.retriever.plans == [PLAN, PLAN]
    assert isinstance(world.planner, FakePlanner)
    assert len(world.planner.requests) == 1


def test_a_revision_attempt_asks_neither_the_guardrail_nor_the_rewriter_again() -> None:
    """Both models run once per request, however many attempts it takes."""
    world = World()
    guard = FakeGuard(GUARD_ALLOWS)
    rewriter = FakeRewriter(["one", "two"])
    world.planner = PlanningService(guard, rewriter, world.settings)

    playlist = world.workflow().run(make_request(6, variability=0.5))

    assert playlist.standards_lowered is True
    assert world.composer_calls == 2
    assert len(guard.requests) == 1
    assert len(rewriter.calls) == 1
    plans = world.retriever.plans
    assert len(plans) == 2 and plans[0] is plans[1]
    assert plans[0].queries[-2:] == ["one calm", "two calm"]


def test_a_rejected_request_stops_before_every_other_stage() -> None:
    """A rejection makes no model call and no search, and is not retryable."""
    world = World()
    guard = FakeGuard(GUARD_REJECTS)
    rewriter = FakeRewriter(["one", "two", "three", "four"])
    world.planner = PlanningService(guard, rewriter, world.settings)

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow().run(make_request(3))

    assert caught.value.code is WorkflowFailureCode.REQUEST_REJECTED
    assert caught.value.retryable is False
    assert len(guard.requests) == 1
    assert rewriter.calls == []
    assert world.retriever.requests == []
    assert world.decider.asked == []
    assert world.composer_calls == 0


def test_a_guardrail_outage_is_a_failure_and_never_a_rejection_or_an_allow() -> None:
    """The request is neither refused nor searched, and the failure can be retried."""
    world = World()
    error = GuardrailError(GuardrailFailure.UNAVAILABLE, retryable=True)
    rewriter = FakeRewriter(["one", "two", "three", "four"])
    world.planner = PlanningService(FakeGuard(error), rewriter, world.settings)

    with pytest.raises(WorkflowFailed) as caught:
        world.workflow().run(make_request(3))

    assert caught.value.code is WorkflowFailureCode.GUARDRAIL_UNAVAILABLE
    assert caught.value.retryable is True
    assert rewriter.calls == []
    assert world.retriever.requests == []
    assert world.composer_calls == 0


def test_a_failed_rewriter_still_gives_a_playlist_from_the_base_queries() -> None:
    """The request was allowed, so the base queries are searched."""
    world = World()
    rewriter = FakeRewriter(RuntimeError("down"))
    world.planner = PlanningService(FakeGuard(GUARD_ALLOWS), rewriter, world.settings)

    playlist = world.workflow().run(make_request(3, variability=0.5))

    assert song_ids(playlist.tracks) == [1, 2, 3]
    assert len(rewriter.calls) == 1
    [plan] = world.retriever.plans
    assert plan.queries[0] == "starting over"
    assert len(plan.queries) == 4


def test_the_standard_workflow_plans_first_and_shares_one_planner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guardrail uses the evaluator's decider; every attempt shares the planner."""
    world = World(query_rewriting_enabled=True)
    evaluator = SongEvaluator(world.decider, load_questions(), world.settings)
    rewriter = FakeRewriter(["one", "two", "three", "four"])
    monkeypatch.setattr(
        CandidateRetriever, "from_settings", classmethod(lambda cls, s: world.retriever)
    )
    monkeypatch.setattr(
        SongEvaluator, "from_settings", classmethod(lambda cls, s: evaluator)
    )
    monkeypatch.setattr(
        LlmQueryRewriter, "from_settings", classmethod(lambda cls, s: rewriter)
    )

    workflow = PlaylistWorkflow.from_settings(world.settings)

    names = [[stage.name for stage in stages] for stages in workflow.attempts]
    assert names == [["plan", "retrieve", "evaluate", "compose"]] * 2
    first, second = (stages[0] for stages in workflow.attempts)
    assert isinstance(first, PlanStage) and isinstance(second, PlanStage)
    assert first.planner is second.planner
    planner = first.planner
    assert isinstance(planner, PlanningService)
    assert planner.rewriter is rewriter
    assert isinstance(planner.guard, RequestGuard)
    assert planner.guard.decider is evaluator.decider
    assert planner.settings is world.settings


def test_the_standard_workflow_has_no_rewriter_while_rewriting_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off by default: the rewriter is never built, so no model is needed."""
    world = World()
    evaluator = SongEvaluator(world.decider, load_questions(), world.settings)
    monkeypatch.setattr(
        CandidateRetriever, "from_settings", classmethod(lambda cls, s: world.retriever)
    )
    monkeypatch.setattr(
        SongEvaluator, "from_settings", classmethod(lambda cls, s: evaluator)
    )

    def fail(cls: type[LlmQueryRewriter], settings: Settings) -> LlmQueryRewriter:
        raise AssertionError("the rewriter must not be built while rewriting is off")

    monkeypatch.setattr(LlmQueryRewriter, "from_settings", classmethod(fail))

    workflow = PlaylistWorkflow.from_settings(world.settings)

    planner = workflow.attempts[0][0]
    assert isinstance(planner, PlanStage)
    assert isinstance(planner.planner, PlanningService)
    assert planner.planner.rewriter is None
    assert world.settings.query_rewriting_enabled is False
