"""Tests for the workflow state and its three stages.

Each stage is tested alone: the retriever and the evaluator are replaced by
fakes, and the composer and ranking are the real, deterministic code. Settings
are built from the committed ``config.toml`` with the match limits and the
composer's settings pinned, so the hand-calculated picks do not move when the
real values are tuned. The songs and artists are fictional.
"""

from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from pop_can.config import Settings
from pop_can.playlist.composer import PlaylistComposer
from pop_can.playlist.evaluator import (
    BatchEvaluation,
    EvaluationFailure,
    EvaluationResult,
)
from pop_can.playlist.models import (
    EvaluatedCandidate,
    EvaluationScores,
    PlaylistRequest,
    QueryPlan,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.stages import (
    ComposeStage,
    EvaluateStage,
    RetrieveStage,
    WorkflowFailed,
    WorkflowFailureCode,
    WorkflowState,
)

PINNED_SETTINGS = {
    "match_min_qualification": 0.5,
    "match_min_dimension": 0.4,
    "revision_match_min_dimension": 0.3,
    "playlist_artist_max_share": 0.5,
    "playlist_artist_repeat_penalty_at_min_variability": 0.0,
    "playlist_artist_repeat_penalty_at_max_variability": 0.15,
}


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the stage settings pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        The settings.
    """
    return Settings(_env_file=None, **(PINNED_SETTINGS | overrides))  # type: ignore[arg-type]


def make_request(song_count: int = 2) -> PlaylistRequest:
    """Build a request that asks about the theme only.

    Args:
        song_count: How many songs to ask for.

    Returns:
        The validated request.
    """
    return PlaylistRequest.model_validate(
        {"theme": "starting over", "song_count": song_count},
        context=make_settings(),
    )


def make_candidate(song_id: int) -> SongCandidate:
    """Build a fictional candidate sung by its own artist.

    Args:
        song_id: The id of the fictional song.

    Returns:
        The candidate.
    """
    song = SongSummary(
        song_id=song_id, title=f"Song {song_id}", singers=[f"Artist {song_id}"]
    )
    return SongCandidate(song=song)


def make_scores(theme: float, qualification: float = 0.9) -> EvaluationScores:
    """Build scores for a request that asks about the theme only.

    Args:
        theme: The theme score.
        qualification: The qualification score.

    Returns:
        The scores.
    """
    return EvaluationScores(theme=theme, qualification=qualification)


def make_evaluated(
    song_id: int, scores: EvaluationScores, match: bool
) -> EvaluatedCandidate:
    """Build an evaluated song with a stored match flag.

    Args:
        song_id: The id of the fictional song.
        scores: Its scores.
        match: The flag stored with it, whatever the scores say.

    Returns:
        The evaluated candidate.
    """
    return EvaluatedCandidate(
        candidate=make_candidate(song_id), scores=scores, match=match
    )


class FakeRetriever:
    """A retriever that returns a fixed pool and records the requests."""

    def __init__(self, pool: list[SongCandidate]) -> None:
        """Set the pool to return.

        Args:
            pool: The candidates, best first.
        """
        self.pool = pool
        self.requests: list[PlaylistRequest] = []

    def retrieve(
        self, request: PlaylistRequest, plan: QueryPlan | None = None
    ) -> list[SongCandidate]:
        """Record the request and return the pool.

        Args:
            request: The playlist request.
            plan: The search texts to run; unused.

        Returns:
            The fixed pool.
        """
        self.requests.append(request)
        return list(self.pool)


class FakeEvaluator:
    """An evaluator that scores songs from a table and records what it is sent."""

    def __init__(
        self,
        scores: dict[int, EvaluationScores],
        limit: int,
        failing: frozenset[int] = frozenset(),
        retryable: bool = True,
    ) -> None:
        """Set the scores to return and the songs that fail.

        Args:
            scores: The scores by song id.
            limit: What ``candidate_limit`` returns.
            failing: Ids of songs that fail to evaluate.
            retryable: Whether those failures may succeed on a retry.
        """
        self.scores = scores
        self.limit = limit
        self.failing = failing
        self.retryable = retryable
        self.sent: list[list[int]] = []

    def candidate_limit(self, request: PlaylistRequest) -> int:
        """Return the fixed limit.

        Args:
            request: The playlist request, unused.

        Returns:
            The limit.
        """
        return self.limit

    def evaluate_many(
        self, request: PlaylistRequest, candidates: Sequence[SongCandidate]
    ) -> BatchEvaluation:
        """Score the candidates from the table, failing the ones set to fail.

        Args:
            request: The playlist request, unused.
            candidates: The candidates to score.

        Returns:
            The results and failures in candidate order.
        """
        self.sent.append([candidate.song.song_id for candidate in candidates])
        results = []
        failures = []
        for candidate in candidates:
            song_id = candidate.song.song_id
            if song_id in self.failing:
                failures.append(
                    EvaluationFailure(
                        song_id=song_id,
                        message="The decider did not answer in time.",
                        retryable=self.retryable,
                    )
                )
            else:
                scores = self.scores[song_id]
                evaluated = EvaluatedCandidate(
                    candidate=candidate, scores=scores, match=True
                )
                results.append(EvaluationResult(evaluated=evaluated, model="fake"))
        return BatchEvaluation(results=results, failures=failures, skipped=0)


def test_the_state_cannot_be_changed_in_place() -> None:
    """A stage must return a copy; assigning a slot is an error."""
    state = WorkflowState(request=make_request())

    with pytest.raises(ValidationError):
        state.pool = []  # type: ignore[misc]


def test_next_attempt_keeps_the_request_and_scores_and_forgets_the_rest() -> None:
    """Only the request and the evaluated songs carry over to another attempt."""
    scored = make_evaluated(1, make_scores(0.9), match=True)
    state = WorkflowState(
        request=make_request(),
        pool=[make_candidate(1)],
        evaluated={1: scored},
        compose_error="Too few songs.",
    )

    following = state.next_attempt()

    assert following.request == state.request
    assert following.evaluated == {1: scored}
    assert following.pool == []
    assert following.draft is None
    assert following.compose_error is None
    assert state.pool and state.compose_error == "Too few songs."


def test_retrieve_fills_the_pool_and_leaves_the_rest() -> None:
    """The pool is what the retriever returned for the request."""
    request = make_request()
    retriever = FakeRetriever([make_candidate(5), make_candidate(3)])
    start = WorkflowState(request=request)

    state = RetrieveStage(retriever).run(start)

    assert [candidate.song.song_id for candidate in state.pool] == [5, 3]
    assert retriever.requests == [request]
    assert state.request == request
    assert start.pool == []


def test_evaluate_scores_only_the_front_of_the_pool_up_to_the_limit() -> None:
    """The stage takes the first ``candidate_limit`` songs of the pool."""
    pool = [make_candidate(number) for number in range(1, 6)]
    scores = {number: make_scores(0.9) for number in range(1, 6)}
    evaluator = FakeEvaluator(scores, limit=3)

    state = EvaluateStage(evaluator, make_settings()).run(
        WorkflowState(request=make_request(), pool=pool)
    )

    assert evaluator.sent == [[1, 2, 3]]
    assert set(state.evaluated) == {1, 2, 3}


def test_evaluate_does_not_ask_again_about_a_song_it_already_scored() -> None:
    """A song scored in an earlier attempt is kept and not sent again."""
    pool = [make_candidate(number) for number in range(1, 5)]
    earlier = make_evaluated(1, make_scores(0.9), match=True)
    evaluator = FakeEvaluator({number: make_scores(0.8) for number in (2, 3)}, limit=3)

    state = EvaluateStage(evaluator, make_settings()).run(
        WorkflowState(request=make_request(), pool=pool, evaluated={1: earlier})
    )

    assert evaluator.sent == [[2, 3]]
    assert set(state.evaluated) == {1, 2, 3}
    assert state.evaluated[1].scores == earlier.scores


def test_evaluate_judges_every_song_again_with_its_own_match_limits() -> None:
    """A lower standard admits a song that was scored under the usual one."""
    borderline = make_evaluated(1, make_scores(0.35), match=False)
    strong = make_evaluated(2, make_scores(0.8), match=True)
    start = WorkflowState(request=make_request(), evaluated={1: borderline, 2: strong})
    evaluator = FakeEvaluator({}, limit=0)

    usual = EvaluateStage(evaluator, make_settings()).run(start)
    lowered = EvaluateStage(evaluator, make_settings(match_min_dimension=0.3)).run(
        start
    )
    stricter = EvaluateStage(evaluator, make_settings(match_min_dimension=0.9)).run(
        start
    )

    assert (usual.evaluated[1].match, usual.evaluated[2].match) == (False, True)
    assert (lowered.evaluated[1].match, lowered.evaluated[2].match) == (True, True)
    assert (stricter.evaluated[1].match, stricter.evaluated[2].match) == (False, False)


def test_a_lowered_standard_does_not_admit_a_song_the_qualification_rejects() -> None:
    """The qualification limit is not lowered, so an unsuitable song stays out."""
    unsuitable = make_evaluated(1, make_scores(0.95, qualification=0.3), match=False)

    no_dimension_bar = make_settings(
        match_min_dimension=0.0, revision_match_min_dimension=0.0
    )

    state = EvaluateStage(FakeEvaluator({}, limit=0), no_dimension_bar).run(
        WorkflowState(request=make_request(), evaluated={1: unsuitable})
    )

    assert state.evaluated[1].match is False


@pytest.mark.parametrize("retryable", [True, False])
def test_evaluate_fails_when_the_decider_failed_for_every_song(
    retryable: bool,
) -> None:
    """With nothing scored and every call failed, the workflow cannot go on."""
    evaluator = FakeEvaluator(
        {}, limit=2, failing=frozenset({1, 2}), retryable=retryable
    )

    with pytest.raises(WorkflowFailed) as caught:
        EvaluateStage(evaluator, make_settings()).run(
            WorkflowState(
                request=make_request(),
                pool=[make_candidate(1), make_candidate(2)],
            )
        )

    assert caught.value.code is WorkflowFailureCode.EVALUATOR_UNAVAILABLE
    assert caught.value.retryable is retryable
    assert "The decider did not answer in time." in str(caught.value)


def test_evaluate_carries_on_when_only_some_songs_failed() -> None:
    """A partial outage is left to the composer to judge."""
    evaluator = FakeEvaluator({2: make_scores(0.9)}, limit=2, failing=frozenset({1}))

    state = EvaluateStage(evaluator, make_settings()).run(
        WorkflowState(
            request=make_request(),
            pool=[make_candidate(1), make_candidate(2)],
        )
    )

    assert set(state.evaluated) == {2}


def test_evaluate_carries_on_when_earlier_scores_exist_and_new_calls_fail() -> None:
    """Songs scored in an earlier attempt are enough to go on with."""
    earlier = make_evaluated(1, make_scores(0.9), match=True)
    evaluator = FakeEvaluator({}, limit=2, failing=frozenset({2}))

    state = EvaluateStage(evaluator, make_settings()).run(
        WorkflowState(
            request=make_request(),
            pool=[make_candidate(1), make_candidate(2)],
            evaluated={1: earlier},
        )
    )

    assert set(state.evaluated) == {1}


def test_compose_builds_the_playlist_from_the_best_matching_songs() -> None:
    """Songs that do not match are left out however high they scored."""
    evaluated = {
        1: make_evaluated(1, make_scores(0.6), match=True),
        2: make_evaluated(2, make_scores(0.9), match=True),
        3: make_evaluated(3, make_scores(0.99), match=False),
        4: make_evaluated(4, make_scores(0.7), match=True),
    }
    settings = make_settings()

    state = ComposeStage(PlaylistComposer(settings), settings).run(
        WorkflowState(request=make_request(song_count=2), evaluated=evaluated)
    )

    assert state.draft is not None
    assert [track.song.song_id for track in state.draft.tracks] == [2, 4]
    assert state.compose_error is None


def test_compose_records_why_the_playlist_could_not_be_filled() -> None:
    """Too few matches leave no draft and keep the composer's message."""
    evaluated = {1: make_evaluated(1, make_scores(0.9), match=True)}
    settings = make_settings()

    state = ComposeStage(PlaylistComposer(settings), settings).run(
        WorkflowState(request=make_request(song_count=3), evaluated=evaluated)
    )

    assert state.draft is None
    assert state.compose_error is not None
    assert "only 1 could be chosen" in state.compose_error
    assert "at most" in state.compose_error


def test_compose_clears_an_error_left_by_an_earlier_attempt() -> None:
    """A playlist that is composed leaves no stale error behind."""
    evaluated = {1: make_evaluated(1, make_scores(0.9), match=True)}
    settings = make_settings()

    state = ComposeStage(PlaylistComposer(settings), settings).run(
        WorkflowState(
            request=make_request(song_count=1),
            evaluated=evaluated,
            compose_error="Old error.",
        )
    )

    assert state.draft is not None
    assert state.compose_error is None
