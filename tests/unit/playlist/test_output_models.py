"""Tests for the models the workflow stages pass to each other.

One small, entirely fictional playlist (made-up songs and artists, no real
lyrics) is built by the helpers below. Its tracks are deliberately not in song
id order, so a round trip that sorted or re-keyed them would be noticed.
"""

import json
import math
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from pop_can.playlist.models import (
    EvaluatedCandidate,
    EvaluationScores,
    FinalPlaylist,
    IssueCode,
    LyricPassage,
    PassageSource,
    PlanningAction,
    PlanningResult,
    PlaylistDraft,
    PlaylistTrack,
    QueryHit,
    QueryKind,
    QueryPlan,
    RetrievalSignals,
    SongCandidate,
    SongSummary,
    ValidationIssue,
    ValidationResult,
)


def make_passages() -> list[LyricPassage]:
    """Build one lyric passage and one description passage."""
    return [
        LyricPassage(
            passage_id="p1",
            source=PassageSource.LYRIC,
            text="The last bus hums beneath the rain",
        ),
        LyricPassage(
            passage_id="p2",
            source=PassageSource.DESCRIPTION,
            text="A quiet song about travelling home after a long night.",
        ),
    ]


def make_candidate(song_id: int = 117) -> SongCandidate:
    """Build a candidate found by the full-text search only.

    Args:
        song_id: The id of the fictional song.

    Returns:
        A candidate with two passages and no semantic signal.
    """
    return SongCandidate(
        song=SongSummary(
            song_id=song_id,
            title="Night Bus Home",
            singers=["Lena Harbor"],
            release_year=2009,
        ),
        signals=RetrievalSignals(text_score=7.25, text_rank=2, fused_score=0.0161),
        passages=make_passages(),
    )


def make_track(
    song_id: int,
    title: str,
    singers: list[str],
    scores: EvaluationScores,
    explanation: str,
) -> PlaylistTrack:
    """Build one playlist track.

    Args:
        song_id: The id of the fictional song.
        title: The song's title.
        singers: The song's singers.
        scores: The track's evaluation scores.
        explanation: Why the song fits.

    Returns:
        The track.
    """
    return PlaylistTrack(
        song=SongSummary(song_id=song_id, title=title, singers=singers),
        scores=scores,
        explanation=explanation,
    )


def make_playlist() -> FinalPlaylist:
    """Build the fictional playlist: three songs, unsorted ids, one issue."""
    tracks = [
        make_track(
            302,
            "Paper Lanterns",
            ["The Quiet Meadows"],
            EvaluationScores(theme=0.91, mood=0.85, scenario=0.7, qualification=0.88),
            "Opens softly and sets a hopeful mood.",
        ),
        make_track(
            117,
            "Night Bus Home",
            ["Lena Harbor"],
            EvaluationScores(
                theme=0.8, mood=0.75, artist_preference=1.0, qualification=0.82
            ),
            "A late-night journey that suits the driving scenario.",
        ),
        make_track(
            245,
            "Second Spring",
            ["Lena Harbor", "Miro Vale"],
            EvaluationScores(theme=0.95, qualification=0.9),
            "Closes the playlist on a fresh start.",
        ),
    ]
    issue = ValidationIssue(
        code=IssueCode.ARTIST_CAP_EXCEEDED,
        message="Lena Harbor appears twice.",
        song_ids=[117, 245],
    )
    return FinalPlaylist(
        title="Starting Over, Slowly",
        description="Hopeful late-night songs about new beginnings.",
        tracks=tracks,
        validation=ValidationResult(issues=[issue]),
    )


@pytest.fixture
def playlist() -> FinalPlaylist:
    """The fictional final playlist."""
    return make_playlist()


@pytest.fixture
def parsed(playlist: FinalPlaylist) -> dict[str, object]:
    """The fictional playlist as the JSON a client would receive, parsed."""
    return json.loads(playlist.model_dump_json())


def test_final_playlist_round_trips_through_json(playlist: FinalPlaylist) -> None:
    """Serializing to JSON and loading it again gives an equal playlist."""
    restored = FinalPlaylist.model_validate_json(playlist.model_dump_json())

    assert restored == playlist


def test_round_trip_keeps_ids_and_ordering(playlist: FinalPlaylist) -> None:
    """Song ids come back in playing order, not sorted."""
    restored = FinalPlaylist.model_validate_json(playlist.model_dump_json())

    assert [track.song.song_id for track in restored.tracks] == [302, 117, 245]


def test_round_trip_keeps_scores(playlist: FinalPlaylist) -> None:
    """Every score survives exactly, and a dimension not asked about stays None."""
    restored = FinalPlaylist.model_validate_json(playlist.model_dump_json())

    first, second, third = (track.scores for track in restored.tracks)
    assert first == EvaluationScores(
        theme=0.91,
        mood=0.85,
        scenario=0.7,
        artist_preference=None,
        qualification=0.88,
    )
    assert second.artist_preference == 1.0
    assert second.scenario is None
    assert third.mood is None
    assert third.qualification == 0.9


def test_round_trip_keeps_explanations_and_validation(playlist: FinalPlaylist) -> None:
    """Explanations, title, description and the validation issue survive."""
    restored = FinalPlaylist.model_validate_json(playlist.model_dump_json())

    assert [track.explanation for track in restored.tracks] == [
        "Opens softly and sets a hopeful mood.",
        "A late-night journey that suits the driving scenario.",
        "Closes the playlist on a fresh start.",
    ]
    assert restored.title == "Starting Over, Slowly"
    assert restored.description == "Hopeful late-night songs about new beginnings."
    (issue,) = restored.validation.issues
    assert issue.code is IssueCode.ARTIST_CAP_EXCEEDED
    assert issue.song_ids == [117, 245]
    assert not restored.validation.passed


def test_standards_lowered_defaults_to_false_and_survives_the_round_trip(
    playlist: FinalPlaylist,
) -> None:
    """A playlist made at the usual standard says so; a lowered one keeps its flag."""
    lowered = playlist.model_copy(update={"standards_lowered": True})

    assert playlist.standards_lowered is False
    restored = FinalPlaylist.model_validate_json(lowered.model_dump_json())
    assert restored.standards_lowered is True


def test_json_text_uses_plain_values(
    playlist: FinalPlaylist, parsed: dict[str, object]
) -> None:
    """The JSON holds ids as numbers, enums as strings and missing scores as null."""
    assert parsed == playlist.model_dump(mode="json")
    tracks = parsed["tracks"]
    assert isinstance(tracks, list)
    assert tracks[0]["song"]["song_id"] == 302
    assert tracks[0]["scores"]["artist_preference"] is None
    validation = parsed["validation"]
    assert isinstance(validation, dict)
    assert validation["issues"][0]["code"] == "artist_cap_exceeded"


def test_draft_round_trips_in_track_order_and_needs_a_track(
    playlist: FinalPlaylist,
) -> None:
    """A draft keeps its tracks in order through JSON, and an empty one is refused."""
    draft = PlaylistDraft(
        title=playlist.title, description=playlist.description, tracks=playlist.tracks
    )

    restored = PlaylistDraft.model_validate_json(draft.model_dump_json())

    assert restored == draft
    assert [track.song.song_id for track in restored.tracks] == [302, 117, 245]
    with pytest.raises(ValidationError):
        PlaylistDraft(title="Empty", description="No songs.", tracks=[])


def test_candidate_round_trips_with_missing_signals() -> None:
    """Signals a search did not provide stay None, and both passage sources survive."""
    candidate = make_candidate()

    restored = SongCandidate.model_validate_json(candidate.model_dump_json())

    assert restored == candidate
    assert restored.signals.semantic_score is None
    assert restored.signals.semantic_rank is None
    assert [passage.source for passage in restored.passages] == [
        PassageSource.LYRIC,
        PassageSource.DESCRIPTION,
    ]


def make_pooled_candidate() -> SongCandidate:
    """Build a candidate that two queries found, as the candidate pool does.

    Returns:
        A candidate with a hit for each query and the sum of their scores.
    """
    candidate = make_candidate()
    candidate.hits = [
        QueryHit(
            kind=QueryKind.THEME,
            signals=RetrievalSignals(text_score=7.25, text_rank=2, fused_score=0.0161),
        ),
        QueryHit(
            kind=QueryKind.THEME_MOOD,
            signals=RetrievalSignals(
                semantic_score=0.82, semantic_rank=1, fused_score=0.0164
            ),
        ),
    ]
    candidate.pool_score = 0.0325
    return candidate


def test_a_candidate_from_a_search_has_no_hits_or_pool_score() -> None:
    """Hits and the pool score belong to pooled candidates only."""
    candidate = make_candidate()

    assert candidate.hits == []
    assert candidate.pool_score is None


def test_pooled_candidate_round_trips_with_each_querys_signals() -> None:
    """Both hits, their kinds and the pool score survive JSON."""
    candidate = make_pooled_candidate()

    restored = SongCandidate.model_validate_json(candidate.model_dump_json())

    assert restored == candidate
    assert [hit.kind for hit in restored.hits] == [
        QueryKind.THEME,
        QueryKind.THEME_MOOD,
    ]
    assert restored.hits[1].signals.semantic_rank == 1
    assert restored.pool_score == 0.0325


def test_hit_kinds_must_be_unique_within_a_candidate() -> None:
    """Two hits from the same kind of query are rejected, naming the kind."""
    hit = QueryHit(kind=QueryKind.THEME, signals=RetrievalSignals(text_rank=1))

    with pytest.raises(ValidationError, match=r"repeated: \['theme'\]"):
        SongCandidate(song=make_candidate().song, hits=[hit, hit])


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_pool_score_is_rejected(value: float) -> None:
    """A pool score of NaN or infinity is rejected."""
    with pytest.raises(ValidationError):
        SongCandidate(song=make_candidate().song, pool_score=value)


def test_evaluated_candidate_round_trips_with_its_passages() -> None:
    """The candidate with its passages, the scores and the match all survive."""
    evaluated = EvaluatedCandidate(
        candidate=make_candidate(),
        scores=EvaluationScores(theme=0.8, qualification=0.8),
        match=True,
    )

    restored = EvaluatedCandidate.model_validate_json(evaluated.model_dump_json())

    assert restored == evaluated
    assert [passage.passage_id for passage in restored.candidate.passages] == [
        "p1",
        "p2",
    ]


def test_a_playlist_with_repeated_songs_can_still_be_represented() -> None:
    """Rules like unique songs are reported as issues, not refused by the model."""
    track = make_track(
        117,
        "Night Bus Home",
        ["Lena Harbor"],
        EvaluationScores(theme=0.8, qualification=0.8),
        "Fits.",
    )
    issue = ValidationIssue(
        code=IssueCode.DUPLICATE_SONG, message="Song 117 repeats.", song_ids=[117]
    )

    playlist = FinalPlaylist(
        title="Repeats",
        description="Same song twice.",
        tracks=[track, track],
        validation=ValidationResult(issues=[issue]),
    )

    restored = FinalPlaylist.model_validate_json(playlist.model_dump_json())
    assert [item.song.song_id for item in restored.tracks] == [117, 117]


def test_validation_result_passes_only_without_issues() -> None:
    """``passed`` is true for an empty issue list and false otherwise."""
    issue = ValidationIssue(code=IssueCode.WRONG_SONG_COUNT, message="Expected 12.")

    assert ValidationResult().passed
    assert not ValidationResult(issues=[issue]).passed


def test_passed_is_not_written_to_json() -> None:
    """``passed`` is derived, so it must not be serialized and then rejected on reload."""
    dumped = json.loads(ValidationResult().model_dump_json())

    assert dumped == {"issues": []}
    assert ValidationResult.model_validate(dumped) == ValidationResult()


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_scores_at_the_ends_of_the_scale_are_accepted(value: float) -> None:
    """Both 0 and 1 are valid scores."""
    scores = EvaluationScores(theme=value, mood=value, qualification=value)

    assert scores.theme == value
    assert scores.mood == value


@pytest.mark.parametrize("value", [-0.01, 1.01, math.nan, math.inf, -math.inf])
def test_scores_outside_zero_to_one_are_rejected(value: float) -> None:
    """Out-of-range and non-finite scores are rejected on every dimension."""
    for field in ("theme", "mood", "scenario", "artist_preference", "qualification"):
        fields = {"theme": 0.5, "qualification": 0.5} | {field: value}
        with pytest.raises(ValidationError) as excinfo:
            EvaluationScores.model_validate(fields)
        assert excinfo.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "field", ["text_score", "semantic_score", "semantic_boost", "fused_score"]
)
def test_non_finite_retrieval_scores_are_rejected(field: str) -> None:
    """A retrieval score of NaN or infinity is rejected."""
    for value in (math.nan, math.inf):
        with pytest.raises(ValidationError):
            RetrievalSignals.model_validate({field: value})


@pytest.mark.parametrize(
    ("attempt", "location"),
    [
        pytest.param(
            lambda: SongSummary(song_id=1, title="  "), ("title",), id="song-title"
        ),
        pytest.param(
            lambda: SongSummary(song_id=1, title="Song", singers=[" "]),
            ("singers", 0),
            id="singer",
        ),
        pytest.param(
            lambda: LyricPassage(passage_id="p1", source=PassageSource.LYRIC, text=""),
            ("text",),
            id="passage-text",
        ),
        pytest.param(
            lambda: LyricPassage(passage_id=" ", source=PassageSource.LYRIC, text="x"),
            ("passage_id",),
            id="passage-id",
        ),
        pytest.param(
            lambda: make_track(
                1, "Song", [], EvaluationScores(theme=0.5, qualification=0.5), " "
            ),
            ("explanation",),
            id="explanation",
        ),
        pytest.param(
            lambda: ValidationIssue(code=IssueCode.AVOIDED_ARTIST, message=""),
            ("message",),
            id="issue-message",
        ),
        pytest.param(
            lambda: FinalPlaylist(
                title=" ",
                description="d",
                tracks=[make_playlist().tracks[0]],
                validation=ValidationResult(),
            ),
            ("title",),
            id="playlist-title",
        ),
        pytest.param(
            lambda: FinalPlaylist(
                title="t",
                description="",
                tracks=[make_playlist().tracks[0]],
                validation=ValidationResult(),
            ),
            ("description",),
            id="playlist-description",
        ),
    ],
)
def test_blank_text_is_rejected(
    attempt: Callable[[], object], location: tuple[str | int, ...]
) -> None:
    """Text that must say something cannot be blank, wherever it appears."""
    with pytest.raises(ValidationError) as excinfo:
        attempt()

    assert excinfo.value.errors()[0]["loc"] == location


def test_a_playlist_needs_at_least_one_track() -> None:
    """An empty track list is rejected."""
    with pytest.raises(ValidationError) as excinfo:
        FinalPlaylist(
            title="t", description="d", tracks=[], validation=ValidationResult()
        )

    assert excinfo.value.errors()[0]["loc"] == ("tracks",)


def test_passage_ids_must_be_unique_within_a_candidate() -> None:
    """Two passages sharing an id are rejected, naming the repeated id."""
    passage = make_passages()[0]

    with pytest.raises(ValidationError, match=r"repeated: \['p1'\]"):
        SongCandidate(song=make_candidate().song, passages=[passage, passage])


@pytest.mark.parametrize(
    ("model", "data"),
    [
        (SongSummary, {"song_id": 1, "title": "Song", "album": "Extra"}),
        (RetrievalSignals, {"bm25": 1.0}),
        (EvaluationScores, {"theme": 0.5, "qualification": 0.5, "vibe": 0.5}),
        (ValidationResult, {"issues": [], "passed": True}),
    ],
    ids=["song", "signals", "scores", "validation"],
)
def test_unknown_fields_are_rejected(
    model: type[SongSummary | RetrievalSignals | EvaluationScores | ValidationResult],
    data: dict[str, object],
) -> None:
    """A field the model does not define is an error, not silently dropped."""
    with pytest.raises(ValidationError) as excinfo:
        model.model_validate(data)

    assert excinfo.value.errors()[0]["type"] == "extra_forbidden"


def test_unknown_passage_source_and_issue_code_are_rejected() -> None:
    """Only the defined passage sources and issue codes are accepted."""
    with pytest.raises(ValidationError):
        LyricPassage.model_validate(
            {"passage_id": "p1", "source": "lyrics", "text": "x"}
        )
    with pytest.raises(ValidationError):
        ValidationIssue.model_validate({"code": "bogus", "message": "x"})


def test_planning_action_is_only_allow_or_reject() -> None:
    """A third action would need a decision about what the workflow does."""
    assert {action.value for action in PlanningAction} == {"allow", "reject"}


def test_query_plan_identifies_queries_by_position() -> None:
    """Ids come from the list order, so a model never has to write them."""
    plan = QueryPlan(queries=["starting over", "a new beginning", "sunrise"])

    assert plan.query_ids == ["q1", "q2", "q3"]
    assert plan.fallback_used is False


def test_query_plan_strips_whitespace_around_queries() -> None:
    """Queries are kept as text with no padding."""
    plan = QueryPlan(queries=["  starting over\n"])

    assert plan.queries == ["starting over"]


@pytest.mark.parametrize(
    "data",
    [
        {"queries": []},
        {"queries": ["starting over", "   "]},
        {"queries": ["starting over"], "category": "theme"},
        {"queries": ["starting over"], "fallback_used": "sometimes"},
    ],
    ids=["no-queries", "blank-query", "extra-field", "not-a-bool"],
)
def test_invalid_query_plans_are_rejected(data: dict[str, object]) -> None:
    """An empty plan, a blank query and an unknown field are all errors."""
    with pytest.raises(ValidationError):
        QueryPlan.model_validate(data)


def test_allowed_result_carries_its_query_plan() -> None:
    """An allowed request proceeds with a plan, which survives a JSON round trip."""
    plan = QueryPlan(queries=["starting over", "a new beginning"], fallback_used=True)
    result = PlanningResult(action=PlanningAction.ALLOW, query_plan=plan)

    assert PlanningResult.model_validate_json(result.model_dump_json()) == result
    assert result.query_plan == plan


def test_allowed_result_without_a_plan_is_rejected() -> None:
    """Allowing a request but giving retrieval nothing to search is an error."""
    with pytest.raises(ValidationError, match="needs a query plan"):
        PlanningResult(action=PlanningAction.ALLOW)


def test_rejected_result_with_a_plan_is_rejected() -> None:
    """A rejected request must never reach retrieval, so it carries no plan."""
    with pytest.raises(ValidationError, match="has no query plan"):
        PlanningResult(
            action=PlanningAction.REJECT,
            query_plan=QueryPlan(queries=["starting over"]),
        )


def test_rejected_result_has_no_plan() -> None:
    """A rejection is just the action."""
    result = PlanningResult(action=PlanningAction.REJECT)

    assert result.query_plan is None


def test_planning_result_rejects_unknown_fields_and_actions() -> None:
    """Only allow and reject exist, and the result has only its own fields."""
    with pytest.raises(ValidationError):
        PlanningResult.model_validate({"action": "clarify"})
    with pytest.raises(ValidationError) as excinfo:
        PlanningResult.model_validate({"action": "reject", "reason": "policy"})

    assert excinfo.value.errors()[0]["type"] == "extra_forbidden"
