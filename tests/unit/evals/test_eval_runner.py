"""Tests for the search and decider evaluations in ``pop_can.evals.evaluator``.

No service is needed. Searches are replaced by a fake that returns a fixed
ranking, the catalog by a fake that makes up songs, and the decider by the fake
the ``SongEvaluator`` tests use. The two committed ground-truth files are
loaded as they are, so a malformed row fails here and not in the middle of a
long run.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from pop_can.catalog.song_repository import Credit, Song
from pop_can.config import Settings
from pop_can.evals.evaluator import (
    DeciderCase,
    DeciderOutcome,
    EvaluationRun,
    Evalutator,
    RequestLabels,
    RetrievalCase,
    SearchScore,
    candidate_from_song,
    load_cases,
    parse_args,
    summarize_decider,
)
from pop_can.playlist.evaluator import SongEvaluator
from pop_can.playlist.models import (
    EvaluationScores,
    PlaylistRequest,
    SongCandidate,
    SongSummary,
)
from tests.unit.playlist.test_evaluator import (
    FULL_ANSWERS,
    QUESTIONS,
    FakeDecider,
    make_decider_error,
    make_response,
)

DATA = Path(__file__).resolve().parents[3] / "pop_can" / "evals" / "data"
KINDS = ("positive", "hard_negative", "easy_negative")
REQUEST = {"theme": "starting over", "mood": ["calm"], "scenario": "late-night driving"}
LABELS = {
    "positive": {"include": True, "theme": True, "mood": True, "scenario": True},
    "hard_negative": {"include": False, "theme": True, "mood": True, "scenario": False},
    "easy_negative": {
        "include": False,
        "theme": False,
        "mood": None,
        "scenario": None,
    },
}
NO_MATCH_ANSWERS = {"theme": 0.4, "mood": 0.4, "scenario": 0.4, "qualification": 0.1}


def make_settings() -> Settings:
    """Build settings from ``config.toml`` with the limits the tests rely on.

    Returns:
        Settings with a query plan of up to three queries and match limits of
        0.5 for the qualification and 0.4 per dimension.
    """
    return Settings(
        _env_file=None,
        query_plan_max_count=3,
        match_min_qualification=0.5,
        match_min_dimension=0.4,
    )


def make_candidate(song_id: int) -> SongCandidate:
    """Build a candidate with no passages.

    Args:
        song_id: The song's id.

    Returns:
        The candidate.
    """
    return SongCandidate(song=SongSummary(song_id=song_id, title=f"Song {song_id}"))


class FakeSearch:
    """A search that always returns the same ranking and records its calls."""

    def __init__(self, ranking: list[int]) -> None:
        """Store the ranking to return.

        Args:
            ranking: Song ids, best first.
        """
        self.ranking = ranking
        self.calls: list[tuple[str, int]] = []

    def __call__(self, query: str, depth: int) -> list[SongCandidate]:
        """Record the call and return the front of the ranking.

        Args:
            query: The query text.
            depth: How many results were asked for.

        Returns:
            The first ``depth`` songs of the ranking.
        """
        self.calls.append((query, depth))
        return [make_candidate(song_id) for song_id in self.ranking[:depth]]


class FakeSongs:
    """A catalog that makes up a song for any id and records the ids asked for."""

    def __init__(self) -> None:
        """Start with no lookups."""
        self.requested: list[int] = []

    def get_song(self, song_id: int) -> Song:
        """Record the lookup and make up the song.

        Args:
            song_id: The song's id.

        Returns:
            A song with a short lyric and one singer.
        """
        self.requested.append(song_id)
        return Song(
            song_id=song_id,
            title=f"Song {song_id}",
            lyric="la la la",
            credits=[Credit(role="singer", artist_id=1, name="Singer")],
        )


def make_evaluator(
    search_methods: dict[str, FakeSearch] | None = None,
    songs: FakeSongs | None = None,
    decider: FakeDecider | None = None,
) -> Evalutator:
    """Build an evaluator over fakes.

    Args:
        search_methods: The searches to compare, by name.
        songs: The catalog to read songs from.
        decider: The decider to ask.

    Returns:
        The evaluator.
    """
    settings = make_settings()
    return Evalutator(
        settings,
        search_methods or {},
        songs or FakeSongs(),
        SongEvaluator(decider or FakeDecider(), QUESTIONS, settings),
    )


def make_retrieval_case(song_id: int) -> RetrievalCase:
    """Build a retrieval case that asks about theme, mood and scenario.

    Args:
        song_id: The song the case should find.

    Returns:
        The case.
    """
    return RetrievalCase.model_validate(
        {"song_id": song_id, "title": "Title", "artist": "Artist"} | REQUEST
    )


def make_decider_case(song_id: int) -> DeciderCase:
    """Build a decider case with one request of each kind.

    Args:
        song_id: The song the case is about.

    Returns:
        The case.
    """
    return DeciderCase.model_validate(
        {
            "song_id": song_id,
            "title": f"Song {song_id}",
            "requests": dict.fromkeys(KINDS, REQUEST),
            "labels": LABELS,
        }
    )


def make_outcome(kind: str, *, include: bool, match: bool) -> DeciderOutcome:
    """Build what the decider said about a pair, with the same scores each time.

    Args:
        kind: The kind of request.
        include: The label: whether the song belongs on the playlist.
        match: Whether the decider called the song a match.

    Returns:
        The outcome. Its theme score of 0.8 agrees with the label and its mood
        score of 0.2 does not.
    """
    return DeciderOutcome(
        kind=kind,
        labels=RequestLabels(include=include, theme=True, mood=True, scenario=None),
        scores=EvaluationScores(theme=0.8, mood=0.2, qualification=0.9),
        match=match,
    )


def test_hit_rate_and_mrr_match_a_hand_calculation() -> None:
    """The song at rank 1, at rank 3 and missing give 2/3 and (1 + 1/3 + 0) / 3."""
    results = [[1, 0, 0], [0, 0, 1], [0, 0, 0]]

    assert Evalutator._calculate_hit_rate(results) == pytest.approx(2 / 3)
    assert Evalutator._calculate_mrr(results) == pytest.approx((1 + 1 / 3) / 3)


def test_evaluate_search_cuts_every_k_from_one_search_per_query() -> None:
    """Each query is searched once, at the largest K, and smaller K values slice it."""
    search = FakeSearch([9, 8, 7, 6, 5, 4, 1, 3, 2, 10])
    evaluator = make_evaluator({"fake": search})

    scores = evaluator.evaluate_search(
        [make_retrieval_case(1), make_retrieval_case(9)], [5, 10]
    )

    assert len(search.calls) == 2 * 3
    assert {depth for _, depth in search.calls} == {10}
    assert {score.query for score in scores} == {
        "theme",
        "theme_mood",
        "theme_scenario",
    }
    at_5 = [score for score in scores if score.k == 5]
    at_10 = [score for score in scores if score.k == 10]
    assert all(score.hit_rate == 0.5 and score.mrr == 0.5 for score in at_5)
    assert all(score.hit_rate == 1.0 for score in at_10)
    assert all(score.mrr == pytest.approx((1 + 1 / 7) / 2) for score in at_10)


@pytest.mark.parametrize(
    ("cases", "k_values"),
    [([], [5]), ([make_retrieval_case(1)], []), ([make_retrieval_case(1)], [0, 5])],
)
def test_evaluate_search_rejects_no_cases_and_a_k_below_one(
    cases: list[RetrievalCase], k_values: list[int]
) -> None:
    """Dividing by zero cases and looking at no results are mistakes, not scores."""
    with pytest.raises(ValueError):
        make_evaluator({"fake": FakeSearch([1])}).evaluate_search(cases, k_values)


def test_ground_truth_files_load_and_every_request_is_valid() -> None:
    """Both committed files fit their models and describe valid requests."""
    settings = make_settings()
    retrieval = load_cases(DATA / "ground_truth.jsonl", RetrievalCase)
    decider = load_cases(DATA / "evaluator_ground_truth.jsonl", DeciderCase)

    assert len(retrieval) == 500
    assert len({case.song_id for case in retrieval}) == 500
    assert len(decider) == 100
    assert len({case.song_id for case in decider}) == 100
    fields = [(c.theme, c.mood, c.scenario) for c in retrieval] + [
        (r.theme, r.mood, r.scenario)
        for case in decider
        for r in case.requests.values()
    ]
    for theme, mood, scenario in fields:
        PlaylistRequest.model_validate(
            {"theme": theme, "mood": mood, "scenario": scenario, "song_count": 1},
            context=settings,
        )


def test_decider_ground_truth_has_one_positive_and_two_negatives_per_song() -> None:
    """Only the positive request is to be included, and a hard negative changes one part."""
    for case in load_cases(DATA / "evaluator_ground_truth.jsonl", DeciderCase):
        assert list(case.requests) == list(KINDS)
        assert {kind: label.include for kind, label in case.labels.items()} == {
            "positive": True,
            "hard_negative": False,
            "easy_negative": False,
        }
        positive = case.requests["positive"].model_dump()
        hard = case.requests["hard_negative"].model_dump()
        assert sum(positive[name] != hard[name] for name in positive) == 1


def test_a_case_whose_labels_do_not_match_its_requests_is_rejected() -> None:
    """A request without a label would silently drop out of the summary."""
    with pytest.raises(ValueError, match="label"):
        DeciderCase.model_validate(
            {
                "song_id": 1,
                "title": "Song 1",
                "requests": {"positive": REQUEST},
                "labels": {},
            }
        )


def test_candidate_from_song_shows_the_full_lyric_as_one_passage() -> None:
    """The decider is shown the whole lyric, and nothing for a song without one."""
    song = FakeSongs().get_song(7)

    candidate = candidate_from_song(song)
    without_lyric = candidate_from_song(song.model_copy(update={"lyric": None}))

    assert [passage.text for passage in candidate.passages] == ["la la la"]
    assert candidate.song.singers == ["Singer"]
    assert without_lyric.passages == []


def test_summarize_decider_counts_precision_recall_and_match_rates() -> None:
    """One hit, one miss, one false match and one correct rejection give 1/2 each."""
    outcomes = [
        make_outcome("positive", include=True, match=True),
        make_outcome("positive", include=True, match=False),
        make_outcome("hard_negative", include=False, match=True),
        make_outcome("easy_negative", include=False, match=False),
    ]

    summary = summarize_decider(outcomes, failures=2, dimension_limit=0.4)

    assert (summary.judged, summary.failures) == (4, 2)
    assert (summary.precision, summary.recall, summary.f1) == (0.5, 0.5, 0.5)
    assert summary.match_rate == {
        "positive": 0.5,
        "hard_negative": 1.0,
        "easy_negative": 0.0,
    }
    assert summary.dimension_accuracy == {"theme": 1.0, "mood": 0.0}


def test_summarize_decider_reports_nothing_it_cannot_compute() -> None:
    """With no outcomes there is nothing to divide, so the scores are missing."""
    summary = summarize_decider([], failures=3, dimension_limit=0.4)

    assert (summary.precision, summary.recall, summary.f1) == (None, None, None)
    assert summary.match_rate == {} and summary.dimension_accuracy == {}


def test_evaluate_decider_scores_each_request_and_skips_a_failed_call() -> None:
    """A failure is counted and the other requests of the song are still judged."""
    decider = FakeDecider(
        make_response(**FULL_ANSWERS),
        make_decider_error(),
        make_response(**NO_MATCH_ANSWERS),
    )
    evaluator = make_evaluator(decider=decider)

    summary = evaluator.evaluate_decider([make_decider_case(1)], 5, seed=0)

    assert (summary.judged, summary.failures) == (2, 1)
    assert summary.match_rate == {"positive": 1.0, "easy_negative": 0.0}
    assert (summary.precision, summary.recall) == (1.0, 1.0)
    assert summary.dimension_accuracy == {"theme": 1.0, "mood": 1.0, "scenario": 1.0}
    assert len(decider.requests) == 3


def test_evaluate_decider_samples_the_same_songs_for_the_same_seed() -> None:
    """Two runs with one seed ask about the same songs, and the sample size is a cap."""
    cases = [make_decider_case(song_id) for song_id in range(1, 6)]
    asked = []
    for _ in range(2):
        songs = FakeSongs()
        decider = FakeDecider(*[make_response(**FULL_ANSWERS)] * 6)
        make_evaluator(songs=songs, decider=decider).evaluate_decider(cases, 2, seed=7)
        asked.append(songs.requested)

    assert asked[0] == asked[1]
    assert len(asked[0]) == 2


def test_the_command_line_needs_every_argument() -> None:
    """Nothing is defaulted, so a missing value is an error rather than a guess."""
    args = parse_args(["search", "--ground-truth", "cases.jsonl", "--k", "5", "10"])
    assert (args.command, args.ground_truth, args.k) == (
        "search",
        Path("cases.jsonl"),
        [5, 10],
    )

    for argv in (
        ["search", "--ground-truth", "cases.jsonl"],
        ["decider", "--seed", "1"],
    ):
        with pytest.raises(SystemExit):
            parse_args(argv)


def make_run(command: str, ran_at: datetime) -> EvaluationRun:
    """Build a search run with one score.

    Args:
        command: The evaluation's name.
        ran_at: When the run started.

    Returns:
        The run.
    """
    score = SearchScore(method="text", query="theme", k=5, hit_rate=0.5, mrr=0.25)
    return EvaluationRun(
        command=command,
        ran_at=ran_at,
        ground_truth=Path("cases.jsonl"),
        parameters={"k": [5, 10]},
        results=[score],
    )


def test_runs_are_saved_under_names_that_sort_by_start_time(tmp_path: Path) -> None:
    """The name holds the date and time, so the results folder lists runs in order."""
    earlier = make_run("search", datetime(2026, 10, 20, 9, 5, 7, tzinfo=UTC))
    later = make_run("search", datetime(2026, 10, 20, 11, 30, 45, tzinfo=UTC))
    folder = tmp_path / "results"

    later_file = later.save(folder)
    earlier_file = earlier.save(folder)

    assert later_file.name == "search_20261020_113045.json"
    assert earlier_file.name == "search_20261020_090507.json"
    assert sorted(path.name for path in folder.iterdir()) == [
        earlier_file.name,
        later_file.name,
    ]


def test_a_saved_run_reads_back_the_same(tmp_path: Path) -> None:
    """Both kinds of results survive the round trip through the file."""
    search = make_run("search", datetime(2026, 10, 20, 9, 5, 7, tzinfo=UTC))
    summary = summarize_decider([], failures=2, dimension_limit=0.4)
    decider = EvaluationRun(
        command="decider",
        ran_at=search.ran_at,
        ground_truth=Path("labels.jsonl"),
        parameters={"sample_size": 10, "seed": 42},
        results=summary,
    )

    for run in (search, decider):
        text = run.save(tmp_path).read_text(encoding="utf-8")
        assert EvaluationRun.model_validate_json(text) == run
