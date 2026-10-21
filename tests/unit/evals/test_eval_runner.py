"""Tests for the search and decider evaluations in ``pop_can.evals.evaluator``.

No service is needed. The text and vector searches are replaced by fakes that
return a fixed ranking, the catalog by a fake that makes up songs, and the
decider by the fake the ``SongEvaluator`` tests use. The two committed ground-truth files are
loaded as they are, so a malformed row fails here and not in the middle of a
long run.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from pop_can.catalog.song_repository import Credit, Song
from pop_can.config import Settings
from pop_can.evals import charts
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
    QueryKind,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.retrieval import join_words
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
RRF_K = 60
NO_MATCH_ANSWERS = {"theme": 0.4, "mood": 0.4, "scenario": 0.4, "qualification": 0.1}


def make_settings() -> Settings:
    """Build settings from ``config.toml`` with the limits the tests rely on.

    Returns:
        Settings with a query plan of up to four queries and match limits of
        0.5 for the qualification and 0.4 per dimension.
    """
    return Settings(
        _env_file=None,
        query_plan_max_count=4,
        query_plan_count_at_max_variability=4,
        hybrid_text_weight=1.0,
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


class QuerySearch:
    """A search that returns the ranking chosen for the query, or nothing."""

    def __init__(self, rankings: dict[str, list[int]]) -> None:
        """Store the rankings to return.

        Args:
            rankings: Song ids, best first, by query text.
        """
        self.rankings = rankings

    def __call__(self, query: str, depth: int) -> list[SongCandidate]:
        """Return the front of the query's ranking.

        Args:
            query: The query text.
            depth: How many results were asked for.

        Returns:
            The first ``depth`` songs chosen for the query; none if no ranking
            was chosen for it.
        """
        return [make_candidate(i) for i in self.rankings.get(query, [])[:depth]]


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
    text: FakeSearch | None = None,
    vector: FakeSearch | None = None,
    songs: FakeSongs | None = None,
    decider: FakeDecider | None = None,
    settings: Settings | None = None,
) -> Evalutator:
    """Build an evaluator over fakes.

    Args:
        text: The full-text search.
        vector: The semantic search.
        songs: The catalog to read songs from.
        decider: The decider to ask.
        settings: The settings; the ones the tests rely on if omitted.

    Returns:
        The evaluator.
    """
    settings = settings or make_settings()
    return Evalutator(
        settings,
        text or FakeSearch([]),
        vector or FakeSearch([]),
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


def search_scores(
    evaluator: Evalutator,
    cases: list[RetrievalCase],
    k_values: list[int],
    rrf_k_values: list[int] | None = None,
    vector_weights: list[float] | None = None,
) -> dict[tuple[str, str, int], SearchScore]:
    """Score the searches and index the scores.

    Args:
        evaluator: The evaluator.
        cases: The cases to search for.
        k_values: How many results to look at.
        rrf_k_values: Levels of the fusion constant; 60 if omitted.
        vector_weights: Levels of the semantic weight; 1 if omitted.

    Returns:
        The scores by search, kind of query and K.
    """
    scores = evaluator.evaluate_search(
        cases, k_values, rrf_k_values or [RRF_K], vector_weights or [1.0]
    )
    return {(score.method, score.query, score.k): score for score in scores}


def test_evaluate_search_cuts_every_k_from_one_search_per_query() -> None:
    """Each search runs once per query, to the pool depth, and every K slices it."""
    ranking = [9, 8, 7, 6, 5, 4, 1, 3, 2, 10]
    text, vector = FakeSearch(ranking), FakeSearch(ranking)
    evaluator = make_evaluator(text, vector)
    depth = evaluator.settings.candidate_pool_max

    scores = search_scores(
        evaluator, [make_retrieval_case(1), make_retrieval_case(9)], [5, 10]
    )

    for search in (text, vector):
        assert len(search.calls) == 2 * 4
        assert {called_depth for _, called_depth in search.calls} == {depth}
    assert {method for method, _, _ in scores} == {
        "text",
        "vector",
        "hybrid k=60 tw=1 vw=1",
    }
    assert {query for _, query, _ in scores} == {
        "theme",
        "theme_mood",
        "theme_scenario",
        "theme_mood_scenario",
        "merged_pool",
    }
    for (_, _, k), score in scores.items():
        if k == 5:
            assert score.hit_rate == 0.5 and score.mrr == 0.5
        else:
            assert score.hit_rate == 1.0
            assert score.mrr == pytest.approx((1 + 1 / 7) / 2)


def test_the_hybrid_search_is_scored_at_every_level_of_rrf_k() -> None:
    """A low rrf_k favours the song both searches put first; a high one the song in both."""
    text = FakeSearch([1, 11, 12, 13, 2])
    vector = FakeSearch([20, 21, 22, 23, 2])
    evaluator = make_evaluator(text, vector)

    scores = search_scores(evaluator, [make_retrieval_case(1)], [1, 2], [1, 60])

    assert scores["hybrid k=1 tw=1 vw=1", "theme", 1].hit_rate == 1.0
    assert scores["hybrid k=60 tw=1 vw=1", "theme", 1].hit_rate == 0.0
    assert scores["hybrid k=60 tw=1 vw=1", "theme", 2].hit_rate == 1.0
    assert scores["text", "theme", 1].hit_rate == 1.0
    assert scores["vector", "theme", 1].hit_rate == 0.0


def test_the_hybrid_search_is_scored_at_every_level_of_the_vector_weight() -> None:
    """Weighing the semantic ranking more moves its first song ahead of the text one."""
    text = FakeSearch([1, 2])
    vector = FakeSearch([2, 1])
    evaluator = make_evaluator(text, vector)

    scores = search_scores(
        evaluator, [make_retrieval_case(1)], [1], vector_weights=[1.0, 2.0]
    )

    assert scores["hybrid k=60 tw=1 vw=1", "theme", 1].hit_rate == 1.0
    assert scores["hybrid k=60 tw=1 vw=2", "theme", 1].hit_rate == 0.0


def test_the_configured_text_weight_is_used_and_named() -> None:
    """The text weight comes from the settings, and the name says which one ran."""
    settings = make_settings().model_copy(update={"hybrid_text_weight": 3.0})
    evaluator = make_evaluator(
        FakeSearch([1, 2]), FakeSearch([2, 1]), settings=settings
    )

    scores = search_scores(
        evaluator, [make_retrieval_case(1)], [1], vector_weights=[2.0]
    )

    assert scores["hybrid k=60 tw=3 vw=2", "theme", 1].hit_rate == 1.0


def make_query_rankings(
    theme: list[int],
    theme_mood: list[int],
    theme_scenario: list[int],
    theme_mood_scenario: list[int],
) -> dict[str, list[int]]:
    """Name the ranking each query of the test request gets.

    Args:
        theme: The ranking for the theme query.
        theme_mood: The ranking for the theme and mood query.
        theme_scenario: The ranking for the theme and scenario query.
        theme_mood_scenario: The ranking for the query with all three.

    Returns:
        The rankings by query text.
    """
    mood, scenario = REQUEST["mood"], REQUEST["scenario"]
    return {
        join_words(REQUEST["theme"]): theme,
        join_words(REQUEST["theme"], *mood): theme_mood,
        join_words(REQUEST["theme"], scenario): theme_scenario,
        join_words(REQUEST["theme"], *mood, scenario): theme_mood_scenario,
    }


def test_the_merged_pool_ranks_a_song_several_queries_found_first() -> None:
    """A song every query put second beats the song each query put first."""
    settings = make_settings().model_copy(
        update={f"query_weight_{kind.value}": 1.0 for kind in QueryKind}
    )
    rankings = make_query_rankings([2, 1], [3, 1], [4, 1], [5, 1])
    evaluator = make_evaluator(QuerySearch(rankings), FakeSearch([]), settings=settings)

    scores = search_scores(evaluator, [make_retrieval_case(1)], [1, 2])

    for kind in QueryKind:
        assert scores["text", kind.value, 1].hit_rate == 0.0
    assert scores["text", "merged_pool", 1].hit_rate == 1.0
    assert scores["text", "merged_pool", 1].mrr == 1.0
    assert scores["hybrid k=60 tw=1 vw=1", "merged_pool", 1].hit_rate == 1.0


@pytest.mark.parametrize(
    ("theme_weight", "full_weight", "expected_hit_rate"),
    [(3.0, 1.0, 1.0), (1.0, 3.0, 0.0)],
)
def test_the_merged_pool_counts_each_kind_of_query_by_its_weight(
    theme_weight: float, full_weight: float, expected_hit_rate: float
) -> None:
    """The query that counts more puts its first song first; its own score is unchanged."""
    settings = make_settings().model_copy(
        update={f"query_weight_{kind.value}": 1.0 for kind in QueryKind}
        | {
            "query_weight_theme": theme_weight,
            "query_weight_theme_mood_scenario": full_weight,
        }
    )
    rankings = make_query_rankings([2], [], [], [3])
    evaluator = make_evaluator(QuerySearch(rankings), FakeSearch([]), settings=settings)

    scores = search_scores(evaluator, [make_retrieval_case(2)], [1])

    assert scores["text", "theme", 1].hit_rate == 1.0
    assert scores["text", "merged_pool", 1].hit_rate == expected_hit_rate


@pytest.mark.parametrize(
    ("cases", "k_values", "rrf_k_values", "vector_weights"),
    [
        ([], [5], [60], [1.0]),
        ([make_retrieval_case(1)], [], [60], [1.0]),
        ([make_retrieval_case(1)], [0, 5], [60], [1.0]),
        ([make_retrieval_case(1)], [5, 101], [60], [1.0]),
        ([make_retrieval_case(1)], [5], [], [1.0]),
        ([make_retrieval_case(1)], [5], [0], [1.0]),
        ([make_retrieval_case(1)], [5], [60], []),
        ([make_retrieval_case(1)], [5], [60], [0.0]),
    ],
)
def test_evaluate_search_rejects_levels_that_cannot_be_scored(
    cases: list[RetrievalCase],
    k_values: list[int],
    rrf_k_values: list[int],
    vector_weights: list[float],
) -> None:
    """No cases, a K outside the pool, or a missing or non-positive level is a mistake."""
    with pytest.raises(ValueError):
        make_evaluator(FakeSearch([1]), FakeSearch([1])).evaluate_search(
            cases, k_values, rrf_k_values, vector_weights
        )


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


def test_the_levels_to_compare_are_optional_lists() -> None:
    """Omitted levels stay None, so the configured values are used instead."""
    base = ["search", "--ground-truth", "cases.jsonl", "--k", "5"]

    omitted = parse_args(base)
    given = parse_args([*base, "--rrf-k", "10", "20", "--vector-weight", "1", "2.5"])

    assert (omitted.rrf_k, omitted.vector_weight) == (None, None)
    assert (given.rrf_k, given.vector_weight) == ([10, 20], [1.0, 2.5])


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
        parameters={
            "k": [5, 10],
            "rrf_k": [20, 60],
            "text_weight": 1.0,
            "vector_weights": [1.0, 2.0],
        },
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


def make_levels_run() -> EvaluationRun:
    """Build a search run that compares eight searches, as a run with levels does.

    Returns:
        The run: text, vector and six hybrid levels, each scored at two values
        of K for two kinds of query.
    """
    methods = ["text", "vector"] + [
        f"hybrid k={rrf_k} tw=1 vw={weight}"
        for rrf_k in (10, 20, 60)
        for weight in (1, 2)
    ]
    scores = [
        SearchScore(
            method=method,
            query=query,
            k=k,
            hit_rate=0.1 * (number + 1),
            mrr=0.05 * (number + 1),
        )
        for query in ("theme", "merged_pool")
        for k in (5, 10)
        for number, method in enumerate(methods)
    ]
    return EvaluationRun(
        command="search",
        ran_at=datetime(2026, 10, 20, 12, 21, 25, tzinfo=UTC),
        ground_truth=Path("cases.jsonl"),
        parameters={"k": [5, 10], "rrf_k": [10, 20, 60], "vector_weights": [1.0, 2.0]},
        results=scores,
    )


def test_the_search_chart_has_a_line_for_every_level_being_compared() -> None:
    """More searches than the three the chart started with each get a line and a legend entry."""
    figure = charts.plot_run(make_levels_run())

    [legend] = figure.legends
    assert len(legend.get_texts()) == 8
    assert len(figure.axes) == 2 * 2


def test_a_decider_run_is_charted_as_bars() -> None:
    """A saved decider run is drawn with the decider chart, whatever the evaluation."""
    summary = summarize_decider(
        [make_outcome("positive", include=True, match=True)], 0, 0.4
    )
    run = EvaluationRun(
        command="decider",
        ran_at=datetime(2026, 10, 20, 12, 0, 0, tzinfo=UTC),
        ground_truth=Path("labels.jsonl"),
        parameters={"sample_size": 1, "seed": 42},
        results=summary,
    )

    assert len(charts.plot_run(run).axes) == 3


def test_the_plot_command_charts_a_saved_run_beside_its_results_file(
    tmp_path: Path,
) -> None:
    """The chart takes the results file's name, so each run has its own chart."""
    results_file = make_levels_run().save(tmp_path)

    charts.main(["plot", "--results", str(results_file)])

    chart_file = results_file.with_suffix(".png")
    assert chart_file.exists() and chart_file.stat().st_size > 0


def test_the_chart_command_needs_the_results_file_to_plot() -> None:
    """Plotting a saved run names its file; evaluating still takes the evaluator's arguments."""
    assert charts.parse_args(["plot", "--results", "run.json"]).results == Path(
        "run.json"
    )
    assert charts.parse_args(["search", "--ground-truth", "c.jsonl", "--k", "5"]).k == [
        5
    ]
    with pytest.raises(SystemExit):
        charts.parse_args(["plot"])


@pytest.mark.parametrize(
    ("highest", "expected"),
    [(0.0, 0.1), (0.04, 0.1), (0.27, 0.3), (0.61, 0.7), (0.95, 1.0), (1.0, 1.0)],
)
def test_the_score_axis_stops_just_above_the_highest_score(
    highest: float, expected: float
) -> None:
    """Differences of a few points stay visible, and the axis never passes 1."""
    assert charts.axis_limit(highest) == pytest.approx(expected)


def test_each_row_of_the_search_chart_is_scaled_to_its_own_scores() -> None:
    """Hit rate and MRR are on different scales, so they do not share one axis."""
    figure = charts.plot_run(make_levels_run())

    hit_rate_top = figure.axes[0].get_ylim()[1]
    mrr_top = figure.axes[-1].get_ylim()[1]
    assert mrr_top < hit_rate_top


def test_the_full_request_is_searched_as_one_more_combination() -> None:
    """The theme, moods and scenario are joined into a fourth query, beside the planned three."""
    text, vector = FakeSearch([1]), FakeSearch([1])
    evaluator = make_evaluator(text, vector)

    scores = search_scores(evaluator, [make_retrieval_case(1)], [1])

    searched = [query for query, _ in text.calls]
    assert searched == [
        "starting over",
        "starting over calm",
        "starting over late-night driving",
        "starting over calm late-night driving",
    ]
    assert {query for _, query, _ in scores} >= {"theme_mood_scenario"}


def test_a_request_without_a_mood_has_no_full_request_combination() -> None:
    """Without both a mood and a scenario the combination would repeat another query."""
    case = RetrievalCase.model_validate(
        {"song_id": 1, "title": "Title", "artist": "Artist"} | REQUEST | {"mood": []}
    )
    text = FakeSearch([1])
    evaluator = make_evaluator(text, FakeSearch([1]))

    scores = search_scores(evaluator, [case], [1])

    assert [query for query, _ in text.calls] == [
        "starting over",
        "starting over late-night driving",
    ]
    assert "theme_mood_scenario" not in {query for _, query, _ in scores}
