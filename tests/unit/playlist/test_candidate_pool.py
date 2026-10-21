"""Tests for merging query results into the candidate pool.

``merge_query_results`` is pure, so it is tested with hand-written results of
fictional songs. They are the ones in ``docs/CANDIDATE_POOL_EXAMPLE.md``, so the
numbers in that document are checked here. ``build_candidate_pool`` is tested
with a fake hybrid search that records how it was called, so no Elasticsearch,
PostgreSQL or model is needed.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    QueryHit,
    QueryKind,
    RetrievalQuery,
    RetrievalSignals,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.retrieval import (
    QueryResult,
    build_candidate_pool,
    merge_passages,
    merge_query_results,
    query_weights,
)
from pop_can.search.hybrid_search import HybridSearch

RRF_K = 60
SCOPE_ARTISTS = ["Coldplay", "Radiohead"]
THEME = RetrievalQuery(kind=QueryKind.THEME, text="starting over")
MOOD = RetrievalQuery(
    kind=QueryKind.THEME_MOOD, text="starting over hopeful slightly melancholic"
)
SCENARIO = RetrievalQuery(
    kind=QueryKind.THEME_SCENARIO, text="starting over late-night driving"
)
POOL_ORDER = [102, 105, 101, 106, 103, 104]
EQUAL_WEIGHTS = dict.fromkeys(QueryKind, 1.0)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the values they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with some values replaced.

    Args:
        overrides: Settings that replace the ones in ``config.toml``.

    Returns:
        The settings. The pool defaults to 1 to 5 songs so that the cap is
        easy to see, and to the three queries of the worked example, all
        counting the same.
    """
    fields = {
        "candidate_pool_min": 1,
        "candidate_pool_max": 5,
        "query_plan_max_count": 3,
        "query_plan_count_at_min_variability": 1,
        "query_plan_count_at_max_variability": 1,
        "query_weight_theme": 1.0,
        "query_weight_theme_mood": 1.0,
        "query_weight_theme_scenario": 1.0,
        "query_weight_theme_mood_scenario": 1.0,
    } | overrides
    return Settings(_env_file=None, **fields)  # type: ignore[arg-type]


def rrf(*ranks: int) -> float:
    """Return the Reciprocal Rank Fusion score of a song found at ``ranks``.

    Args:
        ranks: The song's 1-based rank in each ranking that found it.

    Returns:
        The sum of ``1 / (60 + rank)``.
    """
    return sum(1 / (RRF_K + rank) for rank in ranks)


def make_candidate(
    song_id: int,
    text_rank: int | None = None,
    semantic_rank: int | None = None,
    passages: list[str] | None = None,
) -> SongCandidate:
    """Build what one query's hybrid search returns for a fictional song.

    Args:
        song_id: The song's id.
        text_rank: Its rank in the full-text results, if found there.
        semantic_rank: Its rank in the semantic results, if found there.
        passages: The texts of its evidence passages, numbered ``p1``, ``p2``...

    Returns:
        The candidate, with a fused score computed from its ranks.
    """
    ranks = [rank for rank in (text_rank, semantic_rank) if rank is not None]
    return SongCandidate(
        song=SongSummary(
            song_id=song_id, title=f"Song {song_id}", singers=[f"Singer {song_id}"]
        ),
        signals=RetrievalSignals(
            text_score=10.0 - text_rank if text_rank else None,
            text_rank=text_rank,
            semantic_score=1 - semantic_rank / 100 if semantic_rank else None,
            semantic_rank=semantic_rank,
            fused_score=rrf(*ranks),
        ),
        passages=[
            LyricPassage(passage_id=f"p{number}", source=PassageSource.LYRIC, text=text)
            for number, text in enumerate(passages or [], start=1)
        ],
    )


def example_results() -> list[QueryResult]:
    """Build the three queries' results from the worked example.

    Returns:
        The results of the theme, mood and scenario queries, in plan order.
    """
    return [
        (
            THEME,
            [
                make_candidate(
                    101, 1, 2, ["begin again tonight", "leave the old town"]
                ),
                make_candidate(
                    102, 2, 1, ["begin again tonight", "leave the old town"]
                ),
                make_candidate(103, 3),
                make_candidate(104, semantic_rank=3),
            ],
        ),
        (
            MOOD,
            [
                make_candidate(
                    102, 1, 1, ["a small light ahead", "begin again tonight"]
                ),
                make_candidate(105, 2, 2),
                make_candidate(101, 3),
            ],
        ),
        (
            SCENARIO,
            [
                make_candidate(106, 1, 2),
                make_candidate(105, semantic_rank=1),
                make_candidate(
                    102, 2, passages=["empty road at midnight", "begin again tonight"]
                ),
            ],
        ),
    ]


def song_ids(candidates: list[SongCandidate]) -> list[int]:
    """Return the song ids of ``candidates`` in order."""
    return [candidate.song.song_id for candidate in candidates]


def by_id(candidates: list[SongCandidate]) -> dict[int, SongCandidate]:
    """Index ``candidates`` by song id."""
    return {candidate.song.song_id: candidate for candidate in candidates}


def snapshot(results: list[QueryResult]) -> list[Any]:
    """Describe results as plain data, so a later change can be noticed.

    Args:
        results: Query results.

    Returns:
        Each query and its candidates as dictionaries.
    """
    return [
        (query.model_dump(), [candidate.model_dump() for candidate in candidates])
        for query, candidates in results
    ]


def test_the_worked_example_is_pooled_in_score_order() -> None:
    pool = merge_query_results(
        example_results(), pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert song_ids(pool) == POOL_ORDER
    expected_scores = {
        102: rrf(2, 1) + rrf(1, 1) + rrf(2),
        105: rrf(2, 2) + rrf(1),
        101: rrf(1, 2) + rrf(3),
        106: rrf(1, 2),
        103: rrf(3),
        104: rrf(3),
    }
    for candidate in pool:
        assert candidate.pool_score == pytest.approx(
            expected_scores[candidate.song.song_id]
        )


def test_the_cap_keeps_the_best_five_and_the_lower_id_of_a_tie() -> None:
    pool = merge_query_results(
        example_results(), pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert song_ids(pool) == [102, 105, 101, 106, 103]


@pytest.mark.parametrize("cap", range(1, 9))
def test_the_cap_is_always_honored_and_never_padded(cap: int) -> None:
    pool = merge_query_results(
        example_results(), pool_max=cap, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert song_ids(pool) == POOL_ORDER[:cap]
    assert len(set(song_ids(pool))) == len(pool)


def test_equal_scores_are_ordered_by_song_id_whatever_the_input_order() -> None:
    results = example_results()
    theme, theme_candidates = results[0]
    results[0] = (theme, list(reversed(theme_candidates)))

    pool = merge_query_results(
        results, pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert song_ids(pool) == POOL_ORDER


def test_overlapping_queries_give_one_candidate_per_song() -> None:
    results: list[QueryResult] = [
        (query, [make_candidate(song_id, 1) for song_id in (7, 8, 9)])
        for query in (THEME, MOOD, SCENARIO)
    ]

    pool = merge_query_results(
        results, pool_max=10, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert song_ids(pool) == [7, 8, 9]
    for candidate in pool:
        assert [hit.kind for hit in candidate.hits] == [
            QueryKind.THEME,
            QueryKind.THEME_MOOD,
            QueryKind.THEME_SCENARIO,
        ]


def test_every_querys_signals_survive_in_plan_order() -> None:
    results = example_results()
    song_102 = by_id(
        merge_query_results(
            results, pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
        )
    )[102]

    assert song_102.hits == [
        QueryHit(kind=kind, signals=candidates[index].signals)
        for kind, (_, candidates), index in zip(
            (QueryKind.THEME, QueryKind.THEME_MOOD, QueryKind.THEME_SCENARIO),
            results,
            (1, 0, 2),
            strict=True,
        )
    ]


def test_a_song_found_by_one_query_has_one_hit() -> None:
    song_106 = by_id(
        merge_query_results(
            example_results(), pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
        )
    )[106]

    assert [hit.kind for hit in song_106.hits] == [QueryKind.THEME_SCENARIO]
    assert song_106.signals == song_106.hits[0].signals


def test_signals_are_those_of_the_best_hit() -> None:
    pool = by_id(
        merge_query_results(
            example_results(), pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
        )
    )

    assert pool[102].signals.text_rank == 1
    assert pool[102].signals.semantic_rank == 1
    assert pool[102].signals.fused_score == pytest.approx(rrf(1, 1))
    assert pool[101].signals.text_rank == 1
    assert pool[101].signals.semantic_rank == 2


def test_the_earlier_query_wins_a_tie_between_hits() -> None:
    results: list[QueryResult] = [
        (THEME, [make_candidate(7, text_rank=1)]),
        (MOOD, [make_candidate(7, semantic_rank=1)]),
    ]

    [candidate] = merge_query_results(
        results, pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert candidate.signals.text_rank == 1
    assert candidate.signals.semantic_rank is None


def test_a_hit_without_a_fused_score_adds_nothing() -> None:
    bare = make_candidate(7)
    bare.signals.fused_score = None
    results: list[QueryResult] = [
        (THEME, [bare]),
        (MOOD, [make_candidate(7, text_rank=1)]),
    ]

    [candidate] = merge_query_results(
        results, pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert candidate.pool_score == pytest.approx(rrf(1))
    assert len(candidate.hits) == 2


def test_a_song_repeated_within_one_query_counts_once() -> None:
    results: list[QueryResult] = [
        (THEME, [make_candidate(7, text_rank=1), make_candidate(7, text_rank=5)])
    ]

    [candidate] = merge_query_results(
        results, pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert len(candidate.hits) == 1
    assert candidate.pool_score == pytest.approx(rrf(1))


def test_the_worked_example_keeps_one_passage_from_each_query() -> None:
    song_102 = by_id(
        merge_query_results(
            example_results(), pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
        )
    )[102]

    assert [(p.passage_id, p.text) for p in song_102.passages] == [
        ("p1", "begin again tonight"),
        ("p2", "a small light ahead"),
        ("p3", "empty road at midnight"),
    ]


def test_passages_numbered_by_different_searches_do_not_collide() -> None:
    results: list[QueryResult] = [
        (THEME, [make_candidate(7, 1, passages=["first"])]),
        (MOOD, [make_candidate(7, 1, passages=["second"])]),
    ]

    [candidate] = merge_query_results(
        results, pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert [(p.passage_id, p.text) for p in candidate.passages] == [
        ("p1", "first"),
        ("p2", "second"),
    ]


@pytest.mark.parametrize(
    ("passage_lists", "max_passages", "expected"),
    [
        pytest.param(
            [["a1", "a2"], ["b1", "b2"], ["c1"]],
            4,
            ["a1", "b1", "c1", "a2"],
            id="one_from_each_query_first",
        ),
        pytest.param(
            [["a", "b"], ["a", "c"]],
            3,
            ["a", "b", "c"],
            id="repeat_skipped_and_taken_later",
        ),
        pytest.param([["a1", "a2"], ["b1"]], 2, ["a1", "b1"], id="capped"),
        pytest.param([["a1", "a2", "a3"]], 2, ["a1", "a2"], id="one_query"),
        pytest.param([[], ["b1"]], 3, ["b1"], id="query_without_passages"),
        pytest.param([[], []], 3, [], id="no_passages"),
        pytest.param([], 3, [], id="no_queries"),
    ],
)
def test_passages_are_taken_round_robin_without_repeats(
    passage_lists: list[list[str]], max_passages: int, expected: list[str]
) -> None:
    lists = [
        [
            LyricPassage(passage_id=f"p{number}", source=PassageSource.LYRIC, text=text)
            for number, text in enumerate(texts, start=1)
        ]
        for texts in passage_lists
    ]

    merged = merge_passages(lists, max_passages)

    assert [passage.text for passage in merged] == expected
    assert [passage.passage_id for passage in merged] == [
        f"p{number}" for number in range(1, len(expected) + 1)
    ]


def test_a_passage_keeps_the_source_it_was_first_found_with() -> None:
    description = LyricPassage(
        passage_id="p1", source=PassageSource.DESCRIPTION, text="same"
    )
    lyric = LyricPassage(passage_id="p1", source=PassageSource.LYRIC, text="same")

    [merged] = merge_passages([[description], [lyric]], max_passages=3)

    assert merged.source is PassageSource.DESCRIPTION


def test_no_results_give_an_empty_pool() -> None:
    assert (
        merge_query_results([], pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS)
        == []
    )
    assert (
        merge_query_results(
            [(THEME, [])], pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
        )
        == []
    )


@pytest.mark.parametrize("pool_max", [0, -1])
def test_a_cap_below_one_is_rejected(pool_max: int) -> None:
    with pytest.raises(ValueError, match="pool_max must be at least 1"):
        merge_query_results(
            example_results(),
            pool_max=pool_max,
            max_passages=3,
            query_weights=EQUAL_WEIGHTS,
        )


def test_the_same_input_always_gives_the_same_pool() -> None:
    first = merge_query_results(
        example_results(), pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )
    second = merge_query_results(
        example_results(), pool_max=5, max_passages=3, query_weights=EQUAL_WEIGHTS
    )

    assert first == second


def test_the_inputs_are_not_changed_and_not_shared_with_the_pool() -> None:
    results = example_results()
    before = snapshot(results)

    pool = merge_query_results(
        results, pool_max=6, max_passages=3, query_weights=EQUAL_WEIGHTS
    )
    assert snapshot(results) == before

    for candidate in pool:
        candidate.song.singers.append("Someone Else")
        candidate.signals.text_rank = 99
        for hit in candidate.hits:
            hit.signals.semantic_rank = 99
        for passage in candidate.passages:
            passage.text = "changed"
    assert snapshot(results) == before


@dataclass
class FakeHybridSearch:
    """Stand-in for ``HybridSearch`` that answers each query from a table.

    Attributes:
        results: What a search for each query text returns; any other query
            returns nothing.
        error: Raised by every search instead, if set.
        calls: The query and the options of every search made.
    """

    results: dict[str, list[SongCandidate]] = field(default_factory=dict)
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def search(self, query: str, **options: Any) -> list[SongCandidate]:
        """Record the call and return copies of the canned candidates."""
        self.calls.append({"query": query, **options})
        if self.error is not None:
            raise self.error
        return [
            candidate.model_copy(deep=True) for candidate in self.results.get(query, [])
        ]


def make_searcher(
    results: list[QueryResult] | None = None, error: Exception | None = None
) -> FakeHybridSearch:
    """Build a fake search that answers with the given query results.

    Args:
        results: The candidates to return for each query.
        error: An error to raise from every search, if any.

    Returns:
        The fake.
    """
    table = {query.text: list(candidates) for query, candidates in results or []}
    return FakeHybridSearch(results=table, error=error)


def build_pool(
    searcher: FakeHybridSearch, settings: Settings, **overrides: object
) -> list[SongCandidate]:
    """Build the pool for the scope example, or a variation of it.

    Args:
        searcher: The fake search to run the queries on.
        settings: Settings that supply the limits.
        overrides: Request fields that replace those of the scope example.

    Returns:
        The pooled candidates.
    """
    fields = {
        "theme": "starting over",
        "song_count": 12,
        "mood": ["hopeful", "slightly melancholic"],
        "scenario": "late-night driving",
        "preferred_artists": SCOPE_ARTISTS,
    } | overrides
    request = PlaylistRequest.model_validate(fields, context=settings)
    return build_candidate_pool(request, cast(HybridSearch, searcher), settings)


def test_each_planned_query_is_searched_in_plan_order() -> None:
    searcher = make_searcher()

    build_pool(searcher, make_settings())

    assert [call["query"] for call in searcher.calls] == [
        THEME.text,
        MOOD.text,
        SCENARIO.text,
    ]


def test_the_search_limits_come_from_the_settings() -> None:
    settings = make_settings(
        candidate_pool_min=2,
        candidate_pool_max=7,
        passage_max_count=2,
        passage_max_length=90,
        preferred_artist_boost=3.5,
        semantic_preferred_artist_boost=0.07,
    )
    searcher = make_searcher()

    build_pool(searcher, settings)

    for call in searcher.calls:
        assert call["num_results"] == 7
        assert call["pool_size"] == 7
        assert call["max_passages"] == 2
        assert call["max_passage_length"] == 90
        assert call["text_preferred_boost"] == 3.5
        assert call["semantic_preferred_boost"] == 0.07


def test_every_query_lifts_the_preferred_artists() -> None:
    searcher = make_searcher()

    build_pool(searcher, make_settings())

    assert [call["preferred_singers"] for call in searcher.calls] == [SCOPE_ARTISTS] * 3


def test_avoided_artists_are_left_out_of_every_search() -> None:
    searcher = make_searcher()

    build_pool(searcher, make_settings(), avoid_artists=["Mira Stone"])

    assert [call["avoided_singers"] for call in searcher.calls] == [["Mira Stone"]] * 3


def test_absent_artists_are_passed_as_none() -> None:
    searcher = make_searcher()

    build_pool(searcher, make_settings(), preferred_artists=[])

    for call in searcher.calls:
        assert call["preferred_singers"] is None
        assert call["avoided_singers"] is None


def test_the_query_plan_cap_limits_the_searches() -> None:
    searcher = make_searcher()

    build_pool(searcher, make_settings(query_plan_max_count=1))

    assert [call["query"] for call in searcher.calls] == [THEME.text]


def test_the_pool_is_merged_and_capped_by_the_settings() -> None:
    searcher = make_searcher(example_results())

    assert song_ids(build_pool(searcher, make_settings(candidate_pool_max=5))) == [
        102,
        105,
        101,
        106,
        103,
    ]
    assert song_ids(build_pool(searcher, make_settings(candidate_pool_max=3))) == [
        102,
        105,
        101,
    ]


def test_a_thin_pool_is_returned_as_it_is() -> None:
    searcher = make_searcher([(THEME, [make_candidate(7, 1), make_candidate(8, 2)])])
    settings = make_settings(candidate_pool_min=4, candidate_pool_max=5)

    pool = build_pool(searcher, settings)

    assert song_ids(pool) == [7, 8]
    assert len(pool) < settings.candidate_pool_min


def test_an_error_from_a_search_is_not_swallowed() -> None:
    searcher = make_searcher(error=RuntimeError("search down"))

    with pytest.raises(RuntimeError, match="search down"):
        build_pool(searcher, make_settings())


def test_the_pool_score_is_each_hits_fused_score_times_its_querys_weight() -> None:
    weights = {
        QueryKind.THEME: 0.5,
        QueryKind.THEME_MOOD: 1.0,
        QueryKind.THEME_SCENARIO: 2.0,
        QueryKind.THEME_MOOD_SCENARIO: 1.0,
    }

    pool = merge_query_results(
        example_results(), pool_max=6, max_passages=3, query_weights=weights
    )

    for candidate in pool:
        assert candidate.pool_score == pytest.approx(
            sum(
                weights[hit.kind] * (hit.signals.fused_score or 0.0)
                for hit in candidate.hits
            )
        )


def test_a_heavier_query_brings_its_own_best_song_to_the_front() -> None:
    weights = dict.fromkeys(QueryKind, 0.01) | {QueryKind.THEME_SCENARIO: 100.0}
    scenario_results = example_results()[2][1]

    pool = merge_query_results(
        example_results(), pool_max=6, max_passages=3, query_weights=weights
    )

    assert pool[0].song.song_id == scenario_results[0].song.song_id
    assert pool[0].song.song_id != POOL_ORDER[0]


def test_the_best_hit_is_chosen_by_fused_score_whatever_the_weights() -> None:
    weights = dict.fromkeys(QueryKind, 1.0) | {QueryKind.THEME: 0.001}

    equal = by_id(merge_query_results(example_results(), 6, 3, EQUAL_WEIGHTS))
    weighted = by_id(merge_query_results(example_results(), 6, 3, weights))

    assert weighted[102].signals == equal[102].signals


def test_the_weight_of_each_kind_of_query_comes_from_the_settings() -> None:
    settings = make_settings(
        query_weight_theme=0.5,
        query_weight_theme_mood=1.5,
        query_weight_theme_scenario=2.5,
        query_weight_theme_mood_scenario=3.5,
    )

    assert query_weights(settings) == {
        QueryKind.THEME: 0.5,
        QueryKind.THEME_MOOD: 1.5,
        QueryKind.THEME_SCENARIO: 2.5,
        QueryKind.THEME_MOOD_SCENARIO: 3.5,
    }


def test_the_built_pool_counts_each_query_as_much_as_its_setting_says() -> None:
    settings = make_settings(
        query_weight_theme=0.01,
        query_weight_theme_mood=0.01,
        query_weight_theme_scenario=100.0,
    )
    scenario_first = example_results()[2][1][0].song.song_id

    pool = build_pool(make_searcher(example_results()), settings)

    assert pool[0].song.song_id == scenario_first
