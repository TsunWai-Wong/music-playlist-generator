"""Tests for merging query results into the candidate pool.

``merge_query_results`` is pure, so it is tested with hand-written results of
fictional songs. They are the ones in ``docs/CANDIDATE_POOL_EXAMPLE.md``, so the
numbers in that document are checked here. ``build_candidate_pool`` and
``CandidateRetriever`` are tested with a fake hybrid search that records how it
was called, so no Elasticsearch, PostgreSQL or model is needed. The wiring
of ``CandidateRetriever.from_settings`` is checked without calling any service.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from pydantic import SecretStr

from pop_can.catalog.song_repository import SongRepository
from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    QueryHit,
    QueryPlan,
    RetrievalQuery,
    RetrievalSignals,
    SimilarSongs,
    SimilarSongsStatus,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.retrieval import (
    CandidateRetriever,
    QueryResult,
    build_candidate_pool,
    merge_passages,
    merge_query_results,
)
from pop_can.search.gemini_embedder import GeminiEmbedder
from pop_can.search.hybrid_search import HybridSearch
from pop_can.search.vector_search import GEMINI_TABLE

RRF_K = 60
SCOPE_ARTISTS = ["Coldplay", "Radiohead"]
THEME = RetrievalQuery(query_id="q1", text="starting over")
MOOD = RetrievalQuery(query_id="q2", text="starting over hopeful slightly melancholic")
SCENARIO = RetrievalQuery(query_id="q3", text="starting over late-night driving")
PLAN = QueryPlan(queries=[THEME.text, MOOD.text, SCENARIO.text])
POOL_ORDER = [101, 102, 106, 105, 103, 104]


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
        easy to see, the fallback plan to the three queries of the worked
        example, and no similar songs are searched.
    """
    fields = {
        "candidate_pool_min": 1,
        "candidate_pool_max": 5,
        "query_plan_max_count": 3,
        "associative_query_count_at_min_variability": 0,
        "associative_query_count_at_max_variability": 0,
        "similar_seed_count_at_min_variability": 0,
        "similar_seed_count_at_max_variability": 0,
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


def merge(results: list[QueryResult], pool_max: int) -> list[SongCandidate]:
    """Merge ``results`` with room for three passages per song.

    Args:
        results: Each query with the candidates its search returned.
        pool_max: Most candidates to return.

    Returns:
        The pooled candidates.
    """
    return merge_query_results(results, pool_max=pool_max, max_passages=3)


def test_the_worked_example_takes_each_querys_best_song_first() -> None:
    pool = merge(example_results(), pool_max=6)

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


def test_the_cap_keeps_the_front_of_the_pool() -> None:
    pool = merge(example_results(), pool_max=5)

    assert song_ids(pool) == [101, 102, 106, 105, 103]


@pytest.mark.parametrize("cap", range(1, 9))
def test_the_cap_is_always_honored_and_never_padded(cap: int) -> None:
    pool = merge(example_results(), pool_max=cap)

    assert song_ids(pool) == POOL_ORDER[:cap]
    assert len(set(song_ids(pool))) == len(pool)


def test_every_query_gets_a_share_of_the_pool_however_weak_its_scores() -> None:
    strong = [
        make_candidate(song_id, rank) for song_id, rank in enumerate(range(1, 7), 1)
    ]
    weak = [make_candidate(10 + rank, 50 + rank) for rank in range(1, 7)]

    pool = merge([(THEME, strong), (MOOD, weak)], pool_max=4)

    assert song_ids(pool) == [1, 11, 2, 12]


def test_every_query_has_a_place_even_when_there_are_more_queries_than_places() -> None:
    results: list[QueryResult] = [
        (query, [make_candidate(song_id, 1)])
        for song_id, query in zip((7, 8, 9), (THEME, MOOD, SCENARIO), strict=True)
    ]

    assert song_ids(merge(results, pool_max=2)) == [7, 8]


def test_a_query_that_finds_nothing_leaves_its_places_to_the_other_songs() -> None:
    songs = [make_candidate(song_id, song_id) for song_id in range(1, 7)]

    pool = merge([(THEME, songs), (MOOD, [])], pool_max=4)

    assert song_ids(pool) == [1, 2, 3, 4]


def test_a_song_two_queries_claim_uses_up_the_share_of_both() -> None:
    first = [make_candidate(song_id, song_id) for song_id in (1, 2, 3, 4, 5)]
    second = [
        make_candidate(song_id, rank) for rank, song_id in enumerate((1, 2, 6), 1)
    ]

    pool = merge([(THEME, first), (MOOD, second)], pool_max=4)

    assert song_ids(pool) == [1, 2, 3, 6]
    assert [hit.query_id for hit in pool[0].hits] == ["q1", "q2"]


def test_the_places_left_go_by_combined_score_not_by_the_best_single_rank() -> None:
    first = [
        make_candidate(song_id, rank) for rank, song_id in enumerate((1, 2, 3, 4, 5), 1)
    ]
    second = [
        make_candidate(song_id, rank) for rank, song_id in enumerate((1, 2, 6, 7, 5), 1)
    ]

    pool = merge([(THEME, first), (MOOD, second)], pool_max=4)

    assert song_ids(pool) == [1, 2, 5, 3]
    assert pool[2].pool_score == pytest.approx(rrf(5, 5))


def test_equal_scores_are_ordered_by_song_id_whatever_the_input_order() -> None:
    claimed = [make_candidate(3, 1), make_candidate(2, 2)]
    mood = (MOOD, [make_candidate(3, 1), make_candidate(2, 2)])
    ties = [make_candidate(30, 5), make_candidate(20, 5)]

    forward = merge([(THEME, claimed + ties), mood], pool_max=4)
    backward = merge([(THEME, claimed + ties[::-1]), mood], pool_max=4)

    assert song_ids(forward) == song_ids(backward) == [3, 2, 20, 30]


def test_the_front_of_the_pool_follows_the_order_of_each_querys_results() -> None:
    results = example_results()
    theme, theme_candidates = results[0]
    results[0] = (theme, list(reversed(theme_candidates)))

    assert song_ids(merge(results, pool_max=6)) != POOL_ORDER


def test_overlapping_queries_give_one_candidate_per_song() -> None:
    results: list[QueryResult] = [
        (query, [make_candidate(song_id, 1) for song_id in (7, 8, 9)])
        for query in (THEME, MOOD, SCENARIO)
    ]

    pool = merge(results, pool_max=10)

    assert song_ids(pool) == [7, 8, 9]
    for candidate in pool:
        assert [hit.query_id for hit in candidate.hits] == ["q1", "q2", "q3"]


def test_every_querys_signals_survive_in_plan_order() -> None:
    results = example_results()
    song_102 = by_id(merge(results, pool_max=6))[102]

    assert song_102.hits == [
        QueryHit(query_id=query.query_id, signals=candidates[index].signals)
        for (query, candidates), index in zip(results, (1, 0, 2), strict=True)
    ]


def test_a_song_found_by_one_query_has_one_hit() -> None:
    song_106 = by_id(merge(example_results(), pool_max=6))[106]

    assert [hit.query_id for hit in song_106.hits] == ["q3"]
    assert song_106.signals == song_106.hits[0].signals


def test_signals_are_those_of_the_best_hit() -> None:
    pool = by_id(merge(example_results(), pool_max=6))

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

    [candidate] = merge(results, pool_max=5)

    assert candidate.signals.text_rank == 1
    assert candidate.signals.semantic_rank is None


def test_a_hit_without_a_fused_score_adds_nothing() -> None:
    bare = make_candidate(7)
    bare.signals.fused_score = None
    results: list[QueryResult] = [
        (THEME, [bare]),
        (MOOD, [make_candidate(7, text_rank=1)]),
    ]

    [candidate] = merge(results, pool_max=5)

    assert candidate.pool_score == pytest.approx(rrf(1))
    assert len(candidate.hits) == 2


def test_a_song_repeated_within_one_query_counts_once() -> None:
    results: list[QueryResult] = [
        (THEME, [make_candidate(7, text_rank=1), make_candidate(7, text_rank=5)])
    ]

    [candidate] = merge(results, pool_max=5)

    assert len(candidate.hits) == 1
    assert candidate.pool_score == pytest.approx(rrf(1))


def test_every_query_counts_the_same_in_the_pool_score() -> None:
    pool = merge(example_results(), pool_max=6)

    for candidate in pool:
        assert candidate.pool_score == pytest.approx(
            sum(hit.signals.fused_score or 0.0 for hit in candidate.hits)
        )


def test_the_worked_example_keeps_one_passage_from_each_query() -> None:
    song_102 = by_id(merge(example_results(), pool_max=6))[102]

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

    [candidate] = merge(results, pool_max=5)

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
    assert merge([], pool_max=5) == []
    assert merge([(THEME, [])], pool_max=5) == []


@pytest.mark.parametrize("pool_max", [0, -1])
def test_a_cap_below_one_is_rejected(pool_max: int) -> None:
    with pytest.raises(ValueError, match="pool_max must be at least 1"):
        merge(example_results(), pool_max=pool_max)


def test_the_same_input_always_gives_the_same_pool() -> None:
    first = merge(example_results(), pool_max=5)
    second = merge(example_results(), pool_max=5)

    assert first == second


def test_the_inputs_are_not_changed_and_not_shared_with_the_pool() -> None:
    results = example_results()
    before = snapshot(results)

    pool = merge(results, pool_max=6)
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
        similar: The songs nearest to each seed song id; any other seed has
            none.
        error: Raised by every search instead, if set.
        calls: The query and the options of every search made.
        similar_calls: The seed and the options of every similar-songs search.
    """

    results: dict[str, list[SongCandidate]] = field(default_factory=dict)
    similar: dict[int, list[SongCandidate]] = field(default_factory=dict)
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    similar_calls: list[dict[str, Any]] = field(default_factory=list)

    def search(self, query: str, **options: Any) -> list[SongCandidate]:
        """Record the call and return copies of the canned candidates."""
        self.calls.append({"query": query, **options})
        if self.error is not None:
            raise self.error
        return [
            candidate.model_copy(deep=True) for candidate in self.results.get(query, [])
        ]

    def get_similar_songs(
        self,
        song_id: int,
        num_results: int,
        avoided_singers: list[str] | None = None,
    ) -> SimilarSongs:
        """Record the call and return copies of the canned neighbours."""
        self.similar_calls.append(
            {
                "song_id": song_id,
                "num_results": num_results,
                "avoided_singers": avoided_singers,
            }
        )
        return SimilarSongs(
            seed_song_id=song_id,
            status=SimilarSongsStatus.FOUND,
            candidates=[
                candidate.model_copy(deep=True)
                for candidate in self.similar.get(song_id, [])
            ],
        )


def make_searcher(
    results: list[QueryResult] | None = None,
    error: Exception | None = None,
    similar: dict[int, list[SongCandidate]] | None = None,
) -> FakeHybridSearch:
    """Build a fake search that answers with the given query results.

    Args:
        results: The candidates to return for each query.
        error: An error to raise from every search, if any.
        similar: The candidates to return for each seed song id.

    Returns:
        The fake.
    """
    table = {query.text: list(candidates) for query, candidates in results or []}
    return FakeHybridSearch(results=table, similar=similar or {}, error=error)


def make_neighbour(song_id: int, rank: int) -> SongCandidate:
    """Build what a similar-songs search returns for a fictional song.

    Args:
        song_id: The song's id.
        rank: Its 1-based rank among the seed's neighbours.

    Returns:
        The candidate, with a semantic rank and score against the seed only.
    """
    return SongCandidate(
        song=SongSummary(song_id=song_id, title=f"Song {song_id}"),
        signals=RetrievalSignals(semantic_score=1 - rank / 100, semantic_rank=rank),
    )


def make_request(settings: Settings, **overrides: object) -> PlaylistRequest:
    """Build the scope example request, or a variation of it.

    Args:
        settings: Settings that supply the request limits.
        overrides: Request fields that replace those of the scope example.

    Returns:
        The validated request.
    """
    fields = {
        "theme": "starting over",
        "song_count": 12,
        "mood": ["hopeful", "slightly melancholic"],
        "scenario": "late-night driving",
        "preferred_artists": SCOPE_ARTISTS,
    } | overrides
    return PlaylistRequest.model_validate(fields, context=settings)


def build_pool(
    searcher: FakeHybridSearch,
    settings: Settings,
    plan: QueryPlan = PLAN,
    **overrides: object,
) -> list[SongCandidate]:
    """Build the pool for the scope example, or a variation of it.

    Args:
        searcher: The fake search to run the queries on.
        settings: Settings that supply the limits.
        plan: The search texts to run.
        overrides: Request fields that replace those of the scope example.

    Returns:
        The pooled candidates.
    """
    request = make_request(settings, **overrides)
    return build_candidate_pool(request, plan, cast(HybridSearch, searcher), settings)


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


def test_every_query_of_the_given_plan_is_searched_whatever_the_cap() -> None:
    searcher = make_searcher()

    build_pool(searcher, make_settings(query_plan_max_count=1))

    assert [call["query"] for call in searcher.calls] == [
        THEME.text,
        MOOD.text,
        SCENARIO.text,
    ]


def test_the_pool_is_merged_and_capped_by_the_settings() -> None:
    searcher = make_searcher(example_results())

    assert song_ids(build_pool(searcher, make_settings(candidate_pool_max=5))) == [
        101,
        102,
        106,
        105,
        103,
    ]
    assert song_ids(build_pool(searcher, make_settings(candidate_pool_max=3))) == [
        101,
        102,
        106,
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


def similar_settings(**overrides: object) -> Settings:
    """Build settings that use up to two seeds of two songs each.

    Args:
        overrides: Settings that replace these.

    Returns:
        Settings with room for the worked example and its neighbours.
    """
    fields = {
        "candidate_pool_max": 10,
        "similar_seed_count_at_max_variability": 2,
        "similar_songs_per_seed": 2,
    } | overrides
    return make_settings(**fields)


def example_neighbours() -> dict[int, list[SongCandidate]]:
    """Give the nearest songs to the two best songs of the worked example.

    Returns:
        Song 101 has the neighbours 201 and 202; song 102 has 203 and 103, which
        the theme query also found.
    """
    return {
        101: [make_neighbour(201, 1), make_neighbour(202, 2)],
        102: [make_neighbour(203, 1), make_neighbour(103, 2)],
    }


@pytest.mark.parametrize(
    ("variability", "seeds"), [(0.0, []), (0.5, [101]), (1.0, [101, 102])]
)
def test_the_best_songs_of_the_pool_are_the_seeds_as_variability_rises(
    variability: float, seeds: list[int]
) -> None:
    searcher = make_searcher(example_results())

    build_pool(searcher, similar_settings(), variability=variability)

    assert [call["song_id"] for call in searcher.similar_calls] == seeds


def test_each_seed_brings_the_configured_number_of_songs() -> None:
    searcher = make_searcher(example_results())

    build_pool(searcher, similar_settings(similar_songs_per_seed=7), variability=1.0)

    assert {call["num_results"] for call in searcher.similar_calls} == {7}


def test_avoided_artists_are_left_out_of_the_similar_songs() -> None:
    searcher = make_searcher(example_results())

    build_pool(
        searcher, similar_settings(), variability=1.0, avoid_artists=["Mira Stone"]
    )

    assert [call["avoided_singers"] for call in searcher.similar_calls] == [
        ["Mira Stone"]
    ] * 2


def test_absent_avoided_artists_are_passed_as_none() -> None:
    searcher = make_searcher(example_results())

    build_pool(searcher, similar_settings(), variability=1.0)

    assert [call["avoided_singers"] for call in searcher.similar_calls] == [None] * 2


def test_similar_songs_join_the_pool_as_sources_of_their_own() -> None:
    searcher = make_searcher(example_results(), similar=example_neighbours())

    pool = build_pool(searcher, similar_settings(), variability=1.0)

    assert song_ids(pool) == [101, 102, 106, 201, 203, 105, 202, 103, 104]


def test_no_variability_leaves_the_pool_as_the_queries_made_it() -> None:
    searcher = make_searcher(example_results(), similar=example_neighbours())

    pool = build_pool(searcher, similar_settings(), variability=0.0)

    assert song_ids(pool) == POOL_ORDER


def test_a_similar_song_keeps_only_how_close_it_is_to_its_seed() -> None:
    searcher = make_searcher(example_results(), similar=example_neighbours())

    pool = by_id(build_pool(searcher, similar_settings(), variability=1.0))

    [hit] = pool[201].hits
    assert hit.query_id == "s1"
    assert hit.signals == RetrievalSignals(semantic_score=0.99, semantic_rank=1)
    assert pool[201].pool_score == 0.0


def test_a_similar_song_adds_nothing_to_the_score_of_a_song_a_query_found() -> None:
    searcher = make_searcher(example_results(), similar=example_neighbours())

    pool = by_id(build_pool(searcher, similar_settings(), variability=1.0))

    assert [hit.query_id for hit in pool[103].hits] == ["q1", "s2"]
    assert pool[103].pool_score == pytest.approx(rrf(3))
    assert pool[103].signals.fused_score == pytest.approx(rrf(3))


def test_a_seed_without_similar_songs_takes_no_place_and_keeps_the_names() -> None:
    searcher = make_searcher(example_results(), similar={102: [make_neighbour(203, 1)]})

    pool = by_id(build_pool(searcher, similar_settings(), variability=1.0))

    assert [hit.query_id for hit in pool[203].hits] == ["s2"]


class FakeSongs:
    """Stand-in for ``SongRepository`` that must not be needed."""

    def get_song(self, song_id: int) -> Any:
        """Fail, because these tests find every song by full-text search."""
        raise AssertionError(f"song {song_id} should not be read")


def make_retriever(
    searcher: FakeHybridSearch, settings: Settings
) -> CandidateRetriever:
    """Build a retriever on a fake search.

    Args:
        searcher: The fake search to run the queries on.
        settings: Settings that supply the limits.

    Returns:
        The retriever.
    """
    return CandidateRetriever(
        cast(HybridSearch, searcher), cast(SongRepository, FakeSongs()), settings
    )


def test_the_retriever_searches_the_plan_it_is_given() -> None:
    searcher = make_searcher()
    settings = make_settings(query_plan_max_count=1)
    plan = QueryPlan(queries=["a new beginning", "sunrise after a long night"])

    make_retriever(searcher, settings).retrieve(make_request(settings), plan)

    assert [call["query"] for call in searcher.calls] == [
        "a new beginning",
        "sunrise after a long night",
    ]


def test_the_retriever_searches_the_gemini_vectors_of_the_embedding_model() -> None:
    settings = make_settings(
        gemini_api_key=SecretStr("test-key"),
        embedding_model="gemini-test",
        vector_hubness_penalty=0.3,
    )

    vector_search = CandidateRetriever.from_settings(settings).searcher.vector_searcher

    assert isinstance(vector_search.embedder, GeminiEmbedder)
    assert vector_search.embedder.model == "gemini-test"
    assert vector_search.model_name == "gemini-test"
    assert vector_search.table == GEMINI_TABLE
    assert vector_search.hubness_penalty == 0.3


def test_the_retriever_needs_a_gemini_key_and_an_embedding_model() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_MODEL and GEMINI_API_KEY"):
        CandidateRetriever.from_settings(make_settings())
