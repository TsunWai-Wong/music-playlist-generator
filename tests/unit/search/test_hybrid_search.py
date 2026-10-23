"""Tests for Reciprocal Rank Fusion and ``HybridSearch.search``.

``fuse_rankings`` is pure, so it is tested with hand-written ranked lists of
fictional songs. ``HybridSearch.search`` is tested with fake searches that
record how they were called, so no Elasticsearch, PostgreSQL or model is needed.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    RetrievalSignals,
    SimilarSongs,
    SimilarSongsStatus,
    SongCandidate,
    SongSummary,
)
from pop_can.search.hybrid_search import HybridSearch, fuse_rankings
from pop_can.search.text_search import TextSearch
from pop_can.search.vector_search import VectorSearch

RRF_K = 60
TEXT_WEIGHT = 1.0
VECTOR_WEIGHT = 1.0
A, B, C, D = 1, 2, 3, 4
QUERY = "a quiet song about going home"
PREFERRED = ["Lena Harbor"]
AVOIDED = ["Mira Stone"]


def make_candidate(
    song_id: int,
    text_score: float | None = None,
    semantic_score: float | None = None,
    semantic_boost: float | None = None,
    singers: list[str] | None = None,
    passage: str | None = None,
    **stale_signals: Any,
) -> SongCandidate:
    """Build a candidate for a fictional song.

    Args:
        song_id: The song's id.
        text_score: The full-text score it arrives with, if any.
        semantic_score: The cosine similarity it arrives with, if any.
        semantic_boost: The semantic boost it arrives with, if any.
        singers: The song's singers.
        passage: The text of its one evidence passage, if it has one.
        **stale_signals: Extra signal fields, such as a rank that fusion must
            replace.

    Returns:
        The candidate.
    """
    passages = (
        [LyricPassage(passage_id="p1", source=PassageSource.LYRIC, text=passage)]
        if passage
        else []
    )
    return SongCandidate(
        song=SongSummary(
            song_id=song_id, title=f"Song {song_id}", singers=singers or []
        ),
        signals=RetrievalSignals(
            text_score=text_score,
            semantic_score=semantic_score,
            semantic_boost=semantic_boost,
            **stale_signals,
        ),
        passages=passages,
    )


def song_ids(candidates: list[SongCandidate]) -> list[int]:
    """Return the song ids of ``candidates`` in order."""
    return [candidate.song.song_id for candidate in candidates]


def by_id(candidates: list[SongCandidate]) -> dict[int, SongCandidate]:
    """Index ``candidates`` by song id."""
    return {candidate.song.song_id: candidate for candidate in candidates}


def test_known_rrf_values_and_order() -> None:
    text = [make_candidate(A), make_candidate(B), make_candidate(C)]
    semantic = [make_candidate(B), make_candidate(D), make_candidate(A)]

    fused = fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert song_ids(fused) == [B, A, D, C]
    scores = {c.song.song_id: c.signals.fused_score for c in fused}
    assert scores[B] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[A] == pytest.approx(1 / 61 + 1 / 63)
    assert scores[D] == pytest.approx(1 / 62)
    assert scores[C] == pytest.approx(1 / 63)


def test_rrf_k_changes_the_scores() -> None:
    fused = fuse_rankings(
        [make_candidate(A)],
        [make_candidate(A)],
        rrf_k=1,
        text_weight=TEXT_WEIGHT,
        vector_weight=VECTOR_WEIGHT,
    )

    assert fused[0].signals.fused_score == pytest.approx(1 / 2 + 1 / 2)


def test_each_search_scales_its_own_share_of_the_score() -> None:
    text = [make_candidate(A)]
    semantic = [make_candidate(A), make_candidate(B)]

    fused = fuse_rankings(text, semantic, RRF_K, text_weight=0.5, vector_weight=3.0)

    scores = {c.song.song_id: c.signals.fused_score for c in fused}
    assert scores[A] == pytest.approx(0.5 / 61 + 3.0 / 61)
    assert scores[B] == pytest.approx(3.0 / 62)


def test_a_heavier_vector_weight_can_reorder_the_ranking() -> None:
    text = [make_candidate(A), make_candidate(C)]
    semantic = [make_candidate(B), make_candidate(C)]

    equal = fuse_rankings(text, semantic, RRF_K, 1.0, 1.0)
    vector_heavy = fuse_rankings(text, semantic, RRF_K, 1.0, 2.0)
    text_heavy = fuse_rankings(text, semantic, RRF_K, 2.0, 1.0)

    assert song_ids(equal) == [C, A, B]
    assert song_ids(vector_heavy) == [C, B, A]
    assert song_ids(text_heavy) == [C, A, B]


def test_only_the_ratio_of_the_weights_changes_the_order() -> None:
    text = [make_candidate(A), make_candidate(C), make_candidate(D)]
    semantic = [make_candidate(B), make_candidate(C), make_candidate(A)]

    once = fuse_rankings(text, semantic, RRF_K, 1.0, 2.0)
    scaled = fuse_rankings(text, semantic, RRF_K, 5.0, 10.0)

    assert song_ids(once) == song_ids(scaled)


def test_a_song_found_by_both_keeps_every_component() -> None:
    text = [make_candidate(B, text_score=12.5), make_candidate(A, text_score=9.0)]
    semantic = [
        make_candidate(C, semantic_score=0.75),
        make_candidate(D, semantic_score=0.6),
        make_candidate(A, semantic_score=0.5, semantic_boost=0.05),
    ]

    signals = by_id(fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT))[
        A
    ].signals

    assert signals.text_score == 9.0
    assert signals.text_rank == 2
    assert signals.semantic_score == 0.5
    assert signals.semantic_rank == 3
    assert signals.semantic_boost == 0.05
    assert signals.fused_score == pytest.approx(1 / 62 + 1 / 63)


def test_a_song_found_by_one_search_has_no_signal_from_the_other() -> None:
    text = [make_candidate(A, text_score=7.0)]
    semantic = [make_candidate(B, semantic_score=0.6, semantic_boost=0.05)]

    fused = by_id(fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT))

    text_only, semantic_only = fused[A].signals, fused[B].signals
    assert (text_only.text_score, text_only.text_rank) == (7.0, 1)
    assert text_only.semantic_score is None
    assert text_only.semantic_rank is None
    assert text_only.semantic_boost is None
    assert text_only.fused_score == pytest.approx(1 / 61)
    assert semantic_only.text_score is None
    assert semantic_only.text_rank is None
    assert (semantic_only.semantic_score, semantic_only.semantic_rank) == (0.6, 1)
    assert semantic_only.semantic_boost == 0.05
    assert semantic_only.fused_score == pytest.approx(1 / 61)


def test_ranks_come_from_list_position_not_from_the_candidates() -> None:
    text = [make_candidate(A, text_rank=99), make_candidate(B, text_rank=99)]
    semantic = [make_candidate(B, semantic_rank=42)]

    fused = by_id(fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT))

    assert fused[A].signals.text_rank == 1
    assert fused[B].signals.text_rank == 2
    assert fused[B].signals.semantic_rank == 1


def test_a_song_found_by_both_searches_appears_once() -> None:
    text = [make_candidate(A), make_candidate(B)]
    semantic = [make_candidate(B), make_candidate(A)]

    assert sorted(
        song_ids(fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT))
    ) == [A, B]


def test_a_repeat_within_a_list_counts_once_at_its_first_position() -> None:
    text = [make_candidate(A), make_candidate(B), make_candidate(A), make_candidate(C)]

    fused = by_id(fuse_rankings(text, [], RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT))

    assert set(fused) == {A, B, C}
    assert [fused[song_id].signals.text_rank for song_id in (A, B, C)] == [1, 2, 3]
    assert fused[A].signals.fused_score == pytest.approx(1 / 61)


@pytest.mark.parametrize(
    ("first_id", "second_id"),
    [(3, 9), (9, 3)],
    ids=["low-id-in-text", "low-id-in-semantic"],
)
def test_equal_scores_are_ordered_by_song_id_whichever_list_found_them(
    first_id: int, second_id: int
) -> None:
    text = [make_candidate(first_id)]
    semantic = [make_candidate(second_id)]

    fused = fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert song_ids(fused) == [3, 9]
    assert fused[0].signals.fused_score == fused[1].signals.fused_score


def test_symmetric_rank_pairs_tie_and_are_ordered_by_song_id() -> None:
    text = [make_candidate(5), make_candidate(2)]
    semantic = [make_candidate(2), make_candidate(5)]

    fused = fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert song_ids(fused) == [2, 5]
    assert fused[0].signals.fused_score == fused[1].signals.fused_score


def test_the_same_input_always_gives_the_same_output() -> None:
    text = [make_candidate(song_id) for song_id in (7, 3, 9, 1)]
    semantic = [make_candidate(song_id) for song_id in (9, 7, 5, 3)]

    first = fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert all(
        fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT) == first
        for _ in range(5)
    )


def test_the_inputs_are_not_changed() -> None:
    text = [
        make_candidate(A, text_score=9.0, passage="the last bus"),
        make_candidate(B),
    ]
    semantic = [make_candidate(B, semantic_score=0.5), make_candidate(C)]
    text_before = [candidate.model_dump() for candidate in text]
    semantic_before = [candidate.model_dump() for candidate in semantic]
    text_ids = [id(candidate) for candidate in text]

    fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert [candidate.model_dump() for candidate in text] == text_before
    assert [candidate.model_dump() for candidate in semantic] == semantic_before
    assert [id(candidate) for candidate in text] == text_ids


def test_the_results_share_nothing_with_the_inputs() -> None:
    text = [make_candidate(A, passage="the last bus")]
    semantic = [make_candidate(B, singers=["Omar Vale"])]

    fused = by_id(fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT))
    fused[A].passages.clear()
    fused[B].song.singers.append("Someone Else")

    assert all(fused[song_id] is not c for song_id in (A, B) for c in text + semantic)
    assert [passage.text for passage in text[0].passages] == ["the last bus"]
    assert semantic[0].song.singers == ["Omar Vale"]


def test_song_and_passages_come_from_the_text_candidate() -> None:
    text = [make_candidate(A, singers=["Lena Harbor"], passage="the last bus")]
    semantic = [make_candidate(A, singers=["Omar Vale"])]

    [fused] = fuse_rankings(text, semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert fused.song.singers == ["Lena Harbor"]
    assert [passage.text for passage in fused.passages] == ["the last bus"]


def test_a_semantic_only_song_keeps_its_summary_and_has_no_passages() -> None:
    semantic = [make_candidate(B, singers=["Omar Vale"])]

    [fused] = fuse_rankings([], semantic, RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT)

    assert fused.song.title == "Song 2"
    assert fused.song.singers == ["Omar Vale"]
    assert fused.passages == []


def test_no_candidates_gives_no_results() -> None:
    assert fuse_rankings([], [], RRF_K, TEXT_WEIGHT, VECTOR_WEIGHT) == []


@dataclass
class FakeSearch:
    """Stand-in for ``TextSearch`` or ``VectorSearch``.

    Attributes:
        candidates: What every search returns.
        error: Raised by every search instead, if set.
        calls: The arguments of every search made.
    """

    candidates: list[SongCandidate] = field(default_factory=list)
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def search(self, *args: Any, **kwargs: Any) -> list[SongCandidate]:
        """Record the call and return the canned candidates."""
        self.calls.append({"args": args, **kwargs})
        if self.error is not None:
            raise self.error
        return list(self.candidates)

    def get_similar_songs(self, *args: Any) -> SimilarSongs:
        """Record the call and return the canned candidates as similar songs."""
        self.calls.append({"args": args})
        return SimilarSongs(
            seed_song_id=args[0],
            status=SimilarSongsStatus.FOUND,
            candidates=list(self.candidates),
        )


def make_hybrid(
    text: FakeSearch,
    semantic: FakeSearch,
    rrf_k: int = RRF_K,
    text_weight: float = TEXT_WEIGHT,
    vector_weight: float = VECTOR_WEIGHT,
) -> HybridSearch:
    """Build a ``HybridSearch`` over fake searches.

    Args:
        text: The fake full-text search.
        semantic: The fake semantic search.
        rrf_k: The fusion constant.
        text_weight: How much the full-text ranking counts.
        vector_weight: How much the semantic ranking counts.

    Returns:
        The hybrid search.
    """
    return HybridSearch(
        cast(TextSearch, text),
        cast(VectorSearch, semantic),
        rrf_k,
        text_weight,
        vector_weight,
    )


def run_hybrid(hybrid: HybridSearch, **options: Any) -> list[SongCandidate]:
    """Run ``search`` with the arguments these tests do not care about.

    Args:
        hybrid: The search to run.
        **options: Overrides for the default arguments.

    Returns:
        The fused candidates.
    """
    arguments = {
        "num_results": 10,
        "pool_size": 20,
        "max_passages": 3,
        "max_passage_length": 200,
    } | options
    return hybrid.search(QUERY, **arguments)


def test_search_fuses_what_the_two_searches_return() -> None:
    text = FakeSearch([make_candidate(A), make_candidate(B)])
    semantic = FakeSearch([make_candidate(B), make_candidate(C)])

    results = run_hybrid(make_hybrid(text, semantic))

    assert song_ids(results) == [B, A, C]
    assert results[0].signals.text_rank == 2
    assert results[0].signals.semantic_rank == 1


def test_search_uses_the_configured_fusion_constant() -> None:
    text = FakeSearch([make_candidate(A)])

    [result] = run_hybrid(make_hybrid(text, FakeSearch(), rrf_k=1))

    assert result.signals.fused_score == pytest.approx(1 / 2)


def test_search_uses_the_configured_weights() -> None:
    text = FakeSearch([make_candidate(A)])
    semantic = FakeSearch([make_candidate(A)])

    [result] = run_hybrid(
        make_hybrid(text, semantic, rrf_k=1, text_weight=2.0, vector_weight=3.0)
    )

    assert result.signals.fused_score == pytest.approx(2.0 / 2 + 3.0 / 2)


def test_search_cuts_the_fused_list_to_num_results() -> None:
    text = FakeSearch([make_candidate(A), make_candidate(B), make_candidate(C)])
    semantic = FakeSearch([make_candidate(C), make_candidate(B), make_candidate(D)])

    results = run_hybrid(make_hybrid(text, semantic), num_results=2)

    assert song_ids(results) == [C, B]


def test_each_search_fetches_pool_size_songs_not_num_results() -> None:
    text, semantic = FakeSearch(), FakeSearch()

    run_hybrid(make_hybrid(text, semantic), num_results=5, pool_size=40)

    assert text.calls[0]["args"][:2] == (QUERY, 40)
    assert semantic.calls[0]["args"][:2] == (QUERY, 40)


def test_only_the_text_search_gets_the_passage_limits() -> None:
    text, semantic = FakeSearch(), FakeSearch()

    run_hybrid(make_hybrid(text, semantic), max_passages=4, max_passage_length=120)

    assert text.calls[0]["args"][2:] == (4, 120)
    assert semantic.calls[0]["args"] == (QUERY, 20)


def test_artist_options_reach_both_searches_each_with_its_own_boost() -> None:
    text, semantic = FakeSearch(), FakeSearch()

    run_hybrid(
        make_hybrid(text, semantic),
        preferred_singers=PREFERRED,
        text_preferred_boost=5.0,
        semantic_preferred_boost=0.05,
        avoided_singers=AVOIDED,
    )

    assert text.calls[0]["preferred_singers"] == PREFERRED
    assert text.calls[0]["preferred_boost"] == 5.0
    assert text.calls[0]["avoided_singers"] == AVOIDED
    assert semantic.calls[0]["preferred_singers"] == PREFERRED
    assert semantic.calls[0]["preferred_boost"] == 0.05
    assert semantic.calls[0]["avoided_singers"] == AVOIDED


def test_without_artist_options_the_searches_get_none() -> None:
    text, semantic = FakeSearch(), FakeSearch()

    run_hybrid(make_hybrid(text, semantic))

    for fake in (text, semantic):
        assert fake.calls[0]["preferred_singers"] is None
        assert fake.calls[0]["preferred_boost"] is None
        assert fake.calls[0]["avoided_singers"] is None


def test_similar_songs_are_asked_of_the_semantic_search_alone() -> None:
    text, semantic = FakeSearch(), FakeSearch(candidates=[make_candidate(A)])

    result = make_hybrid(text, semantic).get_similar_songs(B, 5, AVOIDED)

    assert result.seed_song_id == B
    assert [candidate.song.song_id for candidate in result.candidates] == [A]
    assert semantic.calls == [{"args": (B, 5, AVOIDED)}]
    assert text.calls == []


@pytest.mark.parametrize("failing", ["text", "semantic"])
def test_an_error_from_either_search_is_not_swallowed(failing: str) -> None:
    error = ValueError("preferred_boost is required with preferred_singers.")
    text = FakeSearch(error=error if failing == "text" else None)
    semantic = FakeSearch(error=error if failing == "semantic" else None)

    with pytest.raises(ValueError, match="preferred_boost"):
        run_hybrid(make_hybrid(text, semantic), preferred_singers=PREFERRED)
