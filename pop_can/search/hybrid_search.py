"""Hybrid search: full-text and semantic results fused into one ranking.

``fuse_rankings`` merges two best-first lists of ``SongCandidate`` with
weighted Reciprocal Rank Fusion and keeps how each song was found: its rank and
score in each search and its fused score. ``HybridSearch`` runs both searches
and fuses what they return.
"""

from collections.abc import Sequence
from typing import Any

from pop_can.monitoring import get_tracer, set_documents
from pop_can.playlist.models import RetrievalSignals, SimilarSongs, SongCandidate
from pop_can.search.text_search import TextSearch
from pop_can.search.vector_search import VectorSearch

tracer = get_tracer(__name__)

RankedCandidate = tuple[int, SongCandidate]


def rank_candidates(candidates: Sequence[SongCandidate]) -> dict[int, RankedCandidate]:
    """Number a best-first list from 1, keeping each song's first appearance.

    Args:
        candidates: Candidates from one search, best first.

    Returns:
        Each distinct song id with its 1-based rank and candidate, in rank
        order. A repeat of a song is dropped and does not use up a rank.
    """
    ranked: dict[int, RankedCandidate] = {}
    for candidate in candidates:
        ranked.setdefault(candidate.song.song_id, (len(ranked) + 1, candidate))
    return ranked


def fuse_song(
    text: RankedCandidate | None,
    semantic: RankedCandidate | None,
    rrf_k: int,
    text_weight: float,
    vector_weight: float,
) -> tuple[float, SongCandidate]:
    """Combine what the two searches know about one song.

    Args:
        text: The song's rank and candidate in the full-text results, if found.
        semantic: The same for the semantic results.
        rrf_k: The Reciprocal Rank Fusion constant.
        text_weight: How much the full-text ranking counts.
        vector_weight: How much the semantic ranking counts.

    Returns:
        The fused score and a new candidate. The song summary and passages come
        from the full-text candidate if there is one, because only it has
        highlighted passages. Neither input is changed or shared with the
        result.
    """
    found = [entry for entry in (text, semantic) if entry is not None]
    fused_score = sum(
        weight / (rrf_k + entry[0])
        for weight, entry in ((text_weight, text), (vector_weight, semantic))
        if entry is not None
    )
    signals = RetrievalSignals(
        text_score=text[1].signals.text_score if text else None,
        text_rank=text[0] if text else None,
        semantic_score=semantic[1].signals.semantic_score if semantic else None,
        semantic_rank=semantic[0] if semantic else None,
        semantic_boost=semantic[1].signals.semantic_boost if semantic else None,
        fused_score=fused_score,
    )
    source = found[0][1]
    return fused_score, source.model_copy(update={"signals": signals}, deep=True)


def fuse_rankings(
    text_candidates: Sequence[SongCandidate],
    semantic_candidates: Sequence[SongCandidate],
    rrf_k: int,
    text_weight: float,
    vector_weight: float,
) -> list[SongCandidate]:
    """Fuse a full-text and a semantic ranking with Reciprocal Rank Fusion.

    A song's fused score is the sum of ``weight / (rrf_k + rank)`` over the
    searches that found it, where the weight is that search's own and ranks are
    counted from 1. Ranks come from each list's order, so both lists must be
    best first; any rank already on a candidate is replaced by its position. A
    song found twice, in one list or in both, appears once.

    Args:
        text_candidates: Full-text results, best first.
        semantic_candidates: Semantic results, best first.
        rrf_k: The fusion constant; larger values flatten the difference
            between ranks.
        text_weight: How much the full-text ranking counts.
        vector_weight: How much the semantic ranking counts. Only the ratio of
            the two weights changes the order, because scaling both scales
            every score alike.

    Returns:
        One new candidate per song, each carrying its full-text and semantic
        rank and score (``None`` for a search that did not find it) and its
        fused score. The best fused score comes first; songs with equal scores
        are ordered by song id, so the order never depends on the input order.
        The inputs are not changed.
    """
    text_ranked = rank_candidates(text_candidates)
    semantic_ranked = rank_candidates(semantic_candidates)
    fused = [
        fuse_song(
            text_ranked.get(song_id),
            semantic_ranked.get(song_id),
            rrf_k,
            text_weight,
            vector_weight,
        )
        for song_id in text_ranked.keys() | semantic_ranked.keys()
    ]
    fused.sort(key=lambda entry: (-entry[0], entry[1].song.song_id))
    return [candidate for _, candidate in fused]


class HybridSearch:
    """Runs the full-text and semantic searches and fuses their results."""

    text_searcher: TextSearch
    vector_searcher: VectorSearch
    rrf_k: int
    text_weight: float
    vector_weight: float

    def __init__(
        self,
        text_searcher: TextSearch,
        vector_searcher: VectorSearch,
        rrf_k: int,
        text_weight: float,
        vector_weight: float,
    ) -> None:
        """Store the searches and how their rankings are fused.

        Args:
            text_searcher: The full-text search.
            vector_searcher: The semantic search.
            rrf_k: The Reciprocal Rank Fusion constant (see ``fuse_rankings``).
            text_weight: How much the full-text ranking counts.
            vector_weight: How much the semantic ranking counts.
        """
        self.text_searcher = text_searcher
        self.vector_searcher = vector_searcher
        self.rrf_k = rrf_k
        self.text_weight = text_weight
        self.vector_weight = vector_weight

    def search(
        self,
        query: str,
        num_results: int,
        pool_size: int,
        max_passages: int,
        max_passage_length: int,
        preferred_singers: list[str] | None = None,
        text_preferred_boost: float | None = None,
        semantic_preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
    ) -> list[SongCandidate]:
        """Search the song corpus with full-text and semantic search combined.

        Each search returns its best ``pool_size`` songs, and the two rankings
        are fused (see ``fuse_rankings``). Both searches get the same artist
        names, each with its own boost, because the two scores are on different
        scales. Preferred singers only lift their songs in each ranking, and
        avoided singers are left out of both.

        Args:
            query: What the songs should be about.
            num_results: Most songs to return after fusion.
            pool_size: Most songs to fetch from each search before fusion. If
                it is smaller than ``num_results`` fewer songs may come back.
            max_passages: Most evidence passages for each song.
            max_passage_length: Most characters in each passage.
            preferred_singers: Singers whose songs should rank higher.
            text_preferred_boost: Score added to a song by a preferred singer
                in the full-text search; required with ``preferred_singers``.
            semantic_preferred_boost: Cosine similarity added to such a song in
                the semantic search; required with ``preferred_singers``.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            Up to ``num_results`` candidates, best fused score first, each
            carrying how the searches found it.

        Raises:
            ValueError: If ``preferred_singers`` is given without a boost for
                each search.
        """
        with tracer.start_as_current_span(
            "hybrid_search", openinference_span_kind="chain"
        ) as span:
            span.set_input(query)
            span.set_attribute("retriever.pool_size", pool_size)
            span.set_attribute("retriever.rrf_k", self.rrf_k)
            span.set_attribute("retriever.text_weight", self.text_weight)
            span.set_attribute("retriever.vector_weight", self.vector_weight)

            text_candidates = self.text_searcher.search(
                query,
                pool_size,
                max_passages,
                max_passage_length,
                preferred_singers=preferred_singers,
                preferred_boost=text_preferred_boost,
                avoided_singers=avoided_singers,
            )
            semantic_candidates = self.vector_searcher.search(
                query,
                pool_size,
                preferred_singers=preferred_singers,
                preferred_boost=semantic_preferred_boost,
                avoided_singers=avoided_singers,
            )

            fused = fuse_rankings(
                text_candidates,
                semantic_candidates,
                self.rrf_k,
                self.text_weight,
                self.vector_weight,
            )
            results = fused[:num_results]
            set_documents(
                span,
                [trace_document(candidate) for candidate in results],
                scores=[candidate.signals.fused_score or 0.0 for candidate in results],
            )
            return results

    def get_similar_songs(
        self,
        song_id: int,
        num_results: int,
        avoided_singers: list[str] | None = None,
    ) -> SimilarSongs:
        """Find the songs whose embeddings are nearest to a seed song's.

        Only the semantic search can do this, so it is asked directly; see
        ``VectorSearch.get_similar_songs``.

        Args:
            song_id: The seed song.
            num_results: Most songs to return.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            The seed's id, what became of the search, and the similar songs
            best first.
        """
        return self.vector_searcher.get_similar_songs(
            song_id, num_results, avoided_singers
        )


def trace_document(candidate: SongCandidate) -> dict[str, Any]:
    """Describe a candidate with the fields a trace shows for a document.

    Args:
        candidate: A fused candidate.

    Returns:
        The song's id, title and singers. Passages are left out, like lyrics.
    """
    return {
        "id": candidate.song.song_id,
        "song_name": candidate.song.title,
        "singers": candidate.song.singers,
    }
