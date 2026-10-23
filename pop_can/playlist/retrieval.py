"""Turn a playlist request into a bounded pool of candidate songs.

A request is searched from several angles at once, so a query plan holds a few
search texts (a ``QueryPlan``, made by ``pop_can.playlist.planning``). Retrieval
runs the plan it is given and never makes one.

Preferred artists do not change what is searched for. ``retrieval_queries``
gives every query the request's preferred artists so that the search can lift
their songs (a boost, never a filter).

``build_candidate_pool`` runs the queries and ``merge_query_results`` merges
what they find by song id into the pool that evaluation works from. A song that
several queries found is one candidate that keeps what each query reported. Every
query gets its share of the front of the pool: the results of the queries are
taken in turn, best first, and the places left are filled by combined score. All
queries count the same. ``docs/CANDIDATE_POOL_EXAMPLE.md`` walks through an
example.

The higher a request's variability, the more of the best songs in the pool become
seeds (``similar_results``). The songs nearest to each seed join the merge as one
more source, named ``s1``, ``s2``, ... after the seed's place in the pool. Their
signals say how close they are to the seed, not how well they fit a query, so
they add nothing to a song's pool score.

``CandidateRetriever`` is what the rest of the application uses: it builds the
searches from ``Settings``, builds the pool, and gives a song that only the
semantic search found its full lyrics as its one passage, because vector search
cannot say which part of a song matched.
"""

from collections.abc import Sequence
from itertools import zip_longest
from typing import Self

from pop_can.catalog.song_repository import SongRepository
from pop_can.config import Settings
from pop_can.db.database import Database
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    PlaylistRequest,
    QueryHit,
    QueryPlan,
    RetrievalQuery,
    SongCandidate,
)
from pop_can.playlist.ranking import interpolated_count
from pop_can.search.gemini_embedder import GeminiEmbedder
from pop_can.search.hybrid_search import HybridSearch
from pop_can.search.text_search import TextSearch
from pop_can.search.vector_search import GEMINI_TABLE, VectorSearch

QueryResult = tuple[RetrievalQuery, Sequence[SongCandidate]]


def retrieval_queries(
    request: PlaylistRequest, plan: QueryPlan
) -> list[RetrievalQuery]:
    """Turn a plan into the searches to run for a request.

    The plan holds only text. The preferred artists come from the request, so a
    rewriter can never add or drop one.

    Args:
        request: The validated playlist request.
        plan: The search texts.

    Returns:
        One query per text, identified by its position in the plan. Each carries
        its own copy of the request's preferred artists. Neither argument is
        changed.
    """
    return [
        RetrievalQuery(
            query_id=query_id,
            text=text,
            preferred_artists=list(request.preferred_artists),
        )
        for query_id, text in zip(plan.query_ids, plan.queries, strict=True)
    ]


def hit_score(hit: QueryHit) -> float:
    """Return how much a hit adds to a song's pool score.

    Args:
        hit: How one query found a song.

    Returns:
        The hit's ``fused_score``, or 0 if it has none.
    """
    return hit.signals.fused_score or 0.0


def merge_passages(
    passage_lists: Sequence[Sequence[LyricPassage]], max_passages: int
) -> list[LyricPassage]:
    """Merge the passages that different queries found for one song.

    Passages are taken one list at a time, each list's first passage and then
    each list's second, so that no query's evidence is crowded out by another's
    when the limit is reached. A passage whose text was already taken is
    skipped. Every search numbers its own passages ``p1``, ``p2``, ..., so the
    kept ones are numbered again.

    Args:
        passage_lists: The passages each query found, in query order.
        max_passages: Most passages to keep.

    Returns:
        New passages numbered ``p1``, ``p2``, ... in the order they were taken.
    """
    taken: dict[str, PassageSource] = {}
    for round_of_passages in zip_longest(*passage_lists):
        for passage in round_of_passages:
            if passage is not None and len(taken) < max_passages:
                taken.setdefault(passage.text, passage.source)
    return [
        LyricPassage(passage_id=f"p{number}", source=source, text=text)
        for number, (text, source) in enumerate(taken.items(), start=1)
    ]


def pool_song(
    found: Sequence[tuple[str, SongCandidate]], max_passages: int
) -> SongCandidate:
    """Combine what the queries that found one song reported about it.

    Args:
        found: The song's candidate from each query that found it, in query
            order and with the id of that query.
        max_passages: Most passages to keep.

    Returns:
        A new candidate with a hit per query, the sum of their fused scores as
        its pool score, the signals of its best hit (the earlier query wins a
        tie) and the merged passages. The song comes from the first query that
        found it. Nothing is shared with ``found``.
    """
    hits = [
        QueryHit(query_id=query_id, signals=candidate.signals.model_copy())
        for query_id, candidate in found
    ]
    best = max(hits, key=hit_score)
    return SongCandidate(
        song=found[0][1].song.model_copy(deep=True),
        signals=best.signals.model_copy(),
        passages=merge_passages(
            [candidate.passages for _, candidate in found], max_passages
        ),
        hits=hits,
        pool_score=sum(hit_score(hit) for hit in hits),
    )


def merge_query_results(
    results: Sequence[QueryResult], pool_max: int, max_passages: int
) -> list[SongCandidate]:
    """Merge the results of the planned queries into one capped pool.

    A song is one candidate however many queries found it (see ``pool_song``);
    a song repeated within one query's results counts once, at its first
    place. The front of the pool gives every query its share: each query may
    claim its best ``pool_max // len(results)`` results (at least 1), and the
    claims are taken in turns, the best result of each query, then the second
    best of each, and so on, in query order. A song an earlier query claimed is
    not claimed again, and keeps the hits of every query that found it. The
    places left are filled with the other songs by pool score, best first, with
    equal scores ordered by song id. The pool is cut to ``pool_max`` and never
    padded: if fewer songs were found, fewer are returned.

    Args:
        results: Each query with the candidates its search returned, best
            first, in plan order.
        pool_max: Most candidates to return; at least 1.
        max_passages: Most passages to keep for each song.

    Returns:
        The pooled candidates. The inputs are not changed.

    Raises:
        ValueError: If ``pool_max`` is less than 1.
    """
    if pool_max < 1:
        raise ValueError(f"pool_max must be at least 1, got {pool_max}")

    found_by_song: dict[int, list[tuple[str, SongCandidate]]] = {}
    ranked: list[list[int]] = []
    for query, candidates in results:
        seen: dict[int, None] = {}
        for candidate in candidates:
            song_id = candidate.song.song_id
            if song_id not in seen:
                seen[song_id] = None
                found_by_song.setdefault(song_id, []).append(
                    (query.query_id, candidate)
                )
        ranked.append(list(seen))

    pooled = {
        song_id: pool_song(found, max_passages)
        for song_id, found in found_by_song.items()
    }
    share = max(1, pool_max // max(len(results), 1))
    claimed: dict[int, None] = {}
    for turn in zip_longest(*(song_ids[:share] for song_ids in ranked)):
        for song_id in turn:
            if song_id is not None:
                claimed.setdefault(song_id)
    others = sorted(
        (song_id for song_id in pooled if song_id not in claimed),
        key=lambda song_id: (-(pooled[song_id].pool_score or 0.0), song_id),
    )
    return [pooled[song_id] for song_id in [*claimed, *others][:pool_max]]


def similar_results(
    request: PlaylistRequest,
    pool: Sequence[SongCandidate],
    searcher: HybridSearch,
    settings: Settings,
) -> list[QueryResult]:
    """Find the songs nearest to the best songs of a pool.

    The number of seeds depends on the request's variability (see
    ``interpolated_count``); none is searched at the lowest variability. The
    seeds are the first songs of the pool. The artists to avoid are left out,
    and the preferred artists play no part, because the songs are chosen by
    their closeness to the seed.

    Args:
        request: The validated playlist request.
        pool: The merged pool, best first.
        searcher: The hybrid search to ask for similar songs.
        settings: Settings that supply the seed counts and the songs per seed.

    Returns:
        One result per seed that has similar songs, in the seed's order. Its
        query is named ``s`` and the seed's place in the pool, counted from 1.
    """
    seed_count = interpolated_count(
        request,
        settings,
        settings.similar_seed_count_at_min_variability,
        settings.similar_seed_count_at_max_variability,
    )
    results: list[QueryResult] = []
    for place, seed in enumerate(pool[:seed_count], start=1):
        similar = searcher.get_similar_songs(
            seed.song.song_id,
            settings.similar_songs_per_seed,
            avoided_singers=request.avoid_artists or None,
        )
        if similar.candidates:
            query = RetrievalQuery(
                query_id=f"s{place}", text=f"similar to {seed.song.title}"
            )
            results.append((query, similar.candidates))
    return results


def build_candidate_pool(
    request: PlaylistRequest,
    plan: QueryPlan,
    searcher: HybridSearch,
    settings: Settings,
) -> list[SongCandidate]:
    """Retrieve the candidate songs for a request.

    Runs the plan's queries (see ``retrieval_queries``) one after the other.
    Each search fetches up to ``candidate_pool_max`` songs, so one query alone
    could fill the pool, and the results are merged by ``merge_query_results``.
    The songs nearest to the best of them (see ``similar_results``) are then
    merged in as more sources, and the pool is cut again. The preferred artists
    of each query lift their songs, and the artists to avoid are left out of
    every search. A pool shorter than ``candidate_pool_min`` is returned as it
    is; judging it thin is left to the caller.

    Args:
        request: The validated playlist request.
        plan: The search texts to run.
        searcher: The hybrid search to run each query on.
        settings: Settings that supply the pool, passage, boost and
            similar-song limits.

    Returns:
        At most ``candidate_pool_max`` candidates, every query's best results
        first.
    """
    results = [
        (
            query,
            searcher.search(
                query.text,
                num_results=settings.candidate_pool_max,
                pool_size=settings.candidate_pool_max,
                max_passages=settings.passage_max_count,
                max_passage_length=settings.passage_max_length,
                preferred_singers=query.preferred_artists or None,
                text_preferred_boost=settings.preferred_artist_boost,
                semantic_preferred_boost=settings.semantic_preferred_artist_boost,
                avoided_singers=request.avoid_artists or None,
            ),
        )
        for query in retrieval_queries(request, plan)
    ]
    pool = merge_query_results(
        results, settings.candidate_pool_max, settings.passage_max_count
    )
    return merge_query_results(
        [*results, *similar_results(request, pool, searcher, settings)],
        settings.candidate_pool_max,
        settings.passage_max_count,
    )


class CandidateRetriever:
    """Retrieves the candidate songs for a playlist request."""

    searcher: HybridSearch
    songs: SongRepository
    settings: Settings

    def __init__(
        self, searcher: HybridSearch, songs: SongRepository, settings: Settings
    ) -> None:
        """Store what retrieval needs.

        Args:
            searcher: The hybrid search to run each query on.
            songs: Where to read the lyrics of songs that only the semantic
                search found.
            settings: Settings that supply the query, pool, passage and boost
                limits.
        """
        self.searcher = searcher
        self.songs = songs
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build a retriever on the services that ``settings`` names.

        The semantic search encodes each query with the Gemini embedding model
        of ``EMBEDDING_MODEL`` and searches the vectors stored under that name
        in ``curated.song_embeddings_3072``, so every search makes one call to
        the Gemini API.

        Args:
            settings: The application settings.

        Returns:
            A retriever using Elasticsearch, PostgreSQL and the Gemini API.

        Raises:
            ValueError: If the Gemini API key or the embedding model is not set.
        """
        database = Database(
            None
            if settings.database_url is None
            else settings.database_url.get_secret_value()
        )
        embedder = GeminiEmbedder.from_settings(settings)
        searcher = HybridSearch(
            TextSearch(settings.elasticsearch_url, settings.elasticsearch_index),
            VectorSearch(
                embedder,
                settings.vector_hubness_penalty,
                database,
                table=GEMINI_TABLE,
                model_name=embedder.model,
            ),
            settings.rrf_k,
            settings.hybrid_text_weight,
            settings.hybrid_vector_weight,
        )
        return cls(searcher, SongRepository(database), settings)

    def retrieve(
        self, request: PlaylistRequest, plan: QueryPlan
    ) -> list[SongCandidate]:
        """Retrieve the candidate pool for a request.

        The pool is built by ``build_candidate_pool``. A song that no query
        found by full-text search has no passages, so its full lyrics become its
        one passage; a song without lyrics keeps none.

        Args:
            request: The validated playlist request.
            plan: The search texts to run.

        Returns:
            At most ``candidate_pool_max`` candidates, every query's best
            results first.
        """
        pool = build_candidate_pool(request, plan, self.searcher, self.settings)
        for candidate in pool:
            if all(hit.signals.text_rank is None for hit in candidate.hits):
                lyric = self.songs.get_song(candidate.song.song_id).lyric
                if lyric:
                    candidate.passages = [
                        LyricPassage(
                            passage_id="p1", source=PassageSource.LYRIC, text=lyric
                        )
                    ]
        return pool
