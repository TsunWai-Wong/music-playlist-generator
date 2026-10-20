"""Turn a playlist request into a bounded pool of candidate songs.

One query holding every requirement is a weak search, so the request is
searched from a few angles instead: its theme alone, the theme with its moods,
the theme with its scenario, and the theme with both. ``build_query_plan``
creates those queries deterministically, without a model. An angle the request
has no words for is left out rather than invented.

Preferred artists do not change what is searched for. Each query carries them
so that the search can lift their songs (a boost, never a filter).

``build_candidate_pool`` runs the queries and ``merge_query_results`` merges
what they find by song id into the pool that evaluation works from. A song that
several queries found is one candidate that keeps what each query reported, and
the pool is cut to a configured size by a rule that does not depend on the
order in which results arrive. Each kind of query counts as much as its
configured weight. ``docs/CANDIDATE_POOL_EXAMPLE.md`` walks through an example.

``CandidateRetriever`` is what the rest of the application uses: it builds the
searches from ``Settings``, builds the pool, and gives a song that only the
semantic search found its full lyrics as its one passage, because vector search
cannot say which part of a song matched.
"""

from collections.abc import Mapping, Sequence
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
    QueryKind,
    RetrievalQuery,
    SongCandidate,
)
from pop_can.search.embedder import Embedder
from pop_can.search.hybrid_search import HybridSearch
from pop_can.search.text_search import TextSearch
from pop_can.search.vector_search import VectorSearch

QueryResult = tuple[RetrievalQuery, Sequence[SongCandidate]]


def join_words(*parts: str) -> str:
    """Join pieces of text into one string with single spaces between words.

    Args:
        parts: Pieces of text; any whitespace inside them is collapsed.

    Returns:
        The words of every piece, in order, separated by one space.
    """
    return " ".join(" ".join(parts).split())


def build_query_plan(
    request: PlaylistRequest, max_queries: int
) -> list[RetrievalQuery]:
    """Plan the searches that retrieve candidates for a request.

    The queries come in this order: the theme; the theme with the moods, if the
    request has any; the theme with the scenario, if it has one; the theme with
    the moods and the scenario, if it has both. Two queries with the same
    words, ignoring case, are one query, and the first is kept.
    The plan is then cut to ``max_queries`` from the end, so the theme query is
    always kept, and a repeated query never uses up one of the places.

    Args:
        request: The validated playlist request.
        max_queries: Most queries to return; at least 1.

    Returns:
        The distinct queries, theme first. Each carries its own copy of the
        request's preferred artists. The request is not changed.

    Raises:
        ValueError: If ``max_queries`` is less than 1.
    """
    if max_queries < 1:
        raise ValueError(f"max_queries must be at least 1, got {max_queries}")

    angles = [(QueryKind.THEME, join_words(request.theme))]
    if request.mood:
        angles.append((QueryKind.THEME_MOOD, join_words(request.theme, *request.mood)))
    if request.scenario:
        angles.append(
            (QueryKind.THEME_SCENARIO, join_words(request.theme, request.scenario))
        )
    if request.mood and request.scenario:
        angles.append(
            (
                QueryKind.THEME_MOOD_SCENARIO,
                join_words(request.theme, *request.mood, request.scenario),
            )
        )

    plan: dict[str, RetrievalQuery] = {}
    for kind, text in angles:
        plan.setdefault(
            text.casefold(),
            RetrievalQuery(
                kind=kind,
                text=text,
                preferred_artists=list(request.preferred_artists),
            ),
        )
    return list(plan.values())[:max_queries]


def query_weights(settings: Settings) -> dict[QueryKind, float]:
    """Say how much each kind of query counts in the candidate pool.

    Args:
        settings: Settings that hold the weight of each kind of query.

    Returns:
        The weight of every kind of query.
    """
    return {
        QueryKind.THEME: settings.query_weight_theme,
        QueryKind.THEME_MOOD: settings.query_weight_theme_mood,
        QueryKind.THEME_SCENARIO: settings.query_weight_theme_scenario,
        QueryKind.THEME_MOOD_SCENARIO: settings.query_weight_theme_mood_scenario,
    }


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
    found: Sequence[tuple[QueryKind, SongCandidate]],
    max_passages: int,
    query_weights: Mapping[QueryKind, float],
) -> SongCandidate:
    """Combine what the queries that found one song reported about it.

    Args:
        found: The song's candidate from each query that found it, in query
            order and with the kind of that query.
        max_passages: Most passages to keep.
        query_weights: How much each kind of query counts.

    Returns:
        A new candidate with a hit per query, the sum of their fused scores,
        each times its query's weight, as its pool score, the signals of its
        best hit (the earlier query wins a tie, and the weights do not count)
        and the merged passages. The song comes from the first query that
        found it. Nothing is shared with ``found``.
    """
    hits = [
        QueryHit(kind=kind, signals=candidate.signals.model_copy())
        for kind, candidate in found
    ]
    best = max(hits, key=hit_score)
    return SongCandidate(
        song=found[0][1].song.model_copy(deep=True),
        signals=best.signals.model_copy(),
        passages=merge_passages(
            [candidate.passages for _, candidate in found], max_passages
        ),
        hits=hits,
        pool_score=sum(query_weights[hit.kind] * hit_score(hit) for hit in hits),
    )


def merge_query_results(
    results: Sequence[QueryResult],
    pool_max: int,
    max_passages: int,
    query_weights: Mapping[QueryKind, float],
) -> list[SongCandidate]:
    """Merge the results of the planned queries into one capped pool.

    A song is one candidate however many queries found it (see ``pool_song``);
    a song repeated within one query's results counts once, at its first
    place. The pool is ordered by pool score, best first, with equal scores
    ordered by song id, and cut to ``pool_max``. It is never padded: if fewer
    songs were found, fewer are returned.

    Args:
        results: Each query with the candidates its search returned, in plan
            order.
        pool_max: Most candidates to return; at least 1.
        max_passages: Most passages to keep for each song.
        query_weights: How much each kind of query counts.

    Returns:
        The pooled candidates. The inputs are not changed.

    Raises:
        ValueError: If ``pool_max`` is less than 1.
    """
    if pool_max < 1:
        raise ValueError(f"pool_max must be at least 1, got {pool_max}")

    found_by_song: dict[int, list[tuple[QueryKind, SongCandidate]]] = {}
    for query, candidates in results:
        seen: set[int] = set()
        for candidate in candidates:
            song_id = candidate.song.song_id
            if song_id not in seen:
                seen.add(song_id)
                found_by_song.setdefault(song_id, []).append((query.kind, candidate))

    pool = [
        pool_song(found, max_passages, query_weights)
        for found in found_by_song.values()
    ]
    pool.sort(
        key=lambda candidate: (-(candidate.pool_score or 0.0), candidate.song.song_id)
    )
    return pool[:pool_max]


def build_candidate_pool(
    request: PlaylistRequest, searcher: HybridSearch, settings: Settings
) -> list[SongCandidate]:
    """Retrieve the candidate songs for a request.

    Plans the queries (see ``build_query_plan``) and runs them one after the
    other. Each search fetches up to ``candidate_pool_max`` songs, so one query
    alone could fill the pool, and the results are merged by
    ``merge_query_results``. The preferred artists of each query lift their
    songs, and the artists to avoid are left out of every search. A pool
    shorter than ``candidate_pool_min`` is returned as it is; judging it thin is
    left to the caller.

    Args:
        request: The validated playlist request.
        searcher: The hybrid search to run each query on.
        settings: Settings that supply the query, pool, passage and boost limits.

    Returns:
        At most ``candidate_pool_max`` candidates, best pool score first.
    """
    plan = build_query_plan(request, settings.query_plan_max_count)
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
        for query in plan
    ]
    return merge_query_results(
        results,
        settings.candidate_pool_max,
        settings.passage_max_count,
        query_weights(settings),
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

        Loads the embedding model, so build one retriever and reuse it.

        Args:
            settings: The application settings.

        Returns:
            A retriever using Elasticsearch, PostgreSQL and the embedding model.
        """
        database = Database(
            None
            if settings.database_url is None
            else settings.database_url.get_secret_value()
        )
        searcher = HybridSearch(
            TextSearch(settings.elasticsearch_url, settings.elasticsearch_index),
            VectorSearch(Embedder(), settings.vector_hubness_penalty, database),
            settings.rrf_k,
            settings.hybrid_text_weight,
            settings.hybrid_vector_weight,
        )
        return cls(searcher, SongRepository(database), settings)

    def retrieve(self, request: PlaylistRequest) -> list[SongCandidate]:
        """Retrieve the candidate pool for a request.

        The pool is built by ``build_candidate_pool``. A song that no query
        found by full-text search has no passages, so its full lyrics become its
        one passage; a song without lyrics keeps none.

        Args:
            request: The validated playlist request.

        Returns:
            At most ``candidate_pool_max`` candidates, best pool score first.
        """
        pool = build_candidate_pool(request, self.searcher, self.settings)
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
