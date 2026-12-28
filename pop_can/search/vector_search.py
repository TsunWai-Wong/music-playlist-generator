import logging
from collections.abc import Iterable, Mapping
from string import Template
from typing import Any

from pop_can.catalog import SongNotFoundError, SongRepository
from pop_can.db.database import Database
from pop_can.monitoring import get_tracer, set_documents
from pop_can.playlist.models import (
    RetrievalSignals,
    SimilarSongs,
    SimilarSongsStatus,
    SongCandidate,
    SongSummary,
)
from pop_can.search.embedder import MODEL_NAME, Embedder
from pop_can.search.gemini_embedder import GeminiEmbedder
from pop_can.search.utils import check_table_name, clean_names

logger = logging.getLogger(__name__)

tracer = get_tracer(__name__)

DEFAULT_TABLE = "curated.song_embeddings"

GEMINI_TABLE = "curated.song_embeddings_3072"

DISTANCE_SQL = "e.embedding <=> %(query_vector)s::vector"

# Whether a song has a singer whose catalog name is in the named parameter.
# Artists are matched by exact name, like the ``singers`` field of the text index.
SINGER_MATCH_SQL = Template(
    """EXISTS (
        SELECT 1
        FROM curated.songs_artists_roles sar
        JOIN curated.artists a ON a.id = sar.artist_id
        JOIN curated.roles r ON r.id = sar.role_id
        WHERE sar.song_id = e.song_id
          AND r.role_name = 'singer'
          AND a.name = ANY(%($names)s)
    )"""
)

# A hub song is close to many others, so it comes up for unrelated requests. Its
# stored hubness, scaled by the penalty, is taken off its score when ranking. A
# song with no stored hubness is not penalized.
HUBNESS_PENALTY_SQL = "(-%(hubness_penalty)s * COALESCE(e.hubness, 0))"

PREFERRED_BOOST_SQL = (
    "CASE WHEN "
    + SINGER_MATCH_SQL.substitute(names="preferred_singers")
    + " THEN %(preferred_boost)s ELSE 0 END"
)

AVOIDED_FILTER_SQL = "\n      AND NOT " + SINGER_MATCH_SQL.substitute(
    names="avoided_singers"
)

SEED_FILTER_SQL = "\n      AND e.song_id <> %(excluded_song_id)s"

# Fetch the nearest neighbours first and join their metadata afterwards, so the
# distance scan runs over the narrow embeddings table and the artist join only
# touches the handful of rows actually being returned. The artist options and
# the excluded song act inside ``nearest`` so that they apply before ``LIMIT``.
NEAREST_SONGS_SQL = Template(
    """
WITH nearest AS (
    SELECT e.song_id,
           1 - ($distance) AS score,
           $boost AS boost
    FROM $table e
    WHERE e.model_name = %(model_name)s$seed_filter$avoided_filter
    ORDER BY $order_by
    LIMIT %(num_results)s
)
SELECT s.id,
       s.song_name,
       s.description_text,
       s.publish_time,
       s.image_url,
       s.youtube_id,
       n.score,
       n.boost,
       COALESCE(array_agg(DISTINCT a.name)
                FILTER (WHERE r.role_name = 'singer'), '{}') AS singers
FROM nearest n
JOIN curated.songs s ON s.id = n.song_id
LEFT JOIN curated.songs_artists_roles sar ON sar.song_id = s.id
LEFT JOIN curated.artists a ON a.id = sar.artist_id
LEFT JOIN curated.roles r ON r.id = sar.role_id
GROUP BY s.id, n.score, n.boost
ORDER BY n.score + n.boost DESC
"""
)


def build_nearest_songs_sql(
    boosted: bool,
    avoids: bool,
    excludes_song: bool = False,
    penalized: bool = False,
    table: str = DEFAULT_TABLE,
) -> str:
    """Assemble the nearest-songs statement for the options in use.

    Only constant fragments are joined, never caller text: singer names and the
    boost stay bound parameters. The boost is what ranking adds to the cosine
    similarity: a preferred singer's boost and the hubness penalty, which is
    negative. Without a boost the results are ordered by plain distance, which
    is the expression a vector index can serve; with one they are ordered by
    distance minus the boost, which needs an exact scan.

    Args:
        boosted: Whether songs by preferred singers get a boost. The statement
            then needs ``preferred_singers`` and ``preferred_boost``.
        avoids: Whether songs by avoided singers are left out. The statement
            then needs ``avoided_singers``.
        excludes_song: Whether one song is left out, however close it is.
            The statement then needs ``excluded_song_id``.
        penalized: Whether hub songs are pushed down. The statement then needs
            ``hubness_penalty``.
        table: The schema-qualified table of embeddings to search.

    Returns:
        The SQL, with ``query_vector``, ``model_name`` and ``num_results``
        always required.

    Raises:
        ValueError: If ``table`` is not a plain ``schema.table`` name.
    """
    boosts = [
        sql
        for used, sql in (
            (boosted, PREFERRED_BOOST_SQL),
            (penalized, HUBNESS_PENALTY_SQL),
        )
        if used
    ]
    boost = "0"
    order_by = DISTANCE_SQL
    if boosts:
        boost = boosts[0] if len(boosts) == 1 else "(" + " + ".join(boosts) + ")"
        order_by = f"({DISTANCE_SQL}) - {boost}"
    return NEAREST_SONGS_SQL.substitute(
        distance=DISTANCE_SQL,
        boost=boost,
        table=check_table_name(table),
        seed_filter=SEED_FILTER_SQL if excludes_song else "",
        avoided_filter=AVOIDED_FILTER_SQL if avoids else "",
        order_by=order_by,
    )


def to_pgvector(vector: Iterable[float]) -> str:
    """Render a vector in pgvector's literal form for casting server-side.

    Args:
        vector: The vector's components.

    Returns:
        The vector as text, for example ``"[0.1,0.2]"``.
    """
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


def build_nearest_songs_query(
    query_vector: Iterable[float],
    num_results: int,
    preferred_singers: list[str] | None,
    preferred_boost: float | None,
    avoided_singers: list[str] | None,
    excluded_song_id: int | None = None,
    hubness_penalty: float | None = None,
    model_name: str = MODEL_NAME,
    table: str = DEFAULT_TABLE,
) -> tuple[str, dict[str, object]]:
    """Build the statement and parameters for one nearest-songs search.

    Singers are matched by their exact catalog name (see ``clean_names``) and
    only by their singer credit. Preferred singers never narrow the results: a
    song by anyone else still matches, and a song by a preferred singer just
    ranks higher. Avoided singers do narrow them: a song with any of them is
    left out before the limit is applied, and avoiding wins if a singer is
    both preferred and avoided.

    Args:
        query_vector: The encoded query.
        num_results: Most songs to return.
        preferred_singers: Singers whose songs should rank higher.
        preferred_boost: Cosine similarity added, for ranking only, to a song by
            a preferred singer. Required when there are preferred singers, and
            ignored otherwise.
        avoided_singers: Singers whose songs must not be returned.
        excluded_song_id: A song that must not be returned, left out before
            the limit is applied.
        hubness_penalty: How much each song's stored hubness is taken off its
            similarity when ranking. ``None`` or 0 leaves the ranking alone.
        model_name: The embedding model whose vectors are searched.
        table: The schema-qualified table of embeddings to search.

    Returns:
        The SQL and the parameters it binds. Parameters for an option that is
        not in use are left out.

    Raises:
        ValueError: If there are preferred singers but no ``preferred_boost``.
    """
    preferred = clean_names(preferred_singers)
    avoided = clean_names(avoided_singers)
    parameters: dict[str, object] = {
        "query_vector": to_pgvector(query_vector),
        "model_name": model_name,
        "num_results": num_results,
    }
    if preferred:
        if preferred_boost is None:
            raise ValueError("preferred_boost is required with preferred_singers.")
        parameters["preferred_singers"] = preferred
        parameters["preferred_boost"] = preferred_boost
    if avoided:
        parameters["avoided_singers"] = avoided
    if excluded_song_id is not None:
        parameters["excluded_song_id"] = excluded_song_id
    if hubness_penalty:
        parameters["hubness_penalty"] = hubness_penalty
    statement = build_nearest_songs_sql(
        bool(preferred),
        bool(avoided),
        excluded_song_id is not None,
        bool(hubness_penalty),
        table,
    )
    return statement, parameters


def candidate_from_row(row: Mapping[str, Any], rank: int) -> SongCandidate:
    """Turn one row of the nearest-songs query into a typed candidate.

    Args:
        row: A row of ``NEAREST_SONGS_SQL``.
        rank: The row's 1-based position in the results; 1 is best.

    Returns:
        A candidate carrying the song's summary and its semantic signals. It has
        no passages: vector search does not know which part of a song matched.

    Raises:
        pydantic.ValidationError: If the row has no usable song id or title.
    """
    publish_time = row["publish_time"]
    return SongCandidate(
        song=SongSummary(
            song_id=row["id"],
            title=row["song_name"],
            singers=row["singers"],
            release_year=publish_time.year if publish_time else None,
            image_url=row["image_url"],
            youtube_id=row["youtube_id"],
        ),
        signals=RetrievalSignals(
            semantic_score=row["score"],
            semantic_rank=rank,
            semantic_boost=row["boost"] or None,
        ),
    )


class VectorSearch:
    """Semantic search over the stored song embeddings."""

    embedder: Embedder | GeminiEmbedder
    hubness_penalty: float
    db: Database
    songs: SongRepository
    table: str
    model_name: str

    def __init__(
        self,
        embedder: Embedder | GeminiEmbedder,
        hubness_penalty: float,
        db: Database | None = None,
        table: str = DEFAULT_TABLE,
        model_name: str = MODEL_NAME,
    ) -> None:
        """Store what a search needs.

        Args:
            embedder: Encodes queries into the embeddings' vector space.
            hubness_penalty: How much a song's hubness is taken off its
                similarity when ``search`` ranks; 0 turns the penalty off.
            db: The database holding the embeddings; a new ``Database`` if
                omitted.
            table: The schema-qualified table of embeddings to search. Only
                ``search`` reads it; the similar-songs search, the index and the
                catalog's embedding lookup work on the default table.
            model_name: The embedding model whose vectors are searched. It must
                be the model the embedder encodes queries with.
        """
        self.embedder = embedder
        self.hubness_penalty = hubness_penalty
        self.db = db if db is not None else Database()
        self.songs = SongRepository(self.db)
        self.table = check_table_name(table)
        self.model_name = model_name

    def embedd_documents(self, hubness_neighbours: int) -> int:
        """Embed every song that still needs a vector, and store it.

        Delegates to the ETL stage rather than repeating it: embeddings are
        written in exactly one place, so the ``source_sha`` skip logic and the
        ``etl_runs`` batch record apply here too. The songs' hubness is
        refreshed afterwards.

        Args:
            hubness_neighbours: How many of its nearest songs a song's hubness
                averages over.

        Returns:
            The number of songs embedded.
        """
        from pop_can.etl.song_embedder import SongEmbedder

        return SongEmbedder(
            hubness_neighbours,
            embedder=self.embedder,
            table=self.table,
            model_name=self.model_name,
        ).run()

    def build_index(self, lists_or_m: int | None = None) -> None:
        """Create the pgvector HNSW index over the stored embeddings.

        This is the pgvector counterpart of fitting an in-memory index: rather
        than loading vectors into the process, it builds an approximate-nearest
        -neighbour structure inside postgres that the ``<=>`` operator can use.

        Optional. Without it, ``vector_search`` still works — postgres just
        scans every row, which is *exact* rather than approximate. At the
        current corpus size that scan measures ~15 ms against ~1.5 ms with the
        index, so the index trades exact recall for ~13 ms and an index roughly
        the size of the table. It earns its keep nearer 100k rows.

        The index only serves searches ordered by plain distance. A search with
        preferred singers orders by distance minus a boost, so it stays an exact
        scan. A search with avoided singers does use the index, but postgres
        applies that filter to the rows the index returns, so it can return
        fewer songs than asked for unless ``hnsw.iterative_scan`` is enabled.
        Leaving out the seed song in ``get_similar_songs`` is filtered the
        same way.
        """
        with self.db as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS song_embeddings_hnsw
                    ON curated.song_embeddings
                    USING hnsw (embedding vector_cosine_ops)
                    """
                )
        logger.info("HNSW index present on curated.song_embeddings.")

    def drop_index(self) -> None:
        """Remove the HNSW index, returning searches to exact scans."""
        with self.db as conn:
            with conn.cursor() as cur:
                cur.execute("DROP INDEX IF EXISTS curated.song_embeddings_hnsw")
        logger.info("HNSW index dropped from curated.song_embeddings.")

    def search(
        self,
        query: str,
        num_results: int,
        preferred_singers: list[str] | None = None,
        preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
    ) -> list[SongCandidate]:
        """Semantic search over the song embeddings, best matches first.

        Each candidate keeps the cosine similarity of its embedding to the
        query and its rank, so later stages can rank on how the song was found.
        Singers are matched by their exact catalog name (see
        ``build_nearest_songs_query``). Preferred singers only lift their songs
        in the ranking, so songs by other singers can still be returned. Hub
        songs, which are close to many others, are pushed down by the hubness
        penalty. The lift and the penalty are not added to ``semantic_score``,
        which stays the raw cosine similarity; they are reported together as
        ``semantic_boost`` instead, so a candidate can rank above one with a
        higher score. Avoided singers remove their songs from the results.

        Args:
            query: What the songs should be about.
            num_results: Most songs to return.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Cosine similarity added, for ranking only, to a
                song by a preferred singer; required when ``preferred_singers``
                is given.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            One candidate per song, in ranking order.

        Raises:
            ValueError: If ``preferred_singers`` is given without
                ``preferred_boost``.
        """
        rows = self._traced_rows(
            query, num_results, preferred_singers, preferred_boost, avoided_singers
        )
        return [candidate_from_row(row, rank) for rank, row in enumerate(rows, start=1)]

    def get_similar_songs(
        self,
        song_id: int,
        num_results: int,
        avoided_singers: list[str] | None = None,
    ) -> SimilarSongs:
        """Find the songs whose embeddings are nearest to a seed song's.

        The seed's stored embedding is the query, so nothing is encoded. The
        seed is left out in the database before the limit is applied, so the
        result holds ``num_results`` other songs when that many qualify. Each
        candidate's ``semantic_score`` is its cosine similarity to the seed and
        ``semantic_rank`` its position among the neighbours; they say nothing
        about any search query. Singers are matched as in ``search``.

        A seed that is not in the catalog, or that has no embedding, is not an
        error: the result says so in its status and has no candidates, and no
        search is run.

        Args:
            song_id: The seed song.
            num_results: Most songs to return.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            The seed's id, what became of the search, and the similar songs
            best first.
        """
        with tracer.start_as_current_span(
            "similar_songs", openinference_span_kind="retriever"
        ) as span:
            span.set_input(f"songs similar to song {song_id}")
            span.set_attribute("retriever.num_results", num_results)
            try:
                seed_vector = self.songs.get_embedding(song_id, MODEL_NAME)
            except SongNotFoundError:
                logger.warning("Similar songs: no song with id %s.", song_id)
                return SimilarSongs(
                    seed_song_id=song_id, status=SimilarSongsStatus.SEED_NOT_FOUND
                )
            if seed_vector is None:
                logger.warning("Similar songs: song %s has no embedding.", song_id)
                return SimilarSongs(
                    seed_song_id=song_id, status=SimilarSongsStatus.SEED_NOT_EMBEDDED
                )
            rows = self._query_postgres(
                seed_vector,
                num_results,
                avoided_singers=avoided_singers,
                excluded_song_id=song_id,
            )
            set_documents(span, rows, scores=[row["score"] for row in rows])
            candidates = [
                candidate_from_row(row, rank) for rank, row in enumerate(rows, start=1)
            ]
            return SimilarSongs(
                seed_song_id=song_id,
                status=SimilarSongsStatus.FOUND,
                candidates=candidates,
            )

    def _traced_rows(
        self,
        query: str,
        num_results: int,
        preferred_singers: list[str] | None = None,
        preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the search inside a retriever span and return the raw rows.

        Args:
            query: What the songs should be about.
            num_results: Most songs to return.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Cosine similarity added, for ranking only, to a
                song by a preferred singer.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            The rows, best match first.
        """
        with tracer.start_as_current_span(
            "vector_search", openinference_span_kind="retriever"
        ) as span:
            span.set_input(query)
            span.set_attribute("retriever.num_results", num_results)
            query_vector = self.embedder.encode(query)
            rows = self._query_postgres(
                query_vector,
                num_results,
                preferred_singers,
                preferred_boost,
                avoided_singers,
                hubness_penalty=self.hubness_penalty,
            )
            set_documents(span, rows, scores=[row["score"] for row in rows])
            return rows

    def _query_postgres(
        self,
        query_vector: Iterable[float],
        num_results: int,
        preferred_singers: list[str] | None = None,
        preferred_boost: float | None = None,
        avoided_singers: list[str] | None = None,
        excluded_song_id: int | None = None,
        hubness_penalty: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return the nearest songs to an already-encoded query vector.

        Scoped to ``self.model_name`` because the table is keyed by
        ``(song_id, model_name)``: without it a corpus embedded under two
        models would mix incomparable vectors into one ranking.

        Args:
            query_vector: The encoded query.
            num_results: Most songs to return.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Cosine similarity added, for ranking only, to a
                song by a preferred singer.
            avoided_singers: Singers whose songs must not be returned.
            excluded_song_id: A song that must not be returned.
            hubness_penalty: How much each song's stored hubness is taken off
                its similarity when ranking.

        Returns:
            The rows, best match first.
        """
        statement, parameters = build_nearest_songs_query(
            query_vector,
            num_results,
            preferred_singers,
            preferred_boost,
            avoided_singers,
            excluded_song_id,
            hubness_penalty,
            self.model_name,
            self.table,
        )
        with self.db as conn:
            with conn.cursor() as cur:
                cur.execute(statement, parameters)
                return cur.fetchall()
