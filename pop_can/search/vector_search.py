import logging
from collections.abc import Iterable, Mapping
from string import Template
from typing import Any

from pop_can.db.database import Database
from pop_can.monitoring import get_tracer, set_documents
from pop_can.playlist.models import RetrievalSignals, SongCandidate, SongSummary
from pop_can.search.embedder import MODEL_NAME, Embedder
from pop_can.search.utils import clean_names

logger = logging.getLogger(__name__)

tracer = get_tracer(__name__)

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

PREFERRED_BOOST_SQL = (
    "CASE WHEN "
    + SINGER_MATCH_SQL.substitute(names="preferred_singers")
    + " THEN %(preferred_boost)s ELSE 0 END"
)

AVOIDED_FILTER_SQL = "\n      AND NOT " + SINGER_MATCH_SQL.substitute(
    names="avoided_singers"
)

# Fetch the nearest neighbours first and join their metadata afterwards, so the
# distance scan runs over the narrow embeddings table and the artist join only
# touches the handful of rows actually being returned. Both artist options act
# inside ``nearest`` so that they apply before ``LIMIT``.
NEAREST_SONGS_SQL = Template(
    """
WITH nearest AS (
    SELECT e.song_id,
           1 - ($distance) AS score,
           $boost AS boost
    FROM curated.song_embeddings e
    WHERE e.model_name = %(model_name)s$avoided_filter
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


def build_nearest_songs_sql(boosted: bool, avoids: bool) -> str:
    """Assemble the nearest-songs statement for the artist options in use.

    Only constant fragments are joined, never caller text: singer names and the
    boost stay bound parameters. Without a boost the results are ordered by
    plain distance, which is the expression a vector index can serve; with one
    they are ordered by distance minus the boost, which needs an exact scan.

    Args:
        boosted: Whether songs by preferred singers get a boost. The statement
            then needs ``preferred_singers`` and ``preferred_boost``.
        avoids: Whether songs by avoided singers are left out. The statement
            then needs ``avoided_singers``.

    Returns:
        The SQL, with ``query_vector``, ``model_name`` and ``num_results``
        always required.
    """
    order_by = DISTANCE_SQL
    if boosted:
        order_by = f"({DISTANCE_SQL}) - {PREFERRED_BOOST_SQL}"
    return NEAREST_SONGS_SQL.substitute(
        distance=DISTANCE_SQL,
        boost=PREFERRED_BOOST_SQL if boosted else "0",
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
        "model_name": MODEL_NAME,
        "num_results": num_results,
    }
    if preferred:
        if preferred_boost is None:
            raise ValueError("preferred_boost is required with preferred_singers.")
        parameters["preferred_singers"] = preferred
        parameters["preferred_boost"] = preferred_boost
    if avoided:
        parameters["avoided_singers"] = avoided
    return build_nearest_songs_sql(bool(preferred), bool(avoided)), parameters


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

    embedder: Embedder
    db: Database

    def __init__(self, embedder: Embedder, db: Database | None = None) -> None:
        """Store what a search needs.

        Args:
            embedder: Encodes queries into the embeddings' vector space.
            db: The database holding the embeddings; a new ``Database`` if
                omitted.
        """
        self.embedder = embedder
        self.db = db if db is not None else Database()

    def embedd_documents(self) -> int:
        """Embed every song that still needs a vector, and store it.

        Delegates to the ETL stage rather than repeating it: embeddings are
        written in exactly one place, so the ``source_sha`` skip logic and the
        ``etl_runs`` batch record apply here too. Returns the number embedded.
        """
        from pop_can.etl.song_embedder import SongEmbedder

        return SongEmbedder(embedder=self.embedder).run()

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
        in the ranking, so songs by other singers can still be returned. The
        lift is not added to ``semantic_score``, which stays the raw cosine
        similarity; it is reported as ``semantic_boost`` instead, so a
        candidate can rank above one with a higher score. Avoided singers
        remove their songs from the results.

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

    def vector_search(self, query: str, num_results: int = 5) -> list[dict[str, Any]]:
        """Semantic search returning plain rows, best matches first.

        Kept for ``HybridSearch``, which still works on dictionaries. Unlike
        ``search`` it takes no artist options and keeps no ranks. New code
        should call ``search``.

        Args:
            query: What the songs should be about.
            num_results: Most songs to return.

        Returns:
            One row per song, with its ``score`` (cosine similarity).
        """
        return self._traced_rows(query, num_results)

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
    ) -> list[dict[str, Any]]:
        """Return the nearest songs to an already-encoded query vector.

        Scoped to ``MODEL_NAME`` because the table is keyed by
        ``(song_id, model_name)``: without it a corpus embedded under two
        models would mix incomparable vectors into one ranking.

        Args:
            query_vector: The encoded query.
            num_results: Most songs to return.
            preferred_singers: Singers whose songs should rank higher.
            preferred_boost: Cosine similarity added, for ranking only, to a
                song by a preferred singer.
            avoided_singers: Singers whose songs must not be returned.

        Returns:
            The rows, best match first.
        """
        statement, parameters = build_nearest_songs_query(
            query_vector,
            num_results,
            preferred_singers,
            preferred_boost,
            avoided_singers,
        )
        with self.db as conn:
            with conn.cursor() as cur:
                cur.execute(statement, parameters)
                return cur.fetchall()
