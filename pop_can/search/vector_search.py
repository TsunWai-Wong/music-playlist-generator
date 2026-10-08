import logging

from pop_can.db.database import Database
from pop_can.monitoring import get_tracer, set_documents
from pop_can.search.embedder import Embedder, MODEL_NAME


logger = logging.getLogger(__name__)

tracer = get_tracer(__name__)

# Fetch the nearest neighbours first and join their metadata afterwards, so the
# distance scan runs over the narrow embeddings table and the artist join only
# touches the handful of rows actually being returned.
NEAREST_SONGS_SQL = """
WITH nearest AS (
    SELECT e.song_id,
           1 - (e.embedding <=> %(query_vector)s::vector) AS score
    FROM curated.song_embeddings e
    WHERE e.model_name = %(model_name)s
    ORDER BY e.embedding <=> %(query_vector)s::vector
    LIMIT %(num_results)s
)
SELECT s.id,
       s.song_name,
       s.description_text,
       s.publish_time,
       n.score,
       COALESCE(array_agg(DISTINCT a.name)
                FILTER (WHERE r.role_name = 'singer'), '{}') AS singers
FROM nearest n
JOIN curated.songs s ON s.id = n.song_id
LEFT JOIN curated.songs_artists_roles sar ON sar.song_id = s.id
LEFT JOIN curated.artists a ON a.id = sar.artist_id
LEFT JOIN curated.roles r ON r.id = sar.role_id
GROUP BY s.id, n.score
ORDER BY n.score DESC
"""


def to_pgvector(vector) -> str:
    """Render a vector in pgvector's literal form for casting server-side."""
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


class VectorSearch:
    embedder: Embedder
    db: Database

    def __init__(self, embedder: Embedder, db: Database | None = None) -> None:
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

    def vector_search(self, query: str, num_results: int = 5) -> list[dict]:
        """Semantic search over the song embeddings, best matches first."""
        with tracer.start_as_current_span(
            "vector_search", openinference_span_kind="retriever"
        ) as span:
            span.set_input(query)
            span.set_attribute("retriever.num_results", num_results)
            query_vector = self.embedder.encode(query)
            results = self._vector_search(query_vector, num_results)
            set_documents(span, results, scores=[row["score"] for row in results])
            return results

    def _vector_search(self, query_vector, num_results: int) -> list[dict]:
        """Return the nearest songs to an already-encoded query vector.

        Scoped to ``MODEL_NAME`` because the table is keyed by
        ``(song_id, model_name)``: without it a corpus embedded under two
        models would mix incomparable vectors into one ranking.
        """
        with self.db as conn:
            with conn.cursor() as cur:
                cur.execute(
                    NEAREST_SONGS_SQL,
                    {
                        "query_vector": to_pgvector(query_vector),
                        "model_name": MODEL_NAME,
                        "num_results": num_results,
                    },
                )
                return cur.fetchall()
