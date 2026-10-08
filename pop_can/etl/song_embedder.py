import hashlib
import logging

from pop_can.etl.base import ETLStage
from pop_can.etl.etl_logging import log_event
from pop_can.search.embedder import DOCUMENT_PROMPT, Embedder, MODEL_NAME
from pop_can.search.vector_search import to_pgvector

logger = logging.getLogger("etl.embed")

# Embedding is the slow stage by orders of magnitude, so it commits per batch
# rather than at the end: a crash three hours in keeps everything already done.
BATCH_SIZE = 16


def build_source_text(song: dict) -> str:
    """Join the fields that make up a song's embedded text.

    Description first, lyric second: the description is the shorter, denser
    summary, so it survives truncation if a song ever exceeds the token cap.
    """
    parts = [song.get("description_text"), song.get("lyric")]
    return "\n\n".join(part.strip() for part in parts if part and part.strip())


def source_sha(text: str) -> bytes:
    """Digest of the exact text embedded, used to skip unchanged songs."""
    return hashlib.sha256(text.encode("utf-8")).digest()


class SongEmbedder(ETLStage):
    stage = "embed"

    def __init__(self, embedder: Embedder | None = None) -> None:
        super().__init__()
        # Constructing an Embedder loads a multi-gigabyte ONNX graph, so it is
        # deferred until _execute() actually finds work to do.
        self._embedder = embedder

    def _execute(self, batch_id: int) -> int:
        """Embed every song whose text has no current vector, and store it.

        Incremental on two axes: songs already embedded under this model are
        skipped, and a song whose ``source_sha`` still matches is left alone
        even if the row was re-upserted by the transform stage. Songs with no
        description and no lyric have nothing to embed and are skipped.
        Returns the number of songs embedded. (The surrounding batch lifecycle
        lives in :meth:`ETLStage.run`.)
        """
        pending = self._get_unembedded_songs()
        if not pending:
            log_event(logger, logging.INFO, "embed_skipped", batch_id=batch_id, pending=0)
            return 0

        embedder = self._embedder or Embedder()
        self._embedder = embedder

        embedded = 0
        for start in range(0, len(pending), BATCH_SIZE):
            chunk = pending[start : start + BATCH_SIZE]
            vectors = embedder.encode_batch(
                [song["source_text"] for song in chunk], prompt=DOCUMENT_PROMPT
            )
            self._store_embeddings(chunk, vectors, batch_id)
            embedded += len(chunk)
            log_event(
                logger,
                logging.INFO,
                "songs_embedded",
                batch_id=batch_id,
                count=len(chunk),
                done=embedded,
                total=len(pending),
            )
        return embedded

    def _get_unembedded_songs(self) -> list[dict]:
        """Return songs needing a vector, each with its assembled source text.

        A song qualifies when it has no row for this model, or when the stored
        ``source_sha`` no longer matches its current text. The digest is
        computed in Python rather than SQL so it stays identical to the one
        written back by :meth:`_store_embeddings`.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT s.id, s.description_text, s.lyric, e.source_sha
                    FROM curated.songs s
                    LEFT JOIN curated.song_embeddings e
                           ON e.song_id = s.id AND e.model_name = %s
                    ORDER BY s.id
                    """,
                    (MODEL_NAME,),
                )
                rows = cur.fetchall()

        pending = []
        for row in rows:
            text = build_source_text(row)
            if not text:
                continue
            digest = source_sha(text)
            if row["source_sha"] is not None and bytes(row["source_sha"]) == digest:
                continue
            pending.append({"id": row["id"], "source_text": text, "source_sha": digest})
        return pending

    def _store_embeddings(self, songs: list[dict], vectors, batch_id: int) -> None:
        """Upsert one chunk of vectors, replacing any prior row for this model.

        pgvector accepts its literal form — ``[0.1,0.2,...]`` — so the vector
        is passed as that string (see :func:`to_pgvector`) and cast server-side.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                for song, vector in zip(songs, vectors):
                    cur.execute(
                        """
                        INSERT INTO curated.song_embeddings
                            (song_id, model_name, embedding, source_sha, batch_id)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (song_id, model_name) DO UPDATE SET
                            embedding  = EXCLUDED.embedding,
                            source_sha = EXCLUDED.source_sha,
                            created_at = now(),
                            batch_id   = EXCLUDED.batch_id
                        """,
                        (
                            song["id"],
                            MODEL_NAME,
                            to_pgvector(vector),
                            song["source_sha"],
                            batch_id,
                        ),
                    )
