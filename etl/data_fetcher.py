from enum import Enum
from pathlib import Path

from db.database import Database
from etl import api_service_903, ingest_charts, ingest_songs, utils

# Where song article images are saved, resolved from the repo root.
ARTICLE_IMAGES_DIR = Path(__file__).resolve().parents[1] / "assets" / "article_images"


class ArticleType(Enum):
    SONG = 2
    CHINESE_CHART = 3


class DataFetcher:
    def __init__(
        self,
        start_index: int | None = None,
        end_index: int | None = None,
    ) -> None:
        self.db_connection = Database()
        self.start_index = (
            start_index if start_index is not None else self._get_unfetched_index()
        )
        self.end_index = (
            end_index
            if end_index is not None
            else api_service_903.get_latest_article_id()
        )

    def scrape(self) -> int:
        """Scrape every article from ``start_index`` to ``end_index`` inclusive.

        Opens an ``etl_runs`` batch, then for each id fetches the detail payload
        and hands it to :meth:`_ingest_article`, which parses and stores understood
        article types (songs into ``raw.songs``; charts into
        ``raw.chinese_chart_issue`` / ``raw.chinese_chart_item``) stamped with
        the batch id. Ids with no article, or of an unsupported type, are
        skipped. The batch is marked completed on success or failed if a scrape
        raises. Returns the number of articles inserted.
        """
        batch_id = self._start_batch()
        inserted = 0
        try:
            for article_id in range(self.start_index, self.end_index + 1):
                data = api_service_903.fetch_article(article_id)
                if not data.get("response"):
                    continue  # no article at this id

                if self._ingest_article(data, batch_id):
                    inserted += 1
        except Exception:
            self._finish_batch(batch_id, "failed")
            raise
        self._finish_batch(batch_id, "completed")
        return inserted

    def _start_batch(self) -> int:
        """Open a new ``etl_runs`` row and return its generated ``batch_id``.

        The integer id is stamped on every row inserted during this run so a
        batch can be traced back to (and rolled forward from) its run record.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO etl_runs (status) VALUES ('running') "
                    "RETURNING batch_id"
                )
                return cur.fetchone()["batch_id"]

    def _finish_batch(self, batch_id: int, status: str) -> None:
        """Mark an ``etl_runs`` batch finished with the given ``status``."""
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE etl_runs SET status = %s, finished_at = now() "
                    "WHERE batch_id = %s",
                    (status, batch_id),
                )

    def _get_unfetched_index(self) -> int:
        """Return the next article index to scrape based on what's already stored.

        Looks up the largest ``article_index`` in ``raw.songs`` and returns it
        plus one. If the table is empty, start from 1.
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT MAX(article_index) AS max_index FROM raw.songs")
                row = cur.fetchone()

        max_index = row["max_index"] if row else None
        if max_index is None:
            return 1
        return max_index + 1

    def _ingest_article(self, data: dict, batch_id: int) -> bool:
        """Route an article-detail payload to the parser and inserter for its type.

        ``data`` is the full ``{"response": ...}`` JSON from the article-detail
        API. Song articles (:attr:`ArticleType.SONG`) are parsed and written to
        ``raw.songs``; chart articles (:attr:`ArticleType.CHINESE_CHART`) to
        ``raw.chinese_chart_issue`` / ``raw.chinese_chart_item``. Every row is
        stamped with ``batch_id``. Returns ``True`` when something was inserted
        and ``False`` for unsupported article types.
        """
        article_type = data["response"]["article_type"]
        if article_type == ArticleType.SONG.value:
            song = ingest_songs.parse_song(data)
            ingest_songs.insert_song_to_db(self.db_connection, song, batch_id)
            utils.save_image(
                song["image_url"],
                ARTICLE_IMAGES_DIR,
                f"img-article-{song['article_id_903']}",
            )
            return True
        if article_type == ArticleType.CHINESE_CHART.value:
            ingest_charts.insert_chart_to_db(
                self.db_connection, ingest_charts.parse_chart(data), batch_id
            )
            return True
        return False
