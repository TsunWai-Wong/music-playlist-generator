from enum import Enum
from pathlib import Path

from db.database import Database
from etl import api_service_903, ingest_charts, ingest_songs, utils

# Where song article images are saved, resolved from the repo root.
ARTICLE_IMAGES_DIR = Path(__file__).resolve().parents[1] / "assets" / "article_images"


class ArticleType(Enum):
    SONG = 2
    CHINESE_CHART = 3

# Purpose: Add a new article which does not exist in the database yet
# Each scraped article type, its my903 listing column, and the query that
# returns the largest article id already stored for it (the high-water mark).
# Because the run ingests oldest-first by id, that max is a contiguous frontier:
# everything at or below it is stored, so paging can stop there.
COLUMNS = (
    (
        ArticleType.SONG,
        9,  # column id
        "SELECT MAX(article_id_903) AS id FROM raw.songs"
        ),
    (
        ArticleType.CHINESE_CHART,
        7,  # column id
        "SELECT MAX(article_id) AS id FROM raw.chinese_chart_issue",
        ),
)


class DataFetcher:
    def __init__(self) -> None:
        self.db_connection = Database()

    def scrape(self) -> int:
        """Scrape every not-yet-stored article and ingest it.

        Opens an ``etl_runs`` batch, asks :meth:`_get_unfetched_ids` for the
        article ids missing from the database, then for each fetches the detail
        payload and hands it to :meth:`_ingest_article`, which parses and stores
        understood article types (songs into ``raw.songs``; charts into
        ``raw.chinese_chart_issue`` / ``raw.chinese_chart_item``) stamped with
        the batch id. Ids with no article, or of an unsupported type, are
        skipped. The batch is marked completed on success or failed if a scrape
        raises. Returns the number of articles inserted.
        """
        batch_id = self._start_batch()
        inserted = 0
        try:
            for article_id in self._get_unfetched_ids():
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

    def _get_unfetched_ids(self) -> list[int]:
        """Return the article ids that are not yet stored, oldest first.

        For each listing column it reads the largest article id already stored
        (the high-water mark), then pages the column feed (see
        :func:`api_service_903.iter_article_pages`) collecting ids greater than
        it. Paging a column stops once a whole page is entirely at or below the
        mark: because the cursor feed is contiguous and id-vs-date inversions
        are local (far smaller than a 50-item page), such a page means nothing
        newer remains below it. Comparing against a single max id — instead of
        loading every stored id — is safe only because the run ingests
        oldest-first by id, which keeps that max a contiguous frontier (a crash
        leaves the gap above it, recovered next run).

        The feed is paged newest-first (needed for the stop check), but each
        column's ids are sorted ascending before returning so the run ingests
        articles oldest-first by id.
        """
        unfetched: list[int] = []
        for _article_type, column_id, query_for_max_id in COLUMNS:
            watermark = self._max_stored_id(query_for_max_id)
            ids: list[int] = []
            for page in api_service_903.iter_article_pages(column_id):
                new_ids = [
                    item["item_id"]
                    for item in page
                    if item["item_id"] > watermark
                ]
                ids.extend(new_ids)
                if not new_ids:
                    break  # whole page at/below the mark -> nothing newer below
            ids.sort()  # ascending id, so the run keeps MAX(id) a contiguous frontier
            unfetched.extend(ids)
        return unfetched

    def _max_stored_id(self, query_for_max_id: str) -> int:
        """Return the largest stored article id, or 0 when the table is empty.

        ``query_for_max_id`` must select a single ``id`` column holding the
        ``MAX`` of the my903 article ids (e.g. ``MAX(raw.songs.article_id_903)``).
        """
        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(query_for_max_id)
                row = cur.fetchone()
        return (row["id"] if row else None) or 0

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
