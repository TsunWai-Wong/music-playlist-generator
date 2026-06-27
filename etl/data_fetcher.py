import random
import re
import time
from datetime import datetime, timedelta, timezone
from enum import Enum
from html import unescape
import requests

from db.database import Database

ARTICLE_LIST_URL = "https://www.my903.com/api/article/list"
ARTICLE_DETAIL_URL = "https://www.my903.com/api/article/{article_id}"
ARTICLE_COLUMN_ID = 9  # 派台歌 (new songs) listing, 7 for cantonese chart
HKT = timezone(timedelta(hours=8))  # my903 timestamps are Hong Kong local time

# Transient HTTP statuses worth retrying (rate limit + server errors).
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_API_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0

# Random pause (seconds) before each article request, to be a polite client.
POLITE_DELAY_RANGE = (1.0, 3.0)


class ArticleType(Enum):
    SONG = 2
    CHINESE_CHART = 3


class SongScraper:
    def __init__(
        self,
        start_index: int | None = None,
        end_index: int | None = None,
    ) -> None:
        self.db_connection = Database()
        self.start_index = (
            start_index if start_index is not None else self._get_existing_index()
        )
        self.end_index = (
            end_index if end_index is not None else self._get_latest_index()
        )

    def scrape(self) -> int:
        """Scrape every article from ``start_index`` to ``end_index`` inclusive.

        Opens an ``etl_runs`` batch, then for each id fetches the detail payload
        and hands it to :meth:`_get_info`, which parses and stores understood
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
                data = self._call_api(article_id)
                if not data.get("response"):
                    continue  # no article at this id

                if self._get_info(data, batch_id):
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

    def _get_existing_index(self) -> int:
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

    def _get_latest_index(self) -> int:
        """Return the newest article id published in the my903 派台歌 column.

        Queries the article-list API for the most recent entry and returns its
        ``item_id``, which is the ``/article/<id>`` identifier of the newest
        published article.
        """
        response = requests.get(
            ARTICLE_LIST_URL,
            params={
                # !!!! Has to be changed chart data is also obtained
                "article_column_id": ARTICLE_COLUMN_ID,
                "limit": 1,
                "offset": 0,
            },
            headers={"Referer": "https://www.my903.com/"},
            timeout=30,
        )
        response.raise_for_status()

        content = response.json()["response"]["content"]
        if not content:
            raise RuntimeError(
                f"No articles found for column {ARTICLE_COLUMN_ID}"
            )
        return content[0]["item_id"]

    def _call_api(self, article_id: int) -> dict:
        """Fetch a single article's detail payload from the my903 API.

        Builds the ``/api/article/<id>`` URL, requests it, and returns the
        parsed JSON body (the ``{"response": ...}`` dict) ready for
        :meth:`_get_info`.

        Connection/timeout errors and retryable HTTP statuses (429 and 5xx) are
        retried up to ``MAX_API_RETRIES`` times with an exponential backoff.
        Non-retryable HTTP errors (e.g. 404) are raised immediately.
        """
        url = ARTICLE_DETAIL_URL.format(article_id=article_id)
        headers = {"Referer": "https://www.my903.com/"}

        # Be polite: a jittered pause so we don't hammer the API at a fixed rate.
        time.sleep(random.uniform(*POLITE_DELAY_RANGE))

        for attempt in range(1, MAX_API_RETRIES + 1):
            try:
                response = requests.get(url, headers=headers, timeout=30)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                status = (
                    exc.response.status_code if exc.response is not None else None
                )
                retryable = status is None or status in RETRY_STATUS_CODES
                if not retryable or attempt == MAX_API_RETRIES:
                    raise
                time.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))

        # The loop always returns or raises; this satisfies static analysis.
        raise RuntimeError(f"Failed to fetch article {article_id}")

    def _get_info(self, data: dict, batch_id: int) -> bool:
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
            self._insert_song_db(self._parse_song_info(data), batch_id)
            return True
        if article_type == ArticleType.CHINESE_CHART.value:
            self._insert_chart_db(self._parse_chart_info(data), batch_id)
            return True
        return False

    def _parse_song_info(self, payload: dict) -> dict:
        """Flatten an article-detail API payload into a ``raw.songs`` row.

        ``payload`` is the full JSON body returned by
        ``https://www.my903.com/api/article/<id>`` (i.e. it still has the outer
        ``{"response": ...}`` wrapper). Only call this for song articles
        (``article_type`` == :attr:`ArticleType.SONG`); the ``song_item`` block
        it relies on is assumed to be present.

        The returned dict's keys match the ``raw.songs`` columns. The artist
        fields are lists (psycopg adapts them to Postgres arrays), and
        ``youtube_id`` is ``None`` when the article has no YouTube media.
        """
        article = payload["response"]
        song = article["song_item"]

        # song_item.description is HTML holding both the intro and the lyrics,
        # separated by the 【歌詞】 marker.
        intro_html, _, lyric_html = song.get("description", "").partition("【歌詞】")
        description_text = (
            self._html_to_text(intro_html).split("【歌曲簡介】", 1)[-1].strip()
        )
        lyric = self._html_to_text(lyric_html) or None

        youtube_media = song.get("youtube_media")
        youtube_id = youtube_media.get("yt_id") if youtube_media else None

        image = article.get("highlight_media") or article.get("thumbnail") or {}

        return {
            "song_name": song["name"],
            # The site exposes create_date/create_time as og:published_time.
            "publish_time": datetime.fromisoformat(
                f"{article['create_date']}T{article['create_time']}"
            ).replace(tzinfo=HKT),
            "singer": song.get("singer_list", []),
            "composer": song.get("composer_list", []),
            "arranger": song.get("arranger_list", []),
            "lyricist": song.get("lyricist_list", []),
            "producer": song.get("producer_list", []),
            "description_text": description_text or None,
            "lyric": lyric,
            "image_url": image.get("src"),
            "youtube_id": youtube_id,
            "article_id_903": article["article_id"],
            "song_id_903": article["song_id"],
        }

    def _parse_chart_info(self, payload: dict) -> dict:
        """Flatten a chart article-detail payload into issue + item rows.

        ``payload`` is the full JSON body returned by
        ``https://www.my903.com/api/article/<id>`` for a chart article
        (``article_type`` == :attr:`ArticleType.CHINESE_CHART`). Returns a dict
        with two keys matching the chart tables:

        - ``"issue"``: a single ``raw.chinese_chart_issue`` row.
        - ``"items"``: a list of ``raw.chinese_chart_item`` rows, one per
          ranked song, sorted by ``rank``. Each item keeps ``song_id_903`` (the
          my903 song id) rather than a local ``raw.songs`` id; the inserter
          resolves the foreign key.
        """
        article = payload["response"]

        issue = {
            "article_id": article["article_id"],
            # weekly_id is the raw my903 id, transformed to year/week later.
            "weekly_id": article.get("song_chart_week_id"),
            "title": article["title"],
            # publish_time is the article's schedule_ts.
            "publish_time": self._parse_hkt(article.get("schedule_ts")),
            "last_update_datetime": self._parse_hkt(
                article.get("last_update_datetime")
            ),
        }

        # song_chart is a dict keyed by rank ("1".."20"); values hold the song.
        song_chart = article.get("song_chart") or {}
        items = [
            {
                "rank": entry["ranking"],
                "last_week_rank": entry.get("last_week_ranking"),
                "song_id_903": entry.get("song_id"),
                "song_name": entry.get("name"),
                "audio_url": entry.get("audio_url"),
            }
            for entry in song_chart.values()
        ]
        items.sort(key=lambda item: item["rank"])

        return {"issue": issue, "items": items}

    @staticmethod
    def _parse_hkt(value: str | None) -> datetime | None:
        """Parse a my903 ``YYYY-MM-DD HH:MM:SS`` timestamp as Hong Kong time."""
        if not value:
            return None
        return datetime.fromisoformat(value).replace(tzinfo=HKT)

    @staticmethod
    def _html_to_text(html: str) -> str:
        """Convert the API's HTML rich text into plain text.

        ``<br>`` becomes a single newline and ``</p>``/``<hr>`` a blank line.
        The source's cosmetic newlines are dropped first so that only real
        breaks survive. Returns an empty string for empty input.
        """
        text = html.replace("\r", "").replace("\n", "")
        text = re.sub(r"(?i)<br\s*/?>", "\n", text)
        text = re.sub(r"(?i)</p\s*>|<hr\s*/?>", "\n\n", text)
        text = re.sub(r"<[^>]+>", "", text)
        text = unescape(text).replace("\xa0", " ")
        text = "\n".join(line.strip() for line in text.split("\n"))
        return re.sub(r"\n{3,}", "\n\n", text).strip()

    def _insert_song_db(self, song: dict, batch_id: int) -> int:
        """Insert a parsed song row (from :meth:`_parse_song_info`) into ``raw.songs``.

        ``song``'s keys must match ``raw.songs`` column names; ``batch_id`` is
        added to tag the row with its scrape run. Returns the ``id`` of the
        newly inserted row. The surrounding ``Database`` context manager commits
        on success and rolls back if the insert raises.
        """
        song = {**song, "batch_id": batch_id}
        columns = list(song)
        column_list = ", ".join(columns)
        placeholders = ", ".join(f"%({column})s" for column in columns)
        query = (
            f"INSERT INTO raw.songs ({column_list}) "
            f"VALUES ({placeholders}) RETURNING id"
        )

        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(query, song)
                return cur.fetchone()["id"]

    def _insert_chart_db(self, info: dict, batch_id: int) -> int:
        """Insert a parsed chart (from :meth:`_parse_chart_info`) into the chart tables.

        Writes one ``raw.chinese_chart_issue`` header row and one
        ``raw.chinese_chart_item`` row per ranked song, all stamped with
        ``batch_id``. The whole chart is written in a single transaction.

        Re-scraping the same article is idempotent: the issue is upserted on its
        unique ``article_id`` and its existing items are replaced. Each item's
        ``song_id`` foreign key is resolved from ``song_id_903`` against
        ``raw.songs`` and left ``NULL`` when that song hasn't been scraped yet
        (``song_name`` still records which song it was). Returns the issue id.
        """
        issue = info["issue"]

        with self.db_connection as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO raw.chinese_chart_issue
                        (article_id, weekly_id, title, publish_time,
                         last_update_datetime, batch_id)
                    VALUES
                        (%(article_id)s, %(weekly_id)s, %(title)s,
                         %(publish_time)s, %(last_update_datetime)s,
                         %(batch_id)s)
                    ON CONFLICT (article_id) DO UPDATE SET
                        weekly_id = EXCLUDED.weekly_id,
                        title = EXCLUDED.title,
                        publish_time = EXCLUDED.publish_time,
                        last_update_datetime = EXCLUDED.last_update_datetime,
                        batch_id = EXCLUDED.batch_id
                    RETURNING id
                    """,
                    {**issue, "batch_id": batch_id},
                )
                issue_id = cur.fetchone()["id"]

                # Replace any items from a previous scrape of this issue so a
                # re-run doesn't accumulate duplicate rows.
                cur.execute(
                    "DELETE FROM raw.chinese_chart_item WHERE issue_id = %s",
                    (issue_id,),
                )

                for item in info["items"]:
                    # Resolve the local songs.id from the my903 song id; NULL if
                    # that song hasn't been scraped into raw.songs yet.
                    cur.execute(
                        "SELECT id FROM raw.songs WHERE song_id_903 = %s",
                        (item["song_id_903"],),
                    )
                    row = cur.fetchone()
                    song_id = row["id"] if row else None

                    cur.execute(
                        """
                        INSERT INTO raw.chinese_chart_item
                            (issue_id, rank, last_week_rank, song_id,
                             song_name, audio_url, batch_id)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            issue_id,
                            item["rank"],
                            item["last_week_rank"],
                            song_id,
                            item["song_name"],
                            item["audio_url"],
                            batch_id,
                        ),
                    )

        return issue_id
