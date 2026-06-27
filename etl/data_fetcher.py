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
    CANTO_CHART = 3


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

        For each id it fetches the detail payload, and when that payload holds an
        article whose type is understood (only songs for now) it parses it and
        inserts the row into ``raw.songs``. Ids with no article, or of an
        unsupported type, are skipped. Returns the number of songs inserted.
        """
        inserted = 0
        for article_id in range(self.start_index, self.end_index + 1):
            data = self._call_api(article_id)
            if not data.get("response"):
                continue  # no article at this id

            info = self._get_info(data)
            if info is None:
                continue  # unsupported article type (for now)

            self._insert_song_db(info)
            inserted += 1
        return inserted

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

    def _get_info(self, data: dict) -> dict | None:
        """Dispatch an article-detail payload to the parser for its type.

        ``data`` is the full ``{"response": ...}`` JSON from the article-detail
        API. Only song articles (:attr:`ArticleType.SONG`) are handled for now,
        returning the parsed ``raw.songs`` row; other article types are left for
        later and currently return ``None``.
        """
        article_type = data["response"]["article_type"]
        if article_type == ArticleType.SONG.value:
            return self._parse_song_info(data)
        # TODO: handle other article types (e.g. ArticleType.CANTO_CHART).
        return None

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

    def _insert_song_db(self, song: dict) -> int:
        """Insert a parsed song row (from :meth:`_get_info`) into ``raw.songs``.

        ``song``'s keys must match ``raw.songs`` column names. Returns the
        ``id`` of the newly inserted row. The surrounding ``Database`` context
        manager commits on success and rolls back if the insert raises.
        """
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
