import random
import time

import requests

ARTICLE_LIST_URL = "https://www.my903.com/api/article/list"
ARTICLE_DETAIL_URL = "https://www.my903.com/api/article/{article_id}"
ARTICLE_COLUMN_ID = 9  # 派台歌 (new songs) listing, 7 for cantonese chart

# Transient HTTP statuses worth retrying (rate limit + server errors).
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_API_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0

# Random pause (seconds) before each article request, to be a polite client.
POLITE_DELAY_RANGE = (1.0, 3.0)


def get_latest_article_id() -> int:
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


def fetch_article(article_id: int) -> dict:
    """Fetch a single article's detail payload from the my903 API.

    Builds the ``/api/article/<id>`` URL, requests it, and returns the
    parsed JSON body (the ``{"response": ...}`` dict) ready for
    :meth:`_ingest_article`.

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
