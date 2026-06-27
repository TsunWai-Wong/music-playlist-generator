import random
import time

import requests

ARTICLE_LIST_URL = "https://www.my903.com/api/article/list"
ARTICLE_DETAIL_URL = "https://www.my903.com/api/article/{article_id}"
PAGE_LIST_LIMIT = 50  # the article-list endpoint caps a page at 50 items

# Transient HTTP statuses worth retrying (rate limit + server errors).
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_API_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0

# Random pause (seconds) before each article request, to be a polite client.
POLITE_DELAY_RANGE = (1.0, 3.0)


def iter_article_pages(column_id: int, stop_at_ts: int | None = None):
    """Yield successive pages of article-list items for ``column_id``, newest first.

    Pages the column feed in batches of ``PAGE_LIST_LIMIT`` using the API's
    opaque ``next_offset`` cursor. Because each request resumes from the
    server's own cursor (keyset pagination) rather than a numeric offset,
    consecutive pages are contiguous: no item is skipped or repeated between
    pages. Iteration ends when the feed is exhausted (no ``next_offset`` or an
    empty page) or the cursor stops advancing.

    ``stop_at_ts`` is an optional hard lower bound: a Unix ``display_ts`` below
    which we stop paging. Because the feed is ordered by publish time, once an
    entire page predates it nothing newer follows. This bounds how far back a
    first-time backfill reaches; it is not the incremental stop (the caller
    dedupes against the database for that).

    Each yielded value is the raw list of item dicts for one page.
    """
    headers = {"Referer": "https://www.my903.com/"}
    offset = 0
    previous_offset = None
    while True:
        response = requests.get(
            ARTICLE_LIST_URL,
            params={
                "article_column_id": column_id,
                "limit": PAGE_LIST_LIMIT,
                "offset": offset,
            },
            headers=headers,
            timeout=30,
        )
        response.raise_for_status()
        body = response.json().get("response", {})
        content = body.get("content", [])
        if not content:
            return
        yield content

        # checks whether every item on the current page has a display_ts older than the cutoff
        if stop_at_ts is not None and all(
            item.get("display_ts", 0) < stop_at_ts for item in content
        ):
            return

        next_offset = body.get("next_offset")
        if not next_offset or next_offset == previous_offset:
            return
        previous_offset = next_offset
        offset = next_offset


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
