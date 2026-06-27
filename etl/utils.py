import re
from datetime import datetime, timedelta, timezone
from html import unescape

HKT = timezone(timedelta(hours=8))  # my903 timestamps are Hong Kong local time


def parse_hkt_time(value: str | None) -> datetime | None:
    """Parse a my903 ``YYYY-MM-DD HH:MM:SS`` timestamp as Hong Kong time."""
    if not value:
        return None
    return datetime.fromisoformat(value).replace(tzinfo=HKT)


def html_to_text(html: str) -> str:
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
