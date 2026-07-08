"""Structured logging for the ETL pipeline.

All logging machinery lives here so pipeline code only makes one-line calls.
:func:`setup_logging` (called once at startup) attaches two handlers to the
``"etl"`` logger: a human-readable console stream and a JSON-Lines file at
``logs/etl.log``, rotated nightly with 30 days kept. Modules log through
:func:`log_event`, which attaches structured fields that become JSON keys in
the file log and ``key=value`` pairs on the console.
"""

import json
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

# Log directory at the repo root, independent of the working directory.
LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
LOG_FILE = LOG_DIR / "etl.log"
LOG_BACKUP_DAYS = 30


class JsonLinesFormatter(logging.Formatter):
    """Render each record as one JSON object per line (JSON Lines)."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            line.update(fields)
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """Render a compact human-readable line: time, level, event, key=value."""

    def format(self, record: logging.LogRecord) -> str:
        line = (
            f"{self.formatTime(record, datefmt='%H:%M:%S')} "
            f"{record.levelname:<7} {record.getMessage()}"
        )
        fields = getattr(record, "fields", None)
        if fields:
            pairs = " ".join(f"{key}={value}" for key, value in fields.items())
            line = f"{line} {pairs}"
        return line


def setup_logging(
    console_level: int = logging.INFO, file_level: int = logging.DEBUG
) -> None:
    """Configure the ``"etl"`` logger with console + rotating JSONL handlers.

    Call once at program start. Idempotent: if handlers are already attached
    (e.g. called again in the same process), it leaves them as they are.
    """
    logger = logging.getLogger("etl")
    if logger.handlers:
        return
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(ConsoleFormatter())
    logger.addHandler(console)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = TimedRotatingFileHandler(
        LOG_FILE, when="midnight", backupCount=LOG_BACKUP_DAYS, encoding="utf-8"
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(JsonLinesFormatter())
    logger.addHandler(file_handler)


def log_event(logger: logging.Logger, level: int, event: str, **fields) -> None:
    """Log a structured ``event`` with machine-readable ``fields``.

    ``event`` is a stable snake_case name (the grep/filter key); ``fields``
    carry the values (ids, counts, durations) rather than baking them into
    prose.
    """
    logger.log(level, event, extra={"fields": fields})
