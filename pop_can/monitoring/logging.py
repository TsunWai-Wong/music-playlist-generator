"""Shared structured logging for the API, the playlist workflow and CLI tools.

:func:`setup_logging` (called once at startup) attaches two handlers to the
application's logger namespaces: a human-readable console stream and a
JSON-Lines file, rotated nightly with 30 days kept. Modules log through
:func:`log_event`, which attaches structured fields that become JSON keys in
the file log and ``key=value`` pairs on the console.

One playlist request is traced by binding its ID with :func:`bind_request_id`.
Every record emitted while the ID is bound, from any module, carries it as
``request_id``. Callers do not pass it around. In the API the job ID is the
request ID; bind it inside the function that runs the job, because middleware
context does not reliably outlive the HTTP request.

Lyrics and credentials never reach a log line. Fields with sensitive names are
replaced, credentials embedded in text are masked, and long strings are
truncated (see :func:`sanitize_fields`).
"""

import json
import logging
import re
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

# Log directory at the repo root, independent of the working directory.
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
DEFAULT_LOG_FILE = LOG_DIR / "app.log"
LOG_BACKUP_DAYS = 30
DEFAULT_LOGGER_NAMES = ("pop_can", "etl", "model_gateway")
DEFAULT_MAX_FIELD_CHARS = 500
REDACTED = "[redacted]"

# Field names that must never carry a value. ``tokens`` (a usage count) is
# deliberately not matched; ``token`` and ``*_token`` (a credential) are.
SENSITIVE_KEY = re.compile(
    r"lyric|api[_-]?key|secret|passw(?:or)?d|credential|authorization|database_url"
    r"|(?:^|[_-])token$",
    re.IGNORECASE,
)
URL_CREDENTIALS = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^\s/@]+@")
SECRET_ASSIGNMENT = re.compile(
    r"\b(?P<name>api[_-]?key|key|token|access_token|password|secret)="
    r"[^&\s'\"]+",
    re.IGNORECASE,
)

_REQUEST_ID: ContextVar[str | None] = ContextVar("request_id", default=None)


def new_request_id() -> str:
    """Generate a fresh, unguessable request ID.

    Returns:
        A 32-character lowercase hex string.
    """
    return uuid.uuid4().hex


def get_request_id() -> str | None:
    """Return the request ID bound in the current context, if any.

    Returns:
        The bound request ID, or ``None`` outside :func:`bind_request_id`.
    """
    return _REQUEST_ID.get()


@contextmanager
def bind_request_id(request_id: str | None = None) -> Iterator[str]:
    """Bind a request ID to every log record emitted inside the ``with`` block.

    The binding follows the current thread or asyncio task, so concurrent
    requests never see each other's IDs. Nested blocks restore the outer ID on
    exit. Enter and leave the block in the same task.

    Args:
        request_id: The ID to bind, usually a job ID. A new one is generated
            when omitted.

    Yields:
        The bound request ID.
    """
    bound = request_id or new_request_id()
    token = _REQUEST_ID.set(bound)
    try:
        yield bound
    finally:
        _REQUEST_ID.reset(token)


def redact_text(text: str) -> str:
    """Mask credentials that appear inside free text.

    Handles ``scheme://user:password@host`` URLs and ``key=value`` pairs for
    credential-like names, as found in query strings.

    Args:
        text: Text that may contain credentials, such as an error message.

    Returns:
        The text with each credential replaced by ``[redacted]``.
    """
    text = URL_CREDENTIALS.sub(rf"\g<scheme>{REDACTED}@", text)
    return SECRET_ASSIGNMENT.sub(rf"\g<name>={REDACTED}", text)


def clip_text(text: str, max_chars: int) -> str:
    """Truncate ``text`` to ``max_chars`` characters, marking the cut.

    Args:
        text: The text to limit.
        max_chars: The most characters to keep.

    Returns:
        ``text`` unchanged when it fits, otherwise its prefix plus a marker
        giving the number of dropped characters.
    """
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...[truncated {len(text) - max_chars} chars]"


def _sanitize(key: str, value: object, max_chars: int) -> object:
    """Return a log-safe copy of one field value; see :func:`sanitize_fields`."""
    if SENSITIVE_KEY.search(key):
        return REDACTED
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, Mapping):
        return {str(k): _sanitize(str(k), v, max_chars) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_sanitize(key, item, max_chars) for item in value]
    return clip_text(redact_text(str(value)), max_chars)


def sanitize_fields(
    fields: Mapping[str, object], max_chars: int = DEFAULT_MAX_FIELD_CHARS
) -> dict[str, object]:
    """Make structured fields safe to write to a log.

    A field whose name suggests lyrics or a credential is replaced outright.
    Every other string, including those nested in lists and mappings, has
    embedded credentials masked and is truncated, so full lyrics cannot be
    logged under an innocent field name. Numbers, booleans and ``None`` pass
    through; any other object is logged as its ``str()``.

    Args:
        fields: The fields passed to :func:`log_event`.
        max_chars: The longest string value to keep.

    Returns:
        A new dictionary; ``fields`` is not modified.
    """
    return {key: _sanitize(key, value, max_chars) for key, value in fields.items()}


class RequestIdFilter(logging.Filter):
    """Stamp each record with the request ID bound when it was emitted.

    Attach it to handlers, not loggers: a logger's filters are skipped for
    records propagated from its child loggers, a handler's never are.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Set ``record.request_id`` from the current context.

        Args:
            record: The record being emitted.

        Returns:
            Always ``True``; the filter annotates and never drops records.
        """
        record.request_id = get_request_id()
        return True


class SanitizingFormatter(logging.Formatter):
    """Base formatter that reads a record's event, request ID and safe fields."""

    def __init__(self, max_field_chars: int = DEFAULT_MAX_FIELD_CHARS) -> None:
        """Create the formatter.

        Args:
            max_field_chars: The longest string value written for any field.
        """
        super().__init__()
        self.max_field_chars = max_field_chars

    def event_of(self, record: logging.LogRecord) -> str:
        """Return the record's event name or message with credentials masked."""
        return clip_text(redact_text(record.getMessage()), self.max_field_chars)

    def request_id_of(self, record: logging.LogRecord) -> str | None:
        """Return the request ID stamped by :class:`RequestIdFilter`, if any."""
        request_id: str | None = getattr(record, "request_id", None)
        return request_id

    def fields_of(self, record: logging.LogRecord) -> dict[str, object]:
        """Return the record's structured fields, sanitized."""
        fields: Mapping[str, object] = getattr(record, "fields", None) or {}
        return sanitize_fields(fields, self.max_field_chars)


class JsonLinesFormatter(SanitizingFormatter):
    """Render each record as one JSON object per line (JSON Lines)."""

    def format(self, record: logging.LogRecord) -> str:
        """Render ``record`` as a JSON object.

        Args:
            record: The record to render.

        Returns:
            One line holding ``ts``, ``level``, ``logger``, ``event``,
            ``request_id`` (only when one is bound), the sanitized fields and,
            for a logged exception, a redacted ``exception`` traceback.
        """
        line: dict[str, object] = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "event": self.event_of(record),
        }
        request_id = self.request_id_of(record)
        if request_id is not None:
            line["request_id"] = request_id
        line.update(self.fields_of(record))
        if record.exc_info:
            line["exception"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(line, ensure_ascii=False, default=str)


class ConsoleFormatter(SanitizingFormatter):
    """Render a compact human-readable line: time, level, event, key=value."""

    def format(self, record: logging.LogRecord) -> str:
        """Render ``record`` as a single console line.

        Args:
            record: The record to render.

        Returns:
            ``HH:MM:SS LEVEL event`` followed by ``key=value`` pairs, the
            request ID first when one is bound.
        """
        line = (
            f"{self.formatTime(record, datefmt='%H:%M:%S')} "
            f"{record.levelname:<7} {self.event_of(record)}"
        )
        fields: dict[str, object] = {}
        request_id = self.request_id_of(record)
        if request_id is not None:
            fields["request_id"] = request_id
        fields.update(self.fields_of(record))
        if fields:
            pairs = " ".join(f"{key}={value}" for key, value in fields.items())
            line = f"{line} {pairs}"
        return line


def _is_configured(logger: logging.Logger) -> bool:
    """Report whether :func:`setup_logging` already attached handlers here."""
    return any(
        isinstance(log_filter, RequestIdFilter)
        for handler in logger.handlers
        for log_filter in handler.filters
    )


def setup_logging(
    *,
    log_file: Path | None = None,
    logger_names: Sequence[str] = DEFAULT_LOGGER_NAMES,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
) -> None:
    """Configure console and rotating JSONL logging for the application.

    Call once at program start, from the API or from a command-line tool.
    Handlers go on the named loggers, not the root logger, so third-party
    libraries do not flood the files. Idempotent per logger: a logger that
    already has these handlers is left as it is.

    Args:
        log_file: JSONL file to write; defaults to ``logs/app.log``.
        logger_names: Logger namespaces to configure. Their child loggers
            (``etl.fetch`` under ``etl``) are covered too.
        console_level: Minimum level written to the console.
        file_level: Minimum level written to the file.
        max_field_chars: The longest string value written for any field.
    """
    pending = [
        logging.getLogger(name)
        for name in logger_names
        if not _is_configured(logging.getLogger(name))
    ]
    if not pending:
        return

    target = DEFAULT_LOG_FILE if log_file is None else log_file
    target.parent.mkdir(parents=True, exist_ok=True)

    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(ConsoleFormatter(max_field_chars))
    file_handler = TimedRotatingFileHandler(
        target, when="midnight", backupCount=LOG_BACKUP_DAYS, encoding="utf-8"
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(JsonLinesFormatter(max_field_chars))

    for handler in (console, file_handler):
        handler.addFilter(RequestIdFilter())
    for logger in pending:
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.addHandler(console)
        logger.addHandler(file_handler)


def log_event(logger: logging.Logger, level: int, event: str, **fields: object) -> None:
    """Log a structured ``event`` with machine-readable ``fields``.

    ``event`` is a stable snake_case name (the grep/filter key); ``fields``
    carry the values (ids, counts, durations) rather than baking them into
    prose. The bound request ID is added automatically.

    Args:
        logger: The logger to write to.
        level: The record's level, such as ``logging.INFO``.
        event: The event name.
        **fields: Structured values to record alongside the event.
    """
    logger.log(level, event, extra={"fields": fields})
