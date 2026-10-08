"""Tests for the shared structured logging.

Every test configures a private logger namespace (or, for the ETL wrapper, the
``"etl"`` logger) writing into ``tmp_path``, and a fixture detaches the handlers
afterwards. Nothing here writes to the repository's real ``logs/`` directory.
"""

import asyncio
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from pop_can.etl import etl_logging
from pop_can.monitoring import (
    bind_request_id,
    get_request_id,
    log_event,
    new_request_id,
    setup_logging,
)

TEST_LOGGER_NAME = "pl005_logging_test"

GEMINI_API_KEY = "AIzaSyFakeKey0123456789abcdefghijklmnop"
DATABASE_PASSWORD = "s3cret-pw"
LYRICS_FIRST_LINE = "第0行歌詞內容"
LYRICS = " ".join(f"第{index}行歌詞內容" for index in range(200))


def detach_handlers(logger: logging.Logger) -> None:
    """Close and remove every handler and restore the logger's defaults.

    Args:
        logger: The logger a test configured.
    """
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


@pytest.fixture
def app_logger() -> Iterator[logging.Logger]:
    """Yield the private test logger and detach its handlers afterwards."""
    logger = logging.getLogger(TEST_LOGGER_NAME)
    yield logger
    detach_handlers(logger)


@pytest.fixture
def etl_logger() -> Iterator[logging.Logger]:
    """Yield the real ``"etl"`` logger and detach its handlers afterwards."""
    logger = logging.getLogger(etl_logging.ETL_LOGGER_NAME)
    yield logger
    detach_handlers(logger)


def read_lines(log_file: Path) -> list[dict[str, object]]:
    """Parse a JSON-Lines log file.

    Args:
        log_file: The file written by the JSONL handler.

    Returns:
        One dictionary per line.
    """
    text = log_file.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_structured_line_carries_event_level_and_request_id(
    tmp_path: Path, app_logger: logging.Logger
) -> None:
    """One captured line holds the event name, level and bound request ID."""
    log_file = tmp_path / "app.log"
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))

    with bind_request_id("req-123"):
        log_event(app_logger, logging.WARNING, "candidates_retrieved", count=3)

    (line,) = read_lines(log_file)
    assert line["event"] == "candidates_retrieved"
    assert line["level"] == "WARNING"
    assert line["request_id"] == "req-123"
    assert line["count"] == 3
    assert line["logger"] == TEST_LOGGER_NAME
    assert "ts" in line


def test_console_line_shows_the_request_id(
    tmp_path: Path, app_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    """The human-readable console line leads its pairs with the request ID."""
    setup_logging(log_file=tmp_path / "app.log", logger_names=(TEST_LOGGER_NAME,))

    with bind_request_id("req-123"):
        log_event(app_logger, logging.INFO, "candidates_retrieved", count=3)

    console = capsys.readouterr().err
    assert "INFO" in console
    assert "candidates_retrieved request_id=req-123 count=3" in console


def test_line_omits_lyrics_and_credentials(
    tmp_path: Path, app_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither the file nor the console ever shows lyrics, keys or passwords."""
    log_file = tmp_path / "app.log"
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))
    database_url = f"postgresql://user:{DATABASE_PASSWORD}@db.internal/cantopop"

    with bind_request_id("req-123"):
        log_event(
            app_logger,
            logging.ERROR,
            "provider_failed",
            api_key=GEMINI_API_KEY,
            lyrics=LYRICS,
            database_url=database_url,
            error=f"401 Unauthorized for https://api.example/v1?key={GEMINI_API_KEY}",
            headers={"Authorization": f"Bearer {GEMINI_API_KEY}"},
        )
        try:
            raise RuntimeError(f"cannot connect to {database_url}")
        except RuntimeError:
            app_logger.exception("database_failed")

    written = log_file.read_text(encoding="utf-8")
    console = capsys.readouterr().err
    for output in (written, console):
        assert GEMINI_API_KEY not in output
        assert DATABASE_PASSWORD not in output
        assert LYRICS_FIRST_LINE not in output

    provider_failed, database_failed = read_lines(log_file)
    assert provider_failed["api_key"] == "[redacted]"
    assert provider_failed["lyrics"] == "[redacted]"
    assert provider_failed["database_url"] == "[redacted]"
    assert provider_failed["headers"] == {"Authorization": "[redacted]"}
    assert str(provider_failed["error"]).endswith("?key=[redacted]")
    assert "RuntimeError" in str(database_failed["exception"])
    assert "postgresql://[redacted]@db.internal" in str(database_failed["exception"])


def test_usage_counts_named_tokens_are_not_redacted(
    tmp_path: Path, app_logger: logging.Logger
) -> None:
    """Redaction targets credentials, not model usage counts."""
    log_file = tmp_path / "app.log"
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))

    log_event(app_logger, logging.INFO, "model_call", input_tokens=120, max_tokens=900)

    (line,) = read_lines(log_file)
    assert line["input_tokens"] == 120
    assert line["max_tokens"] == 900


def test_long_strings_are_truncated(tmp_path: Path, app_logger: logging.Logger) -> None:
    """A lyric dumped under an innocent field name is cut to the length cap."""
    log_file = tmp_path / "app.log"
    setup_logging(
        log_file=log_file, logger_names=(TEST_LOGGER_NAME,), max_field_chars=100
    )

    log_event(app_logger, logging.INFO, "passage_loaded", snippet=LYRICS)

    (line,) = read_lines(log_file)
    snippet = str(line["snippet"])
    assert snippet.startswith(LYRICS[:100])
    assert LYRICS[:101] not in snippet
    assert "truncated" in snippet


def test_request_id_is_omitted_when_none_is_bound(
    tmp_path: Path, app_logger: logging.Logger
) -> None:
    """Lines logged outside a bound request keep the existing line shape."""
    log_file = tmp_path / "app.log"
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))

    log_event(app_logger, logging.INFO, "startup")

    (line,) = read_lines(log_file)
    assert "request_id" not in line


def test_child_loggers_inherit_the_bound_request_id(
    tmp_path: Path, app_logger: logging.Logger
) -> None:
    """A module logging under the namespace is traced without extra effort."""
    log_file = tmp_path / "app.log"
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))
    child = logging.getLogger(f"{TEST_LOGGER_NAME}.search")

    with bind_request_id("req-123"):
        child.warning("plain %s message", "formatted")

    (line,) = read_lines(log_file)
    assert line["event"] == "plain formatted message"
    assert line["logger"] == f"{TEST_LOGGER_NAME}.search"
    assert line["request_id"] == "req-123"


def test_setup_logging_is_idempotent(
    tmp_path: Path, app_logger: logging.Logger
) -> None:
    """Calling setup twice does not duplicate handlers or lines."""
    log_file = tmp_path / "app.log"
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))
    setup_logging(log_file=log_file, logger_names=(TEST_LOGGER_NAME,))

    log_event(app_logger, logging.INFO, "startup")

    assert len(app_logger.handlers) == 2
    assert len(read_lines(log_file)) == 1


def test_bind_request_id_nests_and_restores() -> None:
    """Leaving a block restores the ID that was bound before it."""
    assert get_request_id() is None
    with bind_request_id("outer"):
        with bind_request_id("inner"):
            assert get_request_id() == "inner"
        assert get_request_id() == "outer"
    assert get_request_id() is None


def test_bind_request_id_generates_an_id_when_none_is_given() -> None:
    """Omitting the ID binds and yields a fresh one."""
    with bind_request_id() as generated:
        assert get_request_id() == generated
    assert len(generated) == len(new_request_id())
    assert generated != new_request_id()


def test_concurrent_tasks_keep_their_own_request_id() -> None:
    """Two requests running side by side never see each other's ID."""

    async def work(request_id: str) -> str | None:
        with bind_request_id(request_id):
            await asyncio.sleep(0)
            return get_request_id()

    async def run_both() -> list[str | None]:
        return list(await asyncio.gather(work("a"), work("b")))

    assert asyncio.run(run_both()) == ["a", "b"]


def test_etl_setup_writes_the_existing_etl_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, etl_logger: logging.Logger
) -> None:
    """The ETL wrapper keeps its logger, file and call sites working."""
    log_file = tmp_path / "etl.log"
    monkeypatch.setattr(etl_logging, "LOG_FILE", log_file)
    etl_logging.setup_logging()

    assert etl_logging.log_event is log_event
    stage_logger = logging.getLogger("etl.fetch")
    etl_logging.log_event(
        stage_logger, logging.INFO, "run_started", stage="fetch", batch_id=7
    )
    with bind_request_id("run-1"):
        etl_logging.log_event(stage_logger, logging.INFO, "run_completed", count=0)

    started, completed = read_lines(log_file)
    assert started["event"] == "run_started"
    assert started["logger"] == "etl.fetch"
    assert started["stage"] == "fetch"
    assert started["batch_id"] == 7
    assert "request_id" not in started
    assert completed["request_id"] == "run-1"
