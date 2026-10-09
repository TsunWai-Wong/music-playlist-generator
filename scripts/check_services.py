"""Local service health check: is this machine ready to run pop-can?

Run from the repository root (``pop_can`` is imported as a package, so use ``-m``)::

    uv run python -m scripts.check_services

Checks, in order: configuration, PostgreSQL, the pgvector extension, the
Elasticsearch cluster and index, the embedding model files and Phoenix. Phoenix
is optional (it only collects traces), so its absence is a warning. Every other
failed check is required and is printed with one suggested fix.

The command only reads: a read-only PostgreSQL session, Elasticsearch health,
existence and count calls, a file listing and one HTTP GET. It never prints a
credential or any song text.

Exit codes: 0 when no required check failed, 1 when at least one did.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import psycopg
from elasticsearch import ApiError, Elasticsearch, TransportError
from psycopg import Cursor
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, dict_row
from pydantic import ValidationError

from pop_can.config import Settings
from pop_can.db.database import Database
from pop_can.monitoring.logging import redact_text
from pop_can.search.embedder import DEFAULT_MODEL_PATH

EXIT_READY = 0
EXIT_NOT_READY = 1

DEFAULT_TIMEOUT = 5
MODEL_FILES = ("tokenizer.json", "model.onnx", "model.onnx_data")
PHOENIX_UNHEALTHY_STATUS = 500

CONFIGURATION = "Configuration"
POSTGRES = "PostgreSQL"
PGVECTOR = "pgvector"
ELASTICSEARCH = "Elasticsearch"
EMBEDDING_MODEL = "Embedding model"
PHOENIX = "Phoenix (optional)"

CONFIGURATION_FIX = (
    "correct the variables named above in .env (see .env.example) or config.toml"
)
DATABASE_URL_FIX = "correct DATABASE_URL in .env (see .env.example)"
POSTGRES_FIX = "docker compose up -d db"
PGVECTOR_FIX = "uv run python etl.py init"
ELASTICSEARCH_START_FIX = "docker compose up -d elasticsearch"
ELASTICSEARCH_URL_FIX = "correct ELASTICSEARCH_URL in .env (see .env.example)"
ELASTICSEARCH_LOGS_FIX = "docker compose logs --tail 50 elasticsearch"
INDEX_BUILD_FIX = (
    'uv run python -c "from pop_can.db.database import Database; '
    "from pop_can.search.text_search import TextSearch; "
    'TextSearch().build_index(Database())"'
)
MODEL_FIX = "uv run python -m scripts.download_embedding_model"
PHOENIX_FIX = (
    "optional, traces are skipped without it: "
    "docker run -d -p 6006:6006 arizephoenix/phoenix"
)


class Status(StrEnum):
    """Outcome of one check.

    ``FAIL`` is a required service that is not ready and makes the command exit
    non-zero. ``WARN`` is an optional or degraded service and does not. ``SKIP``
    means a prerequisite failed, so the check could not run.
    """

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check.

    Attributes:
        name: The dependency that was checked.
        status: How the check ended.
        detail: What was found, in one line.
        fix: The single suggested fix. Required for ``WARN`` and ``FAIL``,
            absent otherwise.
    """

    name: str
    status: Status
    detail: str
    fix: str | None = None

    def __post_init__(self) -> None:
        """Require a fix on every failed or degraded check.

        Raises:
            ValueError: If a ``WARN`` or ``FAIL`` has no fix, or any other
                status has one.
        """
        needs_fix = self.status in (Status.WARN, Status.FAIL)
        if needs_fix != (self.fix is not None):
            raise ValueError(
                f"{self.name}: a fix is given exactly when status warns or fails"
            )


def describe_error(exc: BaseException) -> str:
    """Summarise an exception on one line, with credentials masked.

    Args:
        exc: The exception to describe.

    Returns:
        The first line of its message, or its class name when it has none.
    """
    reason = exc.reason if isinstance(exc, URLError) else exc
    first_line = (str(reason).strip().splitlines() or [type(exc).__name__])[0]
    return redact_text(first_line)


def fetch_value(cur: Cursor[DictRow], query: str, column: str) -> str | None:
    """Run a query and return one column of its first row.

    Args:
        cur: An open cursor.
        query: A ``SELECT`` statement.
        column: The column to read.

    Returns:
        The value as text, or ``None`` when the query returned no row.
    """
    cur.execute(query)
    row = cur.fetchone()
    return None if row is None else str(row[column])


def check_postgres(database_url: str, connect_timeout: int) -> list[CheckResult]:
    """Check that PostgreSQL accepts a connection and has pgvector installed.

    Args:
        database_url: The connection URL, or an empty string to use the libpq
            ``PG*`` environment variables.
        connect_timeout: Seconds to wait for the server.

    Returns:
        A ``PostgreSQL`` result and a ``pgvector`` result, the latter skipped
        when the connection failed.
    """
    skipped = CheckResult(PGVECTOR, Status.SKIP, "needs a PostgreSQL connection")
    try:
        conninfo = make_conninfo(database_url, connect_timeout=connect_timeout)
    except psycopg.ProgrammingError:
        detail = "DATABASE_URL is not a valid connection string"
        return [CheckResult(POSTGRES, Status.FAIL, detail, DATABASE_URL_FIX), skipped]

    try:
        with Database(conninfo) as conn:
            conn.read_only = True
            with conn.cursor(row_factory=dict_row) as cur:
                version = fetch_value(
                    cur, "SELECT current_setting('server_version') AS v", "v"
                )
                vector = fetch_value(
                    cur,
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'",
                    "extversion",
                )
    except psycopg.Error as exc:
        detail = f"cannot connect: {describe_error(exc)}"
        return [CheckResult(POSTGRES, Status.FAIL, detail, POSTGRES_FIX), skipped]

    server = (version or "unknown").split()[0]
    connected = CheckResult(POSTGRES, Status.OK, f"connected, server {server}")
    if vector is None:
        missing = CheckResult(
            PGVECTOR, Status.FAIL, "extension 'vector' is not installed", PGVECTOR_FIX
        )
        return [connected, missing]
    return [connected, CheckResult(PGVECTOR, Status.OK, f"extension {vector}")]


def cluster_result(status: str) -> CheckResult:
    """Turn an Elasticsearch cluster status into a result.

    Args:
        status: ``green``, ``yellow`` or ``red``.

    Returns:
        ``OK`` for green, ``WARN`` for yellow, ``FAIL`` for anything else.
    """
    detail = f"cluster status {status}"
    if status == "green":
        return CheckResult(ELASTICSEARCH, Status.OK, detail)
    if status == "yellow":
        return CheckResult(ELASTICSEARCH, Status.WARN, detail, ELASTICSEARCH_LOGS_FIX)
    return CheckResult(ELASTICSEARCH, Status.FAIL, detail, ELASTICSEARCH_LOGS_FIX)


def check_elasticsearch(url: str, index: str, timeout: int) -> list[CheckResult]:
    """Check the Elasticsearch cluster and that the lyrics index holds documents.

    Args:
        url: The Elasticsearch base URL.
        index: The name of the lyrics index.
        timeout: Seconds to wait for each request. Requests are not retried.

    Returns:
        A cluster result and an index result, the latter skipped when the
        cluster could not be queried.
    """
    index_name = f"{ELASTICSEARCH} index '{index}'"
    skipped = CheckResult(index_name, Status.SKIP, "needs a reachable Elasticsearch")
    shown_url = redact_text(url)
    try:
        client = Elasticsearch(url, request_timeout=timeout, max_retries=0)
        cluster = cluster_result(str(client.cluster.health()["status"]))
        exists = bool(client.indices.exists(index=index))
        documents = int(client.count(index=index)["count"]) if exists else 0
    except (ApiError, ValueError) as exc:
        detail = f"request to {shown_url} failed: {describe_error(exc)}"
        failed = CheckResult(ELASTICSEARCH, Status.FAIL, detail, ELASTICSEARCH_URL_FIX)
        return [failed, skipped]
    except TransportError as exc:
        detail = f"cannot reach {shown_url}: {describe_error(exc)}"
        failed = CheckResult(
            ELASTICSEARCH, Status.FAIL, detail, ELASTICSEARCH_START_FIX
        )
        return [failed, skipped]

    if not exists:
        return [
            cluster,
            CheckResult(
                index_name, Status.FAIL, "index does not exist", INDEX_BUILD_FIX
            ),
        ]
    if documents == 0:
        return [
            cluster,
            CheckResult(
                index_name, Status.FAIL, "index holds 0 documents", INDEX_BUILD_FIX
            ),
        ]
    return [cluster, CheckResult(index_name, Status.OK, f"{documents:,} documents")]


def check_model_files(model_dir: Path) -> CheckResult:
    """Check that the embedding model files are downloaded and not empty.

    The model is not loaded: a health check should take seconds, and the weights
    are over a gigabyte. A truncated download shows up as an empty file.

    Args:
        model_dir: The directory the ``Embedder`` loads the model from.

    Returns:
        ``OK`` when every file is present, otherwise ``FAIL`` naming each file
        that is missing or empty.
    """
    shown_dir = os.path.relpath(model_dir)
    problems = []
    for name in MODEL_FILES:
        path = model_dir / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif path.stat().st_size == 0:
            problems.append(f"{name} is empty")
    if problems:
        detail = f"{', '.join(problems)} in {shown_dir}"
        return CheckResult(EMBEDDING_MODEL, Status.FAIL, detail, MODEL_FIX)
    return CheckResult(
        EMBEDDING_MODEL, Status.OK, f"{', '.join(MODEL_FILES)} in {shown_dir}"
    )


def check_phoenix(endpoint: str, timeout: int) -> CheckResult:
    """Check that Phoenix answers on the configured collector endpoint.

    Any HTTP answer below 500 counts as reachable, so the check does not depend
    on which page Phoenix serves at the root.

    Args:
        endpoint: The Phoenix collector URL.
        timeout: Seconds to wait for an answer.

    Returns:
        ``OK`` when Phoenix answers, otherwise ``WARN``: it is optional.
    """
    shown_endpoint = redact_text(endpoint)
    try:
        with urlopen(endpoint, timeout=timeout) as response:
            status = int(response.status)
    except HTTPError as exc:
        status = exc.code
    except (OSError, ValueError) as exc:
        detail = f"cannot reach {shown_endpoint}: {describe_error(exc)}"
        return CheckResult(PHOENIX, Status.WARN, detail, PHOENIX_FIX)
    detail = f"{shown_endpoint} answered HTTP {status}"
    if status >= PHOENIX_UNHEALTHY_STATUS:
        return CheckResult(PHOENIX, Status.WARN, detail, PHOENIX_FIX)
    return CheckResult(PHOENIX, Status.OK, detail)


def run_checks(settings: Settings, model_dir: Path, timeout: int) -> list[CheckResult]:
    """Run every check against the configured services.

    Args:
        settings: The application settings naming each service.
        model_dir: The directory holding the embedding model files.
        timeout: Seconds to wait for each network call.

    Returns:
        The results in report order.
    """
    database_url = (
        ""
        if settings.database_url is None
        else settings.database_url.get_secret_value()
    )
    return [
        *check_postgres(database_url, timeout),
        *check_elasticsearch(
            settings.elasticsearch_url, settings.elasticsearch_index, timeout
        ),
        check_model_files(model_dir),
        check_phoenix(settings.phoenix_collector_endpoint, timeout),
    ]


def describe_settings_error(exc: ValidationError) -> str:
    """Name the invalid settings without echoing their values.

    Args:
        exc: The validation error raised while building ``Settings``.

    Returns:
        One entry per problem, each naming the environment variable.
    """
    problems = []
    for error in exc.errors(include_input=False, include_url=False):
        name = ".".join(str(part) for part in error["loc"]).upper()
        message = error["msg"].removeprefix("Value error, ")
        problems.append(f"{name}: {message}" if name else message)
    return "; ".join(problems)


def render_report(results: Sequence[CheckResult]) -> str:
    """Format the results as a plain-text report.

    Args:
        results: The checks in report order.

    Returns:
        One line per check, a ``fix:`` line under each warning or failure, and
        a closing verdict, without a trailing newline.
    """
    labels = {
        Status.OK: "[ OK ]",
        Status.WARN: "[WARN]",
        Status.FAIL: "[FAIL]",
        Status.SKIP: "[SKIP]",
    }
    width = max(len(result.name) for result in results)
    lines = ["Service health (read-only)", ""]
    for result in results:
        lines.append(f"{labels[result.status]} {result.name:<{width}}  {result.detail}")
        if result.fix is not None:
            lines.append(f"       fix: {result.fix}")

    failed = [result.name for result in results if result.status is Status.FAIL]
    warnings = sum(result.status is Status.WARN for result in results)
    lines.append("")
    if failed:
        lines.append(f"Not ready: required checks failed: {', '.join(failed)}")
    else:
        verdict = "Ready: every required check passed."
        lines.append(f"{verdict} Warnings: {warnings}." if warnings else verdict)
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Check that the services pop-can needs are ready."
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="seconds to wait for each service (default: %(default)s)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="directory holding the embedding model files (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    """Print the service health report.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.
        settings: The settings to check against; ``None`` loads them from the
            environment, ``.env`` and ``config.toml``.

    Returns:
        The process exit code: 0 when no required check failed, 1 otherwise.
    """
    args = parse_args(argv)
    try:
        loaded = Settings() if settings is None else settings
    except ValidationError as exc:
        results = [
            CheckResult(
                CONFIGURATION,
                Status.FAIL,
                describe_settings_error(exc),
                CONFIGURATION_FIX,
            )
        ]
    else:
        results = run_checks(loaded, args.model_dir, args.timeout)
    print(render_report(results))
    failed = any(result.status is Status.FAIL for result in results)
    return EXIT_NOT_READY if failed else EXIT_READY


if __name__ == "__main__":
    sys.exit(main())
