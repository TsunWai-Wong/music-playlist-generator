"""Tests for the local service health command.

PostgreSQL, Elasticsearch and Phoenix are replaced by fakes and the embedding
model is a temporary directory, so no service, Docker or network is needed.
Settings are always built without the repository's real, git-ignored ``.env``.
"""

import re
import shutil
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path
from types import TracebackType
from urllib.error import HTTPError, URLError

import psycopg
import pytest
from elastic_transport import ApiResponseMeta, HttpHeaders, NodeConfig
from elastic_transport import ConnectionError as ElasticsearchConnectionError
from elasticsearch import AuthenticationException

from pop_can.config import Settings
from scripts import check_services

DATABASE_PASSWORD = "s3cret-pw"
DATABASE_URL = f"postgresql://sunny:{DATABASE_PASSWORD}@db.internal:5432/cantopop"
ELASTICSEARCH_URL = f"http://elastic:{DATABASE_PASSWORD}@es.internal:9200"
DOCUMENTS = 3549
MARKERS = ("[ OK ]", "[WARN]", "[FAIL]", "[SKIP]")


@dataclass
class PostgresState:
    """What the fake database does and what it was asked.

    Attributes:
        connect_error: Raised when the connection is opened, if set.
        vector_version: The installed pgvector version, or ``None`` if absent.
        statements: Every statement executed.
        read_only_at_execute: ``read_only`` as seen by each statement.
        conninfos: The connection string each ``Database`` was built with.
    """

    connect_error: Exception | None = None
    vector_version: str | None = "0.8.1"
    statements: list[str] = field(default_factory=list)
    read_only_at_execute: list[bool] = field(default_factory=list)
    conninfos: list[str] = field(default_factory=list)


class FakeCursor:
    """Cursor that records statements and answers them from the state."""

    def __init__(self, state: PostgresState, connection: FakeConnection) -> None:
        self.state = state
        self.connection = connection
        self.row: dict[str, str] | None = None

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: str) -> None:
        """Record ``query`` and prepare its canned row.

        Raises:
            AssertionError: If the statement is not one the command should run.
        """
        self.state.statements.append(query)
        self.state.read_only_at_execute.append(self.connection.read_only)
        if "server_version" in query:
            self.row = {"v": "18.4 (Debian 18.4-1.pgdg13+1)"}
        elif "pg_extension" in query:
            version = self.state.vector_version
            self.row = None if version is None else {"extversion": version}
        else:
            raise AssertionError(f"unexpected statement: {query}")

    def fetchone(self) -> dict[str, str] | None:
        """Return the prepared row, if any."""
        return self.row


class FakeConnection:
    """Connection whose ``read_only`` flag is visible to recorded statements."""

    def __init__(self, state: PostgresState) -> None:
        self.state = state
        self.read_only = False

    def cursor(self, row_factory: object = None) -> FakeCursor:
        """Open a fake cursor; rows are always dictionaries."""
        return FakeCursor(self.state, self)


class FakeDatabase:
    """Stand-in for ``pop_can.db.database.Database``."""

    def __init__(self, conninfo: str, state: PostgresState) -> None:
        self.state = state
        state.conninfos.append(conninfo)

    def __enter__(self) -> FakeConnection:
        if self.state.connect_error is not None:
            raise self.state.connect_error
        return FakeConnection(self.state)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


@dataclass
class ElasticsearchState:
    """What the fake Elasticsearch reports.

    Attributes:
        cluster_status: ``green``, ``yellow`` or ``red``.
        index_exists: Whether the lyrics index exists.
        documents: How many documents the index holds.
        error: Raised by every call, if set.
        clients: The URL and keyword arguments of each client built.
    """

    cluster_status: str = "green"
    index_exists: bool = True
    documents: int = DOCUMENTS
    error: Exception | None = None
    clients: list[tuple[str, dict[str, object]]] = field(default_factory=list)

    def raise_if_broken(self) -> None:
        """Raise the configured error, if any."""
        if self.error is not None:
            raise self.error


class FakeCluster:
    """The ``cluster`` namespace of the Elasticsearch client."""

    def __init__(self, state: ElasticsearchState) -> None:
        self.state = state

    def health(self) -> dict[str, str]:
        """Return the cluster status."""
        self.state.raise_if_broken()
        return {"status": self.state.cluster_status}


class FakeIndices:
    """The ``indices`` namespace of the Elasticsearch client."""

    def __init__(self, state: ElasticsearchState) -> None:
        self.state = state

    def exists(self, index: str) -> bool:
        """Report whether the index exists."""
        self.state.raise_if_broken()
        return self.state.index_exists


class FakeElasticsearch:
    """Stand-in for ``elasticsearch.Elasticsearch``."""

    def __init__(
        self, state: ElasticsearchState, url: str, options: dict[str, object]
    ) -> None:
        state.clients.append((url, options))
        self.state = state
        self.cluster = FakeCluster(state)
        self.indices = FakeIndices(state)

    def count(self, index: str) -> dict[str, int]:
        """Return the document count."""
        self.state.raise_if_broken()
        return {"count": self.state.documents}


@dataclass
class PhoenixState:
    """How the fake Phoenix answers.

    Attributes:
        status: The HTTP status it answers with.
        error: Raised instead of answering, if set.
        timeouts: The timeout of each request made.
    """

    status: int = 200
    error: Exception | None = None
    timeouts: list[float] = field(default_factory=list)


class FakeResponse:
    """The part of an HTTP response the command reads."""

    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


@dataclass
class Services:
    """The fakes installed for one test, and the model directory.

    Attributes:
        postgres: The fake database's state.
        elasticsearch: The fake Elasticsearch's state.
        phoenix: The fake Phoenix's state.
        model_dir: A directory holding every model file.
    """

    postgres: PostgresState
    elasticsearch: ElasticsearchState
    phoenix: PhoenixState
    model_dir: Path


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so each test sees only what it sets."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Services:
    """Install fakes for every service; the defaults describe a healthy machine."""
    postgres = PostgresState()
    elasticsearch = ElasticsearchState()
    phoenix = PhoenixState()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in check_services.MODEL_FILES:
        (model_dir / name).write_bytes(b"weights")

    def fake_urlopen(url: str, timeout: float) -> FakeResponse:
        phoenix.timeouts.append(timeout)
        if phoenix.error is not None:
            raise phoenix.error
        if phoenix.status >= 400:
            raise HTTPError(url, phoenix.status, "error", Message(), None)
        return FakeResponse(phoenix.status)

    monkeypatch.setattr(
        check_services, "Database", lambda conninfo: FakeDatabase(conninfo, postgres)
    )
    monkeypatch.setattr(
        check_services,
        "Elasticsearch",
        lambda url, **options: FakeElasticsearch(elasticsearch, url, options),
    )
    monkeypatch.setattr(check_services, "urlopen", fake_urlopen)
    return Services(postgres, elasticsearch, phoenix, model_dir)


def run(
    services: Services,
    capsys: pytest.CaptureFixture[str],
    settings: Settings | None = None,
    extra_args: tuple[str, ...] = (),
) -> tuple[int, str]:
    """Run the command against the installed fakes.

    Args:
        services: The fakes installed for this test.
        capsys: Fixture used to read what the command printed.
        settings: Settings to check against; defaults to ``Settings`` with no
            ``.env`` file.
        extra_args: Command-line arguments in addition to ``--model-dir``.

    Returns:
        The exit code and the printed report.
    """
    argv = ["--model-dir", str(services.model_dir), *extra_args]
    code = check_services.main(
        argv, settings=Settings(_env_file=None) if settings is None else settings
    )
    return code, capsys.readouterr().out


def unreachable_postgres() -> psycopg.OperationalError:
    """Build the error psycopg raises when the server cannot be reached."""
    return psycopg.OperationalError(
        f"connection failed: could not reach {DATABASE_URL}\nsecond line"
    )


def authentication_error() -> AuthenticationException:
    """Build the error Elasticsearch raises when credentials are rejected."""
    meta = ApiResponseMeta(
        status=401,
        http_version="1.1",
        headers=HttpHeaders(),
        duration=0.0,
        node=NodeConfig("http", "es.internal", 9200),
    )
    return AuthenticationException("security_exception", meta, {"error": "no"})


def test_healthy_machine_exits_zero_and_reports_ready(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """With every service up, nothing fails or warns and the verdict is ready."""
    code, report = run(services, capsys)

    assert code == check_services.EXIT_READY
    assert "[FAIL]" not in report
    assert "[WARN]" not in report
    assert re.search(r"\[ OK \] PostgreSQL\s+connected, server 18\.4$", report, re.M)
    assert re.search(r"\[ OK \] pgvector\s+extension 0\.8\.1", report)
    assert re.search(
        rf"\[ OK \] Elasticsearch index 'lyrics'\s+{DOCUMENTS:,} documents", report
    )
    assert re.search(r"\[ OK \] Embedding model\s+tokenizer\.json", report)
    assert re.search(r"\[ OK \] Phoenix \(optional\)\s+http://localhost:6006", report)
    assert report.splitlines()[-1] == "Ready: every required check passed."


def test_unreachable_postgres_is_named_with_one_fix_and_no_password(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dead database fails the run, skips pgvector and does not leak the URL."""
    services.postgres.connect_error = unreachable_postgres()

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(r"\[FAIL\] PostgreSQL\s+cannot connect: connection failed", report)
    assert "fix: docker compose up -d db" in report
    assert re.search(r"\[SKIP\] pgvector", report)
    assert "second line" not in report
    assert DATABASE_PASSWORD not in report
    assert "Not ready: required checks failed: PostgreSQL" in report


def test_invalid_database_url_is_named_without_echoing_it(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed DATABASE_URL is reported by name and never printed."""
    settings = Settings(_env_file=None, database_url=DATABASE_PASSWORD)

    code, report = run(services, capsys, settings)

    assert code == check_services.EXIT_NOT_READY
    assert "DATABASE_URL is not a valid connection string" in report
    assert "fix: correct DATABASE_URL" in report
    assert DATABASE_PASSWORD not in report
    assert services.postgres.conninfos == []


def test_missing_pgvector_fails_with_the_init_fix(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A database without the vector extension fails and says how to add it."""
    services.postgres.vector_version = None

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(r"\[FAIL\] pgvector\s+extension 'vector' is not installed", report)
    assert "fix: uv run python etl.py init" in report
    assert re.search(r"\[ OK \] PostgreSQL", report)


def test_postgres_session_is_read_only_and_runs_only_selects(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """The database cannot be changed: read-only is on first, only SELECTs run."""
    run(services, capsys)

    assert services.postgres.statements
    assert all(services.postgres.read_only_at_execute)
    assert all(s.startswith("SELECT") for s in services.postgres.statements)


def test_timeout_reaches_every_network_call(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dead host fails after the timeout instead of hanging."""
    run(services, capsys, extra_args=("--timeout", "3"))

    assert "connect_timeout=3" in services.postgres.conninfos[0]
    [(_, options)] = services.elasticsearch.clients
    assert options == {"request_timeout": 3, "max_retries": 0}
    assert services.phoenix.timeouts == [3]


def test_unreachable_elasticsearch_fails_and_skips_the_index(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the cluster cannot be reached the index is skipped, not blamed."""
    services.elasticsearch.error = ElasticsearchConnectionError("Connection error")

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(
        r"\[FAIL\] Elasticsearch\s+cannot reach http://localhost:9200", report
    )
    assert "fix: docker compose up -d elasticsearch" in report
    assert re.search(r"\[SKIP\] Elasticsearch index 'lyrics'", report)


def test_rejected_elasticsearch_credentials_fail_without_leaking_them(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """An authentication error names ELASTICSEARCH_URL and masks the password."""
    services.elasticsearch.error = authentication_error()
    settings = Settings(_env_file=None, elasticsearch_url=ELASTICSEARCH_URL)

    code, report = run(services, capsys, settings)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(
        r"\[FAIL\] Elasticsearch\s+request to http://\[redacted\]@", report
    )
    assert "fix: correct ELASTICSEARCH_URL" in report
    assert DATABASE_PASSWORD not in report


def test_malformed_elasticsearch_url_fails_instead_of_crashing(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A URL the client refuses to parse is a failed check, not a traceback."""
    services.elasticsearch.error = ValueError("URL must include a 'scheme'")

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert "fix: correct ELASTICSEARCH_URL" in report


def test_red_cluster_fails(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A red cluster is a required failure that points at the logs."""
    services.elasticsearch.cluster_status = "red"

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(r"\[FAIL\] Elasticsearch\s+cluster status red", report)
    assert "fix: docker compose logs --tail 50 elasticsearch" in report


def test_yellow_cluster_only_warns(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A yellow cluster is reported but does not make the run fail."""
    services.elasticsearch.cluster_status = "yellow"

    code, report = run(services, capsys)

    assert code == check_services.EXIT_READY
    assert re.search(r"\[WARN\] Elasticsearch\s+cluster status yellow", report)
    assert "Ready: every required check passed. Warnings: 1." in report


@pytest.mark.parametrize(
    ("index_exists", "documents", "problem"),
    [(False, 0, "index does not exist"), (True, 0, "index holds 0 documents")],
)
def test_missing_or_empty_index_fails_with_the_build_fix(
    services: Services,
    capsys: pytest.CaptureFixture[str],
    index_exists: bool,
    documents: int,
    problem: str,
) -> None:
    """An index that cannot serve a search fails and says how to build it."""
    services.elasticsearch.index_exists = index_exists
    services.elasticsearch.documents = documents

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(rf"\[FAIL\] Elasticsearch index 'lyrics'\s+{problem}", report)
    assert "TextSearch().build_index(Database())" in report
    assert re.search(r"\[ OK \] Elasticsearch\s+cluster status green", report)


def test_index_name_comes_from_settings(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """The index that is checked is the configured one."""
    settings = Settings(_env_file=None, elasticsearch_index="songs_v2")

    _, report = run(services, capsys, settings)

    assert "Elasticsearch index 'songs_v2'" in report


def test_missing_model_file_is_named(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report names the file that is not there and how to download it."""
    (services.model_dir / "model.onnx_data").unlink()

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert re.search(r"\[FAIL\] Embedding model\s+model\.onnx_data is missing", report)
    assert "fix: uv run python -m scripts.download_embedding_model" in report


def test_empty_model_file_fails(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A truncated download shows up as an empty file."""
    (services.model_dir / "model.onnx").write_bytes(b"")

    code, report = run(services, capsys)

    assert code == check_services.EXIT_NOT_READY
    assert "model.onnx is empty" in report


def test_unreachable_phoenix_only_warns(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """Phoenix is optional: down means a warning with a fix, not a failed run."""
    refused = ConnectionRefusedError(61, "Connection refused")
    services.phoenix.error = URLError(refused)

    code, report = run(services, capsys)

    assert code == check_services.EXIT_READY
    assert re.search(r"\[WARN\] Phoenix \(optional\)\s+cannot reach", report)
    assert "Connection refused" in report
    assert "urlopen error" not in report
    assert "fix: optional, traces are skipped without it" in report
    assert "Ready: every required check passed. Warnings: 1." in report


def test_phoenix_timeout_only_warns(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Phoenix that does not answer in time is a warning too."""
    services.phoenix.error = TimeoutError("timed out")

    code, report = run(services, capsys)

    assert code == check_services.EXIT_READY
    assert re.search(r"\[WARN\] Phoenix \(optional\)\s+cannot reach.*timed out", report)


@pytest.mark.parametrize(("status", "marker"), [(404, "[ OK ]"), (503, "[WARN]")])
def test_phoenix_answer_below_500_counts_as_reachable(
    services: Services, capsys: pytest.CaptureFixture[str], status: int, marker: str
) -> None:
    """Any answer proves the server is up; a 5xx says it is not healthy."""
    services.phoenix.status = status

    code, report = run(services, capsys)

    assert code == check_services.EXIT_READY
    assert re.search(
        rf"{re.escape(marker)} Phoenix \(optional\)\s+.*answered HTTP {status}", report
    )


def test_every_failed_check_has_exactly_one_fix(
    services: Services, capsys: pytest.CaptureFixture[str]
) -> None:
    """With everything broken, each failure and warning carries one fix line."""
    services.postgres.connect_error = unreachable_postgres()
    services.elasticsearch.error = ElasticsearchConnectionError("Connection error")
    services.phoenix.error = URLError(ConnectionRefusedError(61, "refused"))
    (services.model_dir / "tokenizer.json").unlink()

    code, report = run(services, capsys)

    lines = report.splitlines()
    markers = [line[:6] for line in lines if line[:6] in MARKERS]
    fix_lines = [line for line in lines if line.strip().startswith("fix:")]
    assert code == check_services.EXIT_NOT_READY
    assert markers.count("[FAIL]") == 3
    assert markers.count("[WARN]") == 1
    assert markers.count("[SKIP]") == 2
    assert len(fix_lines) == 4
    for index, line in enumerate(lines[:-1]):
        has_fix = lines[index + 1].strip().startswith("fix:")
        if line[:6] in ("[FAIL]", "[WARN]"):
            assert has_fix, line
        elif line[:6] in MARKERS:
            assert not has_fix, line


def test_invalid_settings_are_named_without_their_values(
    services: Services,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bad configuration is one named failure, with no traceback and no secrets."""
    shutil.copy(Path(__file__).resolve().parents[2] / "config.toml", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.setenv("CANDIDATE_POOL_MIN", "50")
    monkeypatch.setenv("CANDIDATE_POOL_MAX", "10")

    code = check_services.main(["--model-dir", str(services.model_dir)])
    report = capsys.readouterr().out

    assert code == check_services.EXIT_NOT_READY
    assert re.search(r"\[FAIL\] Configuration\s+CANDIDATE_POOL_MIN must not", report)
    assert "fix: correct the variables named above in .env" in report
    assert DATABASE_PASSWORD not in report
    assert services.postgres.conninfos == []


@pytest.mark.parametrize(
    ("status", "fix"),
    [
        (check_services.Status.FAIL, None),
        (check_services.Status.WARN, None),
        (check_services.Status.OK, "docker compose up -d db"),
        (check_services.Status.SKIP, "docker compose up -d db"),
    ],
)
def test_a_result_carries_a_fix_exactly_when_it_warns_or_fails(
    status: check_services.Status, fix: str | None
) -> None:
    """The one-fix rule is enforced where results are built."""
    with pytest.raises(ValueError, match="fix"):
        check_services.CheckResult("PostgreSQL", status, "detail", fix)
