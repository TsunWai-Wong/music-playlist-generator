"""Smoke test: every pop_can module imports with no external service available.

Importing must never reach PostgreSQL, Elasticsearch or an AI provider; those
connections belong inside functions that are called on purpose. The check runs
in a fresh interpreter so that each module gets a genuine first import, and so
import-time side effects (e.g. ``load_dotenv()`` filling ``os.environ``) cannot
leak into other tests.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pop_can"

# Runs in the child interpreter. Network entry points are replaced *before*
# anything from pop_can is imported, so an import-time connection raises and
# is reported against the module that attempted it.
GUARDED_IMPORT = textwrap.dedent(
    """
    import importlib
    import socket
    import sys
    import traceback

    def blocked(*args, **kwargs):
        raise RuntimeError("attempted to contact a service during import")

    # Python sockets and DNS: covers Elasticsearch and HTTP-based AI clients.
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.getaddrinfo = blocked
    # libpq opens its own sockets outside Python, so block psycopg directly.
    import psycopg
    psycopg.connect = blocked
    psycopg.Connection.connect = blocked

    failures = []
    for name in sys.argv[1:]:
        try:
            importlib.import_module(name)
        except Exception:
            failures.append(f"--- {name}\\n{traceback.format_exc()}")

    if failures:
        print("\\n".join(failures))
        sys.exit(1)
    """
)


def discover_modules() -> list[str]:
    """Dotted names of every module under pop_can, found without importing any."""
    names = []
    for path in sorted((ROOT / PACKAGE).rglob("*.py")):
        parts = path.relative_to(ROOT).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        # Skips stray non-package directories, e.g. downloaded model folders.
        if all(part.isidentifier() for part in parts):
            names.append(".".join(parts))
    return names


def test_discovery_finds_the_package() -> None:
    # Guards the test below against passing vacuously on an empty module list.
    modules = discover_modules()
    assert PACKAGE in modules
    assert "pop_can.db.database" in modules
    assert "pop_can.search.hybrid_search" in modules


def test_all_modules_import_without_contacting_services() -> None:
    result = subprocess.run(
        [sys.executable, "-c", GUARDED_IMPORT, *discover_modules()],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"import failures:\n{result.stdout}{result.stderr}"
