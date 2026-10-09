"""Test setup shared by every test module."""

from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def run_from_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test in the repository root.

    ``Settings`` finds ``config.toml`` and ``.env`` relative to the working
    directory, so tests must not depend on where pytest was launched from.
    A test that needs another directory can still change into it.
    """
    monkeypatch.chdir(REPOSITORY_ROOT)
