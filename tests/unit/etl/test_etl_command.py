"""Tests for the ``etl.py`` command line: which embedder ``embed`` uses.

``embed`` itself is replaced by a recorder, so no database or API is touched.
"""

import pytest

import etl


@pytest.fixture
def embedders_used(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the start-up side effects and ``embed`` with a recorder.

    Args:
        monkeypatch: Fixture used to replace the functions for this test.

    Returns:
        A list that gains the embedder name each time ``embed`` is called.
    """
    used: list[str] = []

    def record(embedder: str) -> int:
        """Remember the embedder and report success."""
        used.append(embedder)
        return 0

    monkeypatch.setattr(etl, "load_dotenv", lambda: None)
    monkeypatch.setattr(etl, "setup_logging", lambda: None)
    monkeypatch.setattr(etl, "embed", record)
    return used


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    """Run ``etl.main`` as if ``etl.py`` was called with these arguments.

    Args:
        monkeypatch: Fixture used to set the command line.
        arguments: The arguments after the program name.

    Returns:
        The exit code ``main`` returned.
    """
    monkeypatch.setattr("sys.argv", ["etl.py", *arguments])
    return etl.main()


def test_embed_uses_the_gemini_model_the_search_reads_by_default(
    monkeypatch: pytest.MonkeyPatch, embedders_used: list[str]
) -> None:
    assert run(monkeypatch, "embed") == 0

    assert embedders_used == ["gemini"]


def test_the_local_model_must_be_asked_for(
    monkeypatch: pytest.MonkeyPatch, embedders_used: list[str]
) -> None:
    assert run(monkeypatch, "embed", "--embedder", "local") == 0

    assert embedders_used == ["local"]
