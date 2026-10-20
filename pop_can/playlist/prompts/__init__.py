"""Prompt files for the workflow's model calls, kept as plain text."""

from importlib.resources import files


def load_prompt(filename: str) -> str:
    """Read one prompt file from this package.

    Args:
        filename: The file's name with its extension, for example
            ``"song_evaluator.toml"``.

    Returns:
        The file's text.

    Raises:
        FileNotFoundError: If there is no such file.
    """
    return files(__package__).joinpath(filename).read_text(encoding="utf-8")
