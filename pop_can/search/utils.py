"""Helpers shared by the text and vector searches."""


def clean_names(names: list[str] | None) -> list[str]:
    """Trim each artist name and drop the blank ones.

    Both searches clean their artist options with this, so they agree on what
    counts as the same name. Artist names are matched exactly, so the only
    preparation is removing the whitespace around a name.

    Args:
        names: Artist names, or ``None``.

    Returns:
        The trimmed, non-blank names in their original order. Case and the
        spacing inside a name are kept, because names are matched exactly.
    """
    return [name.strip() for name in names or [] if name.strip()]
