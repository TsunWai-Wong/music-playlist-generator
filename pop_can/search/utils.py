"""Helpers shared by the text and vector searches."""

import re

TABLE_NAME_PATTERN = re.compile(r"^[a-z_]+\.[a-z0-9_]+$")


def check_table_name(table: str) -> str:
    """Check that a table name is a plain ``schema.table`` name.

    The name goes into SQL text, so only a name made of lower-case letters, digits
    and underscores is accepted.

    Args:
        table: The schema-qualified table name.

    Returns:
        The same name.

    Raises:
        ValueError: If the name is not a plain ``schema.table`` name.
    """
    if not TABLE_NAME_PATTERN.fullmatch(table):
        raise ValueError(f"not a plain schema.table name: {table!r}")
    return table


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
