"""Turn a playlist request into the searches that retrieve its candidates.

One query holding every requirement is a weak search, so the request is
searched from a few angles instead: its theme alone, the theme with its moods,
and the theme with its scenario. ``build_query_plan`` creates those queries
deterministically, without a model. An angle the request has no words for is
left out rather than invented.

Preferred artists do not change what is searched for. Each query carries them
so that the search can lift their songs (a boost, never a filter).
"""

from pop_can.playlist.models import PlaylistRequest, QueryKind, RetrievalQuery


def join_words(*parts: str) -> str:
    """Join pieces of text into one string with single spaces between words.

    Args:
        parts: Pieces of text; any whitespace inside them is collapsed.

    Returns:
        The words of every piece, in order, separated by one space.
    """
    return " ".join(" ".join(parts).split())


def build_query_plan(
    request: PlaylistRequest, max_queries: int
) -> list[RetrievalQuery]:
    """Plan the searches that retrieve candidates for a request.

    The queries come in this order: the theme; the theme with the moods, if the
    request has any; the theme with the scenario, if it has one. Two queries
    with the same words, ignoring case, are one query, and the first is kept.
    The plan is then cut to ``max_queries`` from the end, so the theme query is
    always kept, and a repeated query never uses up one of the places.

    Args:
        request: The validated playlist request.
        max_queries: Most queries to return; at least 1.

    Returns:
        The distinct queries, theme first. Each carries its own copy of the
        request's preferred artists. The request is not changed.

    Raises:
        ValueError: If ``max_queries`` is less than 1.
    """
    if max_queries < 1:
        raise ValueError(f"max_queries must be at least 1, got {max_queries}")

    angles = [(QueryKind.THEME, join_words(request.theme))]
    if request.mood:
        angles.append((QueryKind.THEME_MOOD, join_words(request.theme, *request.mood)))
    if request.scenario:
        angles.append(
            (QueryKind.THEME_SCENARIO, join_words(request.theme, request.scenario))
        )

    plan: dict[str, RetrievalQuery] = {}
    for kind, text in angles:
        plan.setdefault(
            text.casefold(),
            RetrievalQuery(
                kind=kind,
                text=text,
                preferred_artists=list(request.preferred_artists),
            ),
        )
    return list(plan.values())[:max_queries]
