"""Turn the playlist form's fields into a validated ``PlaylistRequest``.

The form sends loose input: comma-separated strings, stray spacing, mixed case
and a slider position. ``normalize_form_input`` tidies that deterministically,
with no model call, and hands the result to ``PlaylistRequest``, which drops
blank and repeated entries, fills the default variability and enforces the
limits. Descriptors (theme, moods, scenario, avoid terms) are lowercased;
artist names keep the case they were typed in.
"""

from pydantic import ValidationError
from pydantic_core import InitErrorDetails, PydanticCustomError

from pop_can.config import Settings
from pop_can.playlist.models import FormEntries, PlaylistFormInput, PlaylistRequest


def collapse_spaces(text: str) -> str:
    """Trim text and reduce any run of whitespace to one space.

    Args:
        text: The text to tidy.

    Returns:
        The text with single spaces between words.
    """
    return " ".join(text.split())


def split_entries(value: FormEntries) -> list[str]:
    """Turn a form list field into tidy entries.

    A string is split on commas, as the form asks people to separate values. A
    list is taken as it is, so a client that sends one can keep a name that
    contains a comma whole. Blank entries are left for ``PlaylistRequest`` to
    drop.

    Args:
        value: A comma-separated string, a list of entries, or ``None``.

    Returns:
        The entries with their spacing tidied, in the order given.
    """
    if value is None:
        return []
    entries = value.split(",") if isinstance(value, str) else value
    return [collapse_spaces(entry) for entry in entries]


def slider_to_variability(position: int | None, settings: Settings) -> float | None:
    """Look up the variability for a slider position.

    Args:
        position: The slider position, counted from 1, or ``None`` if the
            slider was not moved.
        settings: Settings that hold the variability of each position.

    Returns:
        The variability of the position, or ``None`` so that the request falls
        back to the configured default.

    Raises:
        ValidationError: If the position is not between 1 and the number of
            slider levels.
    """
    if position is None:
        return None
    levels = settings.form_variability_levels
    if not 1 <= position <= len(levels):
        raise ValidationError.from_exception_data(
            "PlaylistFormInput",
            [
                InitErrorDetails(
                    type=PydanticCustomError(
                        "variability_position_out_of_range",
                        "Variability must be a whole number from 1 to {maximum}.",
                        {"maximum": len(levels)},
                    ),
                    loc=("variability",),
                    input=position,
                )
            ],
        )
    return levels[position - 1]


def normalize_form_input(
    form: PlaylistFormInput, settings: Settings
) -> PlaylistRequest:
    """Normalize the playlist form into a validated request.

    Args:
        form: The fields the form posted.
        settings: Settings that supply the slider levels and request limits.

    Returns:
        The validated request.

    Raises:
        ValidationError: If the slider position is out of range, or the
            normalized fields break a request rule such as a blank theme.
    """
    data: dict[str, object] = {
        "theme": collapse_spaces(form.theme).lower(),
        "song_count": form.song_count,
        "mood": [entry.lower() for entry in split_entries(form.mood)],
        "scenario": collapse_spaces(form.scenario or "").lower(),
        "preferred_artists": split_entries(form.preferred_artists),
        "avoid_artists": split_entries(form.avoid_artists),
        "avoid_terms": [entry.lower() for entry in split_entries(form.avoid_terms)],
        "variability": slider_to_variability(form.variability, settings),
    }
    return PlaylistRequest.model_validate(data, context=settings)
