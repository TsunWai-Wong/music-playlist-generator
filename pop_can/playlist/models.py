"""Validated input for playlist generation.

``PlaylistRequest`` is the one definition of a valid request shared by the API
and the playlist workflow. Anything that passes validation is safe to hand to
retrieval, evaluation and composition without re-checking it.

The limits a request must respect (song count range, text length, list sizes,
variability range and default) are configuration, not constants. Supply the
application's ``Settings`` as the validation context::

    request = PlaylistRequest.model_validate(data, context=settings)

Mistakes a person can fix (a blank theme, too many songs, an artist both
wanted and avoided) are reported in plain language. Malformed input, such as
text where a number belongs, keeps Pydantic's standard message.
"""

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from pop_can.config import Settings


def settings_from(info: ValidationInfo) -> Settings:
    """Return the ``Settings`` supplied as the validation context.

    Args:
        info: Validation context passed to a validator.

    Returns:
        The settings that hold the request limits.

    Raises:
        TypeError: If validation was started without ``Settings`` as context.
            This is a programming error, so it is not reported as a validation
            error about the person's input.
    """
    if not isinstance(info.context, Settings):
        raise TypeError(
            "PlaylistRequest limits come from Settings: validate with "
            "PlaylistRequest.model_validate(data, context=settings)"
        )
    return info.context


def check_text_length(value: str, subject: str, max_length: int) -> str:
    """Reject text longer than ``max_length`` characters.

    Args:
        value: The text to check.
        subject: Words that begin the error sentence, such as ``"The theme"``.
        max_length: Longest text allowed, in characters.

    Returns:
        ``value`` unchanged.

    Raises:
        PydanticCustomError: If ``value`` is too long.
    """
    if len(value) > max_length:
        raise PydanticCustomError(
            "text_too_long",
            "{subject} must be at most {max_length} characters.",
            {"subject": subject, "max_length": max_length},
        )
    return value


class PlaylistRequest(BaseModel):
    """What a person asks for when generating a playlist.

    Validate it with ``context=settings`` (see the module docstring); building
    one without that raises ``TypeError``. Surrounding whitespace is stripped
    from every text value. Unknown fields are rejected so that a misspelled
    field name fails loudly instead of being silently ignored.

    Attributes:
        theme: What the songs should be about, for example "starting over".
        song_count: Number of songs wanted, within the configured song count
            range.
        mood: Moods the playlist should evoke. Blank and repeated entries
            (ignoring case) are dropped.
        scenario: Listening situation, for example "late-night driving".
            Blank means none.
        preferred_artists: Artists to favour.
        avoid_artists: Artists to leave out. May not repeat a preferred artist.
        avoid_terms: Genres, themes or words to steer away from.
        variability: How far to stray from familiar picks, within the
            configured variability range. Omitted or null becomes the
            configured default.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    theme: str
    song_count: int
    mood: list[str] = Field(default_factory=list)
    scenario: str | None = None
    preferred_artists: list[str] = Field(default_factory=list)
    avoid_artists: list[str] = Field(default_factory=list)
    avoid_terms: list[str] = Field(default_factory=list)
    variability: float

    @model_validator(mode="before")
    @classmethod
    def apply_default_variability(cls, data: object, info: ValidationInfo) -> object:
        """Fill in the configured default when variability is omitted or null.

        Args:
            data: The raw input.
            info: Validation context holding the settings.

        Returns:
            The input, with ``variability`` set if it was missing.
        """
        if isinstance(data, dict) and data.get("variability") is None:
            default = settings_from(info).request_variability_default
            return {**data, "variability": default}
        return data

    @field_validator("theme")
    @classmethod
    def check_theme(cls, value: str, info: ValidationInfo) -> str:
        """Require a theme that is not blank and not too long.

        Args:
            value: The theme, already stripped of surrounding whitespace.
            info: Validation context holding the settings.

        Returns:
            The validated theme.

        Raises:
            PydanticCustomError: If the theme is blank or too long.
        """
        if not value:
            raise PydanticCustomError(
                "blank_theme", "Please enter a theme for your playlist."
            )
        max_length = settings_from(info).request_text_max_length
        return check_text_length(value, "The theme", max_length)

    @field_validator("song_count")
    @classmethod
    def check_song_count(cls, value: int, info: ValidationInfo) -> int:
        """Keep the song count within the configured range.

        Args:
            value: The requested number of songs.
            info: Validation context holding the settings.

        Returns:
            The validated song count.

        Raises:
            PydanticCustomError: If the count is outside the configured range.
        """
        settings = settings_from(info)
        minimum = settings.request_song_count_min
        maximum = settings.request_song_count_max
        if not minimum <= value <= maximum:
            raise PydanticCustomError(
                "song_count_out_of_range",
                "Song count must be between {minimum} and {maximum}.",
                {"minimum": minimum, "maximum": maximum},
            )
        return value

    @field_validator("scenario")
    @classmethod
    def check_scenario(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Treat a blank scenario as none and keep the text a sensible length.

        Args:
            value: The scenario, already stripped of surrounding whitespace.
            info: Validation context holding the settings.

        Returns:
            The validated scenario, or ``None`` if it was blank.

        Raises:
            PydanticCustomError: If the scenario is too long.
        """
        if not value:
            return None
        max_length = settings_from(info).request_text_max_length
        return check_text_length(value, "The scenario", max_length)

    @field_validator("mood", "preferred_artists", "avoid_artists", "avoid_terms")
    @classmethod
    def clean_list(cls, values: list[str], info: ValidationInfo) -> list[str]:
        """Drop blank and repeated entries and bound the list's size.

        Repeats are compared ignoring case; the first spelling and the original
        order are kept.

        Args:
            values: The entries, each already stripped of surrounding whitespace.
            info: Validation context holding the settings; also names the field
                in error messages.

        Returns:
            The cleaned entries.

        Raises:
            PydanticCustomError: If an entry is too long or there are too many
                entries.
        """
        settings = settings_from(info)
        label = (info.field_name or "").replace("_", " ")
        cleaned: dict[str, str] = {}
        for value in values:
            if value:
                cleaned.setdefault(
                    value.casefold(),
                    check_text_length(
                        value,
                        f"Each entry in {label}",
                        settings.request_text_max_length,
                    ),
                )
        if len(cleaned) > settings.request_list_max_items:
            raise PydanticCustomError(
                "too_many_items",
                "Please enter at most {max_items} items for {label}.",
                {"max_items": settings.request_list_max_items, "label": label},
            )
        return list(cleaned.values())

    @field_validator("avoid_artists")
    @classmethod
    def reject_preferred_artists(
        cls, values: list[str], info: ValidationInfo
    ) -> list[str]:
        """Reject an artist who is both preferred and avoided.

        Args:
            values: The cleaned artists to avoid.
            info: Validation context holding the already validated fields.

        Returns:
            The artists to avoid, unchanged.

        Raises:
            PydanticCustomError: If an avoided artist is also preferred.
        """
        preferred = {name.casefold() for name in info.data.get("preferred_artists", [])}
        for name in values:
            if name.casefold() in preferred:
                raise PydanticCustomError(
                    "artist_preferred_and_avoided",
                    "{artist} cannot be both a preferred artist and an avoided artist.",
                    {"artist": name},
                )
        return values

    @field_validator("variability")
    @classmethod
    def check_variability(cls, value: float, info: ValidationInfo) -> float:
        """Keep variability within the configured range, rejecting NaN.

        Args:
            value: The requested variability.
            info: Validation context holding the settings.

        Returns:
            The validated variability.

        Raises:
            PydanticCustomError: If the value is outside the configured range.
        """
        settings = settings_from(info)
        minimum = settings.request_variability_min
        maximum = settings.request_variability_max
        if not minimum <= value <= maximum:
            raise PydanticCustomError(
                "variability_out_of_range",
                "Variability must be between {minimum} and {maximum}.",
                {"minimum": f"{minimum:g}", "maximum": f"{maximum:g}"},
            )
        return value
