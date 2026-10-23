"""Typed data that the playlist API and workflow share.

``PlaylistRequest`` is the one definition of a valid request. Anything that
passes validation is safe to hand to retrieval, evaluation and composition
without re-checking it.

The limits a request must respect (song count range, text length, list sizes,
variability range and default) are configuration, not constants. Supply the
application's ``Settings`` as the validation context::

    request = PlaylistRequest.model_validate(data, context=settings)

Mistakes a person can fix (a blank theme, too many songs, an artist both
wanted and avoided) are reported in plain language. Malformed input, such as
text where a number belongs, keeps Pydantic's standard message.

The rest of the module holds what the workflow stages pass to each other after
the request: ``PlanningResult`` and ``QueryPlan`` (the guardrail's decision and
the rewritten searches), ``RetrievalQuery`` (query planning),
``SongCandidate`` (retrieval), ``EvaluatedCandidate`` (evaluation),
``PlaylistTrack``, ``PlaylistDraft`` and ``FinalPlaylist`` (composition), and
``ValidationResult`` (checking). They carry
no configurable limits, so they are built and loaded like any Pydantic model.
They also do not enforce the playlist rules (count, unique songs, avoided
artists): those are checked later and reported as ``ValidationIssue``s, which
needs a bad playlist to be representable.

The one exception is ``EvaluationScores.is_match``, which is handed the
settings that hold the match limits. What the evaluator is sent and what it
returns is in ``pop_can.agent.decider`` and ``evaluation.py``.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from pop_can.config import NonBlankStr, Settings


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


FormEntries = str | list[str] | None


class PlaylistFormInput(BaseModel):
    """What the playlist form posts, before it is normalized.

    It carries the fields of ``PlaylistRequest`` in the loose shapes a form
    produces: lists may be one comma-separated string, and the variability is
    the slider position. It needs no settings to build, so it can be parsed
    anywhere; ``normalize_form_input`` turns it into a ``PlaylistRequest``.

    Attributes:
        theme: What the songs should be about.
        song_count: Number of songs wanted.
        mood: Moods, as a comma-separated string or a list.
        scenario: Listening situation; blank or ``None`` means none.
        preferred_artists: Artists to favour, as a string or a list.
        avoid_artists: Artists to leave out, as a string or a list.
        avoid_terms: Genres, themes or words to avoid, as a string or a list.
        variability: Slider position, counted from 1; ``None`` means the
            slider was not moved.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    theme: str
    song_count: int
    mood: FormEntries = None
    scenario: str | None = None
    preferred_artists: FormEntries = None
    avoid_artists: FormEntries = None
    avoid_terms: FormEntries = None
    variability: int | None = None


# A score is the fraction of a perfect match, so 0 to 1 is part of its definition.
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class PassageSource(StrEnum):
    """Where the text of a ``LyricPassage`` was taken from."""

    LYRIC = "lyric"
    DESCRIPTION = "description"


class IssueCode(StrEnum):
    """The hard rules a playlist can break, as machine-readable codes."""

    WRONG_SONG_COUNT = "wrong_song_count"
    DUPLICATE_SONG = "duplicate_song"
    NOT_IN_CANDIDATE_POOL = "not_in_candidate_pool"
    AVOIDED_ARTIST = "avoided_artist"
    MISSING_FIELD = "missing_field"
    ARTIST_CAP_EXCEEDED = "artist_cap_exceeded"


class SimilarSongsStatus(StrEnum):
    """What a search for songs similar to a seed song came back with."""

    FOUND = "found"
    SEED_NOT_FOUND = "seed_not_found"
    SEED_NOT_EMBEDDED = "seed_not_embedded"


class PlanningAction(StrEnum):
    """Whether a validated request may proceed to query rewriting."""

    ALLOW = "allow"
    REJECT = "reject"


class StrictModel(BaseModel):
    """Base for the workflow's data models.

    Unknown fields are errors, so a misnamed field in a model response or an
    out-of-date JSON file fails loudly. Whitespace around text is stripped.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class QueryPlan(StrictModel):
    """Validated rewritten searches for one allowed playlist request.

    Attributes:
        queries: The search texts, in the order they are run. At least one.
        fallback_used: Whether the queries come from the deterministic builder
            because the rewriter was unavailable or its answer was invalid, or
            because rewriting is off.
    """

    queries: list[NonBlankStr] = Field(min_length=1)
    fallback_used: bool = False

    @property
    def query_ids(self) -> list[str]:
        """Identify each query by its position: ``q1``, ``q2``, and so on."""
        return [f"q{position}" for position in range(1, len(self.queries) + 1)]


class PlanningResult(StrictModel):
    """The guardrail action and an allowed request's query plan.

    Attributes:
        action: Whether the request may proceed.
        query_plan: The searches to run. Present exactly when the action is
            ``allow``.
    """

    action: PlanningAction
    query_plan: QueryPlan | None = None

    @model_validator(mode="after")
    def check_plan_matches_action(self) -> Self:
        """Require a plan for an allowed request and none for a rejected one.

        Returns:
            The validated result.

        Raises:
            ValueError: If an allowed result has no plan, or a rejected result
                has one.
        """
        if self.action is PlanningAction.ALLOW and self.query_plan is None:
            raise ValueError("An allowed request needs a query plan")
        if self.action is PlanningAction.REJECT and self.query_plan is not None:
            raise ValueError("A rejected request has no query plan")
        return self


class RetrievalQuery(StrictModel):
    """One search to run for a playlist request.

    Attributes:
        query_id: Which query this is: ``q1``, ``q2``, and so on by position in
            the plan (see ``QueryPlan.query_ids``).
        text: What the songs should be about, with single spaces between words.
        preferred_artists: Artists whose songs the search should lift; empty
            when the request names none.
    """

    query_id: NonBlankStr
    text: NonBlankStr
    preferred_artists: list[NonBlankStr] = Field(default_factory=list)


class SongSummary(StrictModel):
    """The facts about a song that are shown to people and sent to models.

    Attributes:
        song_id: The song's id in the curated catalog.
        title: The song's title.
        singers: Names of the singers; empty if the catalog lists none.
        release_year: Year the song was published, if known.
        image_url: Cover image, if any.
        youtube_id: YouTube video id, if any.
    """

    song_id: int
    title: NonBlankStr
    singers: list[NonBlankStr] = Field(default_factory=list)
    release_year: int | None = None
    image_url: str | None = None
    youtube_id: str | None = None


class LyricPassage(StrictModel):
    """A short piece of text that shows why a song matched.

    Attributes:
        passage_id: Identifier that evaluations cite as evidence; unique within
            one candidate.
        source: Whether the text comes from the lyrics or the description.
        text: The plain text of the passage.
    """

    passage_id: NonBlankStr
    source: PassageSource
    text: NonBlankStr


class RetrievalSignals(StrictModel):
    """How the searches found a song.

    ``None`` means that search did not return the song.

    Attributes:
        text_score: Full-text relevance score.
        text_rank: 1-based position in the full-text results; 1 is best.
        semantic_score: Raw cosine similarity from the vector search, without
            any boost.
        semantic_rank: 1-based position in the vector results; 1 is best.
        semantic_boost: What was added to the cosine similarity to rank the song
            in the vector results: a preferred singer's boost, less the
            hubness penalty; ``None`` if nothing was added. A song can outrank
            one with a higher ``semantic_score`` only by this much.
        fused_score: Reciprocal Rank Fusion score: the sum of
            ``1 / (rrf_k + rank)`` over the rankings that found the song, with
            ranks counted from 1. It uses ``text_rank`` and ``semantic_rank``,
            not the raw scores.
    """

    text_score: FiniteFloat | None = None
    text_rank: int | None = None
    semantic_score: FiniteFloat | None = None
    semantic_rank: int | None = None
    semantic_boost: FiniteFloat | None = None
    fused_score: FiniteFloat | None = None


class QueryHit(StrictModel):
    """How one retrieval query found a song.

    Attributes:
        query_id: The query that found the song.
        signals: What that query's searches reported for the song.
    """

    query_id: NonBlankStr
    signals: RetrievalSignals


class SongCandidate(StrictModel):
    """A song retrieved for a request, before it is evaluated.

    A candidate straight from a search has no ``hits`` and no ``pool_score``.
    In the candidate pool, a song several queries found is one candidate: its
    ``hits`` hold what each query reported and its ``pool_score`` adds them up.
    Its ``signals`` are then those of its best hit, the one with the highest
    ``fused_score``, with the earlier query winning a tie.

    Attributes:
        song: The song itself.
        signals: How the searches found it.
        passages: Short evidence passages. Only a song that no full-text
            search found carries its full lyrics instead (see
            ``CandidateRetriever``).
        hits: How each query found the song, in query order; at most one per
            query. Empty unless the candidate comes from the pool.
        pool_score: The sum of the hits' ``fused_score``, which is Reciprocal
            Rank Fusion over every ranking that found the song; a hit without a
            ``fused_score`` adds nothing. ``None`` unless the candidate comes
            from the pool.
    """

    song: SongSummary
    signals: RetrievalSignals = Field(default_factory=RetrievalSignals)
    passages: list[LyricPassage] = Field(default_factory=list)
    hits: list[QueryHit] = Field(default_factory=list)
    pool_score: FiniteFloat | None = None

    @model_validator(mode="after")
    def check_passage_ids_are_unique(self) -> Self:
        """Reject two passages that share an identifier.

        Returns:
            The validated candidate.

        Raises:
            ValueError: If a passage identifier appears more than once.
        """
        ids = [passage.passage_id for passage in self.passages]
        repeated = sorted(
            {passage_id for passage_id in ids if ids.count(passage_id) > 1}
        )
        if repeated:
            raise ValueError(f"Passage IDs must be unique, repeated: {repeated}")
        return self

    @model_validator(mode="after")
    def check_hit_query_ids_are_unique(self) -> Self:
        """Reject two hits from the same query.

        Returns:
            The validated candidate.

        Raises:
            ValueError: If a query appears in more than one hit.
        """
        ids = [hit.query_id for hit in self.hits]
        repeated = sorted({query_id for query_id in ids if ids.count(query_id) > 1})
        if repeated:
            raise ValueError(f"Hit query ids must be unique, repeated: {repeated}")
        return self


class SimilarSongs(StrictModel):
    """The songs found to be similar to one seed song.

    A candidate's ``semantic_score`` and ``semantic_rank`` measure its
    similarity to the seed song's embedding, not to a search query. Keep these
    candidates apart from query-based ones when merging signals by song.

    Attributes:
        seed_song_id: The song the search started from.
        status: ``FOUND`` if the seed has an embedding to compare against.
            ``SEED_NOT_FOUND`` if the catalog has no such song, and
            ``SEED_NOT_EMBEDDED`` if it has one with no embedding, for example
            because it has no lyric or description.
        candidates: The most similar songs, best first, never including the
            seed. Empty unless ``status`` is ``FOUND``; a ``FOUND`` result can
            still be empty when no other song qualifies.
    """

    seed_song_id: int
    status: SimilarSongsStatus
    candidates: list[SongCandidate] = Field(default_factory=list)


class EvaluationScores(StrictModel):
    """How well a song fits each part of a request.

    A dimension the request did not ask about is ``None``, not zero.

    Attributes:
        theme: Fit to the requested theme.
        mood: Fit to the requested moods.
        scenario: Fit to the requested scenario.
        artist_preference: Fit to the preferred artists. It is shown with the
            song but does not decide the match: a preferred artist lifts a
            song in retrieval, it does not exclude the others.
        qualification: The probability, from the evaluator's yes/no question,
            that the song is appropriate for the playlist. A low value
            disqualifies the song, whatever its other scores.
    """

    theme: Score
    mood: Score | None = None
    scenario: Score | None = None
    artist_preference: Score | None = None
    qualification: Score

    def is_match(self, settings: Settings, variability_position: float) -> bool:
        """Say whether these scores make a song a match for the request.

        The qualification must reach ``match_min_qualification`` and the mood
        and scenario that were scored must each reach ``match_min_dimension``.
        The theme must reach a limit that falls from ``match_min_dimension`` to
        ``match_min_theme_at_max_variability`` as the request's variability
        rises. A dimension that is ``None`` was not asked about and is not
        checked. The artist preference is not checked.

        Args:
            settings: Settings that hold the limits.
            variability_position: Where the request's variability lies in the
                range requests may have: 0 for the lowest, 1 for the highest
                (see ``pop_can.playlist.ranking.variability_position``).

        Returns:
            ``True`` if the song counts as a match.
        """
        at_min = settings.match_min_dimension
        at_max = settings.match_min_theme_at_max_variability
        theme_min = (1 - variability_position) * at_min + variability_position * at_max
        return (
            self.qualification >= settings.match_min_qualification
            and self.theme >= theme_min
            and all(
                score >= at_min
                for score in (self.mood, self.scenario)
                if score is not None
            )
        )


class EvaluatedCandidate(StrictModel):
    """A candidate together with its evaluation.

    The candidate keeps the passages the evaluator was shown, so what a score
    was based on can be looked up.

    Attributes:
        candidate: The song that was evaluated.
        scores: The evaluation scores.
        match: Whether the song counts as a match for the request. Code sets
            it from the scores (``EvaluationScores.is_match``); the evaluator
            does not decide it.
    """

    candidate: SongCandidate
    scores: EvaluationScores
    match: bool


class PlaylistTrack(StrictModel):
    """One song in a playlist.

    Attributes:
        song: The song.
        scores: The evaluation scores that earned it a place.
        explanation: Why the song fits the playlist.
    """

    song: SongSummary
    scores: EvaluationScores
    explanation: NonBlankStr


class PlaylistDraft(StrictModel):
    """A composed playlist that has not been checked yet.

    The composer returns this; the workflow checks it and, with the outcome,
    makes the ``FinalPlaylist``. The order of ``tracks`` is the order the songs
    were chosen in.

    Attributes:
        title: The playlist's title.
        description: A short description of the playlist.
        tracks: The chosen songs; at least one.
    """

    title: NonBlankStr
    description: NonBlankStr
    tracks: list[PlaylistTrack] = Field(min_length=1)


class ValidationIssue(StrictModel):
    """One broken rule found while checking a playlist.

    Attributes:
        code: Which rule was broken.
        message: A readable description of the problem.
        song_ids: Songs involved, if the problem concerns particular songs.
    """

    code: IssueCode
    message: NonBlankStr
    song_ids: list[int] = Field(default_factory=list)


class ValidationResult(StrictModel):
    """The outcome of checking a playlist.

    Attributes:
        issues: Every problem found; empty when the playlist passed.
    """

    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Whether no problem was found."""
        return not self.issues


class FinalPlaylist(StrictModel):
    """The playlist returned to the person who asked for it.

    The order of ``tracks`` is the playing order. Rules such as the song count
    or unique songs are not enforced here; ``validation`` records whether the
    playlist met them.

    Attributes:
        title: The playlist's title.
        description: A short description of the playlist.
        tracks: The songs in playing order; at least one.
        validation: The outcome of checking the playlist.
        standards_lowered: Whether the workflow had to lower its match
            standard to find enough songs, so that some songs fit the request
            less well than the usual standard allows.
    """

    title: NonBlankStr
    description: NonBlankStr
    tracks: list[PlaylistTrack] = Field(min_length=1)
    validation: ValidationResult
    standards_lowered: bool = False
