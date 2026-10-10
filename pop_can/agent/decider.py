"""The wire format of the Strands decider.

The decider reads a ``state`` and answers a set of named questions. Two kinds
of question are modelled here:

* ``noul``: a yes/no question, answered with the probability of yes.
* ``score``: a rating against an ordered list of levels (from the lowest to
  the highest), answered with the expected level, counted from 0.

These types describe one request and one response and know nothing about
playlists; they follow the shape of the decider's own schema
(``strands_decider.schema``) without importing it, so using them never depends
on that package. The decider also has ``choice`` questions, which are not
modelled because nothing uses them yet.

Like ``models.py`` beside it, this module loads no vendor SDK. Sending a request
is done elsewhere.
"""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pop_can.config import NonBlankStr

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class NoulQuestion(BaseModel):
    """A yes/no question, answered with the probability of yes.

    Attributes:
        type: Always ``noul``.
        instructions: The question itself.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    instructions: NonBlankStr


class ScoreQuestion(BaseModel):
    """A rating against ordered levels.

    The decider accepts from 2 to 10 levels.

    Attributes:
        type: Always ``score``.
        instructions: The question itself.
        criteria: What each level means, from the lowest level to the highest.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["score"] = "score"
    instructions: NonBlankStr
    criteria: list[NonBlankStr] = Field(min_length=2, max_length=10)


DeciderQuestion = Annotated[NoulQuestion | ScoreQuestion, Field(discriminator="type")]


class DeciderRequest(BaseModel):
    """What is sent to the decider.

    Attributes:
        state: The situation the questions are about.
        questions: The questions, by name. The decider answers under the same
            names.
    """

    model_config = ConfigDict(extra="forbid")

    state: NonBlankStr
    questions: dict[str, DeciderQuestion]


class NoulAnswer(BaseModel):
    """The decider's answer to a ``noul`` question.

    Attributes:
        type: Always ``noul``.
        noul: The probability that the answer is yes, from 0 to 1.
    """

    model_config = ConfigDict(extra="ignore")

    type: Literal["noul"]
    noul: Probability


class ScoreAnswer(BaseModel):
    """The decider's answer to a ``score`` question.

    Attributes:
        type: Always ``score``.
        score: The expected level, counted from 0 for the lowest level. It is
            between levels when the decider is unsure which one applies.
        legend: What each level meant, keyed by the level's number as text.
    """

    model_config = ConfigDict(extra="ignore")

    type: Literal["score"]
    score: float = Field(ge=0, allow_inf_nan=False)
    legend: dict[str, str] = Field(min_length=2)

    @model_validator(mode="after")
    def check_score_is_within_the_levels(self) -> Self:
        """Reject a score above the highest level.

        Returns:
            The validated answer.

        Raises:
            ValueError: If ``score`` is greater than the highest level.
        """
        highest = len(self.legend) - 1
        if self.score > highest:
            raise ValueError(f"Score {self.score} is above the highest level {highest}")
        return self

    @property
    def fraction(self) -> Probability:
        """How far up the levels the score is: 0 is the lowest, 1 the highest."""
        return self.score / (len(self.legend) - 1)


DeciderAnswer = Annotated[NoulAnswer | ScoreAnswer, Field(discriminator="type")]


class DeciderUsage(BaseModel):
    """Token counts the decider reports for one call.

    Attributes:
        input_tokens: Tokens read.
        output_tokens: Tokens generated.
    """

    model_config = ConfigDict(extra="ignore")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class DeciderResponse(BaseModel):
    """What the decider returns.

    Fields the decider adds later are ignored, because this is another
    service's contract. Everything read here is still checked.

    Attributes:
        model: The decider model that answered.
        answers: The answer to each question, under the question's name.
        usage: Token counts, if reported.
        latency_ms: How long the call took, in milliseconds, if reported.
    """

    model_config = ConfigDict(extra="ignore")

    model: NonBlankStr
    answers: dict[str, DeciderAnswer]
    usage: DeciderUsage | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
