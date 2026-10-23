"""Ask the Strands decider how well a song fits a playlist request.

This module builds what the decider is sent for one song and turns its answers
into an ``EvaluatedCandidate``. It does no network I/O: sending the request is
the evaluator's job (see ``pop_can.agent.decider`` for the wire format).

The request is written into the ``state``, so the guiding questions are the
same for every request and are kept in ``prompts/song_evaluator.toml``, one per
score. The theme, mood and scenario questions are rated against levels. The
``qualification`` question is a yes/no question whose wording holds the criteria
for disqualifying a song. The artist preference is not asked: code compares the
song's singers with the preferred artists, which is a fact rather than a
judgment.
"""

import tomllib
from collections.abc import Mapping

from pydantic import TypeAdapter

from pop_can.agent.decider import (
    DeciderAnswer,
    DeciderQuestion,
    DeciderRequest,
    DeciderResponse,
    NoulAnswer,
    ScoreAnswer,
)
from pop_can.config import Settings
from pop_can.playlist.models import (
    EvaluatedCandidate,
    EvaluationScores,
    PlaylistRequest,
    SongCandidate,
)
from pop_can.playlist.prompts import load_prompt
from pop_can.playlist.ranking import variability_position


def load_questions() -> dict[str, DeciderQuestion]:
    """Read the guiding questions from ``prompts/song_evaluator.toml``.

    Returns:
        The questions by name: theme, mood and scenario are rated against
        ordered levels of agreement, and qualification is a yes/no question.
        Each name is a field of ``EvaluationScores``.
    """
    tables = tomllib.loads(load_prompt("song_evaluator.toml"))
    adapter: TypeAdapter[DeciderQuestion] = TypeAdapter(DeciderQuestion)
    return {name: adapter.validate_python(table) for name, table in tables.items()}


def asked_questions(request: PlaylistRequest) -> list[str]:
    """Name the questions to ask for a request.

    Theme and qualification are always asked. Mood and scenario are asked only
    when the request gives one.

    Args:
        request: The playlist request.

    Returns:
        The question names, in the order they are asked.
    """
    asked = {
        "theme": True,
        "mood": bool(request.mood),
        "scenario": request.scenario is not None,
        "qualification": True,
    }
    return [name for name, is_asked in asked.items() if is_asked]


def build_state(request: PlaylistRequest, candidate: SongCandidate) -> str:
    """Describe the request and the song in a few lines.

    Passages are copied as they are, so the decider sees exactly what the
    retrieval kept.

    Args:
        request: The playlist request.
        candidate: The song to describe, with its passages.

    Returns:
        The state text.
    """
    wanted = [f"theme: {request.theme}"]
    if request.mood:
        wanted.append(f"mood: {', '.join(request.mood)}")
    if request.scenario:
        wanted.append(f"scenario: {request.scenario}")
    if request.preferred_artists:
        wanted.append(f"preferred artists: {', '.join(request.preferred_artists)}")
    singers = ", ".join(candidate.song.singers) or "unknown singer"
    lines = [
        f"Playlist request: {'; '.join(wanted)}.",
        f"Song: {candidate.song.title}, sung by {singers}.",
    ]
    lines += [
        f"{passage.source.value.capitalize()}: {passage.text}"
        for passage in candidate.passages
    ]
    if not candidate.passages:
        lines.append("No lyrics or description are available.")
    return "\n".join(lines)


def build_decider_request(
    request: PlaylistRequest,
    candidate: SongCandidate,
    questions: Mapping[str, DeciderQuestion],
) -> DeciderRequest:
    """Build what to send the decider for one song.

    Args:
        request: The playlist request.
        candidate: The song to evaluate.
        questions: The guiding questions by name, from ``load_questions``.

    Returns:
        The state and the questions that the request calls for.

    Raises:
        ValueError: If a needed question is not in ``questions``.
    """
    names = asked_questions(request)
    missing = [name for name in names if name not in questions]
    if missing:
        raise ValueError(f"No guiding question for: {missing}")
    return DeciderRequest(
        state=build_state(request, candidate),
        questions={name: questions[name] for name in names},
    )


def artist_preference_score(
    request: PlaylistRequest, candidate: SongCandidate
) -> float | None:
    """Score how well the song's singers fit the preferred artists.

    Args:
        request: The playlist request.
        candidate: The song to score.

    Returns:
        ``None`` if the request names no preferred artist, otherwise 1.0 when a
        singer is a preferred artist (ignoring case) and 0.0 when none is.
    """
    if not request.preferred_artists:
        return None
    preferred = {name.casefold() for name in request.preferred_artists}
    sung_by_preferred = any(
        singer.casefold() in preferred for singer in candidate.song.singers
    )
    return 1.0 if sung_by_preferred else 0.0


def answer_value(name: str, answer: DeciderAnswer) -> float:
    """Read the 0-1 value out of the answer to one question.

    Args:
        name: The question's name. ``qualification`` is a yes/no question and
            every other question is rated against levels.
        answer: The decider's answer to it.

    Returns:
        For a yes/no question, the probability of yes. For a rated question,
        how far up the levels the answer is: 0 for the lowest level and 1 for
        the highest.

    Raises:
        ValueError: If the answer is not of the kind the question asks for.
    """
    expected = NoulAnswer if name == "qualification" else ScoreAnswer
    if not isinstance(answer, expected):
        raise ValueError(f"Decider gave a {answer.type} answer to {name!r}")
    return answer.noul if isinstance(answer, NoulAnswer) else answer.fraction


def evaluated_from_response(
    response: DeciderResponse,
    request: PlaylistRequest,
    candidate: SongCandidate,
    settings: Settings,
) -> EvaluatedCandidate:
    """Turn the decider's answers into an evaluated candidate.

    The answers must be exactly those the request calls for, each of the kind
    its question asks for (see ``answer_value``). ``match`` comes from the
    scores and the limits in ``settings``.

    Args:
        response: What the decider returned for ``candidate``.
        request: The request the song was evaluated for.
        candidate: The song that was evaluated.
        settings: Settings that hold the match limits.

    Returns:
        The evaluated candidate.

    Raises:
        ValueError: If a question was not answered, an answer was not asked
            for, or an answer is not of the kind its question asks for.
    """
    asked = set(asked_questions(request))
    answered = set(response.answers)
    if answered != asked:
        raise ValueError(
            f"Decider answered {sorted(answered)}, but {sorted(asked)} were asked"
        )
    points = {
        name: answer_value(name, answer) for name, answer in response.answers.items()
    }
    scores = EvaluationScores(
        theme=points["theme"],
        mood=points.get("mood"),
        scenario=points.get("scenario"),
        artist_preference=artist_preference_score(request, candidate),
        qualification=points["qualification"],
    )
    return EvaluatedCandidate(
        candidate=candidate,
        scores=scores,
        match=scores.is_match(settings, variability_position(request, settings)),
    )
