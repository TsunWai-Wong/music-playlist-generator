"""Tests for what the decider is sent for a song and how its answers are read.

The songs, artists and passages are fictional. The wire format itself is tested
in ``tests/unit/agent/test_decider.py``.
"""

import re

import pytest

from pop_can.agent.decider import DeciderResponse, ScoreQuestion
from pop_can.config import Settings
from pop_can.playlist.evaluation import (
    artist_preference_score,
    asked_questions,
    build_decider_request,
    build_state,
    evaluated_from_response,
    load_questions,
)
from pop_can.playlist.models import (
    EvaluationScores,
    LyricPassage,
    PassageSource,
    PlaylistRequest,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.prompts import load_prompt

QUESTIONS = {
    name: ScoreQuestion(instructions=f"{name}?", criteria=["low", "middle", "high"])
    for name in ("theme", "mood", "scenario", "overall")
}
LEGEND = {"0": "lowest", "1": "low", "2": "middle", "3": "high", "4": "highest"}


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the match limits pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        Settings whose match limits are 0.6 overall and 0.4 per dimension.
    """
    fields = {"match_min_overall": 0.6, "match_min_dimension": 0.4} | overrides
    return Settings(_env_file=None, **fields)  # type: ignore[arg-type]


def make_request(**fields: object) -> PlaylistRequest:
    """Build a request that asks about theme, mood, scenario and an artist.

    Args:
        fields: Request fields that replace the defaults below.

    Returns:
        The validated request.
    """
    data = {
        "theme": "coming home",
        "song_count": 10,
        "mood": ["calm", "hopeful"],
        "scenario": "late-night driving",
        "preferred_artists": ["Lena Harbor"],
    } | fields
    return PlaylistRequest.model_validate(data, context=make_settings())


def make_candidate(
    singers: list[str] | None = None, with_passages: bool = True
) -> SongCandidate:
    """Build a candidate with one lyric passage and one description passage.

    Args:
        singers: The song's singers; defaults to one fictional singer.
        with_passages: Whether the candidate has its two passages.

    Returns:
        The candidate.
    """
    passages = [
        LyricPassage(
            passage_id="p1",
            source=PassageSource.LYRIC,
            text="The last bus hums beneath the rain",
        ),
        LyricPassage(
            passage_id="p2",
            source=PassageSource.DESCRIPTION,
            text="A quiet song about travelling home after a long night.",
        ),
    ]
    return SongCandidate(
        song=SongSummary(
            song_id=117,
            title="Night Bus Home",
            singers=["Lena Harbor"] if singers is None else singers,
        ),
        passages=passages if with_passages else [],
    )


def make_response(**levels: float) -> DeciderResponse:
    """Build a decider response that rates each named question on five levels.

    Args:
        levels: Question names mapped to the expected level to answer with,
            from 0 (lowest) to 4 (highest).

    Returns:
        The response, in the shape the decider documents.
    """
    return DeciderResponse.model_validate(
        {
            "model": "strands-decider-2B-qwen3.5-v1-2610",
            "answers": {
                name: {"type": "score", "score": level, "legend": LEGEND}
                for name, level in levels.items()
            },
            "usage": {"input_tokens": 2995, "output_tokens": 2},
            "latency_ms": 33705.96,
        }
    )


FULL_ANSWERS = {"theme": 3.6, "mood": 3.2, "scenario": 2.8, "overall": 3.4}


def test_the_questions_file_has_one_rated_question_per_asked_score() -> None:
    """The questions are named after the scores and rated against levels."""
    questions = load_questions()

    assert set(questions) == {"theme", "mood", "scenario", "overall"}
    assert set(questions) < set(EvaluationScores.model_fields)
    assert {question.type for question in questions.values()} == {"score"}
    assert all(len(question.criteria) >= 2 for question in questions.values())


def test_loading_a_prompt_file_that_does_not_exist_fails() -> None:
    """A misspelt file name is an error, not an empty prompt."""
    with pytest.raises(FileNotFoundError):
        load_prompt("no_such_prompt.toml")


def test_the_state_describes_the_request_and_the_song() -> None:
    """The state is a few lines that hold every fact the questions need."""
    assert build_state(make_request(), make_candidate()) == (
        "Playlist request: theme: coming home; mood: calm, hopeful; "
        "scenario: late-night driving; preferred artists: Lena Harbor.\n"
        "Song: Night Bus Home, sung by Lena Harbor.\n"
        "Lyric: The last bus hums beneath the rain\n"
        "Description: A quiet song about travelling home after a long night."
    )


def test_the_state_leaves_out_what_the_request_does_not_give() -> None:
    """Missing request details and singers are not described as empty."""
    request = make_request(mood=[], scenario=None, preferred_artists=[])

    state = build_state(request, make_candidate(singers=[]))

    assert state.splitlines()[:2] == [
        "Playlist request: theme: coming home.",
        "Song: Night Bus Home, sung by unknown singer.",
    ]


def test_the_state_says_when_a_song_has_no_text() -> None:
    """Without passages the decider is told there is nothing to read."""
    state = build_state(make_request(), make_candidate(with_passages=False))

    assert state.splitlines()[-1] == "No lyrics or description are available."


def test_the_request_to_the_decider_has_the_documented_shape() -> None:
    """The request serializes to a state and named questions with levels."""
    sent = build_decider_request(make_request(), make_candidate(), QUESTIONS)

    assert sent.model_dump(mode="json") == {
        "state": build_state(make_request(), make_candidate()),
        "questions": {
            name: {
                "type": "score",
                "instructions": question.instructions,
                "criteria": question.criteria,
            }
            for name, question in QUESTIONS.items()
        },
    }


def test_only_the_questions_the_request_calls_for_are_asked() -> None:
    """Mood and scenario are asked only when the request gives them."""
    request = make_request(mood=[], scenario=None)

    assert asked_questions(request) == ["theme", "overall"]
    sent = build_decider_request(request, make_candidate(), QUESTIONS)
    assert list(sent.questions) == ["theme", "overall"]


def test_a_missing_guiding_question_is_an_error() -> None:
    """A request that needs a question the file lacks cannot be built."""
    questions = {name: QUESTIONS[name] for name in ("theme", "overall")}

    with pytest.raises(ValueError, match=r"\['mood', 'scenario'\]"):
        build_decider_request(make_request(), make_candidate(), questions)


def test_the_answers_become_scores_and_a_match() -> None:
    """Levels become scores; code adds the artist and the match."""
    request = make_request()
    candidate = make_candidate()

    evaluated = evaluated_from_response(
        make_response(**FULL_ANSWERS), request, candidate, make_settings()
    )

    assert evaluated.candidate == candidate
    assert evaluated.scores == EvaluationScores(
        theme=0.9, mood=0.8, scenario=0.7, artist_preference=1.0, overall=0.85
    )
    assert evaluated.match is True


def test_dimensions_the_request_does_not_ask_about_stay_empty() -> None:
    """With no mood, scenario or artist, those scores are ``None``."""
    request = make_request(mood=[], scenario=None, preferred_artists=[])

    evaluated = evaluated_from_response(
        make_response(theme=3.6, overall=3.4),
        request,
        make_candidate(),
        make_settings(),
    )

    assert evaluated.scores == EvaluationScores(theme=0.9, overall=0.85)


@pytest.mark.parametrize(
    ("level", "expected"),
    [(0, 0.0), (1, 0.25), (2, 0.5), (2.4, 0.6), (4, 1.0)],
    ids=["lowest level", "second level", "middle level", "between levels", "highest"],
)
def test_a_score_is_how_far_up_the_levels_the_answer_is(
    level: float, expected: float
) -> None:
    """Level 0 is a score of 0 and the top level is a score of 1."""
    request = make_request(mood=[], scenario=None, preferred_artists=[])

    evaluated = evaluated_from_response(
        make_response(theme=level, overall=level),
        request,
        make_candidate(),
        make_settings(),
    )

    assert evaluated.scores.theme == pytest.approx(expected)
    assert evaluated.scores.overall == pytest.approx(expected)


def test_a_yes_no_answer_to_a_rated_question_is_an_error() -> None:
    """The questions ask for a rating, so another kind of answer is refused."""
    request = make_request(mood=[], scenario=None, preferred_artists=[])
    response = DeciderResponse.model_validate(
        {
            "model": "strands-decider",
            "answers": {
                "theme": {"type": "noul", "noul": 0.9},
                "overall": {"type": "score", "score": 3.4, "legend": LEGEND},
            },
        }
    )

    with pytest.raises(ValueError, match="noul answer to 'theme'"):
        evaluated_from_response(response, request, make_candidate(), make_settings())


def test_the_same_answers_match_under_one_limit_and_not_another() -> None:
    """Retuning the limits re-decides the match without asking the decider again."""
    request = make_request()
    candidate = make_candidate()
    response = make_response(**FULL_ANSWERS)

    lenient = make_settings(match_min_overall=0.5)
    strict = make_settings(match_min_overall=0.9)

    assert evaluated_from_response(response, request, candidate, lenient).match
    assert not evaluated_from_response(response, request, candidate, strict).match


@pytest.mark.parametrize("missing", ["theme", "mood", "scenario", "overall"])
def test_an_unanswered_question_is_an_error(missing: str) -> None:
    """Every question that was asked must be answered."""
    answers = {name: value for name, value in FULL_ANSWERS.items() if name != missing}

    with pytest.raises(ValueError, match=re.escape(f"answered {sorted(answers)}")):
        evaluated_from_response(
            make_response(**answers), make_request(), make_candidate(), make_settings()
        )


def test_an_answer_to_a_question_not_asked_is_an_error() -> None:
    """An answer the request never called for is refused, not ignored."""
    request = make_request(mood=[])

    expected = re.escape(
        f"answered {sorted(FULL_ANSWERS)}, "
        "but ['overall', 'scenario', 'theme'] were asked"
    )
    with pytest.raises(ValueError, match=expected):
        evaluated_from_response(
            make_response(**FULL_ANSWERS), request, make_candidate(), make_settings()
        )


@pytest.mark.parametrize(
    ("singers", "preferred", "expected"),
    [
        (["Lena Harbor"], ["Lena Harbor"], 1.0),
        (["lena harbor"], ["Lena Harbor"], 1.0),
        (["Other Singer", "Lena Harbor"], ["Lena Harbor"], 1.0),
        (["Other Singer"], ["Lena Harbor"], 0.0),
        ([], ["Lena Harbor"], 0.0),
        (["Lena Harbor"], [], None),
    ],
    ids=[
        "preferred singer",
        "different case",
        "one of two singers",
        "other singer",
        "no singers",
        "no preference asked",
    ],
)
def test_artist_preference_is_judged_from_the_singers(
    singers: list[str], preferred: list[str], expected: float | None
) -> None:
    """The artist score is 1 or 0 from the names, or ``None`` if not asked."""
    score = artist_preference_score(
        make_request(preferred_artists=preferred), make_candidate(singers=singers)
    )

    assert score == expected
