"""Tests for ``POST /api/playlists``."""

import pytest

from pop_can.api.models import JobStatus
from tests.unit.api.fakes import VALID_FORM, FakeWorkflow, make_client
from tests.unit.playlist.test_output_models import make_playlist


def test_a_valid_form_returns_202_and_a_pending_job() -> None:
    client = make_client(FakeWorkflow())

    response = client.post("/api/playlists", json=VALID_FORM)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == JobStatus.PENDING
    assert body["job_id"]
    assert body["playlist"] is None
    assert body["error"] is None


def test_the_workflow_gets_the_normalized_request() -> None:
    workflow = FakeWorkflow()

    make_client(workflow).post("/api/playlists", json=VALID_FORM)

    [request] = workflow.requests
    assert request.theme == "starting over"
    assert request.song_count == 5
    assert request.mood == ["calm", "hopeful"]
    assert request.scenario == "late-night driving"


def test_the_finished_playlist_is_stored_on_the_job() -> None:
    client = make_client(FakeWorkflow())

    job_id = client.post("/api/playlists", json=VALID_FORM).json()["job_id"]
    job = client.get(f"/api/playlists/{job_id}").json()

    assert job["status"] == JobStatus.COMPLETED
    assert job["playlist"]["title"] == make_playlist().title


def test_each_post_makes_its_own_job() -> None:
    workflow = FakeWorkflow()
    client = make_client(workflow)

    first = client.post("/api/playlists", json=VALID_FORM).json()["job_id"]
    second = client.post("/api/playlists", json=VALID_FORM).json()["job_id"]

    assert first != second
    assert len(workflow.requests) == 2


@pytest.mark.parametrize(
    ("form", "field"),
    [
        ({**VALID_FORM, "song_count": 0}, "song_count"),
        ({**VALID_FORM, "song_count": 5000}, "song_count"),
        ({**VALID_FORM, "theme": "   "}, "theme"),
        ({**VALID_FORM, "variability": 99}, "variability"),
        ({"song_count": 5}, "theme"),
        ({**VALID_FORM, "song_count": "many"}, "song_count"),
        ({**VALID_FORM, "colour": "blue"}, "colour"),
    ],
)
def test_an_invalid_form_returns_422_and_starts_no_job(
    form: dict[str, object], field: str
) -> None:
    workflow = FakeWorkflow()
    client = make_client(workflow)

    response = client.post("/api/playlists", json=form)

    assert response.status_code == 422
    assert field in [problem["loc"][-1] for problem in response.json()["detail"]]
    assert workflow.requests == []


def test_the_422_message_does_not_repeat_what_the_user_typed() -> None:
    client = make_client(FakeWorkflow())

    response = client.post("/api/playlists", json={**VALID_FORM, "song_count": 5000})

    assert "5000" not in response.text
