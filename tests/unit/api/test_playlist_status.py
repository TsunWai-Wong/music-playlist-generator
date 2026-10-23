"""Tests for ``GET /api/playlists/{job_id}``."""

from pop_can.api.jobs import JobStore
from pop_can.api.models import JobStatus
from pop_can.playlist.stages import WorkflowFailed, WorkflowFailureCode
from tests.unit.api.fakes import VALID_FORM, FakeWorkflow, make_client


def test_an_unknown_job_returns_404() -> None:
    response = make_client(FakeWorkflow()).get("/api/playlists/missing")

    assert response.status_code == 404
    assert response.json() == {"detail": "Playlist job not found."}


def test_a_pending_job_has_neither_playlist_nor_error() -> None:
    jobs = JobStore()
    job = jobs.create()

    body = make_client(FakeWorkflow(), jobs).get(f"/api/playlists/{job.job_id}").json()

    assert body["status"] == JobStatus.PENDING
    assert body["playlist"] is None
    assert body["error"] is None


def test_a_running_job_has_neither_playlist_nor_error() -> None:
    jobs = JobStore()
    job = jobs.create()
    jobs.start(job.job_id)

    body = make_client(FakeWorkflow(), jobs).get(f"/api/playlists/{job.job_id}").json()

    assert body["status"] == JobStatus.RUNNING
    assert body["playlist"] is None
    assert body["error"] is None


def test_a_completed_job_returns_the_typed_playlist() -> None:
    client = make_client(FakeWorkflow())
    job_id = client.post("/api/playlists", json=VALID_FORM).json()["job_id"]

    body = client.get(f"/api/playlists/{job_id}").json()

    assert body["status"] == JobStatus.COMPLETED
    assert body["error"] is None
    assert [track["song"]["song_id"] for track in body["playlist"]["tracks"]] == [
        302,
        117,
        245,
    ]


def test_a_workflow_failure_keeps_its_code_and_safe_message() -> None:
    failure = WorkflowFailed(
        WorkflowFailureCode.NOT_ENOUGH_SONGS, "Only 2 songs match.", retryable=False
    )
    client = make_client(FakeWorkflow(failure))
    job_id = client.post("/api/playlists", json=VALID_FORM).json()["job_id"]

    body = client.get(f"/api/playlists/{job_id}").json()

    assert body["status"] == JobStatus.FAILED
    assert body["playlist"] is None
    assert body["error"] == {
        "code": "not_enough_songs",
        "message": "Only 2 songs match.",
        "retryable": False,
    }


def test_an_unexpected_error_is_hidden_from_the_user() -> None:
    secret = "password=hunter2 at postgres://db.internal"
    client = make_client(FakeWorkflow(RuntimeError(secret)))
    job_id = client.post("/api/playlists", json=VALID_FORM).json()["job_id"]

    response = client.get(f"/api/playlists/{job_id}")

    assert response.json()["status"] == JobStatus.FAILED
    assert response.json()["error"]["code"] == "internal_error"
    assert response.json()["error"]["retryable"] is True
    assert "hunter2" not in response.text
    assert "db.internal" not in response.text
