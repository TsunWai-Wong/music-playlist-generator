"""Fakes and builders shared by the API tests."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pop_can.api.jobs import JobStore
from pop_can.api.routes import create_router
from pop_can.config import Settings
from pop_can.playlist.models import FinalPlaylist, PlaylistRequest
from tests.unit.playlist.test_output_models import make_playlist

VALID_FORM = {
    "theme": "  Starting Over ",
    "song_count": 5,
    "mood": "calm, hopeful",
    "scenario": "late-night driving",
}


class FakeWorkflow:
    """A workflow that returns a fixed playlist, or raises a fixed error.

    Attributes:
        requests: The requests it was run with, in order.
    """

    def __init__(self, error: Exception | None = None) -> None:
        """Choose what the workflow does.

        Args:
            error: The error to raise. Without one it returns the fictional
                playlist.
        """
        self.error = error
        self.requests: list[PlaylistRequest] = []

    def run(self, request: PlaylistRequest) -> FinalPlaylist:
        """Record the request, then return the playlist or raise the error.

        Args:
            request: The validated playlist request.

        Returns:
            The fictional playlist.
        """
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return make_playlist()


def make_client(workflow: FakeWorkflow, jobs: JobStore | None = None) -> TestClient:
    """Build a client for an app with the playlist routes over a fake workflow.

    Args:
        workflow: The workflow the routes run.
        jobs: The job store; an empty one when omitted. Pass one to set up jobs
            in a given state.

    Returns:
        A client. It finishes a job's background task before it returns the
        response of the request that started it.
    """
    app = FastAPI()
    store = JobStore() if jobs is None else jobs
    app.include_router(create_router(Settings(_env_file=None), workflow, store))
    return TestClient(app)
