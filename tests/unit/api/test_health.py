"""Tests for the application factory and the health route."""

from fastapi.testclient import TestClient

from pop_can.api.app import create_app
from pop_can.config import Settings
from tests.unit.api.fakes import FakeWorkflow


def test_health_says_ok() -> None:
    client = TestClient(create_app(Settings(_env_file=None), FakeWorkflow()))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_the_factory_does_not_run_the_workflow() -> None:
    workflow = FakeWorkflow()

    TestClient(create_app(Settings(_env_file=None), workflow)).get("/health")

    assert workflow.requests == []
