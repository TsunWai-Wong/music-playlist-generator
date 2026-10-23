"""The FastAPI application.

Run it from the repository root with::

    uv run uvicorn pop_can.api.app:create_default_app --factory

The workflow is built once, when the server starts, and every request shares it.
"""

from fastapi import FastAPI

from pop_can.api.jobs import JobStore
from pop_can.api.routes import Workflow, create_router
from pop_can.config import Settings
from pop_can.monitoring import setup_logging, setup_tracing
from pop_can.playlist.workflow import PlaylistWorkflow


def create_app(settings: Settings, workflow: Workflow) -> FastAPI:
    """Build the application over a workflow.

    Args:
        settings: The application settings.
        workflow: The workflow that makes playlists. Tests pass a fake.

    Returns:
        The application, with an empty job store.
    """
    app = FastAPI(title="Pop Can playlist API")
    app.include_router(create_router(settings, workflow, JobStore()))
    return app


def create_default_app() -> FastAPI:
    """Build the application on the real services the settings name.

    Sets up logging and tracing first, because the workflow's first model call
    needs tracing to be on.

    Returns:
        The application.
    """
    settings = Settings()
    setup_logging()
    setup_tracing()
    return create_app(settings, PlaylistWorkflow.from_settings(settings))
