"""The routes of the playlist API.

A client posts the playlist form and gets a job back at once. The workflow runs
in the background, and the client polls the job until it is completed or failed.
"""

import logging
from typing import Protocol

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import ValidationError

from pop_can.api.jobs import JobStore, UnknownJobError
from pop_can.api.models import Job, JobError
from pop_can.config import Settings
from pop_can.monitoring import bind_request_id, log_event
from pop_can.playlist import PlaylistFormInput, PlaylistRequest, normalize_form_input
from pop_can.playlist.models import FinalPlaylist
from pop_can.playlist.stages import WorkflowFailed

logger = logging.getLogger(__name__)

INTERNAL_ERROR = JobError(
    code="internal_error",
    message="Something went wrong while making the playlist. Please try again.",
    retryable=True,
)


class Workflow(Protocol):
    """Anything that turns a playlist request into a playlist."""

    def run(self, request: PlaylistRequest) -> FinalPlaylist:
        """Generate a playlist.

        Args:
            request: The validated playlist request.

        Returns:
            The playlist.

        Raises:
            WorkflowFailed: If no playlist could be made.
        """
        ...


def describe_errors(error: ValidationError) -> list[dict[str, object]]:
    """List the problems of an invalid form in the shape FastAPI uses for 422.

    Args:
        error: The error raised while normalizing the form.

    Returns:
        One entry per problem, with ``loc`` (starting with ``body``), ``msg`` and
        ``type``. The values the user typed are not echoed.
    """
    return [
        {
            "loc": ["body", *problem["loc"]],
            "msg": problem["msg"].removeprefix("Value error, "),
            "type": problem["type"],
        }
        for problem in error.errors(
            include_url=False, include_context=False, include_input=False
        )
    ]


def run_job(
    job_id: str, request: PlaylistRequest, workflow: Workflow, jobs: JobStore
) -> None:
    """Run the workflow for a job and store the outcome.

    The job always ends ``COMPLETED`` or ``FAILED``. A failure the workflow
    reports keeps its code and message; any other error is logged and the user
    sees a general message, so internal details never leave the server.

    Args:
        job_id: The job to run. It is also the request id of its logs and traces.
        request: The validated playlist request.
        workflow: The workflow to run.
        jobs: The store holding the job.
    """
    jobs.start(job_id)
    with bind_request_id(job_id):
        try:
            playlist = workflow.run(request)
        except WorkflowFailed as failure:
            log_event(
                logger,
                logging.WARNING,
                "playlist_job_failed",
                code=failure.code.value,
                retryable=failure.retryable,
            )
            jobs.fail(
                job_id,
                JobError(
                    code=failure.code.value,
                    message=str(failure),
                    retryable=failure.retryable,
                ),
            )
        except Exception:
            logger.exception("playlist_job_crashed")
            jobs.fail(job_id, INTERNAL_ERROR)
        else:
            jobs.complete(job_id, playlist)


def create_router(settings: Settings, workflow: Workflow, jobs: JobStore) -> APIRouter:
    """Build the routes over a workflow and a job store.

    Args:
        settings: Settings that supply the request limits.
        workflow: The workflow that makes playlists.
        jobs: The store that holds the jobs.

    Returns:
        The router with the health, create and status routes.
    """
    router = APIRouter()

    @router.get("/health")
    def health() -> dict[str, str]:
        """Say that the API is running.

        Returns:
            A fixed ``ok`` status. It does not check the services behind the API;
            ``scripts.check_services`` does.
        """
        return {"status": "ok"}

    @router.post("/api/playlists", status_code=202)
    def create_playlist(
        form: PlaylistFormInput, background_tasks: BackgroundTasks
    ) -> Job:
        """Start a playlist job from the playlist form.

        Args:
            form: The fields the form posted.
            background_tasks: Runs the workflow after the response is sent.

        Returns:
            The new, ``pending`` job. Poll it by its id.

        Raises:
            HTTPException: With status 422 if the form breaks a request rule.
        """
        try:
            request = normalize_form_input(form, settings)
        except ValidationError as error:
            raise HTTPException(
                status_code=422, detail=describe_errors(error)
            ) from error
        job = jobs.create()
        background_tasks.add_task(run_job, job.job_id, request, workflow, jobs)
        return job

    @router.get("/api/playlists/{job_id}")
    def get_playlist(job_id: str) -> Job:
        """Return a job, with its playlist or error once it has one.

        Args:
            job_id: The id returned when the job was created.

        Returns:
            The job as it is now.

        Raises:
            HTTPException: With status 404 if no job has this id.
        """
        try:
            return jobs.get(job_id)
        except UnknownJobError as error:
            raise HTTPException(
                status_code=404, detail="Playlist job not found."
            ) from error

    return router
