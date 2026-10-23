"""The job shapes the playlist API returns."""

from datetime import datetime
from enum import StrEnum

from pydantic import ConfigDict

from pop_can.playlist.models import FinalPlaylist, StrictModel


class JobStatus(StrEnum):
    """Where a playlist job is in its life.

    A job is ``PENDING`` until the workflow starts, ``RUNNING`` while it works,
    and ends as ``COMPLETED`` (it has a playlist) or ``FAILED`` (it has an error).
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class JobError(StrictModel):
    """Why a job ended without a playlist. Safe to show to the user.

    Attributes:
        code: A short name for the reason, such as ``not_enough_songs``.
        message: What went wrong, with no secrets or provider replies.
        retryable: Whether sending the same request again later may succeed.
    """

    code: str
    message: str
    retryable: bool


class Job(StrictModel):
    """One playlist job, as stored and as returned by the API.

    The job id is also the request id that tags the job's logs and traces.

    Attributes:
        job_id: The job's unguessable id.
        status: Where the job is in its life.
        created_at: When the job was created.
        updated_at: When the job last changed.
        playlist: The playlist; set only when the job is ``COMPLETED``.
        error: Why there is no playlist; set only when the job is ``FAILED``.
    """

    model_config = ConfigDict(frozen=True)

    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    playlist: FinalPlaylist | None = None
    error: JobError | None = None
