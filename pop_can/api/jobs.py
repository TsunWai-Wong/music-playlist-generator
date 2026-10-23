"""An in-memory store of playlist jobs.

The store lives in one process. Jobs are lost when the process stops, other
workers cannot see them, and finished jobs are never removed. That is enough for
a single-process MVP; a durable queue is later work.
"""

from datetime import UTC, datetime
from threading import Lock

from pop_can.api.models import Job, JobError, JobStatus
from pop_can.monitoring import new_request_id
from pop_can.playlist.models import FinalPlaylist


class UnknownJobError(KeyError):
    """No job has the given id."""


class InvalidTransitionError(ValueError):
    """A job was asked to change in a way its status does not allow."""


class JobStore:
    """Hold jobs by id and move each one through its life.

    A job goes ``PENDING`` to ``RUNNING`` to ``COMPLETED`` or ``FAILED``. Jobs
    are immutable; every change replaces the stored job, under a lock, so
    threads never see a half-changed job.
    """

    def __init__(self) -> None:
        """Create an empty store."""
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()

    def create(self) -> Job:
        """Add a new ``PENDING`` job.

        Returns:
            The new job.
        """
        now = datetime.now(UTC)
        job = Job(
            job_id=new_request_id(),
            status=JobStatus.PENDING,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job:
        """Return a job.

        Args:
            job_id: The job's id.

        Returns:
            The job as it is now.

        Raises:
            UnknownJobError: If no job has this id.
        """
        with self._lock:
            return self._find(job_id)

    def start(self, job_id: str) -> Job:
        """Move a ``PENDING`` job to ``RUNNING``.

        Args:
            job_id: The job's id.

        Returns:
            The changed job.

        Raises:
            UnknownJobError: If no job has this id.
            InvalidTransitionError: If the job is not ``PENDING``.
        """
        return self._change(job_id, JobStatus.PENDING, JobStatus.RUNNING)

    def complete(self, job_id: str, playlist: FinalPlaylist) -> Job:
        """Move a ``RUNNING`` job to ``COMPLETED`` with its playlist.

        Args:
            job_id: The job's id.
            playlist: The finished playlist.

        Returns:
            The changed job.

        Raises:
            UnknownJobError: If no job has this id.
            InvalidTransitionError: If the job is not ``RUNNING``.
        """
        return self._change(
            job_id, JobStatus.RUNNING, JobStatus.COMPLETED, playlist=playlist
        )

    def fail(self, job_id: str, error: JobError) -> Job:
        """Move a ``RUNNING`` job to ``FAILED`` with its error.

        Args:
            job_id: The job's id.
            error: Why the job has no playlist.

        Returns:
            The changed job.

        Raises:
            UnknownJobError: If no job has this id.
            InvalidTransitionError: If the job is not ``RUNNING``.
        """
        return self._change(job_id, JobStatus.RUNNING, JobStatus.FAILED, error=error)

    def _find(self, job_id: str) -> Job:
        """Look a job up. The caller holds the lock.

        Args:
            job_id: The job's id.

        Returns:
            The job.

        Raises:
            UnknownJobError: If no job has this id.
        """
        try:
            return self._jobs[job_id]
        except KeyError:
            raise UnknownJobError(job_id) from None

    def _change(
        self,
        job_id: str,
        expected: JobStatus,
        status: JobStatus,
        playlist: FinalPlaylist | None = None,
        error: JobError | None = None,
    ) -> Job:
        """Replace a job with a changed copy, if it has the expected status.

        Args:
            job_id: The job's id.
            expected: The status the job must have now.
            status: The status the job gets.
            playlist: The playlist to store, if any.
            error: The error to store, if any.

        Returns:
            The changed job.

        Raises:
            UnknownJobError: If no job has this id.
            InvalidTransitionError: If the job does not have the expected status.
        """
        with self._lock:
            job = self._find(job_id)
            if job.status is not expected:
                raise InvalidTransitionError(
                    f"job {job_id} is {job.status.value}, not {expected.value}"
                )
            changed = job.model_copy(
                update={
                    "status": status,
                    "updated_at": datetime.now(UTC),
                    "playlist": playlist,
                    "error": error,
                }
            )
            self._jobs[job_id] = changed
            return changed
