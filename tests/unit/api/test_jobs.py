"""Tests for the in-memory job store."""

import threading

import pytest

from pop_can.api.jobs import InvalidTransitionError, JobStore, UnknownJobError
from pop_can.api.models import JobError, JobStatus
from tests.unit.playlist.test_output_models import make_playlist

ERROR = JobError(code="not_enough_songs", message="Too few songs.", retryable=False)


def test_a_new_job_is_pending_and_has_its_own_id() -> None:
    jobs = JobStore()

    first = jobs.create()
    second = jobs.create()

    assert first.status is JobStatus.PENDING
    assert first.playlist is None
    assert first.error is None
    assert first.job_id != second.job_id
    assert jobs.get(first.job_id) == first


def test_a_job_runs_and_completes_with_its_playlist() -> None:
    jobs = JobStore()
    job = jobs.create()

    running = jobs.start(job.job_id)
    done = jobs.complete(job.job_id, make_playlist())

    assert running.status is JobStatus.RUNNING
    assert done.status is JobStatus.COMPLETED
    assert done.playlist == make_playlist()
    assert done.error is None
    assert done.updated_at >= job.created_at
    assert jobs.get(job.job_id) == done


def test_a_job_runs_and_fails_with_its_error() -> None:
    jobs = JobStore()
    job = jobs.create()
    jobs.start(job.job_id)

    failed = jobs.fail(job.job_id, ERROR)

    assert failed.status is JobStatus.FAILED
    assert failed.error == ERROR
    assert failed.playlist is None


def test_an_unknown_id_is_reported_by_every_method() -> None:
    jobs = JobStore()

    with pytest.raises(UnknownJobError):
        jobs.get("missing")
    with pytest.raises(UnknownJobError):
        jobs.start("missing")
    with pytest.raises(UnknownJobError):
        jobs.complete("missing", make_playlist())
    with pytest.raises(UnknownJobError):
        jobs.fail("missing", ERROR)


def test_a_job_cannot_finish_before_it_starts() -> None:
    jobs = JobStore()
    job = jobs.create()

    with pytest.raises(InvalidTransitionError):
        jobs.complete(job.job_id, make_playlist())
    with pytest.raises(InvalidTransitionError):
        jobs.fail(job.job_id, ERROR)

    assert jobs.get(job.job_id).status is JobStatus.PENDING


def test_a_job_cannot_start_twice() -> None:
    jobs = JobStore()
    job = jobs.create()
    jobs.start(job.job_id)

    with pytest.raises(InvalidTransitionError):
        jobs.start(job.job_id)


def test_a_finished_job_cannot_change() -> None:
    jobs = JobStore()
    completed = jobs.create()
    jobs.start(completed.job_id)
    jobs.complete(completed.job_id, make_playlist())
    failed = jobs.create()
    jobs.start(failed.job_id)
    jobs.fail(failed.job_id, ERROR)

    for job_id in (completed.job_id, failed.job_id):
        with pytest.raises(InvalidTransitionError):
            jobs.start(job_id)
        with pytest.raises(InvalidTransitionError):
            jobs.complete(job_id, make_playlist())
        with pytest.raises(InvalidTransitionError):
            jobs.fail(job_id, ERROR)

    assert jobs.get(completed.job_id).status is JobStatus.COMPLETED
    assert jobs.get(failed.job_id).status is JobStatus.FAILED


def test_two_threads_cannot_both_start_the_same_job() -> None:
    jobs = JobStore()
    job = jobs.create()
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def start() -> None:
        barrier.wait()
        try:
            jobs.start(job.job_id)
        except InvalidTransitionError:
            outcomes.append("refused")
        else:
            outcomes.append("started")

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["refused", "started"]
    assert jobs.get(job.job_id).status is JobStatus.RUNNING
