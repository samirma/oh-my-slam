"""Cancel (``DELETE /api/jobs/{id}``, map.md §3 Cancel) and job retention (api.md §4:
24 hours after a job ends, whatever versions are kept)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from oh_my_slam.service import schema
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import JOB_KEEP_S, Job, JobCancelledError, Jobs
from oh_my_slam.service.store import Store
from tests.unit.test_service_console import Console, ui  # noqa: F401


def _until(cond: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


# -- cancel --------------------------------------------------------------------------------------


def test_a_queued_job_is_cancelled_at_once_and_never_runs(tmp_path: Path) -> None:
    ran: list[str] = []
    jobs = Jobs(tmp_path, lambda job, changed: ran.append(job.id))
    job = jobs.submit("m", None)  # no worker: it stays queued
    out = jobs.cancel(job.id)
    assert out is job and job.state == "cancelled" and job.ended is not None
    assert not job.active and job.eta_s == 0.0
    assert json.loads((tmp_path / f"{job.id}.json").read_text())["state"] == "cancelled"
    assert schema.problems("Job", jobs.view(job)) == []
    jobs.start()
    jobs.stop(10)
    assert ran == []  # the worker skips it
    with pytest.raises(ApiError) as e:
        jobs.cancel("nope")
    assert e.value.code == "job_not_found"


def test_a_job_cancelled_while_its_map_is_held_never_starts(tmp_path: Path) -> None:
    ran: list[str] = []
    jobs = Jobs(tmp_path, lambda job, changed: ran.append(job.id))
    jobs.start()
    try:
        with jobs.holding("m"):
            job = jobs.submit("m", None)
            _until(jobs._queue.empty)  # the worker took it and waits for the hold
            time.sleep(0.05)
            jobs.cancel(job.id)
            assert job.state == "cancelled"
    finally:
        jobs.stop(10)
    assert ran == []


def test_a_running_job_ends_cancelled_at_its_next_checkpoint(tmp_path: Path) -> None:
    started, go = threading.Event(), threading.Event()
    committed: list[str] = []

    def runner(job: Job, changed: Any) -> None:
        job.state = "registering"
        changed()
        started.set()
        go.wait(10)
        job.progress = 0.5
        changed()  # the checkpoint: JobCancelledError
        committed.append(job.id)

    jobs = Jobs(tmp_path, runner)
    jobs.start()
    try:
        job = jobs.submit("m", None)
        assert started.wait(10)
        out = jobs.cancel(job.id)
        assert out.state == "registering" and job.cancel_requested
        go.set()
        assert asyncio.run(jobs.wait(job.id, 10)).state == "cancelled"
    finally:
        jobs.stop(10)
    assert committed == [] and job.result_version is None and job.ended is not None
    assert schema.problems("Job", jobs.view(job)) == []


def test_a_cancel_past_the_last_checkpoint_or_after_the_end_changes_nothing(tmp_path: Path
                                                                           ) -> None:
    started, go = threading.Event(), threading.Event()

    def runner(job: Job, changed: Any) -> None:
        job.state = "registering"
        changed()
        job.checkpoint(commit=True)  # what the updater does just before its commit
        started.set()
        go.wait(10)
        job.result_version, job.state = 1, "committed"
        changed()

    jobs = Jobs(tmp_path, runner)
    jobs.start()
    try:
        job = jobs.submit("m", None)
        assert started.wait(10)
        # answered at once, never waiting (api.md §4): the job still registering, as it will
        # end committed, the cancel changing nothing
        assert jobs.cancel(job.id).state == "registering"
        assert not job.cancel_requested
        go.set()
        assert asyncio.run(jobs.wait(job.id, 10)).state == "committed"
        assert jobs.cancel(job.id).state == "committed"  # ended: as it is
    finally:
        jobs.stop(10)


def test_a_cancel_requested_job_raises_at_a_checkpoint() -> None:
    job = Job("j", "m", time.time(), "registering")
    job.checkpoint()  # nothing requested
    job.cancel_requested = True
    with pytest.raises(JobCancelledError):
        job.checkpoint(commit=True)
    assert not job.committing


def test_delete_job_through_the_api(ui: Console) -> None:  # noqa: F811
    done = ui.update("m", 2)
    assert done["state"] == "committed"
    r = ui.http.delete(f"/api/jobs/{done['job_id']}")
    assert r.status_code == 200, r.text
    doc = r.json()
    assert schema.problems("Job", doc) == [] and doc["state"] == "committed"
    assert ui.get("/api/jobs/nope", status=404)["error"]["code"] == "job_not_found"
    r = ui.http.delete("/api/jobs/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "job_not_found"
    paths = ui.http.get("/api/openapi.json").json()["paths"]
    assert "delete" in paths["/api/jobs/{id}"] and "get" in paths["/api/jobs/{id}"]


def test_a_cancelled_update_commits_nothing(ui: Console, monkeypatch: pytest.MonkeyPatch  # noqa: F811
                                           ) -> None:
    """Through the updater: a cancel requested during registration ends the job ``cancelled``
    at its last checkpoint, before the commit; the map keeps its versions."""
    first = ui.update("m", 2)
    jobs = ui.service.jobs
    real = Job.checkpoint

    def cancel_then_check(self: Job, commit: bool = False) -> None:
        if commit:
            jobs.cancel(self.id)  # the request arrives just before the commit
        real(self, commit)

    monkeypatch.setattr(Job, "checkpoint", cancel_then_check)
    second = ui.update("m", 2, start=2)
    assert second["state"] == "cancelled" and second["result_version"] is None
    assert ui.service.store.latest("m") == first["result_version"]


def test_a_cancel_after_the_fusion_ends_a_prior_first_job_with_its_quality(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §4, map.md §4 on the prior-first engine: a cancel that arrives as the job fuses
    ends it at the very next checkpoint it reaches, none skipped, and that one is its last, so
    the job, whose registration completed, reports its quality."""
    from starlette.testclient import TestClient

    from oh_my_slam.service import prior_first as pf
    from oh_my_slam.service.app import Service, create_app
    from oh_my_slam.service.timings import Timings
    from oh_my_slam.service.update import Updater
    from tests.fakes.service import FakeBackend, FakeInference
    from tests.synth.room import base_pose
    from tests.unit.test_service_api import Client
    from tests.unit.test_service_prior_first import CAM, frames_for

    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    jobs = Jobs(store.jobs, Updater(store, backend, Timings()))
    jobs.start()
    fuse, check = pf.fuse_objects, Job.checkpoint
    pending: list[bool] = []

    def cancel_while_fusing(*a: Any, **k: Any) -> Any:
        assert jobs.running is not None
        jobs.cancel(jobs.running)
        return fuse(*a, **k)

    def counted(self: Job, commit: bool = False) -> None:
        if self.cancel_requested:
            pending.append(commit)
        check(self, commit)

    monkeypatch.setattr(pf, "fuse_objects", cancel_while_fusing)
    monkeypatch.setattr(Job, "checkpoint", counted)
    service = Service(store, jobs, FakeInference(), backend.require_inference, version="test")
    with TestClient(create_app(service)) as http:
        c = Client(http, backend, service)
        fr, files = frames_for(c, [base_pose(0), base_pose(20)], tag="a")
        job = c.update("m", fr, files, cameras={"cam": CAM})
    jobs.stop(10)
    assert job["state"] == "cancelled" and job["result_version"] is None
    assert job["quality"] is not None and [i["status"] for i in job["inputs"]] == [
        "registered"] * 2
    assert pending == [True]  # one checkpoint after the cancel, the last: it ended the job
    assert not store.latest("m")


# -- retention (api.md §4) -----------------------------------------------------------------------


def test_jobs_are_kept_a_day_whatever_versions_are_kept(tmp_path: Path) -> None:
    now = time.time()
    old = now - 1.5 * JOB_KEEP_S
    jobs = Jobs(tmp_path, lambda job, changed: None)
    for j in (Job("gone", "m", old, "committed", result_version=3, ended=old),
              Job("nothing", "p", old, "rejected", ended=old),
              Job("young", "m", now, "committed", result_version=4, ended=now - 0.9 * JOB_KEEP_S)):
        (tmp_path / f"{j.id}.json").write_text(json.dumps(j.record()))
    jobs.load()
    assert sorted(jobs._jobs) == ["young"]
    assert not (tmp_path / "gone.json").exists() and (tmp_path / "young.json").exists()
    assert [e["job_id"] for e in jobs.entries(None, 50)[0]] == ["young"]
    jobs.get("young").ended = old  # its day passes: gone at once, its file at the next submit
    assert jobs.entries(None, 50) == ([], False)
    with pytest.raises(ApiError) as e:
        jobs.get("young")
    assert e.value.code == "job_not_found" and "24 hours" in e.value.message
    assert (tmp_path / "young.json").exists()
    jobs.submit("m", None)
    assert "young" not in jobs._jobs and not (tmp_path / "young.json").exists()


def test_a_kept_version_may_name_a_job_no_longer_kept(ui: Console) -> None:  # noqa: F811
    job = ui.update("m", 2)
    ui.service.jobs.get(job["job_id"]).ended = time.time() - 2 * JOB_KEEP_S
    (v,) = ui.get("/api/maps/m/versions", "Versions")["versions"]
    assert v["job_id"] == job["job_id"]
    assert ui.get(f"/api/jobs/{v['job_id']}", status=404)["error"]["code"] == "job_not_found"
