"""Update jobs (map.md §3, minimal until O3): created at once, run one at a time by a background
worker, never cancelled by a client disconnect.

States: ``queued`` → ``registering`` → ``committed``, or ``rejected`` (the quality gate or a
hard limit), ``cancelled`` (``DELETE /api/jobs/{id}``) or ``failed`` (an error). A job commits
one version. A cancel ends a queued job at once; a running one ends at its next checkpoint
(each ``changed()``, and just before its commit), committing nothing; once the job commits, a
cancel changes nothing (map.md §3 Cancel: there is no fusion phase to stop). Each job is kept as
``<data>/oms/jobs/<id>.json``, rewritten at every change, for ``JOB_KEEP_S`` after it ends and as
long as a version it committed is kept (api.md §4, oms/2.20); one that was running when the
service stopped is ``failed`` when it starts again."""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.core.log import get_logger, log_context
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.schema import SCHEMA_VERSION
from oh_my_slam.service.store import read_scale, utc

log = get_logger("oh_my_slam.service.jobs")

JOB_KEEP_S = 24 * 3600.0  # at least 24 hours after a job ends (api.md §4)
MAX_WAIT_S = 30.0
ACTIVE = ("queued", "registering", "fusing")
STATUSES = ("registered", "provisional", "kept_at_prior", "rejected")  # an input's (api.md §4)
# the fields a ``JobEntry`` (api.md §10) takes from the ``Job`` body as they are
ENTRY_KEYS = ("job_id", "map", "state", "progress", "eta_s", "created_at", "ended_at",
              "base_version", "provisional_version", "result_version", "latest_version")


_CANCEL = threading.Lock()  # a cancel request against a job's commit (``Job.checkpoint``)


class JobCancelledError(Exception):
    """A running job whose cancel was requested, at a checkpoint: it ends ``cancelled``."""


@dataclass
class Job:
    id: str
    map: str
    created: float
    state: str = "queued"
    progress: float = 0.0
    eta_s: float | None = None
    base_version: int | None = None
    result_version: int | None = None
    inputs: list[dict[str, Any]] | None = None
    quality: dict[str, Any] | None = None
    scale_source: str | None = None
    scale_sigma_rel: float | None = None
    timings_s: dict[str, float] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    ended: float | None = None
    frames: int = 0  # frames sent
    focal_warnings: list[dict[str, Any]] = field(default_factory=list)  # ``focal_check``
    camera_only: int = 0  # ... of them for the multi-view engine (``prior_first.none_engine``)
    classes: dict[str, int] = field(default_factory=dict)  # ... by fusion class (``timings``)
    keyframes: int = 0  # the map's keyframes when it was queued
    started: float | None = None
    # the request, kept while the job runs (not part of the body)
    work: Any = None
    # the job as it was queued: the 202 answer, even when the worker has already started it
    queued_view: dict[str, Any] | None = None
    cancel_requested: bool = False  # ``DELETE /api/jobs/{id}`` while it ran
    committing: bool = False  # past its last checkpoint: a cancel changes nothing

    @property
    def active(self) -> bool:
        return self.state in ACTIVE

    def checkpoint(self, commit: bool = False) -> None:
        """``JobCancelledError`` when a cancel was requested and the job has not committed; with
        ``commit``, the job's last checkpoint, just before its commit: a cancel requested after
        it changes nothing. Once its registration is complete a job has no other checkpoint: a
        cancel then stops its fusion between two keyframes (``cancelling``) and ends it there,
        with its quality report (map.md §4)."""
        with _CANCEL:
            if self.cancel_requested and not self.committing:
                raise JobCancelledError(self.id)
            self.committing = self.committing or commit

    def cancelling(self) -> bool:
        """Whether a cancel was requested and the job's last checkpoint will end it: what is
        left of its fusion is not worth a step (map.md §3 Cancel)."""
        return self.cancel_requested and not self.committing

    def body(self) -> dict[str, Any]:
        """The ``Job`` body."""
        return {
            "schema": SCHEMA_VERSION, "job_id": self.id, "map": self.map, "state": self.state,
            "progress": self.progress, "eta_s": self.eta_s, "created_at": utc(self.created),
            "base_version": self.base_version, "provisional_version": None,
            "result_version": self.result_version, "latest_version": self.result_version,
            "ended_at": None if self.ended is None else utc(self.ended), "inputs": self.inputs,
            "quality": self.quality, "scale_source": self.scale_source,
            "scale_sigma_rel": self.scale_sigma_rel, "timings_s": self.timings_s,
            "error": self.error,
            **({"focal_warnings": self.focal_warnings} if self.focal_warnings else {}),
        }

    def record(self) -> dict[str, Any]:
        return {**self.body(), "created": self.created, "ended": self.ended,
                "frames": self.frames}

    @staticmethod
    def from_record(d: dict[str, Any]) -> Job:
        d = read_scale(dict(d))
        return Job(d["job_id"], d["map"], float(d["created"]), d["state"], float(d["progress"]),
                   d["eta_s"], d.get("base_version"), d["result_version"], d["inputs"],
                   d["quality"], d.get("scale_source"), d.get("scale_sigma_rel"),
                   d.get("timings_s", {}), d["error"], d.get("ended"), int(d.get("frames", 0)),
                   focal_warnings=d.get("focal_warnings", []))


Runner = Callable[[Job, Callable[[], None]], None]


def job_summary(job: Job) -> dict[str, Any] | None:
    """The service log's one line of an ended update job (README "Service log"): its id, map,
    state and versions, ``quality.drift_correction``, and per input its name, status, committed
    ``sigma_pos_m`` / ``sigma_rot_deg``, its prior's kind and sigmas (as used: the trust's
    defaults for one sent without) and its ``prior_residual_*``; a client joins it with its own
    truth on the job id and the input names to measure sigma containment. None for a job
    without inputs."""
    from oh_my_slam.mapping.anchor import prior_sigmas

    if job.inputs is None:
        return None
    priors = {f.name: f.prior for f in getattr(job.work, "frames", None) or []}
    rows = []
    for r in job.inputs:
        p = priors.get(r["name"])
        sp, sr = prior_sigmas(p) if p is not None and p.get("trust") in (
            "metric", "drifting") else (None, None)
        rows.append({"name": r["name"], "status": r["status"], "sigma_pos_m": r["sigma_pos_m"],
                     "sigma_rot_deg": r["sigma_rot_deg"],
                     "prior": None if p is None else p.get("trust"),
                     "prior_sigma_pos_m": sp, "prior_sigma_rot_deg": sr,
                     "prior_sigma_tilt_deg": None if p is None else p.get("sigma_tilt_deg"),
                     "prior_residual_m": r["prior_residual_m"],
                     "prior_residual_deg": r["prior_residual_deg"],
                     "prior_residual_sent_m": r.get("prior_residual_sent_m"),
                     "prior_residual_sent_deg": r.get("prior_residual_sent_deg")})
    q = job.quality or {}
    return {"job_id": job.id, "map": job.map, "state": job.state,
            "base_version": job.base_version, "result_version": job.result_version,
            "drift_correction": q.get("drift_correction"), "inputs": rows}


class Jobs:
    """The jobs of a service and its worker. ``runner(job, changed)`` runs a job, updating its
    fields and calling ``changed()`` after each state change; it ends the job in a final state
    (an exception fails it as ``internal``)."""

    def __init__(self, folder: Path, runner: Runner,
                 predict: Callable[..., float] = lambda *a: 0.0,
                 committed: Callable[[str], set[str]] = lambda name: set()) -> None:
        self.folder = folder
        self.runner = runner
        self.predict = predict  # seconds an update of so many frames (camera-only) takes
        # the ids of the jobs that committed a kept version of a map (``Store.kept_job_ids``):
        # such a job is kept as long as that version is (api.md §4, oms/2.20)
        self.committed = committed
        self._jobs: dict[str, Job] = {}
        self._cond = threading.Condition()
        # the long polls waiting now (``wait``): each one's event loop and wake-up
        self._polls: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self.running: str | None = None
        # maps whose jobs do not start now: the reverts holding each (``holding``)
        self._paused: dict[str, int] = {}

    # -- persistence -----------------------------------------------------------------------------

    def load(self) -> None:
        """The kept jobs of an earlier run: those it left running are failed."""
        now = time.time()
        for p in sorted(self.folder.glob("*.json")):
            try:
                job = Job.from_record(json.loads(p.read_text()))
            except (OSError, ValueError, KeyError, TypeError):
                p.unlink(missing_ok=True)
                continue
            if job.active:
                job.state, job.ended = "failed", now
                job.error = ApiError("internal", "the service stopped while this job ran; "
                                     "send the update again", {"stage": "service_stop"}).body()
                self._save(job)
            self._jobs[job.id] = job
        for jid in self._expired(now):
            del self._jobs[jid]
            (self.folder / f"{jid}.json").unlink(missing_ok=True)

    def _save(self, job: Job) -> None:
        atomic_write_json(self.folder / f"{job.id}.json", job.record())

    def _expired(self, now: float) -> set[str]:
        """The jobs no longer kept: ended more than ``JOB_KEEP_S`` ago, and none of the versions
        they committed is kept (the version store's index names its job)."""
        old = [j for j in self._jobs.values() if j.ended is not None and now - j.ended > JOB_KEEP_S]
        kept: dict[str, set[str]] = {}
        out = set()
        for j in old:
            if j.result_version is not None and j.map not in kept:
                kept[j.map] = self.committed(j.map)
            if j.id not in kept.get(j.map, set()):
                out.add(j.id)
        return out

    def _expire(self) -> None:
        for jid in self._expired(time.time()):
            del self._jobs[jid]
            (self.folder / f"{jid}.json").unlink(missing_ok=True)

    # -- jobs ------------------------------------------------------------------------------------

    def submit(self, map_name: str, work: Any, frames: int = 0, camera_only: int = 0,
               classes: dict[str, int] | None = None, keyframes: int = 0) -> Job:
        job = Job(uuid.uuid4().hex[:16], map_name, time.time(), work=work, frames=frames,
                  camera_only=camera_only, classes=dict(classes or {}), keyframes=keyframes)
        with self._cond:
            self._expire()
            self._jobs[job.id] = job
            job.eta_s = self._eta(job)
            self._save(job)
            job.queued_view = self.view(job)
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Job:
        with self._cond:
            job = self._jobs.get(job_id)
        if job is None:
            raise ApiError("job_not_found", f"no job {job_id!r} (jobs are kept for 24 hours "
                           "after they end, and while a version they committed is kept)",
                           {"job_id": job_id})
        return job

    def first_gravity(self, job_id: str | None) -> float | None:
        """``quality.prior_gravity_deg`` of a kept job, None without one."""
        with self._cond:
            job = self._jobs.get(job_id or "")
            angle = ((job.quality if job else None) or {}).get("prior_gravity_deg")
        return None if angle is None else float(angle)

    def _remaining(self, job: Job, now: float) -> float:
        own = self.predict(job.frames, job.camera_only, job.classes, job.keyframes)
        return max(0.0, own - (now - job.started)) if job.started is not None else own

    def _eta(self, job: Job) -> float:
        """Seconds until ``job`` ends: the jobs ahead of it and its own predicted duration."""
        if not job.active:
            return 0.0
        now = time.time()
        if job.state != "queued":
            return round(self._remaining(job, now), 1)
        ahead = sum(self._remaining(j, now) for j in self._jobs.values()
                    if j.active and j is not job and (j.state != "queued" or j.created < job.created))
        return round(ahead + self._remaining(job, now), 1)

    def view(self, job: Job) -> dict[str, Any]:
        """The ``Job`` body with its current ``eta_s``."""
        with self._cond:
            job.eta_s = self._eta(job)
            return job.body()

    def cancel(self, job_id: str) -> Job:
        """Cancel a job (``DELETE /api/jobs/{id}``, map.md §3): a queued one ends ``cancelled``
        at once; a running one at its next checkpoint (``Job.checkpoint``), committing nothing;
        an ended one, or one past its last checkpoint, is left as it is."""
        job = self.get(job_id)
        with self._cond:
            if job.state == "queued" and self.running != job.id:
                job.state = "cancelled"
                job.ended = time.time()
                job.eta_s = 0.0
                self._save(job)
                self._notify()
            elif job.active:
                with _CANCEL:
                    job.cancel_requested = not job.committing
        if job.cancel_requested:
            log.info("job %s: cancel requested while %s", job.id, job.state)
        return job

    def changed(self, job: Job) -> None:
        if job.active:  # a checkpoint of a running job (``cancel``)
            job.checkpoint()
        with self._cond:
            if not job.active and job.ended is None:
                job.ended = time.time()
            job.eta_s = self._eta(job)
            self._save(job)
            self._notify()

    def _notify(self) -> None:
        """A job's state changed (called under ``_cond``): wake the worker and the polls."""
        self._cond.notify_all()
        for loop, woken in self._polls:
            with contextlib.suppress(RuntimeError):  # a loop closed under its poll
                loop.call_soon_threadsafe(woken.set)

    async def wait(self, job_id: str, wait_s: float) -> Job:
        """The job once its state differs from the current one, or after ``wait_s``; at once
        when it has ended (committed, rejected, cancelled or failed: its state never changes).
        It waits on the event loop: however many clients poll, they take no thread from the
        reads (high_level_spec.md §8: reads never wait for an update)."""
        job = self.get(job_id)
        loop = asyncio.get_running_loop()
        woken = asyncio.Event()
        poll = (loop, woken)
        deadline = loop.time() + min(max(wait_s, 0.0), MAX_WAIT_S)
        with self._cond:
            state = job.state
            self._polls.add(poll)
        try:
            while job.active and job.state == state and (left := deadline - loop.time()) > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(woken.wait(), left)
                woken.clear()
        finally:
            with self._cond:
                self._polls.discard(poll)
        return job

    def map_names(self) -> set[str]:
        """The maps that have a queued or running job."""
        with self._cond:
            return {j.map for j in self._jobs.values() if j.active}

    def entries(self, map_name: str | None, limit: int) -> tuple[list[dict[str, Any]], bool]:
        """The job list (api.md §10): the kept jobs (of ``map_name`` only, when given) as
        ``JobEntry`` bodies, newest ``created_at`` first, at most ``limit``; and whether the
        limit cut the list. Reading it deletes nothing."""
        with self._cond:
            gone = self._expired(time.time())
            kept = sorted((j for j in self._jobs.values()
                           if (map_name is None or j.map == map_name) and j.id not in gone),
                          key=lambda j: -j.created)
            return [self._entry(j) for j in kept[:limit]], len(kept) > limit

    def _entry(self, job: Job) -> dict[str, Any]:
        """A job's ``JobEntry``: the job without its inputs, quality, focal
        warnings and timings."""
        b = self.view(job)
        q = job.quality
        return {**{k: b[k] for k in ENTRY_KEYS},
                "frames": job.frames if job.inputs is None else len(job.inputs),
                "statuses": None if job.inputs is None else {
                    s: sum(i["status"] == s for i in job.inputs) for s in STATUSES},
                "accepted": None if q is None else q.get("accepted"),
                "failed_checks": [] if q is None else list(q.get("failed_checks") or []),
                "error_code": None if job.error is None else job.error.get("code")}

    def active_for(self, map_name: str) -> Job | None:
        """The map's running job, else its oldest queued one."""
        with self._cond:
            mine = sorted((j for j in self._jobs.values() if j.map == map_name and j.active),
                          key=lambda j: (j.state == "queued", j.created))
        return mine[0] if mine else None

    def active_jobs(self, map_name: str) -> list[Job]:
        """The map's queued and running jobs, oldest first."""
        with self._cond:
            return sorted((j for j in self._jobs.values() if j.map == map_name and j.active),
                          key=lambda j: j.created)

    @contextlib.contextmanager
    def holding(self, map_name: str) -> Iterator[None]:
        """No job of the map starts while held (a revert, api.md §5); ``map_busy`` while one is
        registering or fusing, never for queued ones: they wait, then start from what was
        committed. Holds nest (two reverts of a map): jobs start once the last ends."""
        with self._cond:
            job = self._jobs.get(self.running) if self.running else None
            if job is not None and job.map == map_name and job.active:
                raise ApiError("map_busy", f"job {job.id} of map {map_name!r} is {job.state}; "
                               "revert once it has ended", {"job_id": job.id,
                                                            "state": job.state})
            self._paused[map_name] = self._paused.get(map_name, 0) + 1
        try:
            yield
        finally:
            with self._cond:
                left = self._paused.pop(map_name) - 1
                if left:
                    self._paused[map_name] = left
                self._cond.notify_all()

    def queued(self) -> list[Job]:
        with self._cond:
            return sorted((j for j in self._jobs.values() if j.state == "queued"),
                          key=lambda j: j.created)

    # -- worker ----------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._work, name="oms-jobs", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Stop the worker after the job it runs (queued jobs stay queued: they fail at the next
        start)."""
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout)

    def _work(self) -> None:
        while (jid := self._queue.get()) is not None:
            job = self._jobs.get(jid)
            if job is None or job.state != "queued":
                continue
            with self._cond:
                while job.map in self._paused:
                    self._cond.wait()
                if job.state != "queued":  # cancelled while it waited
                    continue
                self.running = jid
            job.started = time.time()
            with log_context(f"job {jid}"):  # every line it logs carries its id
                self._run(job)

    def _run(self, job: Job) -> None:
        """One job on the worker (``_work``), then its summary line (``job_summary``)."""
        jid = job.id
        try:
            try:
                self.runner(job, lambda j=job: self.changed(j))  # type: ignore[misc]
            except JobCancelledError:
                log.info("job %s cancelled while %s", jid, job.state)
                job.state = "cancelled"
            except Exception as exc:  # a bug: the job fails, the worker goes on
                log.exception("job %s failed", jid)
                job.state = "failed"
                job.error = ApiError("internal", f"internal error: {type(exc).__name__}: {exc}",
                                     {"stage": "job"}).body()
            summary = job_summary(job)
            if summary is not None:
                log.info("job summary %s", json.dumps(summary, separators=(",", ":")))
        finally:
            job.work = None
            self.running = None
            if job.active:  # a runner that returned without ending the job
                job.state = "failed"
                job.error = ApiError("internal", "the job ended without a result",
                                     {"stage": "job"}).body()
            self.changed(job)
