"""Replay one episode against the API as a fresh map, and record every answer and its timing."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rpl_api import Api, ApiError, Part
from rpl_episode import Episode, Event, Frame
from rpl_geometry import Arr, inv_T
from rpl_images import mime
from rpl_keyframes import Ledger, held, version_read

TERMINAL = {"committed", "rejected", "cancelled", "failed"}
# the gate the skill sends (specs/evaluation.md, C6); an empty accept_if checks nothing
GATE = {"max_residual_m": 0.10, "max_gauge_shift_m": 0.05, "max_displacement_m": 0.10,
        "max_displacement_deg": 3, "max_rejected_share": 0.5}
MAP = "/api/maps/{name}"


@dataclass
class Options:
    wait_s: float = 10.0  # GET /api/jobs/{id}?wait_s= (at most 30)
    probe_interval_s: float = 0.5
    probes: bool = True
    heights: bool = True
    keep: bool = False
    accept_if: dict[str, Any] = field(default_factory=lambda: dict(GATE))  # sent with O9
    grid_cell_m: float = 0.05
    # grid.drops#free_by_rule: the robot radius of the blind_disc footprint grid, read on
    # episodes whose truth gives the worktop's extent
    footprint_radius_m: float = 0.15
    z_band_m: tuple[float, float] = (0.05, 1.8)
    range_scans: int = 5
    job_timeout_s: float = 1800.0
    depth: bool = True  # send v2 depth images with updates
    locate_batch: int = 8
    sigma_pos_m: float = 0.02
    sigma_rot_deg: float = 1.0
    height_sigma_m: float = 0.02
    # the `metric` replay's prior trust per robot kind (default metric), and the share of the
    # distance travelled added to sigma_pos_m (odometry over-counts)
    prior_trust: dict[str, str] = field(default_factory=dict)
    travel_share: dict[str, float] = field(default_factory=lambda: {"base": 0.10})


@dataclass
class JobObs:
    set_key: str
    names: list[str]
    t_start: float
    job_id: str = ""
    t_posted: float = 0.0
    eta_queued: float | None = None
    states: list[tuple[float, str]] = field(default_factory=list)
    t_fusing: float | None = None
    t_readable: float | None = None
    t_end: float | None = None
    job: dict[str, Any] = field(default_factory=dict)
    dry: dict[str, Any] | None = None
    dry_s: float | None = None
    error: str | None = None
    job_id_recorded: str | None = None  # v2: the episode's job
    recorded_s: float | None = None  # v2: its measured time in the episode
    versions_seen: list[tuple[float, int]] = field(default_factory=list)  # job latest_version
    priors: dict[str, dict[str, Any]] = field(default_factory=dict)  # frame name -> prior sent

    def observe(self, t: float, job: dict[str, Any]) -> None:
        self.job = job
        self.states.append((t, str(job["state"])))
        if job.get("latest_version") is not None:
            self.versions_seen.append((t, int(job["latest_version"])))
        if self.t_fusing is None and job["state"] == "fusing":
            self.t_fusing = t
        if self.t_readable is None and (job.get("provisional_version") is not None
                                        or job.get("result_version") is not None):
            self.t_readable = t
        if job["state"] in TERMINAL:
            self.t_end = t


@dataclass
class LocateObs:
    names: list[str]
    response: dict[str, Any]
    seconds: float
    source: str  # plan | fallback


@dataclass
class Record:
    episode: str
    mode: str
    map: str
    capabilities: list[str]
    sent: list[str] = field(default_factory=list)
    jobs: list[JobObs] = field(default_factory=list)
    # the keyframes of each committed version (rpl_keyframes.Ledger.commit)
    frames: dict[int, dict[str, Any]] = field(default_factory=dict)
    shifts: list[dict[str, Any]] = field(default_factory=list)  # frame.shift (Ledger.shifts)
    objects: dict[int, dict[str, Any]] = field(default_factory=dict)
    locates: list[LocateObs] = field(default_factory=list)
    probe_versions: list[tuple[float, int]] = field(default_factory=list)
    consistency: list[bool] = field(default_factory=list)
    busy_locate_s: list[float] = field(default_factory=list)
    idle_locate_s: list[float] = field(default_factory=list)  # per frame of each request
    first_locate_s: float | None = None  # the replay's first idle locate, per frame (warm-up)
    busy_analyse_s: list[float] = field(default_factory=list)
    idle_analyse_s: list[float] = field(default_factory=list)
    # one-frame dry runs (O10), per frame: their C12 latency (high_level_spec.md §12)
    busy_dry_s: list[float] = field(default_factory=list)
    idle_dry_s: list[float] = field(default_factory=list)
    grid: dict[str, Any] | None = None
    grid_s: float | None = None
    grid_band: tuple[float, float] = (0.05, 1.8)
    grids: dict[int, dict[str, Any]] = field(default_factory=dict)  # per committed version
    grid_footprint: dict[str, Any] | None = None  # the final grid with blind_disc footprint
    objects_s: float | None = None
    analyses: list[tuple[str, list[list[float]], dict[str, Any]]] = field(default_factory=list)
    revert_s: float | None = None
    revert_ok: bool | None = None
    summary: dict[str, Any] | None = None
    versions: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    digests: dict[int, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class Replayer:
    def __init__(self, api: Api, episode: Episode, mode: str, capabilities: list[str],
                 map_name: str, options: Options) -> None:
        self.api, self.ep, self.mode, self.opt = api, episode, mode, options
        self.caps = set(capabilities)
        self.rec = Record(episode.id, mode, map_name, sorted(capabilities))
        self.by_name = {f.name: f for f in episode.all_frames()}
        self.path = MAP.format(name=map_name)
        self.ledger = Ledger(self.locate_again if "O5" in self.caps else None)
        self.anchor_run: str | None = None
        self.probe_frame: Frame | None = None
        # analysis.label_match: the truth labels of the objects in a frame's view, sent as
        # labels with the keyframes' analyses (none: no labels)
        self.labels_for: Callable[[Frame], list[str]] | None = None
        # whether the record fixes the map's alignment: its poses are measured up to that version
        self.aligned: Callable[[Record], bool] = lambda rec: False

    # ---- requests -------------------------------------------------------------------------
    def prior_pose(self, f: Frame) -> Arr:
        """The views.json pose in the map frame: the first run's start frame. A later run's
        poses are moved into it through the truth start poses (README "Assumptions")."""
        assert self.anchor_run is not None
        if f.run == self.anchor_run:
            return f.pose
        sp = self.ep.start_poses
        return inv_T(sp[self.anchor_run]) @ sp[f.run] @ f.pose

    def frame_entry_v2(self, f: Frame, entry: dict[str, Any]) -> dict[str, Any]:
        """A v2 frame as the skill sent it: its sidecar prior (prior replay) and height."""
        p = f.prior
        if self.mode == "metric" and p is not None and p.get("trust", "none") != "none":
            prior = {"trust": p["trust"], "T_map_cam": f.pose.tolist()}
            for key in ("sigma_pos_m", "sigma_rot_deg"):
                if p.get(key) is not None:
                    prior[key] = float(p[key])
            entry["prior"] = prior
        else:
            entry["prior"] = {"trust": "none"}
        if self.opt.heights and f.height_m is not None:
            entry["height_above_floor_m"] = f.height_m
            entry["height_sigma_m"] = f.height_sigma_m if f.height_sigma_m is not None \
                else self.opt.height_sigma_m
        return entry

    def frame_entry(self, f: Frame, part: str) -> dict[str, Any]:
        entry: dict[str, Any] = {"name": f.name, "image": part, "camera_id": f.camera_id}
        if self.ep.version == 2:
            return self.frame_entry_v2(f, entry)
        if self.mode == "metric":
            kind = self.ep.kind
            sigma = max(self.opt.sigma_pos_m, self.opt.travel_share.get(kind, 0.0) * f.travel_m)
            entry["prior"] = {"trust": self.opt.prior_trust.get(kind, "metric"),
                              "T_map_cam": self.prior_pose(f).tolist(), "sigma_pos_m": sigma,
                              "sigma_rot_deg": self.opt.sigma_rot_deg}
        else:
            entry["prior"] = {"trust": "none"}
            if self.opt.heights and f.height_m is not None:
                entry["height_above_floor_m"] = f.height_m
                entry["height_sigma_m"] = self.opt.height_sigma_m
        return entry

    def body_and_parts(self, frames: list[Frame],
                       depth: bool = False) -> tuple[dict[str, Any], list[Part]]:
        """The request body and file parts; ``depth`` adds each frame's depth image (updates
        only: locate frames carry none)."""
        parts: list[Part] = []
        entries = []
        for i, f in enumerate(frames):
            data = f.path.read_bytes()
            parts.append((f"f{i}", f.file, data, mime(data)))
            entry = self.frame_entry(f, f"f{i}")
            if depth and self.opt.depth and f.depth_path is not None:
                parts.append((f"d{i}", f.depth_path.name, f.depth_path.read_bytes(),
                              "image/png"))
                entry["depth"] = f"d{i}"
            entries.append(entry)
        cams = {f.camera_id: self.ep.cameras[f.camera_id] for f in frames}
        return {"cameras": cams, "frames": entries}, parts

    # ---- reads ----------------------------------------------------------------------------
    def locate(self, frames: list[Frame], api: Api | None = None) -> tuple[dict[str, Any], float]:
        body, parts = self.body_and_parts(frames)
        res, s = (api or self.api).call("POST", self.path + "/locate", "POST locate", "Locate",
                                        body=body, parts=parts)
        return dict(res), s

    def locate_again(self, names: list[str], version: int) -> list[dict[str, Any]]:
        """Images of earlier updates located in ``version``, without a prior (evaluation.md
        "Keyframe poses")."""
        body, parts = self.body_and_parts([self.by_name[n] for n in names])
        for entry in body["frames"]:
            entry["prior"] = {"trust": "none"}
        res, _ = self.api.call("POST", self.path + "/locate", "POST locate", "Locate",
                               body={**body, "version": version}, parts=parts)
        return list(res["frames"])

    def analyse(self, f: Frame, T_map_cam: list[list[float]] | None = None,
                api: Api | None = None, labels: list[str] | None = None
                ) -> tuple[dict[str, Any], float]:
        data = f.path.read_bytes()
        body: dict[str, Any] = {"image": "image", "camera_id": f.camera_id, "map": self.rec.map,
                                "outputs": ["range_scan"], "z_band_m": list(self.opt.z_band_m)}
        if T_map_cam is not None:
            body["T_map_cam"] = T_map_cam
        if labels:
            body["labels"] = labels
        res, s = (api or self.api).call("POST", "/api/frames/analyse", "POST analyse",
                                        "Analysis", body=body,
                                        parts=[("image", f.file, data, mime(data))])
        return dict(res), s

    def dry_run(self, frames: list[Frame], api: Api | None = None) -> float:
        """A dry run of ``frames`` (O10), its seconds per frame: the C12 latency target is its
        test (high_level_spec.md §12, inference.md), idle and while an update runs."""
        body, parts = self.body_and_parts(frames)
        _, s = (api or self.api).call("POST", self.path + "/updates", "POST dry run", "DryRun",
                                      params={"dry_run": 1}, body=body, parts=parts)
        return s / len(frames)

    def grid_at(self, version: int | None, footprint: bool = False) -> tuple[dict[str, Any], float]:
        lo, hi = self.opt.z_band_m
        params: dict[str, Any] = {"cell_m": self.opt.grid_cell_m, "z_min": lo, "z_max": hi}
        if footprint:
            params.update(blind_disc="footprint", footprint_radius_m=self.opt.footprint_radius_m)
        if version is not None:
            params["version"] = version
        body, s = self.api.call("GET", self.path + "/grid", "GET grid", "Grid", params=params)
        return dict(body), s

    # ---- probes while a job runs -------------------------------------------------------------
    def probe_loop(self, stop: threading.Event) -> None:
        api = self.api.clone()
        while not stop.wait(self.opt.probe_interval_s):
            try:
                v, d = version_read(api, self.path, self.caps)
                with self.rec.lock:
                    self.rec.probe_versions.append((time.monotonic(), v))
                    self.rec.digests.setdefault(v, d)
                if self.probe_frame is not None and "O5" in self.caps:
                    _, s = self.locate([self.probe_frame], api)
                    self.rec.busy_locate_s.append(s)
                if self.probe_frame is not None and "O7" in self.caps:
                    _, s = self.analyse(self.probe_frame, api=api)
                    self.rec.busy_analyse_s.append(s)
                if self.probe_frame is not None and "O10" in self.caps:
                    self.rec.busy_dry_s.append(self.dry_run([self.probe_frame], api))
            except ApiError as e:
                if e.code != "map_not_found":
                    self.rec.warnings.append(f"probe: {e}")

    def check_consistency(self) -> None:
        """Each version a probe read is read again by number: the same content (C3)."""
        with self.rec.lock:
            pending = dict(self.rec.digests)
            self.rec.digests.clear()
        for v, d in sorted(pending.items()):
            try:
                again = version_read(self.api, self.path, self.caps, v)
            except ApiError as e:
                if e.code != "version_gone":
                    raise
                continue
            self.rec.consistency.append(again == (v, d))

    # ---- one update -----------------------------------------------------------------------
    def update(self, event: Event, frames: list[Frame]) -> JobObs:
        body, parts = self.body_and_parts(frames, depth=True)
        if "O9" in self.caps:  # a v2 job keeps its own gate
            gate = event.accept_if if event.accept_if is not None else self.opt.accept_if
            body["accept_if"] = dict(gate)
        obs = JobObs(event.set_key, [f.name for f in frames], time.monotonic(),
                     job_id_recorded=event.job_id, recorded_s=event.measured_s)
        obs.priors = {e["name"]: e["prior"] for e in body["frames"]
                      if e.get("prior", {}).get("trust", "none") != "none"}
        if "O10" in self.caps:
            obs.dry, obs.dry_s = self.api.call("POST", self.path + "/updates", "POST dry run",
                                               "DryRun", params={"dry_run": 1}, body=body,
                                               parts=parts)
        stop = threading.Event()
        prober = threading.Thread(target=self.probe_loop, args=(stop,), daemon=True)
        if self.opt.probes:
            prober.start()
        job: dict[str, Any] = {}
        try:
            obs.t_start = time.monotonic()
            job, _ = self.api.call("POST", self.path + "/updates", "POST updates", "Job",
                                   body=body, parts=parts, ok=(202,))
            obs.t_posted = time.monotonic()
            obs.job_id, obs.eta_queued = str(job["job_id"]), job.get("eta_s")
            obs.observe(obs.t_posted, job)
            cancelled_at: float | None = None
            while job["state"] not in TERMINAL:
                now = time.monotonic()
                if cancelled_at is None and now - obs.t_start > self.opt.job_timeout_s:
                    # a running job may answer still running: it ends at its next checkpoint,
                    # and the client polls for the terminal state (api.md §4)
                    job, _ = self.api.call("DELETE", f"/api/jobs/{obs.job_id}", "DELETE job",
                                           "Job")
                    obs.error = f"timed out after {self.opt.job_timeout_s:.0f} s; cancelled"
                    obs.observe(time.monotonic(), job)
                    cancelled_at = time.monotonic()
                    continue
                if cancelled_at is not None and now - cancelled_at > self.opt.job_timeout_s:
                    break  # the cancel did not end it either
                job, _ = self.api.call("GET", f"/api/jobs/{obs.job_id}", "GET job", "Job",
                                       params={"wait_s": min(30.0, self.opt.wait_s)})
                obs.observe(time.monotonic(), job)
        except ApiError as e:
            obs.error = str(e)
            self.rec.warnings.append(f"update {event.set_key}: {e}")
        finally:
            stop.set()
            if prober.is_alive():
                prober.join()
        self.rec.sent.extend(obs.names)
        self.check_consistency()
        result = job.get("result_version")
        if result is not None:
            self.rec.frames[int(result)] = self.ledger.commit(
                job, lambda n: self.by_name[n].camera_id)
        if result is not None and "O8" in self.caps:
            objs, _ = self.api.call("GET", self.path + "/objects", "GET objects", "Objects",
                                    params={"version": result})
            self.rec.objects[int(result)] = objs
        if result is not None and "O6" in self.caps:  # grid.id_stability: one grid per version
            self.rec.grids[int(result)] = self.grid_at(int(result))[0]
        self.idle_probes(job)
        if result is not None:
            self.rec.shifts += self.ledger.shifts(job)
        return obs

    def idle_probes(self, job: dict[str, Any]) -> None:
        """One-frame locate and analyse while no job runs (C12 idle latency)."""
        good = [i["name"] for i in job.get("inputs") or [] if i["status"] != "rejected"]
        if not good:
            return
        self.probe_frame = self.by_name[good[-1]]
        if "O5" in self.caps:
            _, s = self.locate([self.probe_frame])
            self.idle_locate(s, 1)
        if "O7" in self.caps:
            _, s = self.analyse(self.probe_frame)
            self.rec.idle_analyse_s.append(s)
        if "O10" in self.caps:
            self.rec.idle_dry_s.append(self.dry_run([self.probe_frame]))

    def idle_locate(self, seconds: float, frames: int) -> None:
        """An idle locate's latency per frame of its request (C12); the first one is also kept
        apart, so the warm-up shows."""
        per = seconds / frames
        self.rec.idle_locate_s.append(per)
        if self.rec.first_locate_s is None:
            self.rec.first_locate_s = per

    def plan_locate(self, frames: list[Frame], source: str) -> None:
        try:
            res, s = self.locate(frames)
        except ApiError as e:
            if e.code != "map_not_found":
                raise
            self.rec.warnings.append(f"locate before the map exists: {len(frames)} frames")
            return
        self.rec.locates.append(LocateObs([f.name for f in frames], res, s, source))
        self.idle_locate(s, len(frames))

    # ---- the whole replay -----------------------------------------------------------------
    def run(self) -> Record:
        t0 = time.monotonic()
        aligned = False
        try:
            self.api.call("DELETE", self.path, "DELETE map", None, ok=(204,))
        except ApiError as e:
            if e.code != "map_not_found":
                raise
        for event in self.ep.events:
            frames = self.ep.frames(event)
            if not frames:
                continue
            if event.op == "update":
                if self.anchor_run is None:
                    self.anchor_run = frames[0].run
                self.rec.jobs.append(self.update(event, frames))
                result = self.rec.jobs[-1].job.get("result_version")
                if result is not None and not aligned:
                    self.ledger.place(self.rec.frames[int(result)])
                    aligned = self.aligned(self.rec)
            elif "O5" in self.caps and self.anchor_run is not None:
                self.plan_locate(frames, "plan")
        self.rec.timings_s["replay_s"] = time.monotonic() - t0
        t1 = time.monotonic()
        if self.rec.jobs and any(j.job.get("result_version") for j in self.rec.jobs):
            self.final_reads()
        self.rec.timings_s["final_reads_s"] = time.monotonic() - t1
        if not self.opt.keep:
            try:
                self.api.call("DELETE", self.path, "DELETE map", None, ok=(204,))
            except ApiError as e:
                self.rec.warnings.append(f"delete: {e}")
        self.rec.timings_s["total_s"] = time.monotonic() - t0
        return self.rec

    def final_reads(self) -> None:
        summary, _ = self.api.call("GET", self.path, "GET map", "MapSummary")
        self.rec.summary = summary
        latest = self.rec.frames[max(self.rec.frames)]
        self.ledger.place(latest)
        keyframes = latest["frames"]
        if "O5" in self.caps and not any(lo.source == "plan" for lo in self.rec.locates):
            kept = set(held(latest))
            rest = [self.by_name[n] for n in self.rec.sent if n not in kept]
            for i in range(0, len(rest), self.opt.locate_batch):
                self.plan_locate(rest[i:i + self.opt.locate_batch], "fallback")
        if "O6" in self.caps:
            lo, hi = self.opt.z_band_m
            self.rec.grid_band = (lo, hi)
            self.rec.grid, self.rec.grid_s = self.grid_at(None)
            self.rec.grids[int(self.rec.grid["map_version"])] = self.rec.grid
            if self.ep.worktop_bounds is not None:  # grid.drops#free_by_rule
                self.rec.grid_footprint, _ = self.grid_at(int(self.rec.grid["map_version"]),
                                                          footprint=True)
        if "O8" in self.caps:
            objs, self.rec.objects_s = self.api.call("GET", self.path + "/objects",
                                                     "GET objects", "Objects")
            self.rec.objects[int(objs["map_version"])] = objs
        if "O7" in self.caps and keyframes and self.opt.range_scans > 0:
            pick = np.unique(np.linspace(0, len(keyframes) - 1,
                                         self.opt.range_scans).round().astype(int))
            for i in pick:
                r = keyframes[int(i)]
                f = self.by_name[r["name"]]
                res, _ = self.analyse(f, r["T_map_cam"], labels=None if self.labels_for is None
                                      else self.labels_for(f))
                self.rec.analyses.append((r["name"], r["T_map_cam"], res))
        if "O2" in self.caps:
            self.rec.versions, _ = self.api.call("GET", self.path + "/versions",
                                                 "GET versions", "Versions")
            newest = int(summary["latest_version"])
            if newest >= 2:
                res, self.rec.revert_s = self.api.call(
                    "POST", self.path + "/revert", "POST revert", "MapSummary",
                    body={"to_version": newest - 1})
                self.rec.revert_ok = int(res["map_version"]) == newest + 1
