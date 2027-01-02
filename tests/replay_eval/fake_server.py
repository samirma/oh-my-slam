"""A fake oh-my-slam service (stdlib http.server on a free loopback port) whose answers are
schema-valid and derived from the synthetic episode's truth through a known map -> world
similarity, so the evaluator's metrics have known values."""

from __future__ import annotations

import base64
import email.parser
import email.policy
import io
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin
from rpl_labels import LabelRule
from rpl_validate import Validator

from .synth import DOOR_Y, house

ALL_CAPS = [f"O{i}" for i in range(1, 12)]
VALIDATOR = Validator()
NOW = "2026-11-09T10:00:00.000Z"
PAGE = b"<!DOCTYPE html>\n<html><head><title>console</title></head><body></body></html>\n"
TERMINAL = ("committed", "rejected", "cancelled", "failed")
SCALE = {"scale_sigma_rel": 0.01}
STORAGE = {"code": "internal", "message": "boom", "retryable": False, "details": {}}
BIRDSEYE = {"width": 200, "height": 200, "pixel_to_map": [[0.1, 0.0, -10.0], [0.0, -0.1, 10.0]]}


def birdseye_png(meta: dict[str, Any], objs: dict[str, Any], updated_at: str) -> bytes:
    """The bird's-eye image of ``meta``: the present objects' footprints, outlined as the service
    draws them (2 px, in each object's colour)."""
    img = Image.new("RGB", (meta["width"], meta["height"]), (0x15, 0x17, 0x1C))
    draw = ImageDraw.Draw(img)
    A = np.array(meta["pixel_to_map"])
    for o in objs["objects"]:
        if o["state"] == "struck":
            continue
        a, (w, d) = math.radians(o["yaw_deg"]), o["size_m"][:2]
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        xy = [R @ [x * w / 2, y * d / 2] + o["centre_m"][:2]
              for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        draw.line([tuple(np.linalg.solve(A[:, :2], p - A[:, 2])) for p in xy],
                  fill=tuple(o["color"]), width=2)
    out = io.BytesIO()
    text = PngImagePlugin.PngInfo()
    text.add_text("updated_at", updated_at)
    img.save(out, "PNG", pnginfo=text)
    return out.getvalue()


@dataclass
class Sim:
    """world = s R map + t, R a yaw."""

    s: float = 1.0
    yaw_deg: float = 0.0
    t: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def R(self) -> np.ndarray:
        a = math.radians(self.yaw_deg)
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0],
                         [0, 0, 1.0]])

    def to_map(self, p: Any) -> np.ndarray:
        return self.R.T @ (np.asarray(p, float) - np.asarray(self.t)) / self.s

    def to_world(self, p: Any) -> np.ndarray:
        return self.s * self.R @ np.asarray(p, float) + np.asarray(self.t)

    def pose_to_map(self, T: np.ndarray) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = self.R.T @ T[:3, :3]
        out[:3, 3] = self.to_map(T[:3, 3])
        return out


def tilt(deg: float) -> np.ndarray:
    """A turn about the x axis."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


@dataclass
class Config:
    truth: dict[str, np.ndarray] = field(default_factory=dict)
    sim: Sim = field(default_factory=lambda: Sim(1.05, 30.0, (0.5, 0.2, 0.0)))  # the map frame
    capabilities: list[str] = field(default_factory=lambda: list(ALL_CAPS))
    reject: dict[str, str] = field(default_factory=dict)  # frame name -> reason
    locate_reject: set[str] = field(default_factory=set)  # rejected no_overlap
    locate_offset: dict[str, float] = field(default_factory=dict)  # name -> x error (world m)
    ambiguous: set[str] = field(default_factory=set)
    gate_reject: set[str] = field(default_factory=set)  # jobs holding these frames are rejected
    durations: tuple[float, float, float] = (0.02, 0.05, 0.12)  # queued, registering, fusing
    gauge_shift: float = 0.0
    move_on_update: float = 0.0  # the map frame's content moves this much (map m) at each update
    invalid_health: bool = False
    no_server_timing: bool = False
    fail_route: str | None = None  # answer 500 internal on this path suffix
    unready_once: bool = False  # the first map summary answers inference_unavailable (retryable)
    eta: float | None = 0.19
    floor_world_z: float = 0.0  # the world z of the plane the grid reports as floor_z_m
    # DELETE of a running job answers it still running; it ends cancelled at the next read
    # (api.md §4: the client polls GET /api/jobs/{id} for the terminal state)
    cancel_lag: bool = False
    # an up recording: the truth poses by image file name (the frames change names), and how far the
    # map's up is off for a map made with those files' own names (deg)
    files: dict[str, np.ndarray] = field(default_factory=dict)
    tilt_deg: float = 0.0
    fails: bool = False  # every job ends failed before its registration
    labels_s: float = 0.0  # an analysis with labels takes this much longer
    reject_jobs: set[str] = field(default_factory=set)  # jobs holding these frames end rejected
    update_sigmas: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (m, deg)


@dataclass
class Job:
    id: str
    map: str
    names: list[str]
    inputs: list[dict[str, Any]]
    created: float
    gated: bool
    state: str = "queued"
    updated_at: str | None = None
    cancelled: bool = False


@dataclass
class MapState:
    cameras: dict[str, Any] = field(default_factory=dict)
    frames: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_at: str = ""  # its last commit
    moved: float = 0.0  # move_on_update, summed


class Fake:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.maps: dict[str, MapState] = {}
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        self.requests: list[tuple[str, str]] = []
        self.commits = 0
        self.grids: dict[str, dict[str, Any]] = {}
        self.unready = cfg.unready_once
        self.accept_ifs: list[Any] = []
        self.analysed: list[dict[str, Any]] = []  # the analyse requests
        self.updates: list[dict[str, Any]] = []  # the update requests
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> Fake:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()

    # ---- the map model ----------------------------------------------------------------------
    def commit(self, job: Job) -> None:
        self.commits += 1
        job.updated_at = self.maps[job.map].updated_at = \
            f"2026-11-09T10:{self.commits // 60:02d}:{self.commits % 60:02d}.000Z"

    def is_rejected(self, job: Job) -> bool:
        return (job.gated and any(n in self.cfg.gate_reject for n in job.names)) or any(
            n in self.cfg.reject_jobs for n in job.names)

    def advance(self, job: Job) -> None:
        """Move a job through its states by elapsed time, with the commit of its registration
        and that of its fusion (O3)."""
        if job.state in TERMINAL:
            return
        if job.cancelled:  # its next checkpoint
            job.state = "cancelled"
            return
        if self.cfg.fails:
            job.state = "failed"
            return
        q, r, f = self.cfg.durations
        age = time.monotonic() - job.created
        if age >= q and job.state == "queued":
            job.state = "registering"
        if age >= q + r and job.state == "registering":
            if self.is_rejected(job):
                job.state = "rejected"
                return
            if job.map not in self.maps:
                self.maps[job.map] = MapState()
            m = self.maps[job.map]
            m.moved += self.cfg.move_on_update if m.updated_at else 0.0
            for i in job.inputs:
                if i["status"] != "rejected":
                    m.frames[i["name"]] = {
                        "name": i["name"], "camera_id": i["camera_id"]}
            self.commit(job)
            job.state = "fusing"
        if age >= q + r + f and job.state == "fusing":
            self.commit(job)
            job.state = "committed"

    def advance_all(self) -> None:
        for j in self.jobs.values():
            self.advance(j)

    def next_change(self, job: Job) -> float:
        q, r, f = self.cfg.durations
        age = time.monotonic() - job.created
        for edge in (q, q + r, q + r + f):
            if age < edge:
                return edge - age
        return 0.0

    def quality(self, job: Job) -> dict[str, Any]:
        rejected = sum(1 for i in job.inputs if i["status"] == "rejected")
        res = {"median_m": 0.01, "max_m": 0.02, "median_deg": 0.1, "max_deg": 0.2, "count": 3}
        gated = self.is_rejected(job)
        return {"gauge_shift": {"translation_m": self.cfg.gauge_shift, "rotation_deg": 0.0},
                "previous_residuals": res,
                "rejected_share": rejected / max(1, len(job.inputs)),
                "low_confidence_share": 0.0,
                "max_displacement_m": 0.01, "max_displacement_deg": 0.1,
                "accepted": not gated, "failed_checks": ["max_residual_m"] if gated else []}

    def job_body(self, job: Job) -> dict[str, Any]:
        registered = job.state not in ("queued", "failed")
        return {"schema": "oms/5.0", "job_id": job.id, "map": job.map, "state": job.state,
                "progress": 1.0 if job.state == "committed" else 0.5,
                "eta_s": self.cfg.eta, "created_at": NOW, "updated_at": job.updated_at,
                "inputs": job.inputs if registered else None,
                "quality": self.quality(job) if registered else None,
                **SCALE,
                "timings_s": {"registration": 0.05},
                "error": STORAGE if job.state == "failed" else None,
                "ended_at": NOW if job.state in TERMINAL else None}

    def job_entry(self, job: Job) -> dict[str, Any]:
        """A JobEntry of the job list (O11)."""
        b = self.job_body(job)
        counts = None if b["inputs"] is None else {
            k: sum(i["status"] == k for i in b["inputs"])
            for k in ("registered", "provisional", "rejected")}
        return {**{k: b[k] for k in ("job_id", "map", "state", "progress", "eta_s",
                                     "created_at", "ended_at", "updated_at")},
                "frames": len(job.names), "statuses": counts, "accepted": None,
                "failed_checks": [], "error_code": None}

    def map_list(self) -> dict[str, Any]:
        """The map list (O11)."""
        return {"schema": "oms/5.0", "maps": [
            {"name": n, "created_at": NOW, "updated_at": m.updated_at,
             "frames": len(m.frames), "objects": 4, "running_job": None,
             "active_jobs": sum(j.map == n and j.state not in TERMINAL
                                for j in self.jobs.values())}
            for n, m in sorted(self.maps.items()) if m.updated_at]}

    def points(self, name: str, q: dict[str, list[str]]) -> dict[str, Any]:
        m = self.maps[name]

        def empty(dtype: str, cols: int | None) -> dict[str, Any]:
            return {"dtype": dtype, "shape": [0] if cols is None else [0, cols], "data": ""}

        return {"schema": "oms/5.0", "map": name, "updated_at": m.updated_at,
                "box_min_m": [float(x) for x in q["min"][0].split(",")],
                "box_max_m": [float(x) for x in q["max"][0].split(",")],
                "voxel_m": float(q.get("voxel_m", ["0.01"])[0]), "truncated": False,
                "xyz": empty("float32", 3), "object_id": empty("uint32", None),
                "rgb": empty("uint8", 3), **SCALE}

    # ---- answers ----------------------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        stat = {"median_s": 0.1, "p90_s": 0.2, "count": 0, "source": "default"}
        body: dict[str, Any] = {
            "schema": "oms/5.0", "version": "fake-1", "service": "ready",
            "inference": {"state": "ready", "device": "mps", "memory_used_gb": 1.0,
                          "memory_cap_gb": 10.0, "error": None},
            "lanes": {"worker": {"state": "idle", "queued": 0, "oldest_s": None}},
            "capabilities": self.cfg.capabilities,
            "timings": {k: dict(stat) for k in (
                "registration_per_frame", "fusion_per_frame", "locate_per_frame",
                "analyse_per_frame", "grid_read", "objects_read")}}
        if self.cfg.invalid_health:
            del body["lanes"]
        return body

    def summary(self, name: str) -> dict[str, Any]:
        m = self.maps[name]
        return {"schema": "oms/5.0", "map": name, "updated_at": m.updated_at,
                "created_at": NOW, "frames": len(m.frames), "provisional_frames": 0, "objects": 4,
                "cameras": m.cameras, "bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]},
                "floor_z_m": float(self.cfg.sim.to_map([0.0, 0.0, 0.0])[2]), "running_job": None, "labels": [], **SCALE}

    def grid(self, name: str, q: dict[str, list[str]]) -> dict[str, Any]:
        """Its content depends on the query alone: computed once for each."""
        key = json.dumps(q)
        if key not in self.grids:
            self.grids[key] = self.grid_content(q)
        return {**self.grids[key], "map": name, "updated_at": self.maps[name].updated_at}

    def grid_content(self, q: dict[str, list[str]]) -> dict[str, Any]:
        sim = self.cfg.sim
        cell = float(q.get("cell_m", ["0.05"])[0])
        band = [float(q.get("z_min", ["0.05"])[0]), float(q.get("z_max", ["1.8"])[0])]
        corners = np.array([sim.to_map([x, y, 0]) for x in (-0.5, 7.5) for y in (-0.5, 3.5)])
        lo, hi = corners.min(axis=0)[:2], corners.max(axis=0)[:2]
        cols, rows = (np.ceil((hi - lo) / cell)).astype(int)
        state = np.zeros((rows, cols), np.uint8)
        observed = np.zeros((rows, cols), np.uint16)
        floor = np.zeros((rows, cols), np.uint8)
        for r in range(rows):
            for c in range(cols):
                wx, wy, _ = sim.to_world([lo[0] + (c + 0.5) * cell, lo[1] + (r + 0.5) * cell,
                                            0.0])
                if not (-0.05 <= wx <= 7.05 and -0.05 <= wy <= 3.05):
                    continue
                observed[r, c] = 3
                edge = min(abs(wx), abs(wx - 7), abs(wy), abs(wy - 3)) <= 0.08
                inner = abs(wx - 4) <= 0.08 and not DOOR_Y[0] <= wy <= DOOR_Y[1]
                state[r, c] = 2 if edge or inner else 1
                floor[r, c] = 1 if state[r, c] == 1 else 0
        door = sim.to_map([4.0, sum(DOOR_Y) / 2, 0.0])
        ja = sim.to_map([4.0, DOOR_Y[0], 0.0])
        jb = sim.to_map([4.0, DOOR_Y[1], 0.0])
        rooms = [[(0, 0), (4, 0), (4, 3), (0, 3)], [(4, 0), (7, 0), (7, 3), (4, 3)]]
        regions = [{"id": i + 1, "area_m2": 12.0, "coverage_share": 0.9,
                    "polygon_m": [sim.to_map([x, y, 0])[:2].tolist() for x, y in poly]}
                   for i, poly in enumerate(rooms)]

        def b64(a: np.ndarray) -> dict[str, Any]:
            return {"dtype": str(a.dtype), "shape": list(a.shape),
                    "data": base64.b64encode(a.astype(a.dtype.newbyteorder("<")).tobytes())
                    .decode()}

        return {"schema": "oms/5.0", "origin_m": lo.tolist(), "cell_m": cell, "shape": [int(rows), int(cols)],
                "z_band_m": band, "floor_z_m": float(sim.to_map([0.0, 0.0, self.cfg.floor_world_z])[2]),
                "floor_sigma_m": 0.01, "height_cap_m": float(band[1]),
                "blind_disc": q.get("blind_disc", ["full"])[0],
                **SCALE,
                "layers": {"state": b64(state), "observations": b64(observed),
                           "height_m": b64(np.full((rows, cols), np.nan, np.float32)),
                           "floor_observed": b64(floor)},
                "regions": regions,
                "passages": [{"id": 1, "centre_m": door[:2].tolist(),
                              "width_m": (DOOR_Y[1] - DOOR_Y[0]) / sim.s,
                              "normal_deg": 0.0, "regions": [1, 2], "kind": "opening",
                              "jambs_m": [ja[:2].tolist(), jb[:2].tolist()], "leaf": None,
                              "sigma_centre_m": 0.02, "sigma_width_m": 0.02,
                              "sigma_jambs_m": 0.02,
                              "leaves": [], "narrow": None, "frontier": None}],
                "frontiers": [{"id": 1, "centre_m": sim.to_map([1.0, 1.0, 0])[:2].tolist(),
                               "length_m": 1.0, "region": 1},
                              {"id": 2, "centre_m": [1e3, 1e3], "length_m": 1.0,
                               "region": None}]}

    def objects(self, name: str) -> dict[str, Any]:
        m = self.maps[name]
        sim = self.cfg.sim
        floor_h = float(sim.to_map([2.0, 2.5, 0.0])[2])
        truth = {"DiningTable": (1, [2.0, 2.5, 0.4]), "Mug": (2, [2.0, 2.5, 0.85]),
                 "Bowl": (3, [2.3, 2.5, 0.83]), "Apple": (4, [2.3, 2.5, 0.86]),
                 "Sofa": (5, [6.0, 2.5, 0.4]), "Chair": (6, [5.0, 0.5, 0.4])}
        support = {"DiningTable": {"kind": "surface", "id": 1}, "Mug": {"kind": "object", "id": 1},
                   "Bowl": {"kind": "surface", "id": 2}, "Apple": {"kind": "object", "id": 3},
                   "Sofa": {"kind": "surface", "id": 1}, "Chair": None}
        out = []
        for label, (oid, w) in truth.items():
            c = sim.to_map(w)
            sup = support[label]
            out.append({
                "id": oid, "label": {"Mug": "cup", "DiningTable": "dining table"}.get(label, label),
                "detected_as": [label], "score": 0.9,
                "centre_m": c.tolist(), "size_m": [0.5, 0.4, 0.3], "yaw_deg": 0.0,
                "sigma_centre_m": 0.02, "extent_seen": {"x": "full", "y": "full", "z": "partial"},
                "mean_rgb": [10, 20, 30], "color": [1, 2, 3], "state": "confirmed",
                "client_label": None,
                "detection_votes": [{"label": label, "share": 1.0}],
                "moved_from_m": None,
                "region": 1 if w[0] < 4 else 2,
                "supported_by": None if sup is None else sup,
                "inside_of": {"id": 3} if label == "Apple" else None})
        out.append({**out[0], "id": 9, "state": "struck"})
        surfaces = [{"id": i, "height_m": h, "area_m2": area, "sigma_height_m": 0.01,
                     "polygon_m": [[0, 0], [1, 0], [1, 1]], "sigma_polygon_m": 0.02}
                    for i, h, area in ((1, floor_h, 20.0), (2, floor_h + 0.8 / sim.s, 1.0))]
        return {"schema": "oms/5.0", "map": name, "updated_at": m.updated_at,
                **SCALE, "objects": out, "surfaces": surfaces}

    def locate(self, name: str, req: dict[str, Any]) -> dict[str, Any]:
        errors = VALIDATOR.errors("LocateRequest", req)
        if errors:
            raise FakeError(400, "invalid_request", errors[0])
        m, sim = self.maps[name], self.cfg.sim
        out = []
        for f in req["frames"]:
            n = f["name"]
            T = self.cfg.truth[n]
            base = {"name": n, "T_map_cam": None, "sigma_pos_m": None, "sigma_rot_deg": None,
                    "ambiguity": None, "rivals": []}
            if n in self.cfg.locate_reject:
                out.append({**base, "status": "rejected", "reason": "no_overlap"})
                continue
            Tw = T.copy()
            Tw[0, 3] += self.cfg.locate_offset.get(n, 0.0)
            Tm = sim.pose_to_map(Tw)
            Tm[0, 3] += m.moved
            amb = {"pos_m": 0.5, "rot_deg": 90.0} if n in self.cfg.ambiguous else None
            out.append({**base, "status": "located", "reason": None,
                        "rivals": [] if amb is None else [{**amb, "support": 0.5}],
                        "T_map_cam": Tm.tolist(), "sigma_pos_m": 0.01,
                        "sigma_rot_deg": 0.5, "ambiguity": amb})
        return {"schema": "oms/5.0", "map": name, "updated_at": m.updated_at,
                **SCALE, "frames": out}

    def analyse(self, req: dict[str, Any], files: dict[str, str]) -> dict[str, Any]:
        """One frame analysed in its level camera frame (api.md §7), at the true scale: its truth
        pose is that of the frame whose image file it sends."""
        errors = VALIDATOR.errors("AnalyseRequest", req)
        if errors:
            raise FakeError(400, "invalid_request", errors[0])
        self.analysed.append(req)
        stem = Path(files[req["image"]]).stem
        T = next(T for n, T in self.cfg.truth.items() if Path(n).stem == stem)
        p, heading = T[:3, 3], math.atan2(T[1, 2], T[0, 2])
        L = np.eye(4)
        L[:3, :3] = Sim(yaw_deg=math.degrees(heading)).R.T @ T[:3, :3]
        beams: list[dict[str, Any]] = []
        for bearing in range(-20, 21, 10):
            b = math.radians(bearing) + heading
            d = np.array([math.cos(b), math.sin(b)])
            hits = []
            for axis, edge in ((0, 0.0), (0, 7.0), (1, 0.0), (1, 3.0), (0, 4.0)):
                if abs(d[axis]) > 1e-9:
                    t = (edge - p[axis]) / d[axis]
                    y = p[1 - axis] + t * d[1 - axis]
                    door = axis == 0 and edge == 4.0 and DOOR_Y[0] <= y <= DOOR_Y[1]
                    if t > 1e-6 and not door:
                        hits.append(t)
            beams.append({"bearing_deg": bearing, "range_m": min(hits), "kind": "obstacle"})
        beams.append({"bearing_deg": 90.0, "range_m": None, "kind": "unseen"})
        out = {"schema": "oms/5.0", "T_level_cam": L.tolist(), "scale_source": "monocular",
               "scale_sigma_rel": 0.1, "range_scan": beams}
        if "objects" in req["outputs"]:
            out["objects"] = []
        if req.get("labels"):
            time.sleep(self.cfg.labels_s)
            out.update(self.label_matches(T, L, req["labels"]))
        return out

    def label_matches(self, T: np.ndarray, L: np.ndarray, labels: list[str]) -> dict[str, Any]:
        """api.md §7 Matches: per client label, the detection of the truth object of that label
        (its centre in the level camera frame, and in the camera's), or null."""
        rule = LabelRule()
        truth = {"DiningTable": [2.0, 2.5, 0.4], "Mug": [2.0, 2.5, 0.85], "Bowl": [2.3, 2.5, 0.83],
                 "Apple": [2.3, 2.5, 0.86], "Sofa": [6.0, 2.5, 0.4], "Chair": [5.0, 0.5, 0.4]}
        objects: list[dict[str, Any]] = []
        matches: list[dict[str, Any]] = []
        for k, label in enumerate(labels):
            w = next((np.array(c, dtype=float) for n, c in truth.items()
                      if rule.canon(n) == rule.canon(label)), None)
            if w is None:
                matches.append({"label": label, "object_id": None, "score": None,
                                "candidates": []})
                continue
            cam = T[:3, :3].T @ (w - T[:3, 3])
            objects.append({
                "id": 1_000_000 + k, "label": label, "detected_as": [label], "score": 0.8,
                "centre_m": (L[:3, :3] @ cam).tolist(), "size_m": [0.1, 0.1, 0.1],
                "yaw_deg": 0.0,
                "sigma_centre_m": 0.02, "extent_seen": {"x": "full", "y": "full", "z": "full"},
                "mean_rgb": [1, 2, 3], "color": [1, 2, 3], "bbox_px": [1, 2, 30, 40],
                "centre_cam_m": cam.tolist()})
            matches.append({"label": label, "object_id": 1_000_000 + k, "score": 0.8,
                            "candidates": [{"object_id": 1_000_000 + k, "score": 0.8}]})
        return {"objects": objects, "matches": matches}

    # ---- HTTP -------------------------------------------------------------------------------
    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                pass

            def send(self, status: int, body: Any = None) -> None:
                raw = isinstance(body, bytes)  # a file: the console's page or an image
                data = body if raw else b"" if body is None else json.dumps(body).encode()
                self.send_response(status)
                if raw:
                    self.send_header("Content-Type", "text/html" if data.startswith(b"<!")
                                     else "image/png" if data.startswith(b"\x89PNG")
                                     else "image/jpeg")
                elif body is not None:
                    self.send_header("Content-Type", "application/json")
                if not fake.cfg.no_server_timing:
                    self.send_header("Server-Timing", "total;dur=1")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def body(self) -> tuple[dict[str, Any], dict[str, str]]:
                """The JSON body, and the file name of each part."""
                n = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(n)
                ctype = self.headers.get("Content-Type", "")
                if not ctype.startswith("multipart/"):
                    return (json.loads(raw) if raw else {}), {}
                msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                    b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + raw)
                parts: dict[str, str] = {}
                req: dict[str, Any] = {}
                for part in msg.iter_parts():
                    pname = part.get_param("name", header="content-disposition")
                    if pname == "request":
                        req = json.loads(part.get_content())
                    else:
                        parts[str(pname)] = str(part.get_filename())
                return req, parts

            def handle_any(self, method: str) -> None:
                url = urlparse(self.path)
                q = parse_qs(url.query)
                path = url.path
                fake.requests.append((method, path))
                try:
                    with fake.lock:
                        fake.advance_all()
                    if fake.cfg.fail_route and path.endswith(fake.cfg.fail_route):
                        raise FakeError(500, "internal", "boom")
                    status, body = fake.route(method, path, q, self)
                    self.send(status, body)
                except FakeError as e:
                    self.send(e.status, {"schema": "oms/5.0", "error": {
                        "code": e.code, "message": e.message, "retryable": e.retryable,
                        "details": {}}})

            def do_GET(self) -> None:
                self.handle_any("GET")

            def do_POST(self) -> None:
                self.handle_any("POST")

            def do_DELETE(self) -> None:
                self.handle_any("DELETE")

        return H

    def route(self, method: str, path: str, q: dict[str, list[str]],
              h: Any) -> tuple[int, Any]:
        parts = path.strip("/").split("/")
        if path == "/api/health":
            return 200, self.health()
        if path == "/ui/":
            return 200, PAGE
        if path == "/api/maps":
            with self.lock:
                return 200, self.map_list()
        if path == "/api/jobs":
            with self.lock:
                jobs = sorted(self.jobs.values(), key=lambda j: -j.created)
                limit = int(q.get("limit", ["50"])[0])
                return 200, {"schema": "oms/5.0", "jobs": [self.job_entry(j)
                                                             for j in jobs[:limit]],
                             "truncated": len(jobs) > limit}
        if path == "/api/frames/analyse":
            req, files = h.body()
            with self.lock:
                if req.get("map") not in self.maps:
                    raise FakeError(404, "map_not_found", "no map")
                return 200, self.analyse(req, files)
        if parts[:2] == ["api", "jobs"]:
            with self.lock:
                job = self.jobs.get(parts[2])
                if job is None:
                    raise FakeError(404, "job_not_found", "no job")
                if method == "DELETE":
                    if self.cfg.cancel_lag and job.state != "queued":
                        job.cancelled = True
                    else:
                        job.state = "cancelled"
                    return 200, self.job_body(job)
            wait = min(30.0, float(q.get("wait_s", ["0"])[0]))
            time.sleep(min(wait, self.next_change(job)))
            with self.lock:
                self.advance(job)
                return 200, self.job_body(job)
        name = parts[2]
        tail = parts[3] if len(parts) > 3 else ""
        if tail == "updates":
            req, files = h.body()
            return self.update(name, req, files, "dry_run" in q)
        with self.lock:
            if name not in self.maps:
                raise FakeError(404, "map_not_found", f"no map {name}")
            m = self.maps[name]
            if method == "DELETE":
                del self.maps[name]
                return 204, None
            if tail == "":
                if self.unready:
                    self.unready = False
                    raise FakeError(503, "inference_unavailable", "starting", True)
                return 200, self.summary(name)
            if tail == "birdseye.png":
                return 200, birdseye_png(BIRDSEYE, self.objects(name), m.updated_at)
            if tail == "points":
                return 200, self.points(name, q)
            if tail == "grid":
                return 200, self.grid(name, q)
            if tail == "objects":
                return 200, self.objects(name)
            if tail == "birdseye":
                        return 200, {"schema": "oms/5.0", "map": name, "updated_at": m.updated_at,
                             **BIRDSEYE, **SCALE}
        if tail == "locate":
            req, _ = h.body()
            with self.lock:
                return 200, self.locate(name, req)
        raise FakeError(404, "invalid_request", f"no route {method} {path}")

    def update(self, name: str, req: dict[str, Any], files: dict[str, str],
               dry: bool) -> tuple[int, Any]:
        ref = {e[k] for e in [*req["frames"], *(req.get("cameras") or {}).values()]
               for k in ("image", "ignore_mask") if k in e}
        errors = VALIDATOR.errors("UpdateRequest", req) + [
            f"no part {p}" for p in ref if p not in files] + [
            f"unreferenced part {p}" for p in files if p not in ref]
        if errors:
            raise FakeError(400, "invalid_request", errors[0])
        with self.lock:
            inputs = []
            for f in req["frames"]:
                n = f["name"]
                row = {"name": n, "camera_id": f["camera_id"]}
                if n in self.cfg.reject:
                    inputs.append({**row, "status": "rejected", "reason": self.cfg.reject[n],
                                   "T_map_cam": None, "sigma_pos_m": None,
                                   "sigma_rot_deg": None})
                    if self.cfg.reject[n] == "too_close":
                        inputs[-1].update(min_distance_m=0.3, scene_distance_m=0.2)
                    continue
                file = files[f["image"]]
                T = self.cfg.sim.pose_to_map(self.cfg.files.get(file, self.cfg.truth.get(n)))
                if Path(file).stem == n:
                    T = tilt(self.cfg.tilt_deg) @ T
                sp, sr = self.cfg.update_sigmas.get(n, (0.01, 0.5))
                inputs.append({**row, "status": "registered", "reason": None,
                               "T_map_cam": T.tolist(),
                               "sigma_pos_m": sp, "sigma_rot_deg": sr})
            if dry:
                job = Job("dry", name, [], inputs, 0.0, False)
                return 200, {"schema": "oms/5.0", "map": name, "updated_at": self.maps[name].updated_at if name in self.maps else None,
                             "frames": [{"name": i["name"],
                                         "plain": False, "too_close": False,
                                         "predicted_status": "registered" if i["status"] !=
                                         "rejected" else "rejected",
                                         "predicted_reason": i["reason"],
                                         **{k: i[k] for k in ("min_distance_m",
                                                              "scene_distance_m") if k in i}}
                                        for i in inputs],
                             "quality": self.quality(job),
                             "predicted_s": {"registration": 0.07, "fusion": 0.12}, "labels": [],
                             **SCALE}
            self.accept_ifs.append(req.get("accept_if"))
            self.updates.append(req)
            if name in self.maps:
                self.maps[name].cameras.update(req.get("cameras", {}))
            job = Job(uuid.uuid4().hex[:8], name, [f["name"] for f in req["frames"]], inputs,
                      time.monotonic(), "accept_if" in req)
            self.jobs[job.id] = job
            return 202, self.job_body(job)


class FakeError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.retryable = status, code, message, retryable


__all__ = ["ALL_CAPS", "Config", "Fake", "Sim", "house"]
