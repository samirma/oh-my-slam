"""Recordings of several cameras (specs/evaluation.md "Recordings of several cameras"): requests
of two or more ``camera_id``s sent in order to one new map, each once the job before it has ended,
and ``update.error_by_camera`` (``pos`` and ``rot``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rpl_api import Api, Part, without_heights
from rpl_geometry import Arr, angle_deg, fit_poses, mat4
from rpl_metrics import Samples, natural_key, wire
from rpl_replay import Options, delete_map, map_path
from rpl_up import EPS, load_folder, part_names, send_update

ALLOW_POS_M = 0.03
ALLOW_ROT_DEG = 5.0
SIGMA_FACTOR = 1.5
MIN_SPAN_M = 0.1


@dataclass
class CameraRecording:
    name: str
    requests: list[dict[str, Any]]
    parts: dict[str, Part]
    poses: dict[str, Arr]  # T_truth_cam by frame name


def load_recording(folder: Path) -> CameraRecording:
    """The camera recording in ``folder``."""
    requests = without_heights(json.loads((folder / "requests.json").read_text()))
    if not isinstance(requests, list):
        raise ValueError("requests.json must be a list of UpdateRequest")
    parts, poses = load_folder(folder, requests)
    return CameraRecording(folder.name, requests, parts, poses)


def max_distance_m(points: Arr) -> float:
    """Largest distance between any two rows of ``points`` (0 when fewer than two)."""
    if len(points) < 2:
        return 0.0
    diff = points[:, None, :] - points[None, :, :]
    return float(np.sqrt((diff ** 2).sum(axis=2)).max())


def score(rec: CameraRecording, jobs: list[dict[str, Any]], samples: Samples) -> dict[str, Any]:
    """Score the ended ``jobs`` of ``rec``, adding per-camera ratios to ``samples``."""
    by_job = [[i for i in (j.get("inputs") or [])
               if j["state"] == "committed" and i["status"] != "rejected"] for j in jobs]
    summary = [{"state": j["state"], "registered": len(rows)}
               for j, rows in zip(jobs, by_job, strict=True)]
    first = next((rows for j, rows in zip(jobs, by_job, strict=True)
                  if j["state"] == "committed"), [])
    if not first:
        return {"jobs": summary, "not_judged": "no committed update with registered frames"}
    # map.md §1 (How it is fixed): the first usable image in name order fixes the map frame
    anchor = min(first, key=lambda i: natural_key(i["name"]))["camera_id"]
    fit = [i for i in first if i["camera_id"] == anchor]
    span = max_distance_m(np.array([rec.poses[i["name"]][:3, 3] for i in fit]))
    if span < MIN_SPAN_M - EPS:
        return {"jobs": summary, "anchor_camera": anchor,
                "not_judged": f"camera {anchor} has no two frames at least {MIN_SPAN_M} m apart "
                              f"in the first committed update (max {span:.3g} m)"}
    try:
        sim = fit_poses([mat4(i["T_map_cam"]) for i in fit], [rec.poses[i["name"]] for i in fit])
    except ValueError as e:
        return {"jobs": summary, "anchor_camera": anchor, "not_judged": str(e)}
    counted = [i for rows in by_job for i in rows]
    all_cams = list(dict.fromkeys(f["camera_id"] for req in rec.requests for f in req["frames"]))
    cameras: dict[str, dict[str, Any]] = {}
    for cam in all_cams:
        rows = [i for i in counted if i["camera_id"] == cam]
        if not rows:
            cameras[cam] = {"frames": 0}
            continue
        pos_errs, rot_errs, pos_sigmas, rot_sigmas = [], [], [], []
        for i in rows:
            W, T = sim.pose(mat4(i["T_map_cam"])), rec.poses[i["name"]]
            pos_errs.append(float(np.linalg.norm(W[:3, 3] - T[:3, 3])))
            rot_errs.append(angle_deg(W[:3, :3], T[:3, :3]))
            pos_sigmas.append(sim.s * float(i["sigma_pos_m"]))
            rot_sigmas.append(float(i["sigma_rot_deg"]))
        e_pos, e_rot = float(np.mean(pos_errs)), float(np.mean(rot_errs))
        s_pos, s_rot = float(np.mean(pos_sigmas)), float(np.mean(rot_sigmas))
        r_pos = e_pos / max(ALLOW_POS_M, SIGMA_FACTOR * s_pos)
        r_rot = e_rot / max(ALLOW_ROT_DEG, SIGMA_FACTOR * s_rot)
        samples.add("update.error_by_camera#pos", r_pos)
        samples.add("update.error_by_camera#rot", r_rot)
        cameras[cam] = {"frames": len(rows), "pos_error_m": e_pos, "rot_error_deg": e_rot,
                        "sigma_pos_m": s_pos, "sigma_rot_deg": s_rot,
                        "pos_ratio": r_pos, "rot_ratio": r_rot}
    return {"jobs": summary, "anchor_camera": anchor, "scale": sim.s, "cameras": cameras}


def measure(api: Api, caps: set[str], rec: CameraRecording, prefix: str,
            opt: Options) -> tuple[dict[str, Any], Samples]:
    """Send all requests of ``rec`` in order to one new map, delete it afterwards, and score."""
    path = map_path(prefix, rec.name)
    s, jobs, before = Samples(), [], None
    delete_map(api, path)
    try:
        for req in rec.requests:
            parts = [rec.parts[p] for p in sorted(part_names(req))]
            job, before = send_update(api, path, caps, req, parts, opt, before, s)
            jobs.append(job)
    finally:
        delete_map(api, path)
    report = score(rec, jobs, s)
    wire(s, api.log)
    return report, s
