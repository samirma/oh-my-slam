"""Up recordings (specs/evaluation.md "Up recordings"): first updates that meet the conditions of
map.md §1 (Up), each sent as a new map twice, the second time with the names given to its frames in
the opposite order, and the angle between the map's +z and the true up (``frame.up``).

A recording is a folder with its request and its true camera poses, or an episode's first update. Its
frames are told apart by their image part, which stays when their names change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rpl_api import Api, ApiError, Part, without_heights
from rpl_floorplan import FloorPlan, TruthObject
from rpl_geometry import Arr, mat4
from rpl_images import mask_pixels, mime
from rpl_metrics import Samples, level_share, natural_key, wire
from rpl_reads import commits, content, one_entry_each
from rpl_replay import MAP, Options, Replayer, follow

# map.md §1 (Up): the conditions
SURFACE_SHARE = 1 / 3
REGISTERED, STEEP, STEEP_DEG = 6, 3, (55.0, 65.0)
STEP_DEG = 30.0
EPS = 1e-9  # a bound met exactly is met


@dataclass
class Recording:
    name: str
    request: dict[str, Any]
    parts: dict[str, Part]
    poses: dict[str, Arr]  # T_truth_cam by image part
    # the level surface that its images show, when the truth gives one: its height and extent, and what
    # can hide it
    level_z: float | None = None
    bounds: Arr | None = None
    objects: list[TruthObject] = field(default_factory=list)
    plan: FloorPlan | None = None


def load_recording(folder: Path) -> Recording:
    """The recording in ``folder``. Its truth names no surface."""
    request = without_heights(json.loads((folder / "request.json").read_text()))
    poses = json.loads((folder / "judging_only_true_camera_poses.json").read_text())
    parts = {}
    for p in sorted(part_names(request)):
        data = (folder / p).read_bytes()
        parts[p] = (p, p, data, mime(data))
    return Recording(folder.name, request, parts,
                     {f["image"]: mat4(poses[f["name"]]) for f in request["frames"]})


def of_episode(replayer: Replayer, objects: list[TruthObject],
               plan: FloorPlan | None) -> Recording | None:
    """An episode's first update as a recording, with the episode's truth, when it meets the
    conditions with the worktop or the room floor as the level surface."""
    ep = replayer.ep
    frames = next((fs for e in ep.events if e.op == "update" and (fs := ep.frames(e))), [])
    if not frames:
        return None
    request, parts = replayer.body_and_parts(frames)
    poses = {part[0]: f.truth for part, f in zip(parts, frames, strict=True)
             if f.truth is not None}
    top = ep.worktop
    surfaces = [] if top is None else [(ep.worktop_z, ep.worktop_bounds, objects)]
    if ep.floor_z is not None:
        surfaces.append((ep.floor_z, None, objects if top is None else [*objects, top]))
    for z, bounds, hiding in surfaces:
        rec = Recording(f"{ep.id}-first-update", request, {p[0]: p for p in parts}, poses, z,
                        bounds, hiding, plan)
        if unmet(rec, set(poses)) is None:
            return rec
    return None


def part_names(request: dict[str, Any]) -> set[str]:
    """The names of the file parts that ``request`` refers to."""
    return {e[k] for e in [*request["frames"], *request["cameras"].values()]
            for k in ("image", "ignore_mask") if k in e}


def reversed_names(request: dict[str, Any]) -> dict[str, Any]:
    """``request`` with the names given to its frames in the opposite name order."""
    names = sorted((f["name"] for f in request["frames"]), key=natural_key)
    other = dict(zip(names, reversed(names), strict=True))
    return {**request, "frames": [{**f, "name": other[f["name"]]} for f in request["frames"]]}


def unmet(rec: Recording, registered: set[str]) -> str | None:
    """The first condition of map.md §1 (Up) that ``rec`` does not meet as a first update that
    registers the frames ``registered`` (image parts); None when it meets all. Where the truth gives
    no surface, an image is only known not to show one that has too few pixels below the horizon."""
    for f in rec.request["frames"]:
        T, cam = rec.poses.get(f["image"]), rec.request["cameras"][f["camera_id"]]
        if T is None:
            return f"{f['name']}: no true pose"
        masks = [mask_pixels(rec.parts[e["ignore_mask"]][2]) != 0
                 for e in (cam, f) if "ignore_mask" in e]
        if level_share(T, cam, rec.level_z, rec.bounds, rec.objects, rec.plan,
                       np.any(masks, axis=0) if masks else None) < SURFACE_SHARE:
            return f"{f['name']}: the level surface is on less than a third of its pixels"
    if len(registered) < REGISTERED:
        return f"{len(registered)} frames registered, fewer than {REGISTERED}"
    looks = np.array([rec.poses[p][:3, 2] for p in sorted(registered)])
    down = np.degrees(np.arcsin(np.clip(-looks[:, 2], -1.0, 1.0)))
    if np.sum((down >= STEEP_DEG[0] - EPS) & (down <= STEEP_DEG[1] + EPS)) < STEEP:
        return f"fewer than {STEEP} registered frames look at the surface at 55 to 65 degrees"
    near = np.degrees(np.arccos(np.clip(looks @ looks.T, -1.0, 1.0))) <= STEP_DEG + EPS
    joined = near[0]
    for _ in looks:
        joined = near[joined].any(axis=0)
    if not joined.all():
        return f"steps of at most {STEP_DEG:.0f} degrees do not join the registered frames"
    return None


def up_deg(rec: Recording, placed: dict[str, Arr]) -> float:
    """The median angle between the map's +z and the true up, over the frames ``placed``."""
    ups = [(rec.poses[p][:3, :3] @ T[:3, :3].T)[2, 2] for p, T in placed.items()]
    return float(np.median(np.degrees(np.arccos(np.clip(ups, -1.0, 1.0)))))


def measure(api: Api, caps: set[str], rec: Recording, prefix: str,
            opt: Options) -> tuple[dict[str, Any], Samples]:
    """Both maps of a recording, on one name whose map is deleted before and after each: the
    ``up_deg`` of each, or why it is ``not_judged``."""
    path = MAP.format(name=re.sub(r"[^A-Za-z0-9._-]", "-", prefix + rec.name)[:64])
    s, report = Samples(), {}

    def delete() -> None:
        try:
            api.call("DELETE", path, "DELETE map", None, ok=(204,))
        except ApiError as e:
            if e.code != "map_not_found":
                raise

    for name, request in (("as_recorded", rec.request),
                          ("names_reversed", reversed_names(rec.request))):
        delete()
        job, _ = api.call("POST", path + "/updates", "POST updates", "Job", body=request,
                          parts=list(rec.parts.values()), ok=(202,))
        job, error = follow(api, job, opt)
        if error is not None:
            raise ApiError(0, "timeout", error, False)
        for check, ok in commits(job, None, content(api, path, caps)).items():
            s.add(check, ok)
        inputs = job["inputs"] or []
        if inputs:
            s.add("contract.inputs", one_entry_each([f["name"] for f in request["frames"]], inputs))
        placed = {f["image"]: mat4(i["T_map_cam"])
                  for f, i in zip(request["frames"], inputs, strict=False)
                  if job["state"] == "committed" and i["status"] != "rejected"}
        why = unmet(rec, set(placed))
        if why is None:
            s.add("frame.up", up := up_deg(rec, placed))
        report[name] = {"state": job["state"], "registered": len(placed),
                        **({"up_deg": up} if why is None else {"not_judged": why})}
    delete()
    wire(s, api.log)
    return {"maps": report}, s
