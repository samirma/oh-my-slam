"""Keyframe poses as a client knows them (specs/evaluation.md "Keyframe poses"). No read returns
them, so the evaluators keep each job's own ``inputs[]``, locate a keyframe's image where a later
job may have moved it, and measure ``frame.shift`` by locating images in consecutive versions."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from typing import Any

import numpy as np
from rpl_api import Api, ApiError
from rpl_geometry import angle_deg, mat4

SHIFT_IMAGES = 5  # frame.shift: at least this many images per pair of versions
LOCATE_BATCH = 8

# (frame names, version) -> the frames of a locate answer
Locate = Callable[[list[str], int], list[dict[str, Any]]]


def located(locate: Locate, names: list[str], version: int) -> dict[str, dict[str, Any]]:
    """The located results by name of ``names`` in ``version``; none in a version no longer
    kept."""
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(names), LOCATE_BATCH):
        try:
            rows = locate(names[i:i + LOCATE_BATCH], version)
        except ApiError as e:
            if e.code != "version_gone":
                raise
            return {}
        out.update({r["name"]: r for r in rows if r["status"] == "located"})
    return out


def keyframes(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every keyframe of a version (``Ledger.commit``); one without a known pose in the map has
    no ``T_map_cam``."""
    return [*body["frames"], *body.get("unplaced", [])]


def held(body: dict[str, Any]) -> list[str]:
    """The names of every keyframe of a version, its pose known or not."""
    return [r["name"] for r in keyframes(body)]


class Ledger:
    """One map's keyframes, from the jobs that added them. ``locate`` is None on a service
    without O5: a keyframe that may have moved then has no pose."""

    def __init__(self, locate: Locate | None) -> None:
        self.locate = locate
        self.rows: dict[str, dict[str, Any]] = {}
        self.updates: list[list[str]] = []  # the names each committed job added
        self.moved: set[str] = set()
        self.placed: set[int] = set()  # the versions whose moved keyframes were located
        self.latest: int | None = None  # the last committed job's version
        self.before: int | None = None  # the version before it

    def commit(self, job: dict[str, Any], camera_of: Callable[[str], str]) -> dict[str, Any]:
        """Add a committed job. The keyframes of its version: ``frames``, each with its pose in
        the map, and ``unplaced``, those that may have moved, without a pose (``place``)."""
        version = int(job["result_version"])
        quality = job.get("quality") or {}
        confirmed = {r["name"] for r in quality.get("reregistered") or []}
        moved = confirmed | {r["name"] for r in quality.get("replaced") or []}
        self.moved |= set(self.rows) if quality.get("rebuilt") else moved & set(self.rows)
        for n in confirmed & set(self.rows):
            self.rows[n]["pose_state"] = "fused"
        new = {i["name"]: {
            "name": i["name"], "camera_id": camera_of(i["name"]), "T_map_cam": i["T_map_cam"],
            "pose_state": "kept_at_prior" if i["status"] == "kept_at_prior" else "fused"}
            for i in job.get("inputs") or [] if i["status"] != "rejected"}
        self.rows.update(new)
        self.updates.append(list(new))
        self.before, self.latest = self.latest, version
        return {"map_version": version, "scale_sigma_rel": job.get("scale_sigma_rel"),
                "frames": [dict(r) for n, r in self.rows.items() if n not in self.moved],
                "unplaced": [{k: v for k, v in r.items() if k != "T_map_cam"}
                             for n, r in self.rows.items() if n in self.moved]}

    def place(self, body: dict[str, Any]) -> None:
        """Locate the ``unplaced`` keyframes of a version whose poses a metric measures, once:
        those located join its ``frames``, in the ledger's order."""
        if self.locate is None or body["map_version"] in self.placed:
            return
        version = body["map_version"]
        self.placed.add(version)
        found = located(self.locate, [r["name"] for r in body["unplaced"]], version)
        order = {n: i for i, n in enumerate(self.rows)}
        body["frames"] = sorted(
            body["frames"] + [{**r, "T_map_cam": found[r["name"]]["T_map_cam"]}
                              for r in body["unplaced"] if r["name"] in found],
            key=lambda r: order[r["name"]])
        body["unplaced"] = [r for r in body["unplaced"] if r["name"] not in found]

    def shift_images(self, updates: list[list[str]]) -> list[str]:
        """``spread`` over the image-confirmed keyframes of ``updates``, or over all of them
        when fewer than SHIFT_IMAGES are confirmed (a kept image seldom locates)."""
        sure = [[n for n in u if self.rows[n]["pose_state"] == "fused"] for u in updates]
        return spread(sure if sum(map(len, sure)) >= SHIFT_IMAGES else updates, SHIFT_IMAGES)

    def shifts(self, job: dict[str, Any]) -> list[dict[str, Any]]:
        """frame.shift of the job last committed to the ledger: per pair of consecutive versions,
        the pose change of images of earlier updates located in both, beyond the job's stated
        gauge shift (``samples``: metres of the map, degrees), and how many of the ``images``
        were not located in both (``left_out``)."""
        if self.locate is None:
            return []
        gauge = (job.get("quality") or {}).get("gauge_shift") or {}
        steps = [(v, updates) for v, updates in (
            (self.before, self.updates[:-1]), (job.get("provisional_version"), self.updates),
            (job["result_version"], self.updates)) if v is not None]
        out = []
        for (a, updates), (b, _) in itertools.pairwise(steps):
            names = self.shift_images(updates)
            old = located(self.locate, names, int(a))
            new = located(self.locate, list(old), int(b))
            out.append({"from": int(a), "to": int(b), "images": len(names),
                        "left_out": len(names) - len(new),
                        "samples": [moved_by(old[n], new[n], gauge) for n in new]})
        return out


def moved_by(a: dict[str, Any], b: dict[str, Any], gauge: dict[str, Any]) -> tuple[float, float]:
    """The pose change (metres, degrees) from ``a`` to ``b`` beyond a stated gauge shift."""
    Ta, Tb = mat4(a["T_map_cam"]), mat4(b["T_map_cam"])
    return (max(0.0, float(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]))
                - float(gauge.get("translation_m", 0.0))),
            max(0.0, angle_deg(Ta[:3, :3], Tb[:3, :3]) - float(gauge.get("rotation_deg", 0.0))))


def spread(updates: list[list[str]], n: int) -> list[str]:
    """``n`` names spread over the updates and within each, or all when there are fewer."""
    groups = [u for u in updates if u]
    if len(groups) > n:
        groups = [groups[i] for i in np.linspace(0, len(groups) - 1, n).round().astype(int)]
    quota = [0] * len(groups)
    for _ in range(min(n, sum(map(len, groups)))):
        room = [i for i, g in enumerate(groups) if quota[i] < len(g)]
        quota[min(room, key=lambda i: quota[i])] += 1
    return [g[int(k)] for g, q in zip(groups, quota, strict=True)
            for k in (np.linspace(0, len(g) - 1, q).round() if q > 1 else [len(g) // 2])]


def version_read(api: Api, path: str, caps: set[str], version: int | None = None
                 ) -> tuple[int, str]:
    """reads.atomic: (the version named, a digest of the whole answer) of one read of a version's
    content, the latest by default: the objects (O8), else the bird's-eye metadata (O1)."""
    params = None if version is None else {"version": version}
    if "O8" in caps:
        body, _ = api.call("GET", path + "/objects", "GET objects", "Objects", params=params)
    else:
        body, _ = api.call("GET", path + "/birdseye", "GET birdseye", "Birdseye", params=params)
    return int(body["map_version"]), hashlib.sha256(
        json.dumps(body, sort_keys=True).encode()).hexdigest()
