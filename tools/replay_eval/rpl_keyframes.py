"""Keyframe poses as a client knows them (specs/evaluation.md "Camera poses"). No read returns
them, so the evaluators keep each job's own ``inputs[]``, locate a keyframe's image where a later
job may have moved it, and measure ``frame.shift`` by locating images before an update and after
its commit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from rpl_geometry import angle_deg, mat4

SHIFT_IMAGES = 5  # frame.shift: at least this many images per update
LOCATE_BATCH = 8

# frame names -> the frames of a locate answer
Locate = Callable[[list[str]], list[dict[str, Any]]]


def located(locate: Locate, names: list[str]) -> dict[str, dict[str, Any]]:
    """The located results by name of ``names`` in the map as it is now."""
    return {r["name"]: r for i in range(0, len(names), LOCATE_BATCH)
            for r in locate(names[i:i + LOCATE_BATCH]) if r["status"] == "located"}


def keyframes(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every keyframe of a map (``Ledger.commit``); one without a known pose in the map has
    no ``T_map_cam``."""
    return [*body["frames"], *body.get("unplaced", [])]


def held(body: dict[str, Any]) -> list[str]:
    """The names of every keyframe of a map, its pose known or not."""
    return [r["name"] for r in keyframes(body)]


class Ledger:
    """One map's keyframes, from the jobs that added them. ``locate`` is None on a service
    without O5: a keyframe that may have moved then has no pose."""

    def __init__(self, locate: Locate | None) -> None:
        self.locate = locate
        self.rows: dict[str, dict[str, Any]] = {}
        self.updates: list[list[str]] = []  # the names each committed job added
        self.moved: set[str] = set()
        self.placed: set[str] = set()  # the commits after which moved keyframes were located
        self.latest: str | None = None  # the last committed job's updated_at
        self.gauge: dict[str, Any] = {}  # and its stated gauge shift
        # frame.shift: the images chosen for the next update, and those located before it
        self.before: tuple[list[str], dict[str, dict[str, Any]]] = ([], {})

    def commit(self, job: dict[str, Any], camera_of: Callable[[str], str]) -> dict[str, Any]:
        """Add a committed job. The map's keyframes after it: ``frames``, each with its pose in
        the map, and ``unplaced``, those that may have moved, without a pose (``place``)."""
        quality = job.get("quality") or {}
        self.gauge = quality.get("gauge_shift") or {}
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
        self.latest = str(job["updated_at"])
        return {"updated_at": self.latest, "scale_sigma_rel": job.get("scale_sigma_rel"),
                "frames": [dict(r) for n, r in self.rows.items() if n not in self.moved],
                "unplaced": [{k: v for k, v in r.items() if k != "T_map_cam"}
                             for n, r in self.rows.items() if n in self.moved]}

    def place(self, body: dict[str, Any]) -> None:
        """Locate the ``unplaced`` keyframes of the last commit, whose poses a metric measures,
        once and before the next update: those located join its ``frames``, in the ledger's
        order."""
        if self.locate is None or body["updated_at"] in self.placed:
            return
        assert body["updated_at"] == self.latest  # only the map as it is now can be asked
        self.placed.add(body["updated_at"])
        found = located(self.locate, [r["name"] for r in body["unplaced"]])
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

    def before_update(self) -> None:
        """frame.shift, before an update is sent: images of the earlier ones located."""
        if self.locate is not None:
            names = self.shift_images(self.updates)
            self.before = names, located(self.locate, names)

    def shift(self) -> dict[str, Any] | None:
        """frame.shift, after the commit of the job last added: how many of the ``images``
        located before it were not located both times (``left_out``), and the pose change of the
        others beyond the job's stated gauge shift (``samples``: metres of the map, degrees).
        None for the map's first update, or without locate."""
        names, old = self.before
        if self.locate is None or not names:
            return None
        new = located(self.locate, list(old))
        return {"updated_at": self.latest, "images": len(names),
                "left_out": len(names) - len(new),
                "samples": [moved_by(old[n], new[n], self.gauge) for n in new]}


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
