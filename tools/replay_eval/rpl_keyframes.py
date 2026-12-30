"""Keyframe poses as a client knows them (specs/evaluation.md "Camera poses"). No read returns
them, so the evaluators keep the ones each job answered in its ``inputs[]``, which hold for every
later state of the map, and measure ``frame.shift`` by locating images before an update and after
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


def held(body: dict[str, Any]) -> list[str]:
    """The names of every keyframe of a map (``Ledger.commit``)."""
    return [r["name"] for r in body["frames"]]


class Ledger:
    """One map's keyframes, from the jobs that added them. ``locate`` is None on a service
    without O5: ``frame.shift`` is not measured then."""

    def __init__(self, locate: Locate | None) -> None:
        self.locate = locate
        self.rows: list[dict[str, Any]] = []
        self.updates: list[list[str]] = []  # the names each committed job added
        self.latest: str | None = None  # the last committed job's updated_at
        self.gauge: dict[str, Any] = {}  # and its stated gauge shift
        # frame.shift: the images chosen for the next update, and those located before it
        self.before: tuple[list[str], dict[str, dict[str, Any]]] = ([], {})

    def commit(self, job: dict[str, Any]) -> dict[str, Any]:
        """Add a committed job. The map after it: its scale and its keyframes (``frames``),
        each with its pose in the map."""
        self.gauge = (job.get("quality") or {}).get("gauge_shift") or {}
        new = [{k: i[k] for k in ("name", "camera_id", "T_map_cam")}
               for i in job.get("inputs") or [] if i["status"] != "rejected"]
        self.rows += new
        self.updates.append([r["name"] for r in new])
        self.latest = str(job["updated_at"])
        return {"updated_at": self.latest, "scale_source": job.get("scale_source"),
                "scale_sigma_rel": job.get("scale_sigma_rel"), "frames": list(self.rows)}

    def before_update(self) -> None:
        """frame.shift, before an update is sent: images of the earlier ones located."""
        if self.locate is not None:
            names = spread(self.updates, SHIFT_IMAGES)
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
