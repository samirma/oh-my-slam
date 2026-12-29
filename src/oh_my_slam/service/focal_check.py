"""``Job.focal_warnings`` (api.md §4): a camera whose stated focal length disagrees with
the one the multi-view model finds in its images. It suggests checking the calibration and changes
nothing else: no intrinsics, check or status reads it."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from oh_my_slam.core.types import Intrinsics

MIN_VIEWS = 8
MAX_MAD_REL = 0.03
MIN_DEVIATION = 0.08


def deviation(w: dict[str, Any]) -> float:
    return float(abs(w["estimated_fx_px"] / w["stated_fx_px"] - 1.0))


def of_call(views: Iterable[tuple[str, Intrinsics, float]], cameras: dict[str, dict[str, Any]]
            ) -> list[dict[str, Any]]:
    """The warnings of one call: its views' camera, rectified intrinsics and estimated
    horizontal focal length in pixels of that image. They are stated for the camera as sent
    (``cameras``), whose ``fx`` is not the rectified one when its ``fy`` differs."""
    by: dict[str, list[float]] = {}
    for cid, K, f in views:
        by.setdefault(cid, []).append(f / K.fx)
    out = []
    for cid, got in by.items():
        if len(got) < MIN_VIEWS:
            continue
        m, fx = float(np.median(got)), float(cameras[cid]["fx"])
        w = {"camera_id": cid, "stated_fx_px": fx, "estimated_fx_px": m * fx, "views": len(got)}
        if float(np.median(np.abs(np.array(got) - m))) <= MAX_MAD_REL * m \
                and deviation(w) > MIN_DEVIATION:
            out.append(w)
    return out


def merged(kept: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One warning per camera: the largest deviation, the first on ties."""
    best = {w["camera_id"]: w for w in kept}
    for w in new:
        old = best.get(w["camera_id"])
        if old is None or deviation(w) > deviation(old):
            best[w["camera_id"]] = w
    return list(best.values())
