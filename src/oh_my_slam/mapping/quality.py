"""The quality report of an update and its gate (map.md §4), shared by the job and the dry run."""

from __future__ import annotations

from typing import Any

from oh_my_slam.mapping.fused_map import Keyframe

LOW_CONFIDENCE_SIGMA_M = 0.10  # README "Per-input status"


def report(kept: list[Keyframe], sent: int, stored: int | None,
           accept_if: dict[str, Any] | None) -> dict[str, Any]:
    """The quality report with its gate of an update that placed ``kept`` of the ``sent`` frames
    on a map of ``stored`` cameras (None: a new one). No camera the map holds moves, and a new one
    stands where its images place it, so every movement is 0."""
    low = sum(k.sigma_pos_m > LOW_CONFIDENCE_SIGMA_M for k in kept)
    still = 0.0 if kept else None
    q = {
        "gauge_shift": None if stored is None else {"translation_m": 0.0, "rotation_deg": 0.0},
        "max_displacement_m": still, "max_displacement_deg": still,
        "previous_residuals": {"median_m": 0.0, "max_m": 0.0, "median_deg": 0.0, "max_deg": 0.0,
                               "count": stored} if stored else None,
        "rejected_share": round(1.0 - len(kept) / sent, 4),
        "low_confidence_share": round(low / len(kept), 4) if kept else 0.0}
    return gate(q, bool(kept), accept_if)


def gate(q: dict[str, Any], kept_any: bool, accept_if: dict[str, Any] | None) -> dict[str, Any]:
    """``accepted`` and ``failed_checks`` of a quality report (map.md §4): nothing kept is the
    hard limit. The ``accept_if`` checks apply each on its own and only when given; a null value passes."""
    prev_res, gauge = q["previous_residuals"], q["gauge_shift"]
    failed = []
    if not kept_any:
        failed.append("hard_limit")
    a = accept_if or {}
    if "max_residual_m" in a and prev_res and prev_res["max_m"] > a["max_residual_m"]:
        failed.append("max_residual_m")
    if "max_gauge_shift_m" in a and gauge and gauge["translation_m"] > a["max_gauge_shift_m"]:
        failed.append("max_gauge_shift_m")
    for key in ("max_displacement_m", "max_displacement_deg"):
        if key in a and q[key] is not None and q[key] > a[key]:
            failed.append(key)
    if "max_rejected_share" in a and q["rejected_share"] > a["max_rejected_share"]:
        failed.append("max_rejected_share")
    q["accepted"] = not failed
    q["failed_checks"] = failed
    return q
