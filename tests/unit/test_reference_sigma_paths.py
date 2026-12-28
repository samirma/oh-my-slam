"""The references' sigma (map.md §2 "Reference sigma") on the two registered-frame paths that do
not go through a points fit's ``_composed``: a MapAnything placement (its call's anchors) and a
frame joined to a stored keyframe's standpoint (that keyframe's centre). Also the floor band of
``InputStatus.inlier_floor_share`` (api.schema.json)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core import constants
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import sigmas, standpoint
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, new_map


def _map_with_two(tmp_path: Path) -> Any:
    m = new_map(tmp_path)
    m.update([frame("w0", base_pose(0))])
    m.update([frame("w1", base_pose(5, 0.2, 0.05))])
    assert len(m.keyframes) == 2
    return m


def test_a_pose_on_a_loose_reference_reports_its_looseness(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("w0", base_pose(0))])
    m.keyframes[0].sigma_pos_m, m.keyframes[0].sigma_rot_deg = 0.42, 3.0
    p = m.update([frame("w1", base_pose(5, 0.2, 0.05))])[0]
    assert p.status == "registered" and p.own_sigmas is not None
    assert p.own_sigmas[0] < 0.1 and p.sigma_pos_m is not None and p.sigma_pos_m > 0.3
    assert m.keyframes[-1].sigma_pos_m == p.sigma_pos_m
    assert p.own_sigma_pos() == p.own_sigmas[0]


def test_a_mapanything_placement_composes_its_anchors_sigmas(tmp_path: Path) -> None:
    m = _map_with_two(tmp_path)
    a, b = m.keyframes
    a.sigma_pos_m, a.sigma_rot_deg = 0.4, 3.0
    b.sigma_pos_m, b.sigma_rot_deg = 0.2, 1.0
    pl = an.Placement("x", "registered", None, np.eye(4), 0.01, 0.2, 0, "mapanything",
                      refs=(a.id, b.id))
    got = m.composed_with_refs(pl)
    # no feature inliers: the anchors weigh alike
    assert got.sigma_pos_m == pytest.approx(math.hypot(0.01, math.sqrt((0.16 + 0.04) / 2)),
                                            abs=1e-4)
    assert got.sigma_rot_deg == pytest.approx(math.hypot(0.2, math.sqrt((9.0 + 1.0) / 2)),
                                              abs=1e-3)
    assert got.own_sigmas == (0.01, 0.2)


def test_a_mapanything_placement_without_known_anchors_is_unchanged(
        tmp_path: Path) -> None:
    m = _map_with_two(tmp_path)
    pl = an.Placement("x", "registered", None, np.eye(4), 0.01, 0.2, 0, "mapanything",
                      refs=("nope",))
    assert m.composed_with_refs(pl).sigma_pos_m == 0.01 and pl.own_sigmas is None


def _joined(m: Any, monkeypatch: pytest.MonkeyPatch, sp: float,
            own: tuple[float, float] | None) -> Any:
    k = m.keyframes[0]
    v = standpoint.View(k.name, K, None, k.T[:3, :3].copy(), k.centre.copy(), True, kid=k.id)
    tv = SimpleNamespace(standpoint=True, inliers=200)
    monkeypatch.setattr(standpoint, "stored_views", lambda am, near: [v])
    monkeypatch.setattr(standpoint, "evaluated", lambda views, pairs: [(1, 0, tv)])
    monkeypatch.setattr(standpoint, "frame_depth", lambda f: None)
    T = k.T.copy()
    T[:3, 3] += [0.03, 0.0, 0.0]
    pl = an.Placement("x", "registered", None, T, sp, 0.4, 150, "pnp", own_sigmas=own,
                      refs=(k.id,))
    f = SimpleNamespace(name="x", K=K, depth=None)
    return standpoint.join_standpoint(m, None, f, None, pl)  # type: ignore[arg-type]


def test_a_joined_standpoint_keeps_its_references_sigma(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _map_with_two(tmp_path)
    k = m.keyframes[0]
    # the image pose rests on a 0.4 m reference: its composed sigma 0.4005 over its own 0.02
    got = _joined(m, monkeypatch, 0.4005, (0.02, 0.3))
    spread = sigmas.calibrated(0.03, 0.0, False)[0]
    assert got.method == "rotation" and np.allclose(got.T[:3, 3], k.centre)
    # the references' term stays: a centimetre spread on a 0.4 m reference is 0.4 m
    ref = math.sqrt(0.4005 ** 2 - 0.02 ** 2)
    assert got.sigma_pos_m == pytest.approx(math.hypot(spread, ref), abs=1e-4)
    assert got.sigma_pos_m > 0.39
    assert got.sigma_rot_deg == 0.4  # the image pose's, its references composed in
    assert got.own_sigmas == (round(spread, 4), 0.3)


def test_a_joined_standpoint_without_composed_references_has_its_spread(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An image pose of no reference's sigma: the joined pose's position sigma is its calibrated
    spread."""
    m = _map_with_two(tmp_path)
    got = _joined(m, monkeypatch, 0.05, None)
    spread = round(sigmas.calibrated(0.03, 0.0, False)[0], 4)
    assert got.sigma_pos_m == spread and got.own_sigmas == (spread, 0.4)


def test_the_inlier_floor_share_band_is_six_centimetres_or_three_sigma() -> None:
    """api.schema.json ``InputStatus.inlier_floor_share``: max(0.06 m, 3 × hypot(the floor's
    sigma, the point's height sigma)) of the map floor (``core.constants``)."""
    assert constants.FLOOR_BAND_MIN_M == 0.06 and constants.FLOOR_BAND_SIGMAS == 3.0
    X = np.array([[0.0, 0.0, 0.059], [0.0, 0.0, 0.061], [0.0, 0.0, 0.089], [0.0, 0.0, 0.091]])
    assert an.floor_points(X, (0.0, 0.01)).tolist() == [True, False, False, False]
    # 3 × hypot(0.01, 0.0283) = 0.09: the sigma term wins over 0.06
    assert an.floor_points(X, (0.0, 0.01), 0.0283).tolist() == [True, True, True, False]
