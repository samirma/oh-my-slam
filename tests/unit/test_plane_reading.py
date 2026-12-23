"""The matches of one plane have two readings (README "Two readings of a plane"): the plane's
homography decomposes into two relative poses. On two pairs of facade photos of
a street video (not in the repository) the refined pose was the false one, 5 and 10 deg off: the rotation check
rejected 50 correctly placed photos, and with them the best views of the building's walls."""

from __future__ import annotations

import json
import logging

import cv2
import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import standpoint as sp

K = Intrinsics(1095.0, 1095.0, 640.0, 360.0, 1280, 720)
WALL = np.array([0.7, 0.3, 0.6]) / np.linalg.norm([0.7, 0.3, 0.6])  # the facade's normal, camera a
TURN_DEG, STEP = 8.6, np.array([-0.95, -0.02, 0.31])  # b's pose in a's camera


def _rot(deg: float) -> np.ndarray:
    axis = np.array([0.35, 0.93, 0.0])
    return an.exp_so3(np.radians(deg) * axis / np.linalg.norm(axis))


def _views(relief: float, seed: int = 0) -> tuple[sp.View, sp.View]:
    """Two cameras before a facade 8 m along its normal; a share ``relief`` of its points stands
    out of it (balconies)."""
    rng = np.random.default_rng(seed)
    uv = np.c_[rng.uniform(120, 1160, 900), rng.uniform(60, 660, 900)]
    ray = np.c_[(uv - [K.cx, K.cy]) / K.fx, np.ones(len(uv))]
    ray = ray[ray @ WALL > 0.25]
    off = np.where(rng.random(len(ray)) < relief, rng.uniform(0.5, 1.5, len(ray)), 0.0)
    X = ray * ((8.0 - off) / (ray @ WALL))[:, None]
    desc = rng.integers(0, 256, (len(X), 128)).astype(np.uint8)
    out = []
    for name, R, c in (("a", np.eye(3), np.zeros(3)), ("b", _rot(TURN_DEG), STEP)):
        x = (X - c) @ R
        px = x[:, :2] / x[:, 2:] * K.fx + [K.cx, K.cy] + rng.normal(0, 0.4, (len(X), 2))
        seen = (x[:, 2] > 0) & np.all((px > 0) & (px < [K.width, K.height]), axis=1)
        out.append(sp.View(name, K, an.Features(px[seen].astype(np.float32), desc[seen]), R, c))
    return out[0], out[1]


def _off(R: np.ndarray) -> float:
    return an.rot_deg(_rot(TURN_DEG).T @ R)


def test_the_matches_of_a_plane_keep_both_its_poses() -> None:
    """Noise alone chooses the refined pose of a bare wall; the true pose is always a reading."""
    false = 0
    for seed in range(6):
        tv = sp.two_view(*_views(0.0, seed))
        assert tv is not None and tv.measurable and tv.plane is not None
        near, far = sorted((_off(tv.R_ab), _off(tv.plane)))
        assert near < 1.5 and far > 2.0
        false += _off(tv.R_ab) == far
    assert false  # the refined pose is the false one for some of them


def test_a_wall_with_relief_has_one_reading() -> None:
    """The points off the plane tell its two poses apart, and a scene without a plane has none."""
    for relief in (0.35, 1.0):
        tv = sp.two_view(*_views(relief))
        assert tv is not None and tv.plane is None
        assert _off(tv.R_ab) < 0.6


def test_no_plane_no_other_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = _views(0.0)
    turned = np.c_[(a.feats.kps - [K.cx, K.cy]) / K.fx, np.ones(len(a.feats.kps))] @ _rot(8.6)
    kps = (turned[:, :2] / turned[:, 2:] * K.fx + [K.cx, K.cy]).astype(np.float32)
    turn = next(an.epipolar_hypotheses(a.feats, K, an.Features(kps, a.feats.desc), K))
    assert sp.plane_reading(turn, _rot(8.6), 1.0) is None  # a turn in place is a homography too
    e = next(an.epipolar_hypotheses(a.feats, K, b.feats, K))
    monkeypatch.setattr(cv2, "findHomography", lambda *_: (None, None))
    assert sp.plane_reading(e, np.eye(3), 1.0) is None


def _z(deg: float) -> np.ndarray:
    return an.exp_so3(np.array([0.0, 0.0, np.radians(deg)]))


def _tv(inliers: int, deg: float, plane: float | None = None, turn: float | None = None
        ) -> sp.TwoView:
    return sp.TwoView(_z(deg), 60.0, inliers, 0.5, 0.01, turn=None if turn is None else _z(turn),
                      plane=None if plane is None else _z(plane))


def _check(fits: dict[tuple[str, str], sp.TwoView], at: tuple[float, float, float]
           ) -> list[sp.PairCheck]:
    """The rotation check of three views a, b, c committed at the rotations ``at``."""
    f = an.Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    views = [sp.View(n, K, f, _z(d), np.zeros(3), False, i)
             for i, (n, d) in enumerate(zip("abc", at, strict=True))]
    pairs = sp.Pairs()
    pairs.fits.update(fits)
    return sp.measured(views, pairs)


def test_the_other_pairs_choose_the_planes_pose(caplog: pytest.LogCaptureFixture) -> None:
    """Correct poses pass whichever pose of the plane was the cheaper one, and a photo turned by
    the false pose's error is still caught."""
    fits = {("a", "b"): _tv(627, 8.4), ("b", "c"): _tv(657, 8.7), ("a", "c"): _tv(239, 5.0, 17.0)}
    with caplog.at_level(logging.INFO, "oh_my_slam.mapping.standpoint"):
        got = _check(fits, (0.0, 8.4, 17.1))
    assert max(c.deg for c in got) < 1.0, got
    assert "the plane's" in caplog.text
    assert max(c.deg for c in _check(fits, (0.0, 8.4, 5.0))) > sp.PAIR_MAX_DEG


def test_a_pair_of_three_readings_takes_the_nearest() -> None:
    chain = {("a", "b"): _tv(200, 10.0), ("b", "c"): _tv(200, 10.0)}
    for other in (_tv(150, 40.0, plane=20.5, turn=27.0), _tv(150, 40.0, plane=27.0, turn=20.5)):
        got = _check({**chain, ("a", "c"): other}, (0.0, 10.0, 20.0))
        assert len(got) == 3 and max(c.deg for c in got) < 1.0


def test_the_planes_pose_follows_its_pair() -> None:
    """Swapped frames and the stored pairs' cache keep it."""
    tv = _tv(200, 40.0, 21.0)
    back = tv.reversed()
    assert back.plane is not None and np.allclose(back.plane, _z(-21.0))
    read = sp.TwoView.from_json(json.loads(json.dumps(tv.to_json())))
    assert read.plane is not None and np.allclose(read.plane, _z(21.0))
    old = _tv(200, 40.0).to_json()
    del old["plane"]  # a map written before
    assert sp.TwoView.from_json(old).plane is None
