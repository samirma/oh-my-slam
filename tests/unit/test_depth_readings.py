"""Every reading of a pair takes the depth confirmation (map.md §1 "Several readings", README
"Readings and depth"). On the client's pair H3-H4 (an RGB-D camera turning in place before a plain
wall; the pictures are not in the repository) a slide along the wall agreed with the depth images
as well as the true turn did. Only the refined pose was tested, and it was the slide: 14.55 deg
measured for a turn of 30.75 deg, past the pair limit, so a correct update was rejected."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import standpoint as sp

F, W, H, WALL_M = 554.0, 640, 480, 1.6
K = Intrinsics(F, F, W / 2, H / 2, W, H)
GRID = Intrinsics(F / 4, F / 4, W / 8, H / 8, W // 4, H // 4)
NORMAL = an.exp_so3(np.array([0.0, np.radians(-19.0), 0.0]))[:, 2]  # the wall's, away from a
ALONG = np.cross([0.0, 1.0, 0.0], NORMAL)


def _yaw(deg: float) -> np.ndarray:
    return an.exp_so3(np.array([0.0, np.radians(deg), 0.0]))


def _views(seed: int, turn_deg: float = 30.75, step: tuple[float, float, float] = (0.02, 0.0, 0.0)
           ) -> tuple[sp.View, sp.View]:
    """Two RGB-D cameras before a wall with a few panels on it, whose texture is one band; b
    turned by ``turn_deg`` and moved by ``step`` in a's camera."""
    rng = np.random.default_rng(seed)
    panels = [(rng.uniform(-2.5, 2.5), rng.uniform(-1, 1), rng.uniform(0.15, 0.4),
               rng.uniform(0.1, 0.5)) for _ in range(8)]

    def depth(R: np.ndarray, c: np.ndarray, uv: np.ndarray) -> np.ndarray:
        d = np.c_[(uv - [K.cx, K.cy]) / F, np.ones(len(uv))] @ R.T
        z = (WALL_M - c @ NORMAL) / (d @ NORMAL)
        z = np.where(z > 0, z, np.inf)
        for x, y, half, out in panels:
            q = (WALL_M - out - c @ NORMAL) / (d @ NORMAL)
            X = c + d * q[:, None]
            on = (q > 0) & (abs(X @ ALONG - x) < half) & (abs(X[:, 1] - y) < half)
            z = np.where(on & (q < z), q, z)
        return z

    uv = np.c_[rng.uniform(5, W - 5, 480), H / 2 + rng.uniform(-20, 20, 480)]
    X = np.c_[(uv - [K.cx, K.cy]) / F, np.ones(480)] * depth(np.eye(3), np.zeros(3), uv)[:, None]
    desc = rng.integers(0, 256, (480, 128)).astype(np.uint8)
    ys, xs = np.mgrid[0:H:4, 0:W:4]
    grid = np.c_[xs.ravel() + 2.0, ys.ravel() + 2.0]
    out = []
    for i, (R, c) in enumerate(((np.eye(3), np.zeros(3)), (_yaw(turn_deg), np.array(step)))):
        x = (X - c) @ R
        px = x[:, :2] / x[:, 2:] * F + [K.cx, K.cy]
        seen = (x[:, 2] > 0.05) & (abs(depth(R, c, px) - x[:, 2]) < 0.02 * x[:, 2])
        px += rng.normal(0, 1.1, px.shape)
        seen &= np.all((px > 0) & (px < [W, H]), axis=1)
        z = depth(R, c, grid)
        img = np.where(z < 8, z, 0).reshape(H // 4, W // 4).astype(np.float32)
        out.append(sp.View("ab"[i], K, an.Features(px[seen].astype(np.float32), desc[seen]), R, c,
                           order=i, depth=lambda img=img: (img, GRID)))
    return out[0], out[1]


def _off(R: np.ndarray, turn_deg: float = 30.75) -> float:
    return an.rot_deg(_yaw(turn_deg).T @ R)


def _fit(seed: int, *motion: Any) -> tuple[sp.View, sp.View, sp.TwoView]:
    a, b = _views(seed, *motion)
    tv = sp.two_view(a, b)
    assert tv is not None and tv.measurable and tv.t_m is not None
    return a, b, tv


@pytest.mark.parametrize("seed", [420, 892])
def test_a_turn_before_a_wall_is_measured_as_the_turn(seed: int) -> None:
    """The refined pose of these pairs is a slide of 0.4-0.5 m, 12-14 deg off the turn, and both
    depth images confirm it: it was the measurement, and rejected the committed poses, which are
    the true ones."""
    a, b, tv = _fit(seed)
    assert _off(tv.R_ab) < 2.0 and float(np.linalg.norm(tv.t_m)) < 0.06 and not tv.others
    inconsistent, rows = sp.check([a, b], sp.Pairs())
    assert not inconsistent and len(rows) == 1


@pytest.mark.parametrize(("seed", "step"), [(42, (0.3, 0.0, 0.1)), (31, (0.15, 0.0, 0.3))])
def test_a_movement_is_not_measured_as_a_turn(seed: int, step: tuple[float, float, float]
                                              ) -> None:
    """The other way round: the plain turn of these pairs, 8-10 deg off, passes the depth
    confirmation beside the true movement."""
    _, _, tv = _fit(seed, 18.0, step)
    assert _off(tv.R_ab, 18.0) < 1.0 and np.allclose(tv.t_m, step, atol=0.06) and not tv.others


def test_a_wrong_committed_turn_is_still_caught() -> None:
    a, b = _views(892)
    b.R = _yaw(30.75 - 14.0)
    assert sp.check([a, b], sp.Pairs())[0]


UNDECIDED = 789  # both its readings hold their matches about as well, 0.3 and 4.6 deg off


def _with_chain(a: sp.View, b: sp.View, R_ab: np.ndarray) -> list[tuple[int, int, sp.TwoView]]:
    """The pairs kept among a, b and a third view c whose two stronger pairs say ``R_ab``."""
    c = sp.View("c", K, a.feats, a.R, a.c, order=2)
    pairs = sp.Pairs()
    pairs.fits[("a", "c")] = sp.TwoView(np.eye(3), 5.0, 900, 0.5, 0.01)
    pairs.fits[("b", "c")] = sp.TwoView(R_ab.T, 5.0, 900, 0.5, 0.01)
    return sp.evaluated([a, b, c], pairs)


def test_readings_the_matches_do_not_separate_wait_for_the_chain(
        caplog: pytest.LogCaptureFixture) -> None:
    a, b, tv = _fit(UNDECIDED)
    assert len(tv.others) == 1 and _off(tv.R_ab) < 1.0 and 4.0 < _off(tv.others[0]) < 5.0
    assert tv.depth and tv.confirmed and not tv.ambiguous
    assert sp.measured([a, b], sp.Pairs()) == []  # no chain: not measurable
    for R in (tv.R_ab, tv.others[0]):
        with caplog.at_level(logging.INFO, "oh_my_slam.mapping.standpoint"):
            got = next(f for i, j, f in _with_chain(a, b, R) if (i, j) == (0, 1))
        assert np.allclose(got.R_ab, R)
    # the reading of fewer matches has no depth position: that was the other's
    assert (got.t_m, got.agreement, got.predicted_px) == (None, None, None)
    assert "deg holding fewer: the chain of stronger pairs takes the latter" in caplog.text


def test_an_undecided_pair_still_lets_its_reference_place_a_frame() -> None:
    """map.md §1 "Several readings": the gate compares a candidate with the reading that holds
    the most matches, by the rules of symmetric scenes and translational twins."""
    a, b, tv = _fit(UNDECIDED)
    pairs = sp.Pairs()
    assert sp.places(a, b, an.pose(b.R, b.c), pairs) and not sp.ambiguous(a, b, pairs)
    slid = an.pose(tv.R_ab, tv.t_m + 0.5 * ALONG)
    assert not sp.places(a, b, slid, pairs)


def test_what_a_reading_must_hold_to_stay(monkeypatch: pytest.MonkeyPatch,
                                          caplog: pytest.LogCaptureFixture) -> None:
    """On seed 892 the slide holds 26 matches and the turn 157, found by two readings that count
    as one; on ``UNDECIDED`` 157 and 125."""
    with caplog.at_level(logging.INFO, "oh_my_slam.mapping.standpoint"):
        _fit(892)
        _fit(UNDECIDED)
    for text in ("confirmed, holds 26 of 187 matches", "confirmed, holds 157 of 187 matches",
                 "confirmed, holds 125 of 184 matches", "(207 inliers), or 31.58 deg"):
        assert text in caplog.text
    monkeypatch.setattr(sp, "READING_RIVAL_SHARE", 0.1)
    assert len(_fit(892)[2].others) == 1
    monkeypatch.setattr(sp, "READING_RIVAL_SHARE", 0.9)
    assert not _fit(UNDECIDED)[2].others


def test_a_reading_the_depth_images_reject_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever it holds: with the turn's depth confirmation failing, the slide is all that is
    left, and with every reading's failing the pair is not measurable."""
    check = sp.depth_check

    def turn_fails(a: an.DepthRef, b: an.DepthRef) -> Any:
        ok, ab, ba = check(a, b)
        return ok and _off(b.T[:3, :3]) > 5.0, ab, ba

    monkeypatch.setattr(sp, "depth_check", turn_fails)
    assert _off(_fit(892)[2].R_ab) > 10.0
    monkeypatch.setattr(sp, "depth_check", lambda a, b: (False, *check(a, b)[1:]))
    tv = sp.two_view(*_views(892))
    assert tv is not None and not tv.measurable


def test_a_stored_pair_measured_by_older_rules_is_measured_again(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1 "Stored-to-stored pairs"."""
    a, b = _views(892)
    cache: dict[str, Any] = {}
    monkeypatch.setattr(sp, "MEASURING_RULES", 1)
    sp.Pairs(cache).stored(a, b)
    (old,) = cache
    cache[old] = None  # what the older rules gave
    assert sp.Pairs(cache).stored(*_views(892)) is None  # the same rules: reused
    monkeypatch.undo()
    got = sp.Pairs(cache).stored(*_views(892))
    assert got is not None and _off(got.R_ab) < 2.0 and len(cache) == 2
