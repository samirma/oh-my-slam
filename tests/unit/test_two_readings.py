"""A camera turning in place has two readings (README "Two readings of a turn"): its matches also
fit, at a lower cost, a camera that turned about twice as far while it moved. The rotation check
measured that false reading on ``examples/camera``: it rejected 13 correctly placed photos of 36
as ``rotation_inconsistent`` (most of the window side of the office), and passed a photo that was
turned by its error."""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import standpoint as sp
from oh_my_slam.service.cameras import Camera

PHOTOS = Path(__file__).parents[2] / "examples" / "camera"
# tools/evaluate/evaluate.py CAMERA_LENS_FX, CAMERA_LENS_OPENCV
LENS = Camera(1392.0, 1392.0, 960.0, 540.0, 1920, 1080,
              (1.995316, 0.819515, 0.0, 0.0, 0.036361, 2.519306, 1.590713, 0.20375))
# each photo's rotation (rotation vector, rad) in the first one's camera, from one fit of the
# epipolar geometry of all 36 photos (233 pairs, 46239 matches): no engine, no map
TRUE = {"img_033_p09_floor": (0.0, 0.0, 0.0), "img_034_p09_low": (0.2801, 0.0015, 0.0029),
        "img_039_p10_low": (0.4028, -0.4715, -0.0133),
        "img_040_p10_floor": (0.0919, -0.4596, -0.0943)}
LOW, FLOOR = "img_039_p10_low", "img_040_p10_floor"


@functools.cache
def _features(name: str) -> an.Features:
    bgr = cv2.imread(str(PHOTOS / f"{name}.jpg"))
    assert bgr is not None
    return an.features(LENS.rectify(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


@functools.cache
def _pairs() -> sp.Pairs:
    """The photos' two-view fits, each fitted once for the module."""
    return sp.Pairs()


def _photos(turned: dict[str, float] | None = None) -> list[sp.View]:
    """The photos at their true rotations, those of ``turned`` pitched off them (deg)."""
    out = []
    for i, (name, v) in enumerate(TRUE.items()):
        off = np.array([np.radians((turned or {}).get(name, 0.0)), 0.0, 0.0])
        out.append(sp.View(name, LENS.canonical(), _features(name),
                           an.exp_so3(np.array(v)) @ an.exp_so3(off), np.zeros(3), False, i))
    return out


def test_photos_of_a_turn_in_place_pass_at_their_true_rotations() -> None:
    views = _photos()
    got = sp.measured(views, _pairs())
    # their strongest pair, of two readings, has no chain of stronger pairs: its false reading is
    # no measurement; the others judge both photos
    pairs = [{c.a, c.b} for c in got]
    assert {LOW, FLOOR} not in pairs and {LOW, FLOOR} <= set().union(*pairs)
    assert max(c.deg for c in got) < 5.0, got
    assert sp.contradicted(got, set(TRUE)) == set()


def test_a_photo_turned_by_the_false_readings_error_is_caught() -> None:
    """The false reading agrees with a photo pitched 18 deg off its true rotation: the check
    then blamed its neighbour or nothing."""
    got = sp.measured(_photos({LOW: 18.0}), _pairs())
    assert sp.contradicted(got, set(TRUE)) == {LOW}


def _z(deg: float) -> np.ndarray:
    return an.exp_so3(np.array([0.0, 0.0, np.radians(deg)]))


def _tv(inliers: int, deg: float, turn: float | None = None) -> sp.TwoView:
    return sp.TwoView(_z(deg), 5.0, inliers, 0.5, 0.01, turn=None if turn is None else _z(turn))


def _measured_deg(fits: dict[tuple[str, str], sp.TwoView]) -> dict[str, float]:
    f = an.Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    views = [sp.View(n, LENS.canonical(), f, np.eye(3), np.zeros(3), False, i)
             for i, n in enumerate("abc")]
    pairs = sp.Pairs()
    pairs.fits.update({p: None for p in (("a", "b"), ("a", "c"), ("b", "c"))
                       if p not in fits and p[::-1] not in fits})
    pairs.fits.update(fits)
    got = {frozenset((views[i].name, views[j].name)): round(an.rot_deg(tv.R_ab), 3)
           for i, j, tv in sp.evaluated(views, pairs)}
    return {a + b: got[frozenset((a, b))] for a, b in fits if frozenset((a, b)) in got}


def test_the_chain_of_stronger_pairs_chooses_the_reading(caplog: pytest.LogCaptureFixture
                                                         ) -> None:
    """The turn, or the moving pose (a phone carried along), whichever is nearer to the chain;
    with neither near it the cycle rule leaves the pair out."""
    chain = {("a", "b"): _tv(200, 10.0), ("b", "c"): _tv(200, 10.0)}
    with caplog.at_level(logging.INFO, "oh_my_slam.mapping.standpoint"):
        assert _measured_deg({**chain, ("a", "c"): _tv(150, 40.0, 21.0)})["ac"] == 21.0
    assert "two readings" in caplog.text
    assert _measured_deg({**chain, ("a", "c"): _tv(150, 22.0, 40.0)})["ac"] == 22.0
    assert _measured_deg({**chain, ("a", "c"): _tv(150, 60.0, 45.0)}).keys() == {"ab", "bc"}


@pytest.mark.parametrize("inliers", [200, 900])
def test_weaker_pairs_never_choose_a_reading(inliers: int) -> None:
    """map.md §1 "Cycle consistency": a chain has strictly more inliers than the pair it judges.
    Without one, a pair of two readings is not measurable, and one of a single reading keeps
    its own rotation, whatever the weaker pairs say."""
    chain = {("a", "b"): _tv(200, 10.0), ("b", "c"): _tv(200, 10.0)}
    assert _measured_deg({**chain, ("a", "c"): _tv(inliers, 40.0, 21.0)}) \
        == {"ab": 10.0, "bc": 10.0}
    assert _measured_deg({("a", "c"): _tv(inliers, 40.0, 21.0)}) == {}
    assert _measured_deg({("a", "c"): _tv(inliers, 40.0)}) == {"ac": 40.0}


@pytest.mark.parametrize("names", ["abc", "bca", "cab"])
def test_the_frames_order_changes_no_reading(names: str) -> None:
    a, b, c = names
    fits = {(a, b): _tv(900, 10.0), (b, c): _tv(800, 11.0), (a, c): _tv(200, 35.0, 20.0)}
    assert _measured_deg(fits) == {a + b: 10.0, b + c: 11.0, a + c: 20.0}


def test_a_second_reading_follows_its_pair() -> None:
    """Swapped frames and the stored pairs' cache keep it."""
    tv = _tv(200, 40.0, 21.0)
    back = tv.reversed()
    assert back.turn is not None and np.allclose(back.turn, _z(-21.0))
    read = sp.TwoView.from_json(json.loads(json.dumps(tv.to_json())))
    assert read.turn is not None and np.allclose(read.turn, _z(21.0))
    old = _tv(200, 40.0).to_json()
    del old["turn"]  # a map written before
    assert sp.TwoView.from_json(old).turn is None
