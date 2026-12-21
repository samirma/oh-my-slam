"""map.md §5 ``mean_rgb`` on the older mapper: each sighting records the robust colour of its
detection's pixels (``Observation.colour``, ``Sighting.rgb``), and the observed colour is the
pixel-weighted mean of the sightings that saw the object best (``sightings_rgb``); a legacy record
whose sightings carry no colour takes its cloud points' median (``service.objects``)."""

from __future__ import annotations

import numpy as np

from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.mapping import objects as ob
from oh_my_slam.mapping.objects import Observation, Sighting
from oh_my_slam.mapping.validity import View
from oh_my_slam.segmentation.api import LiftedInstance
from oh_my_slam.segmentation.detect import Detection
from oh_my_slam.segmentation.lift import Lifted

K = Intrinsics(20.0, 20.0, 10.0, 10.0, 20, 20)


def _observation(mask: np.ndarray, valid: np.ndarray, rgb: np.ndarray | None) -> Observation:
    pts = np.tile([0.0, 0.0, 2.0], (12, 1)) + np.arange(12)[:, None] * 0.01
    inst = LiftedInstance(Detection("chair", 0.9, "yoloe", mask, (0, 0, 20, 20)), mask,
                          Lifted(pts, np.arange(12)))
    view = View(np.full((20, 20), 2.0, np.float32), valid, K, Pose.identity())
    return Observation.of(3, view, inst, rgb=rgb)


def test_a_sighting_records_its_detection_s_colour() -> None:
    mask = np.zeros((20, 20), bool)
    mask[4:16, 4:16] = True
    rgb = np.zeros((20, 20, 3), np.uint8)
    rgb[mask] = (200, 40, 40)
    valid = np.ones((20, 20), bool)
    valid[4:10] = False  # no depth there (an ignored band): its pixels give no colour
    rgb[4:10] = (0, 0, 255)
    s = _observation(mask, valid, rgb).sighting
    assert s.pixels == 144 and s.rgb == (200.0, 40.0, 40.0)
    # recorded with the object, and read back; a sighting written before colours were: none
    assert Sighting.from_list(s.to_list()) == s
    assert Sighting.from_list(s.to_list()[:14]).rgb is None
    # no image: no colour; an image of another grid: none either
    assert _observation(mask, valid, None).colour() == (144, None)
    assert _observation(mask, valid, np.zeros((5, 5, 3), np.uint8)).colour() == (144, None)
    # no valid pixel under the mask, or a validity of another grid: the mask's own pixels
    assert _observation(mask, np.zeros((20, 20), bool), rgb).colour()[1] is not None
    assert _observation(mask, np.ones((5, 5), bool), rgb).colour()[1] is not None
    # an empty mask has no colour
    assert _observation(np.zeros((20, 20), bool), valid, rgb).colour() == (0, None)


def _row(frame: int, border: float, pixels: int, rgb: tuple[float, float, float] | None
         ) -> list[float]:
    return Sighting(frame, 50, border, (0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.1, 0.1, 1.1),
                    pixels=pixels, rgb=rgb).to_list()


def test_the_observed_colour_is_from_the_views_that_saw_it_best() -> None:
    rows = [_row(0, 0.0, 100, (100.0, 0.0, 0.0)), _row(1, 0.0, 300, (200.0, 0.0, 0.0)),
            _row(2, 0.9, 900, (0.0, 0.0, 255.0)),  # cut by the border: after the uncut
            _row(3, 0.0, 50, (0.0, 255.0, 0.0)),
            _row(4, 0.0, 5000, (0.0, 0.0, 0.0)),  # masked: no view of it
            _row(5, 0.0, 9000, None)[:14]]  # a legacy sighting: no colour
    got = ob.sightings_rgb(rows, {4})
    assert got is not None
    assert np.allclose(got, [(100 * 100 + 200 * 300) / 450, 50 * 255 / 450, 0.0])
    # a legacy record: no colour from its sightings (the caller takes its cloud's median)
    assert ob.sightings_rgb([rows[5]], set()) is None and ob.sightings_rgb([], set()) is None
    assert ob.sightings_rgb([_row(6, 0.0, 0, (1.0, 2.0, 3.0))], set()) is None
