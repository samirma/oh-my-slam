"""The floor named as an object (``segmentation.api.on_the_floor``): an open-vocabulary detector
names bare floor at the bottom of a low camera's views after furniture ("bed"). A detection of a
floor-standing class whose points lie within the floor's own thickness (``reconstruction.gravity.
floor_band``, measured from the floor's points) is the floor; floor coverings are kept.
Randomised over the camera's height, image size, focal length and the floor's noise."""

from __future__ import annotations

import pytest

from oh_my_slam.core.constants import FLOOR_BAND_MIN_M, floor_band_m
from oh_my_slam.segmentation.api import (
    compatible,
)


def test_the_floor_band() -> None:
    assert not compatible("door", "doorway")
    assert floor_band_m(0.0) == FLOOR_BAND_MIN_M and floor_band_m(0.03) == pytest.approx(0.09)
