"""``Job.focal_warnings`` (api.md §4): a camera whose stated focal length the multi-view model
finds wrong is named, and nothing else changes."""

from __future__ import annotations

import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.service.focal_check import merged, of_call

K = Intrinsics(500.0, 500.0, 320.0, 240.0, 640, 480)
CAMS = {"a": {"fx": 500.0}, "b": {"fx": 500.0}, "cam": {"fx": 500.0}}


def test_views_that_agree_on_another_focal_length_warn() -> None:
    [w] = of_call([("cam", K, 600.0 + i) for i in range(8)], CAMS)
    assert w["camera_id"] == "cam" and w["views"] == 8 and w["stated_fx_px"] == 500.0
    assert w["estimated_fx_px"] == pytest.approx(603.5)
    # both are given for the camera as sent, whose fx is not the one of its canonical pinhole
    [w] = of_call([("cam", K, 600.0)] * 8, {"cam": {"fx": 400.0}})
    assert w["stated_fx_px"] == 400.0 and w["estimated_fx_px"] == pytest.approx(480.0)


@pytest.mark.parametrize("found", [
    [600.0] * 7,  # too few views
    [530.0] * 8,  # 6 % off
    [520.0, 700.0] * 4])  # they do not agree
def test_what_does_not_warn(found: list[float]) -> None:
    assert of_call([("cam", K, f) for f in found], CAMS) == []


def test_each_camera_keeps_its_largest_deviation() -> None:
    small, large = (of_call([(cid, K, f)] * 8, CAMS) for cid, f in (("a", 560.0), ("a", 400.0)))
    other = of_call([("b", K, 600.0)] * 8, CAMS)
    assert merged(small, large + other) == large + other
    assert merged(large, small) == large
