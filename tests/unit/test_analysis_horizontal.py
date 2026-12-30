"""Frame analysis (api.md §7): the range scan's unsupported beams, through the Starlette app with
``tests.fakes.service.FakeBackend`` (the fixtures of ``test_service_analyse``), every body checked
against api.schema.json; the tilt of a floor plane from the up axis."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pytest
from PIL import Image

from oh_my_slam.mapping import analysis
from oh_my_slam.reconstruction.pointcloud import supported_pixels
from tests.unit.test_service_analyse import An, _knobs, an

__all__ = ["_knobs", "an"]  # the fixtures


def jpeg(grey: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((480, 640, 3), grey, np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def test_border_edge_and_low_confidence_pixels_hold_no_beam(an: An) -> None:
    """"Beams that are not sure" through the API: the model's depth leaves phantoms at 0.4 m on the
    image's border, on a sliver of depth edges and beside its low-confidence pixels (no
    depth); a beam that those alone hold is unseen with support 0, never a short obstacle, and
    the wall the other beams see keeps its range, held by many pixels."""
    cam = {"fx": 300.0, "fy": 300.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480,
           "height_above_floor_m": 0.5}
    d = np.zeros((480, 640), np.float32)
    d[:, 100:540] = 3.0  # a wall 3 m ahead in the middle of the image; no depth elsewhere ...
    d[:, :8] = 0.4  # ... but an 8 px band on the image's border at 0.4 m
    d[:, 400:403] = 0.4  # ... a sliver of depth edges (3 px) at 0.4 m on the wall
    d[:, 560:565] = 0.4  # ... and a phantom beside the model's low-confidence pixels
    an.backend.other_depth = d
    doc = an.analyse({"image": "i", "camera": cam, "outputs": ["range_scan"]}, {"i": jpeg(43)})
    beams = {b["bearing_deg"]: b for b in doc["range_scan"]}

    def at(col: float) -> dict[str, Any]:  # gravity_camera: counter-clockwise from the view
        return beams[float(round(math.degrees(math.atan2(-(col - 320.0), 300.0))))]

    for col in (2.0, 401.0, 562.0):
        assert (at(col)["kind"], at(col)["range_m"], at(col)["support"]) == ("unseen", None, 0)
    centre = beams[0.0]
    assert centre["kind"] == "obstacle" and centre["range_m"] == pytest.approx(3.0, abs=0.01)
    assert centre["support"] > analysis.MIN_BEAM_SUPPORT


def test_the_tilt_of_a_floor_plane() -> None:
    assert analysis.tilt_deg(np.array([0.0, 0.0, 1.0])) == 0.0
    n = np.array([math.sin(math.radians(7.0)), 0.0, math.cos(math.radians(7.0))])
    assert analysis.tilt_deg(n) == pytest.approx(7.0)


def test_supported_pixels() -> None:
    d = np.full((40, 60), 2.0)
    d[10, 10] = 0.0  # no depth
    d[30:, 40:] = 1.0  # a step: a depth edge along it
    ok = supported_pixels(d, 2, 3)
    assert not (ok[:3].any() or ok[-3:].any() or ok[:, :3].any() or ok[:, -3:].any())
    # the hole and the pixels around it it makes edges of (3 x 3), 2 px further
    assert not ok[7:14, 7:14].any() and ok[6, 6] and ok[14, 14] and ok[20, 20]
    assert not ok[28:33, 45].any() and not ok[35, 38:43].any() and ok[35, 50] and ok[25, 45]
    assert supported_pixels(d, 0, 0).sum() > ok.sum()
    tiny = np.full((2, 2), 1.0)
    tiny[0, 0] = 0.0
    assert not supported_pixels(tiny, 5, 0).any()
