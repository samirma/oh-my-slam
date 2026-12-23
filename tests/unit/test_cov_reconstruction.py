"""Reconstruction (the single owner of depth and point-cloud generation) at its edges: a
server whose depth grid is not the image's, gravity of an image without a floor, a floor
refinement that keeps the prior (too little floor, two floor levels, a "floor" above the camera),
pixel selection and normals without a validity mask."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.reconstruction.api import reconstruct_image
from oh_my_slam.reconstruction.gravity import GravityEstimate, refine_with_floor
from tests.fakes.client import FakeClient, FakeFrame

K = Intrinsics(100.0, 100.0, 80.0, 60.0, 160, 120)
UP = np.array([0.0, -1.0, 0.0])  # a level camera (OpenCV axes)


def image(tmp_path: Path, client: FakeClient, depth: np.ndarray) -> Path:
    rgb = np.random.default_rng(3).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    return client.add(tmp_path / "img.png", rgb, FakeFrame(depth.astype(np.float32), K, UP))


# -- single image --------------------------------------------------------------------------------


def test_a_depth_grid_that_is_not_the_images_is_refused(tmp_path: Path) -> None:
    client = FakeClient()
    img = image(tmp_path, client, np.full((60, 80), 2.0))  # the server answered another grid
    with pytest.raises(RuntimeError, match=r"grid mismatch: image \(120, 160\) vs depth "
                                           r"\(60, 80\)"):
        reconstruct_image(img, client=client, want_gravity=False)


def test_gravity_of_an_image_without_a_floor_is_geocalibs(tmp_path: Path) -> None:
    client = FakeClient()
    img = image(tmp_path, client, np.full((120, 160), 2.0))  # a wall facing the camera
    frame = reconstruct_image(img, client=client)
    g = frame.gravity
    assert g is not None and g.source == "geocalib" and np.allclose(g.up_cam, UP)
    assert g.floor_height is None
    assert frame.meta["geocalib_focal_px"] == K.fx


def test_ignored_pixels_give_gravity_no_floor(tmp_path: Path) -> None:
    """map.md §2 "Ignored pixels": the robot's tray, leaning 4 deg before a wall, is no floor. The
    model still sees the image unaltered, and the depth keeps the tray."""
    lean = np.radians(4.0)
    n = np.array([0.0, np.cos(lean), np.sin(lean)])  # the tray's normal, 0.4 m below the camera
    v, u = np.mgrid[:120, :160]
    ray = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones(u.shape)], -1)
    tray = v >= 80
    depth = np.where(tray, 0.4 / np.where(tray, ray @ n, 1.0), 3.0)
    client = FakeClient()
    img = image(tmp_path, client, depth)
    seen = reconstruct_image(img, client=client).gravity
    assert seen is not None and seen.source == "geocalib+floor"
    assert np.degrees(np.arccos(seen.up_cam @ UP)) > 2.0  # without the mask it is one
    frame = reconstruct_image(img, client=client, ignore=np.kron(tray, np.ones((4, 4))) > 0)
    g = frame.gravity
    assert g is not None and g.source == "geocalib" and np.allclose(g.up_cam, UP)
    assert np.allclose(frame.depth, depth)


def _plane(height: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` camera-frame points of a horizontal surface ``height`` m along up (UP)."""
    return np.c_[rng.uniform(-2, 2, n), np.full(n, -height), rng.uniform(1, 5, n)]


def _above(lo: float, hi: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return np.c_[rng.uniform(-1, 1, n), -rng.uniform(lo, hi, n), rng.uniform(2, 4, n)]


@pytest.mark.parametrize(("case", "min_inliers"), [
    ("two floor levels", 1000),  # the band holds both; the plane only one of them
    ("too little floor", 5000),  # the band itself is smaller than needed
    ("floor above the camera", 300),  # the lowest surface is over the camera's head
])
def test_the_floor_refinement_keeps_the_prior(case: str, min_inliers: int) -> None:
    rng = np.random.default_rng(7)
    if case == "floor above the camera":
        pts = np.r_[_plane(0.5, 600, rng), _above(0.7, 1.5, 500, rng)]
    else:
        pts = np.r_[_plane(-1.5, 600, rng), _plane(-1.4, 600, rng), _above(-1.2, -0.5, 500, rng)]
    prior = GravityEstimate(up_cam=UP.copy(), source="geocalib", roll_unc_deg=2.0)
    assert refine_with_floor(pts, prior, min_inliers=min_inliers) is prior


def test_a_single_floor_level_refines_the_prior() -> None:
    rng = np.random.default_rng(7)
    pts = np.r_[_plane(-1.5, 1200, rng), _above(-1.2, -0.5, 500, rng)]
    prior = GravityEstimate(up_cam=UP.copy(), source="geocalib")
    g = refine_with_floor(pts, prior, min_inliers=1000)
    assert g.source == "geocalib+floor" and g.floor_height == pytest.approx(1.5, abs=1e-6)


# -- depth alignment -----------------------------------------------------------------------------


# -- fusion --------------------------------------------------------------------------------------
