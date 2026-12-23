"""Point clouds, gravity refinement, depth alignment and fusion on synthetic scenes (no server)."""

from __future__ import annotations

import numpy as np

from oh_my_slam.core.geometry import angle_between_deg
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.reconstruction.gravity import GravityEstimate, refine_with_floor
from oh_my_slam.reconstruction.pointcloud import PointNormals, pixel_mask, pixel_points
from tests.synth.scene import default_room, look_at, render

K = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240)


def test_pixel_points_unproject_the_selected_pixels() -> None:
    room = default_room()
    pose = look_at(np.array([2.5, 2.0, 1.5]), np.array([0.0, 0.0, 0.5]))
    r = render(room, pose, K)
    m = pixel_mask(r.depth, r.depth > 0)
    assert m.sum() > 0.8 * (r.depth > 0).sum()
    pts, idx = pixel_points(r.depth, K, m)
    assert len(pts) == m.sum() and m.reshape(-1)[idx].all()
    # floor pixels unproject to z ~ 0 in the map frame
    floor = (r.ids.reshape(-1)[idx] == 0)
    assert np.abs(pose.apply(pts)[floor, 2]).max() < 0.02


def test_a_mask_and_normals_edges() -> None:
    d = np.full((4, 4), 2.0)
    assert pixel_mask(d).all()  # no validity mask: every finite depth counts
    pn = PointNormals(np.c_[np.random.default_rng(0).uniform(0, 1, (50, 2)), np.zeros(50)],
                      np.array([[0.5, 0.5, 3.0]]))
    first = pn.at(np.arange(10))
    assert np.array_equal(pn.at(np.arange(20))[:10], first)  # the index is built once
    assert np.allclose(first[:, 2], 1.0)


def test_gravity_floor_refinement_within_5_degrees() -> None:
    room = default_room()
    pose = look_at(np.array([2.5, 2.0, 1.5]), np.array([0.0, 0.0, 0.3]))
    r = render(room, pose, K)
    xyz, _ = pixel_points(r.depth, K, r.depth > 0)
    up = pose.R.T @ np.array([0.0, 0.0, 1.0])

    def tilted(deg: float) -> np.ndarray:
        side = np.cross(up, [1.0, 0.0, 0.0])
        out: np.ndarray = up + np.tan(np.radians(deg)) * side / np.linalg.norm(side)
        return out / np.linalg.norm(out)

    prior = GravityEstimate(tilted(3.0), "geocalib", 1.0, 1.5)
    est = refine_with_floor(xyz, prior)
    assert est.source == "geocalib+floor" and angle_between_deg(est.up_cam, up) < 0.5
    assert est.floor_height is not None and abs(est.floor_height - 1.5) < 0.03
    # a prior about 20 degrees off is kept (the floor's normal lies outside the 5 degrees)
    far = up + [0.4, 0.0, 0.0]
    kept = refine_with_floor(xyz, GravityEstimate(far / np.linalg.norm(far), "geocalib"))
    assert kept.source == "geocalib"
    assert refine_with_floor(xyz[:10], prior) is prior  # too few points
    flat = np.tile([0.3, 0.2, 2.0], (500, 1))
    assert refine_with_floor(flat, prior) is prior  # no height range: no floor to find
    assert refine_with_floor(np.tile(xyz, (3, 1)), prior).source == "geocalib+floor"  # thinned
