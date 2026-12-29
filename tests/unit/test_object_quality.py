"""Object quality: floor grounding only where the evidence supports it, and no support in an
object's mask."""

from __future__ import annotations

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.segmentation.api import fit_object_obb
from oh_my_slam.segmentation.obb import OBB

UP = np.array([0.0, 0.0, 1.0])
K = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240)


def slab(rng: np.random.Generator, size: tuple[float, float, float],
         center: tuple[float, float, float], n: int = 3000) -> np.ndarray:
    """Points filling a box (a visible surface patch when one side is thin)."""
    return rng.uniform(-0.5, 0.5, (n, 3)) * np.asarray(size) + np.asarray(center)


def bottom(b: OBB) -> float:
    return float(b.center[2] - b.size[2] / 2)


# --- floor grounding (segmentation) --------------------------------------------------------------


def test_grounding_only_where_the_evidence_supports_it() -> None:
    rng = np.random.default_rng(0)
    floor = 0.0
    # a chair's backrest showing 0.3 m above a table: its lower part is hidden -> grounded
    b = fit_object_obb(slab(rng, (0.45, 0.05, 0.3), (0, 0, 0.65)), "chair", UP, floor)
    assert bottom(b) == pytest.approx(floor, abs=1e-6) and b.size[2] == pytest.approx(0.8, abs=0.03)
    # a table seen from above shows only its top: grounded whatever the top's thickness
    b = fit_object_obb(slab(rng, (1.0, 0.6, 0.04), (0, 0, 0.73)), "dining table", UP, floor)
    assert bottom(b) == pytest.approx(floor, abs=1e-6)
    # a 5 cm print lying on a 0.9 m counter, detected as a person: never extended to the floor
    b = fit_object_obb(slab(rng, (0.3, 0.2, 0.05), (0, 0, 0.93)), "person", UP, floor)
    assert b.size[2] < 0.1 and bottom(b) > 0.85
    # ... nor a tiny fragment of a floor-standing class
    b = fit_object_obb(slab(rng, (0.08, 0.05, 0.06), (0, 0, 0.5)), "chair", UP, floor)
    assert b.size[2] < 0.1
    # a plant on a table is not closed down to the floor; one trimmed at the floor contact is
    b = fit_object_obb(slab(rng, (0.3, 0.3, 0.4), (0, 0, 0.95)), "potted plant", UP, floor)
    assert bottom(b) > 0.7
    b = fit_object_obb(slab(rng, (0.3, 0.3, 0.4), (0, 0, 0.3)), "potted plant", UP, floor)
    assert bottom(b) == pytest.approx(floor, abs=1e-6)
    # a door whose lower 0.4 m the keyframes that detected it never saw (behind a kitchen island)
    b = fit_object_obb(slab(rng, (0.85, 0.05, 1.5), (0, 0, 1.15)), "door", UP, floor)
    assert bottom(b) == pytest.approx(floor, abs=1e-6) and b.size[2] == pytest.approx(1.9, abs=0.05)
    # classes that are not floor-standing keep their visible box; no floor, no grounding
    b = fit_object_obb(slab(rng, (0.07, 0.07, 0.25), (0, 0, 0.3)), "bottle", UP, floor)
    assert bottom(b) > 0.15
    b = fit_object_obb(slab(rng, (0.45, 0.05, 0.3), (0, 0, 0.65)), "chair", UP, None)
    assert b.size[2] == pytest.approx(0.3, abs=0.03)


def test_support_bled_onto_is_trimmed_from_a_mask() -> None:
    """A window's mask that ran onto a strip of the windowsill in front of it: the strip is
    trimmed from the mask and from the lifted points; a laptop's base (half of it) and a flat
    keyboard are left whole."""
    from oh_my_slam.segmentation.api import LiftedInstance, trim_support
    from oh_my_slam.segmentation.detect import Detection
    from oh_my_slam.segmentation.lift import lift_mask

    p = np.radians(25.0)  # the camera at the origin looks along +x, 25° down
    f = np.array([np.cos(p), 0.0, -np.sin(p)])
    right = np.array([0.0, -1.0, 0.0])
    pose = Pose(np.stack([right, np.cross(f, right), f], axis=1), np.zeros(3))
    v, u = np.mgrid[0:240, 0:320]
    rays = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones(u.shape)], -1) @ pose.R.T

    def scene(vertical: tuple[float, float, float], horizontal: tuple[float, float, float],
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Depth of a vertical plane at x = ``vertical[0]`` (z from its [1] to [2]) above a
        horizontal one at z = ``horizontal[0]`` (x from [1] to [2]), |y| <= 0.4; the masks of
        each."""
        with np.errstate(divide="ignore", invalid="ignore"):
            tv = vertical[0] / rays[..., 0]
            zv = tv * rays[..., 2]
            onv = (tv > 0) & (np.abs(tv * rays[..., 1]) <= 0.4) & (zv >= vertical[1]) \
                & (zv <= vertical[2])
            th = horizontal[0] / rays[..., 2]
            xh = th * rays[..., 0]
            onh = (th > 0) & (np.abs(th * rays[..., 1]) <= 0.4) & (xh >= horizontal[1]) \
                & (xh <= horizontal[2])
        depth = np.where(onv, tv, np.where(onh, th, 3.0))
        onh &= ~onv
        return depth.astype(np.float32), onv, onh

    def instance(mask: np.ndarray, depth: np.ndarray, label: str) -> LiftedInstance:
        lifted = lift_mask(mask, depth, K, None, pose)
        return LiftedInstance(Detection(label, 0.8, "yoloe", mask, (0, 0, 1, 1)), mask, lifted)

    depth, window, sill = scene((0.8, -0.35, 0.3), (-0.35, 0.5, 0.8))
    # the mask covers the sill up to 0.18 m in front of the glass
    xs = np.where(sill, depth * rays[..., 0], np.inf)
    bled = window | (sill & (xs >= 0.62))
    inst = instance(bled, depth, "window")
    out = trim_support(inst, depth, K, np.ones(depth.shape, bool), pose)
    # what is left of the strip lies against the glass (within the footprint's cell)
    assert (out.mask & window).sum() == window.sum() and (xs[out.mask & sill] > 0.75).all()
    assert (bled & sill & ~out.mask).sum() > 0.8 * (bled & sill).sum()
    x = out.lifted.points[:, 0]
    assert np.percentile(x, 2) > 0.77 and np.percentile(inst.lifted.points[:, 0], 2) < 0.66
    # a laptop: its base (half of what the mask covers) is the laptop
    depth, screen, base = scene((0.8, -0.35, -0.15), (-0.35, 0.6, 0.8))
    lap = instance(screen | base, depth, "laptop")
    assert trim_support(lap, depth, K, np.ones(depth.shape, bool), pose) is lap
    # a flat keyboard: nothing stands above its bottom band
    kb = instance(base, depth, "keyboard")
    assert trim_support(kb, depth, K, np.ones(depth.shape, bool), pose) is kb


# --- point counts --------------------------------------------------------------------------------
