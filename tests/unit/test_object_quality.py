"""No support in an object's mask (``segmentation.api.trim_support``)."""

from __future__ import annotations

import numpy as np

from oh_my_slam.core.types import Intrinsics, Pose

K = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240)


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
