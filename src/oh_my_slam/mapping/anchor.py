"""Similarity transforms and the robust fit that brings a multi-view call's own frame onto the map
frame (map.md §2 step 8; ``mapping.register_ma``).

The fit takes *anchors*: camera poses of the call whose map-frame value is known, those of its
stored keyframes. An anchor constrains the camera centre (``SIGMA_POS_M``) and its orientation
(``SIGMA_ROT_DEG``). It is robust: one hypothesis from each anchor, scored by the anchors within
``K_SIGMA`` of it, then a weighted Procrustes refinement of centres and orientations together on
the inliers. A pose that disagrees with the majority cannot pull the fit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

K_SIGMA = 3.0  # an anchor whose residual exceeds this many sigmas is an outlier
SIGMA_POS_M = 0.05  # how far a stored pose and the call's may disagree (1 sigma)
SIGMA_ROT_DEG = 2.0
REFINEMENTS = 3  # at most: the refined fit's inliers may be others


def rotation_deg(R: Array) -> float:
    """The angle of rotation ``R``, in degrees."""
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def nearest_rotation(M: Array) -> Array:
    """The rotation closest to ``M`` (Frobenius)."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt))) or 1.0])
    out: Array = U @ D @ Vt
    return out


@dataclass(frozen=True)
class Sim3:
    """``x' = s R x + t``."""

    s: float = 1.0
    R: Array = field(default_factory=lambda: np.eye(3))
    t: Array = field(default_factory=lambda: np.zeros(3))

    def point(self, x: Array) -> Array:
        out: Array = self.s * (np.asarray(x, np.float64) @ self.R.T) + self.t
        return out

    def pose(self, T: Array) -> Array:
        """A camera pose ``T_internal_cam`` (4x4) as ``T_map_cam``: rotation and centre move,
        the camera's own axes and units do not."""
        T = np.asarray(T, np.float64)
        out = np.eye(4)
        out[:3, :3] = self.R @ T[:3, :3]
        out[:3, 3] = self.point(T[:3, 3])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"s": self.s, "R": self.R.tolist(), "t": self.t.tolist()}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Sim3:
        return Sim3(float(d["s"]), np.asarray(d["R"], np.float64), np.asarray(d["t"], np.float64))


@dataclass
class Anchor:
    """A camera whose pose ``src`` in the call should land on ``dst`` in the map frame (4x4)."""

    src: Array
    dst: Array


def residual(S: Sim3, a: Anchor) -> tuple[float, float]:
    """Position (m) and rotation (deg) residuals of anchor ``a`` under ``S``."""
    T = S.pose(a.src)
    return (float(np.linalg.norm(T[:3, 3] - a.dst[:3, 3])),
            rotation_deg(a.dst[:3, :3].T @ T[:3, :3]))


def chi(S: Sim3, a: Anchor) -> float:
    """The larger of an anchor's position and rotation residuals, in sigmas."""
    dp, dr = residual(S, a)
    return max(dp / SIGMA_POS_M, dr / SIGMA_ROT_DEG)


def _refine(anchors: list[Anchor], use: list[bool], scale: float) -> Sim3:
    """Weighted Procrustes of centres and orientations over the anchors ``use`` marks."""
    A = [a for a, u in zip(anchors, use, strict=True) if u]
    wc, wr = 1.0 / SIGMA_POS_M ** 2, 1.0 / (2.0 * math.radians(SIGMA_ROT_DEG) ** 2)
    P = np.array([a.src[:3, 3] for a in A])
    Q = np.array([a.dst[:3, 3] for a in A])
    pm, qm = P.mean(0), Q.mean(0)
    R = nearest_rotation(scale * wc * (Q - qm).T @ (P - pm)
                         + wr * sum(a.dst[:3, :3] @ a.src[:3, :3].T for a in A))
    return Sim3(scale, R, qm - scale * R @ pm)


def fit(anchors: list[Anchor], scale: float) -> Sim3:
    """The robust similarity of scale ``scale`` bringing ``anchors`` (at least one) onto their
    map-frame poses."""
    best: tuple[int, float, Sim3] | None = None
    for a in anchors:
        R = a.dst[:3, :3] @ a.src[:3, :3].T
        S = Sim3(scale, R, a.dst[:3, 3] - scale * R @ a.src[:3, 3])
        c = [chi(S, b) for b in anchors]
        got = (sum(v <= K_SIGMA for v in c), -float(sum(min(v, K_SIGMA) ** 2 for v in c)), S)
        if best is None or got[:2] > best[:2]:
            best = got
    assert best is not None
    S = best[2]
    use = [chi(S, a) <= K_SIGMA for a in anchors]  # the hypothesis' own anchor at least
    for _ in range(REFINEMENTS):
        S = _refine(anchors, use, scale)
        new = [chi(S, a) <= K_SIGMA for a in anchors]
        if new == use or not any(new):
            break
        use = new
    return S
