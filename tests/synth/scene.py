"""Synthetic rooms with boxes, ray-cast analytically into RGB + metric depth.

Map frame: z up, metres. Cameras: OpenCV axes, ``Pose`` = camera-to-map.
Surfaces get a procedural high-frequency texture so feature matching works on the renders.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.geometry import rot_z
from oh_my_slam.core.types import Intrinsics, Pose


@dataclass
class Box:
    center: NDArray[np.float64]  # map frame
    size: NDArray[np.float64]  # width (x), depth (y), height (z)
    yaw: float = 0.0
    color: tuple[int, int, int] = (200, 60, 60)
    label: str = "box"

    def corners(self) -> NDArray[np.float64]:
        sx, sy, sz = np.asarray(self.size) / 2
        c = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
        return c @ rot_z(self.yaw).T + self.center


@dataclass
class Room:
    size: tuple[float, float, float] = (6.0, 5.0, 2.6)
    boxes: list[Box] = field(default_factory=list)
    floor_color: tuple[int, int, int] = (150, 120, 90)
    wall_color: tuple[int, int, int] = (190, 190, 180)

    def solids(self) -> list[tuple[Box, int]]:
        """(box, id) of every surface — id 0 floor, 1 walls/ceiling, k+2 box k."""
        W, D, H = self.size
        shell = [((0, D / 2 + 0.005, H / 2), (W, 0.01, H)),
                 ((0, -D / 2 - 0.005, H / 2), (W, 0.01, H)),
                 ((W / 2 + 0.005, 0, H / 2), (0.01, D, H)),
                 ((-W / 2 - 0.005, 0, H / 2), (0.01, D, H)),
                 ((0, 0, H + 0.005), (W, D, 0.01))]
        floor = Box(np.array([0, 0, -0.005]), np.array([W, D, 0.01]), color=self.floor_color)
        return [(floor, 0),
                *((Box(np.array(c), np.array(s), color=self.wall_color), 1) for c, s in shell),
                *((box, k + 2) for k, box in enumerate(self.boxes))]


def matrix(pose: Pose) -> NDArray[np.float64]:
    """The 4x4 matrix of a pose."""
    return np.vstack([np.column_stack([pose.R, pose.t]), [0.0, 0.0, 0.0, 1.0]])


def look_at(eye: NDArray, target: NDArray, up: NDArray = np.array([0.0, 0.0, 1.0])) -> Pose:
    """Camera-to-map pose with OpenCV axes looking from ``eye`` at ``target``."""
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Pose(np.stack([x, y, z], axis=1), eye)


def _texture(points: NDArray, base: NDArray) -> NDArray:
    """Deterministic high-frequency pattern modulating the base colour."""
    p = points * 9.0
    n = (np.sin(p[:, 0] * 3.1 + np.cos(p[:, 1] * 2.3)) + np.sin(p[:, 1] * 4.7 + p[:, 2] * 1.9)
         + np.cos(p[:, 2] * 5.3 + p[:, 0] * 1.3))
    h = np.floor(p * 2.0 + 1e-6).astype(np.int64)
    hashv = ((h[:, 0] * 73856093) ^ (h[:, 1] * 19349663) ^ (h[:, 2] * 83492791)) % 97 / 97.0
    f = 0.55 + 0.15 * n / 3.0 + 0.35 * hashv
    return np.clip(base * f[:, None] * 1.1, 0, 255)


@dataclass
class Render:
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]  # z-depth, 0 = no hit
    ids: NDArray[np.int32]  # surface id per pixel (-1 none, 0 floor, 1 walls, k+2 box k)


def _hits(box: Box, origin: NDArray, dirs: NDArray) -> NDArray:
    """The ray parameter at which each ray meets the box's surface (slab method); inf: never."""
    R = rot_z(box.yaw)
    o, d, half = (origin - box.center) @ R, dirs @ R, np.asarray(box.size, float) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (-half - o) / d, (half - o) / d
    near, far = np.fmin(a, b).max(axis=1), np.fmax(a, b).min(axis=1)
    t = np.where(near > 0, near, far)
    return np.where((near <= far) & (t > 0), t, np.inf)


def render(room: Room, pose: Pose, K: Intrinsics) -> Render:
    u, v = np.meshgrid(np.arange(K.width), np.arange(K.height))
    dirs_cam = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1)
    dirs = dirs_cam.reshape(-1, 3) @ pose.R.T  # unit z in the camera frame: t is the z-depth
    best = np.full(len(dirs), np.inf)
    ids = np.full(len(dirs), -1, np.int32)
    base = np.zeros((len(dirs), 3))
    for box, sid in room.solids():
        t = _hits(box, pose.t, dirs)
        nearer = t < best
        best[nearer], ids[nearer], base[nearer] = t[nearer], sid, box.color
    hit = np.isfinite(best)
    rgb = np.zeros((len(dirs), 3))
    rgb[hit] = _texture(pose.t + dirs[hit] * best[hit, None], base[hit])
    return Render(
        rgb=rgb.reshape(K.height, K.width, 3).astype(np.uint8),
        depth=np.where(hit, best, 0).astype(np.float32).reshape(K.height, K.width),
        ids=ids.reshape(K.height, K.width),
    )


def orbit_poses(n: int, radius: float = 1.6, height: float = 1.4, target_z: float = 0.5,
                start: float = 0.0, span: float = 2 * np.pi) -> list[Pose]:
    out = []
    for k in range(n):
        a = start + span * k / max(n, 1)
        eye = np.array([radius * np.cos(a), radius * np.sin(a), height])
        out.append(look_at(eye, np.array([0.0, 0.0, target_z])))
    return out


def default_room() -> Room:
    return Room(boxes=[
        Box(np.array([1.2, 0.8, 0.4]), np.array([0.9, 0.5, 0.8]), 0.3, (220, 40, 40), "cabinet"),
        Box(np.array([-1.3, -0.6, 0.25]), np.array([0.6, 0.6, 0.5]), -0.4, (40, 180, 60),
            "box"),
        Box(np.array([0.2, -1.5, 0.45]), np.array([1.6, 0.4, 0.9]), 0.0, (50, 70, 210), "sofa"),
    ])
