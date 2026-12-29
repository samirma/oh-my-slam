"""Points from a depth grid: the pixel selection (validity, flying pixels), the unprojection of the
selected pixels, and normals of an unordered (map) cloud."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.constants import MAX_GRID_SIDE as MAX_GRID_SIDE
from oh_my_slam.core.geometry import depth_edge_mask, unproject_pixels
from oh_my_slam.core.types import Intrinsics

NORMAL_NEIGHBOURS = 16  # k of the k-NN plane fit for map normals
_NORMAL_CHUNK = 65_536  # points per worker task
DEFAULT_EDGE = 0.04  # relative depth jump that marks a flying pixel


def pixel_mask(depth: NDArray[Any], valid: NDArray[Any] | None = None) -> NDArray[np.bool_]:
    """Pixels that become points: finite positive depth, valid, not a flying pixel (edges are
    found on the full valid grid)."""
    d = np.asarray(depth)
    ok = np.isfinite(d) & (d > 0)
    if valid is not None:
        ok &= np.asarray(valid, dtype=bool)
    out: NDArray[np.bool_] = ok & ~depth_edge_mask(np.where(ok, d, 0.0), rel_threshold=DEFAULT_EDGE)
    return out


def supported_pixels(depth: NDArray[Any], margin_px: int, border_px: int,
                     edge: float = DEFAULT_EDGE) -> NDArray[np.bool_]:
    """Pixels whose depth a surface may rest on (api.md §7 "Beams that are not sure"): a valid depth
    (finite, above 0) farther than ``margin_px`` pixels (Chebyshev) from every pixel without one
    (the model's low-confidence pixels, which its validity mask leaves at 0, a sensor's holes,
    ignored pixels) and from every depth edge (``depth_edge_mask`` at the relative jump
    ``edge``, the flying-pixel rule of ``pixel_mask``), and outside the image's outer
    ``border_px`` pixels on each side. A model's depth blends across an occlusion over a few
    pixels, more than the 3 x 3 flying-pixel window sees, and bends at the image border."""
    d = np.asarray(depth, np.float64)
    valid = np.isfinite(d) & (d > 0)
    bad = ~valid | depth_edge_mask(np.where(valid, d, 0.0), rel_threshold=edge)
    if margin_px > 0:
        bad = _grow(bad, margin_px)
    out: NDArray[np.bool_] = ~bad
    if border_px > 0:
        out[:border_px] = False
        out[-border_px:] = False
        out[:, :border_px] = False
        out[:, -border_px:] = False
    return out


def _grow(mask: NDArray[np.bool_], r: int) -> NDArray[np.bool_]:
    """``mask`` dilated by a (2 ``r`` + 1)-pixel square (separable: rows, then columns)."""
    out = np.asarray(mask, bool).copy()
    for axis in (0, 1):
        src = out.copy()
        n = src.shape[axis]
        for s in range(1, r + 1):
            lo: list[slice] = [slice(None)] * 2
            hi: list[slice] = [slice(None)] * 2
            lo[axis], hi[axis] = slice(min(s, n), None), slice(None, max(n - s, 0))
            out[tuple(lo)] |= src[tuple(hi)]
            out[tuple(hi)] |= src[tuple(lo)]
    return out


def pixel_points(depth: NDArray[Any], K: Intrinsics, mask: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
    """Camera-frame points for ``mask`` pixels and their flat pixel indices (row-major)."""
    v, u = np.nonzero(mask)
    z = np.asarray(depth)[v, u].astype(np.float64)
    pts = unproject_pixels(u, v, z, K.K())
    return pts, v * mask.shape[1] + u


# --- normals --------------------------------------------------------------------------------------


class PointNormals:
    """Normals of an unordered cloud, computed only for the points asked for, and kept.

    The normal of point ``i`` is the smallest principal axis of its ``k`` nearest neighbours in
    the *whole* cloud, oriented towards the nearest of ``viewpoints`` (camera centres; the origin
    when there are none). It depends only on the cloud, never on which other points are asked
    for or in which order: the neighbour index is built once, and every normal is computed with
    element-wise arithmetic in a fixed order (no reductions whose summation order could vary),
    so asking for a voxel-thinned subset gives exactly the rows of the full result. The cost is
    therefore proportional to the points asked for (plus one index build per cloud)."""

    def __init__(self, xyz: NDArray[Any], viewpoints: NDArray[Any], k: int = NORMAL_NEIGHBOURS
                 ) -> None:
        self.pts = np.ascontiguousarray(np.asarray(xyz, dtype=np.float64).reshape(-1, 3))
        vp = np.asarray(viewpoints, dtype=np.float64).reshape(-1, 3)
        self.viewpoints = vp if len(vp) else np.zeros((1, 3))
        self.k = max(1, min(k, len(self.pts)))
        self._normals = np.zeros((len(self.pts), 3), np.float32)
        self._done = np.zeros(len(self.pts), bool)
        self._lock = threading.Lock()
        self._trees: tuple[Any, Any] | None = None

    def _index(self) -> tuple[Any, Any]:
        if self._trees is None:
            from scipy.spatial import cKDTree

            self._trees = (cKDTree(self.pts), cKDTree(self.viewpoints))
        return self._trees

    def at(self, rows: NDArray[Any]) -> NDArray[np.float32]:
        """``(len(rows), 3)`` unit normals of the points ``rows`` (indices into the cloud)."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        with self._lock:
            todo = np.unique(rows[~self._done[rows]])
            if len(todo):
                self._compute(todo)
                self._done[todo] = True
            return self._normals[rows]

    def _compute(self, rows: NDArray[np.int64]) -> None:
        tree, vp_tree = self._index()
        chunks = [rows[s:s + _NORMAL_CHUNK] for s in range(0, len(rows), _NORMAL_CHUNK)]

        def work(chunk: NDArray[np.int64]) -> None:
            p = self.pts[chunk]
            _, nb = tree.query(p, k=self.k)
            nb_t = np.asarray(nb).reshape(len(chunk), self.k).T  # (k, m): neighbour j of each
            dev = []  # per axis, (k, m) offsets of the neighbours from their mean
            for axis in range(3):
                x = self.pts[:, axis][nb_t]
                total = x[0]
                for j in range(1, self.k):
                    total = total + x[j]
                dev.append(x - total / self.k)
            cov = np.empty((len(chunk), 3, 3))
            for a in range(3):
                for b in range(a, 3):
                    acc = dev[a][0] * dev[b][0]
                    for j in range(1, self.k):
                        acc = acc + dev[a][j] * dev[b][j]
                    cov[:, a, b] = cov[:, b, a] = acc
            n = np.linalg.eigh(cov)[1][:, :, 0]  # one LAPACK call per 3 x 3 matrix
            _, near = vp_tree.query(p, k=1)
            to_view = self.viewpoints[np.asarray(near)] - p
            flip = (n[:, 0] * to_view[:, 0] + n[:, 1] * to_view[:, 1]
                    + n[:, 2] * to_view[:, 2]) < 0
            n[flip] *= -1
            self._normals[chunk] = n.astype(np.float32)

        if len(chunks) == 1:
            work(chunks[0])
            return
        with ThreadPoolExecutor(max_workers=min(len(chunks), os.cpu_count() or 1)) as pool:
            list(pool.map(work, chunks))  # each chunk writes its own rows
