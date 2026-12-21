"""The requests' cameras (``Camera``) and the pinhole the mapper sees.

A camera has intrinsics ``fx, fy, cx, cy`` for its image size, optional OpenCV distortion, an
optional ignore mask (non-zero: the robot's own body), the metres per unit of its depth PNGs and
an optional height above the floor. The mapper models a pinhole with one focal length and the
principal point at the centre. A frame whose camera is not already that pinhole is therefore
resampled once to the camera's *canonical pinhole*: same size, focal length ``sqrt(fx fy)``,
principal point at the image centre, no distortion, no rotation. The optical frame is unchanged,
so the poses the mapper estimates are the camera's own. Its depth PNG and ignore mask are
resampled with it (nearest neighbour). The image itself is left unaltered on its ignored pixels:
every model gets it so, and their outputs drop those pixels afterwards; only the feature
extractors fill them (``core.images.filled``; map.md §2 "Ignored pixels")."""

from __future__ import annotations

import functools
import io
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.service.errors import invalid

DEFAULT_DEPTH_SCALE_M = 0.001


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion: tuple[float, ...] = ()
    depth_scale_m: float = DEFAULT_DEPTH_SCALE_M
    height_above_floor_m: float | None = None
    height_sigma_m: float | None = None

    @staticmethod
    def from_json(d: dict[str, Any]) -> Camera:
        dist = d.get("distortion") or {}
        return Camera(float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]),
                      int(d["width"]), int(d["height"]),
                      tuple(float(c) for c in dist.get("coefficients", ())),
                      float(d.get("depth_scale_m", DEFAULT_DEPTH_SCALE_M)),
                      d.get("height_above_floor_m"), d.get("height_sigma_m"))

    @property
    def focal(self) -> float:
        return math.sqrt(self.fx * self.fy)

    @property
    def is_canonical(self) -> bool:
        """Whether the camera already is its canonical pinhole (no resampling)."""
        return (not any(self.distortion) and abs(self.fx - self.fy) < 1e-6 * self.fx
                and abs(self.cx - self.width / 2.0) < 1e-3 and abs(self.cy - self.height / 2.0) < 1e-3)

    def canonical(self) -> Intrinsics:
        """The canonical pinhole's intrinsics (``given``)."""
        f = self.focal
        return Intrinsics(f, f, self.width / 2.0, self.height / 2.0, self.width, self.height,
                          "given")

    def _maps(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])
        m1, m2 = cv2.initUndistortRectifyMap(K, cv_distortion(self.distortion), None,
                                             self.canonical().K(), (self.width, self.height),
                                             cv2.CV_32FC1)
        return np.asarray(m1, np.float32), np.asarray(m2, np.float32)

    def rectify(self, img: NDArray[Any], nearest: bool = False) -> NDArray[Any]:
        """``img`` (this camera's size) as its canonical pinhole sees it."""
        if self.is_canonical:
            return img
        m1, m2 = self._maps()
        out: NDArray[Any] = cv2.remap(img, m1, m2,
                                      cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE if not nearest
                                      else cv2.BORDER_CONSTANT, borderValue=0)
        return out

    def unrectify(self, img: NDArray[Any]) -> NDArray[Any]:
        """``img`` (the canonical pinhole's size) as this camera's own pixels see it, the
        inverse of ``rectify``: each pixel takes the canonical pixel nearest its ray (nearest
        neighbour: masks, depth), 0 where the canonical image does not reach."""
        if self.is_canonical:
            return img
        m1, m2 = _inverse_maps(self)
        out: NDArray[Any] = cv2.remap(img, m1, m2, cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out

    def beyond(self) -> NDArray[np.bool_] | None:
        """The pixels of the canonical pinhole that this camera's image does not reach (filled
        from its border by ``rectify``); None when it reaches them all."""
        seen = self.rectify(np.full((self.height, self.width), 255, np.uint8), nearest=True) > 0
        return None if seen.all() else ~seen


def cv_distortion(coefficients: tuple[float, ...]) -> NDArray[np.float64]:
    """A camera's distortion as OpenCV takes it: its 4 to 8 coefficients (``Camera.distortion``,
    api.schema.json ``Camera``: k1, k2, p1, p2[, k3[, k4, k5, k6]]) zero-padded to the 8 of the
    rational model, since OpenCV refuses a vector of 6 or 7; none: no distortion."""
    out = np.zeros(8, np.float64)
    out[:len(coefficients)] = coefficients
    return out


@functools.lru_cache(maxsize=8)
def _inverse_maps(cam: Camera) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per pixel of a camera, the canonical pixel its ray falls on (``Camera.unrectify``)."""
    u, v = np.meshgrid(np.arange(cam.width, dtype=np.float32),
                       np.arange(cam.height, dtype=np.float32))
    K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]])
    got = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2), K,
                              cv_distortion(cam.distortion),
                              P=cam.canonical().K()).reshape(cam.height, cam.width, 2)
    return (np.ascontiguousarray(got[..., 0], np.float32),
            np.ascontiguousarray(got[..., 1], np.float32))


def same_camera(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two ``Camera`` bodies describe the same camera (the ignore mask's part name may
    differ: its content is compared by the caller)."""
    def norm(d: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in d.items() if k != "ignore_mask" and v is not None}
        out.setdefault("depth_scale_m", DEFAULT_DEPTH_SCALE_M)
        if not (out.get("distortion") or {}).get("coefficients") or not any(
                out["distortion"]["coefficients"]):
            out.pop("distortion", None)
        return out
    return norm(a) == norm(b)


def decode_rgb(data: bytes, field: str) -> NDArray[np.uint8]:
    """An 8-bit RGB JPEG or PNG as RGB pixels, as stored (EXIF orientation is not applied: the
    camera's intrinsics describe the stored pixels). A colour image is 8-bit RGB (high_level_spec
    §4): an alpha channel or a palette of RGB entries is accepted, a grey, CMYK or 16-bit image
    is not."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("JPEG", "PNG"):
                raise invalid(field, f"{field}: a JPEG or PNG image is expected, got {im.format}")
            # a PNG's raw mode tells its bit depth (Pillow opens a 16-bit RGB PNG as RGB)
            deep = any(";16" in str(t.args) for t in im.tile)
            if im.mode not in RGB_MODES or deep:
                raise invalid(field, f"{field}: an 8-bit RGB image is expected, got {im.format} "
                              f"{im.mode}" + (" with 16-bit samples" if deep else ""))
            return np.asarray(im.convert("RGB"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise invalid(field, f"{field}: cannot decode the image ({exc})") from exc


RGB_MODES = ("RGB", "RGBA", "P")  # Pillow's modes of an 8-bit RGB image (``decode_rgb``)


def decode_png16(data: bytes, field: str) -> NDArray[np.uint16]:
    """A 16-bit single-channel PNG (depth)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, mode = im.format, im.mode
            arr = np.asarray(im)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise invalid(field, f"{field}: cannot decode the PNG ({exc})") from exc
    if fmt != "PNG" or arr.ndim != 2 or mode not in ("I;16", "I;16B", "I;16L", "I"):
        raise invalid(field, f"{field}: a 16-bit single-channel PNG is expected "
                      f"(got {fmt} {mode})")
    return arr.astype(np.uint16)


def decode_mask(data: bytes, field: str) -> NDArray[np.bool_]:
    """An 8-bit PNG mask: non-zero pixels are ignored."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            arr = np.asarray(im.convert("L"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise invalid(field, f"{field}: cannot decode the mask ({exc})") from exc
    if fmt != "PNG":
        raise invalid(field, f"{field}: an 8-bit PNG mask is expected (got {fmt})")
    out: NDArray[np.bool_] = arr > 0
    return out


def mapper_depth(depth: NDArray[np.uint16], cam: Camera, mask: NDArray[np.bool_] | None
                 ) -> NDArray[np.float32]:
    """A depth PNG in metres on the canonical pinhole (0: no value; ignored pixels have none)."""
    d = cam.rectify(depth, nearest=True).astype(np.float32) * cam.depth_scale_m
    if mask is not None:
        d[cam.rectify(mask.astype(np.uint8), nearest=True) > 0] = 0.0
    out: NDArray[np.float32] = d
    return out
