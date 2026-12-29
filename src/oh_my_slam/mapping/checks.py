"""Per-frame image measurements behind the rejection reasons (api.md §4; thresholds in README,
"Per-input status").

Every frame of an update is measured before it reaches the mapper:

* ``features`` — SIFT keypoints on the image scaled to at most ``WORK_SIDE`` px:
  ``few_features`` asks whether it has enough detail to be placed by;
* ``texture`` — the share of pixels whose intensity gradient exceeds ``TEXTURE_GRADIENT`` grey
  levels per pixel, at ``TEXTURE_SIDE`` px: a bare wall or ceiling has almost none;
* ``sharpness`` — the variance of the Laplacian at the working size over its variance at a
  quarter of it. Blur removes the fine scale and keeps the coarse one, so the ratio does not
  depend on the scene's content as the plain variance of the Laplacian does;
* the median depth (``median_depth``), of the monocular model or of the multi-view one.

A frame cannot be used when it is ``plain``, ``blur`` or has ``few_features``, in that order (api.md
§4): it is rejected before mapping, but for one with ``few_features`` that enough verified matches
tie to another (``register.Photo.few``). ``too_close`` (``TOO_CLOSE_M``) comes before them for such a
frame, and is decided with its place for every other."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

WORK_SIDE = 1024
TEXTURE_SIDE = 512
TEXTURE_GRADIENT = 4.0  # grey levels per pixel (Sobel / 8)
PLAIN_TEXTURE = 0.01  # bare walls 0.0003-0.0024; the 128 reference frames >= 0.0395
BLUR_SHARPNESS = 0.035  # the reference frames >= 0.12; a Gaussian blur of >= 1.2 px < 0.035
FEW_FEATURES = 60  # placed images with fewer were up to 6.5 deg off, with 120 or more 1.6 deg
# a quarter of OpenCV's default
SIFT_CONTRAST = 0.01
TOO_CLOSE_M = 0.30  # median depth along the optical axis


@dataclass(frozen=True)
class Measures:
    features: int
    texture: float
    sharpness: float


def _scaled(gray: NDArray[np.uint8], side: int) -> NDArray[np.uint8]:
    h, w = gray.shape
    s = min(1.0, side / max(h, w))
    if s >= 1.0:
        return gray
    return np.asarray(cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))),
                                 interpolation=cv2.INTER_AREA), np.uint8)


def measure(rgb: NDArray[np.uint8], ignore: NDArray[np.bool_] | None = None) -> Measures:
    """The measurements of an RGB frame; ``ignore`` pixels (the robot's body) take no part."""
    gray = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), np.uint8)
    work = _scaled(gray, WORK_SIDE)
    keep = None
    if ignore is not None and ignore.any():
        # a work pixel is kept only when the image area it is averaged from holds no ignored
        # pixel (map.md §2, Ignored pixels: none to the keypoints or the blur check), as the
        # gray image is resampled
        keep = cv2.resize((~ignore).astype(np.float32), (work.shape[1], work.shape[0]),
                          interpolation=cv2.INTER_AREA) > 0.999
    mask = None if keep is None else keep.astype(np.uint8) * 255
    low: Any = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST)  # type: ignore[attr-defined]
    kps = low.detect(work, mask)
    tex = _scaled(gray, TEXTURE_SIDE).astype(np.float32)
    mag = np.hypot(cv2.Sobel(tex, cv2.CV_32F, 1, 0), cv2.Sobel(tex, cv2.CV_32F, 0, 1)) / 8.0
    if ignore is not None and ignore.any():
        # a texture pixel counts only when its 3 x 3 Sobel kernel reads no pixel that holds
        # an ignored one (map.md §2, Ignored pixels: none to the ``plain`` check)
        whole = cv2.resize((~ignore).astype(np.float32), (tex.shape[1], tex.shape[0]),
                           interpolation=cv2.INTER_AREA) > 0.999
        k = cv2.erode(whole.astype(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_REPLICATE) > 0
        mag = mag[k]
    texture = float((mag > TEXTURE_GRADIENT).mean()) if mag.size else 0.0
    size = (max(1, work.shape[1] // 4), max(1, work.shape[0] // 4))
    small = cv2.resize(work, size, interpolation=cv2.INTER_AREA)
    small_keep = None if keep is None else \
        cv2.resize(keep.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.999
    fine = _laplacian_var(work, keep)
    coarse = _laplacian_var(small, small_keep)
    return Measures(len(kps), texture, fine / coarse if coarse > 1e-6 else 0.0)


def _laplacian_var(img: NDArray[np.uint8], keep: NDArray[np.bool_] | None) -> float:
    """The variance of the Laplacian of ``img`` over the ``keep`` pixels whose 3 x 3 kernel
    reads no ignored pixel (map.md §2, Ignored pixels: an ignored pixel takes no part in the
    blur check); 0 without any."""
    lap = cv2.Laplacian(img.astype(np.float32), cv2.CV_32F)
    if keep is None:
        return float(lap.var())
    inner = cv2.erode(keep.astype(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_REPLICATE) > 0
    v = lap[inner]
    return float(v.var()) if v.size else 0.0


def median_depth(depth_m: NDArray[np.float32]) -> float | None:
    """The median of the valid (positive, finite) depths, or None without any."""
    v = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
    return float(np.median(v)) if v.size else None


def reason(m: Measures) -> str | None:
    """Why the image of a frame cannot be used, or None."""
    if m.texture < PLAIN_TEXTURE:
        return "plain"
    if m.sharpness < BLUR_SHARPNESS:
        return "blur"
    if m.features < FEW_FEATURES:
        return "few_features"
    return None
