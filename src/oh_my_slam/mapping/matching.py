"""Which images show the same (README "How images are placed"): SIFT matches between two images.

They choose the old images that go along with new ones, say of two images on which the model wavers
whether they hold together (``verified``), and tell a view the map already has from one that shows
something new (``shows_same``). No pose is computed from them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.images import filled, on_grid
from oh_my_slam.core.types import Intrinsics

MAX_FEATURES = 1500
SIFT_CONTRAST = 0.02
ROOTSIFT_QUANT = 512.0
RATIO = 0.8  # Lowe's ratio test
EPIPOLAR_THRESHOLD = 1.5 / 600  # of a match to the two-view geometry, in focal lengths
MIN_MATCHES = 15  # verified matches of two images that show the same place
# two images of a still camera differ by more than this many grey levels in at most this share of
# their pixels, blurred: 10 levels were measured there, and 20 or more where a patch of 25 x 25
# pixels of 640 x 480 had changed (README "Duplicates")
SAME_GREY = 15.0
SAME_SHARE = 0.001


@dataclass
class Features:
    """The keypoints of an image (pixels) and their RootSIFT descriptors, quantised."""

    at: NDArray[np.float32]
    desc: NDArray[np.uint8]


def features(rgb: NDArray[np.uint8], ignore: NDArray[np.bool_] | None = None) -> Features:
    """The features of an image, none on its ``ignore`` pixels nor on their outline."""
    gray = cv2.cvtColor(filled(rgb, ignore), cv2.COLOR_RGB2GRAY)
    mask = None if ignore is None else (~ignore).astype(np.uint8) * 255
    sift: Any = cv2.SIFT_create(MAX_FEATURES,  # type: ignore[attr-defined]
                                contrastThreshold=SIFT_CONTRAST)
    kps, desc = sift.detectAndCompute(gray, mask)
    if desc is None:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    d = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1e-7))
    return Features(np.array([k.pt for k in kps], np.float32),
                    np.clip(np.round(d * ROOTSIFT_QUANT), 0, 255).astype(np.uint8))


def matches(a: Features, b: Features) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The features of ``a`` and ``b`` that are each other's nearest and pass the ratio test."""
    if len(a.at) < 2 or len(b.at) < 2:
        return np.zeros(0, np.intp), np.zeros(0, np.intp)
    da, db = a.desc.astype(np.float32), b.desc.astype(np.float32)
    d2 = (da ** 2).sum(1)[:, None] + (db ** 2).sum(1)[None] - 2.0 * da @ db.T
    each = np.arange(len(da))
    near = d2.argmin(axis=1)
    mutual = d2.argmin(axis=0)[near] == each
    best = d2[each, near]
    d2[each, near] = np.inf
    ia = np.flatnonzero(mutual & (best < RATIO ** 2 * d2.min(axis=1)))
    return ia, near[ia]


def verified(a: Features, Ka: Intrinsics, b: Features, Kb: Intrinsics) -> int:
    """How many matches of two images fit one two-view geometry with their known lenses; 0 below
    ``MIN_MATCHES``."""
    ia, ib = matches(a, b)
    if len(ia) < MIN_MATCHES:
        return 0
    _, ok = cv2.findEssentialMat(Ka.rays(a.at[ia]), Kb.rays(b.at[ib]), np.eye(3),
                                 cv2.USAC_MAGSAC, 0.999, EPIPOLAR_THRESHOLD)
    n = 0 if ok is None else int(ok.sum())
    return n if n >= MIN_MATCHES else 0


def shows_same(a: NDArray[np.uint8], fa: Features, b: NDArray[np.uint8], fb: Features,
               ignore_a: NDArray[np.bool_] | None = None,
               ignore_b: NDArray[np.bool_] | None = None) -> bool:
    """Whether image ``a`` shows what ``b``, a view from the same place, shows (api.md §4,
    ``duplicate``): with ``b`` turned onto it, all but ``SAME_SHARE`` of its pixels, blurred,
    are within ``SAME_GREY`` grey levels, but for one brightness. ``ignore_a``, ``ignore_b``:
    their pixels left out, on any grid."""
    ia, ib = matches(fa, fb)
    if len(ia) < MIN_MATCHES:
        return False
    H, _ = cv2.findHomography(fb.at[ib], fa.at[ia], cv2.RANSAC, a.shape[1] / 160)
    if H is None:
        return False
    size, blur = (a.shape[1], a.shape[0]), a.shape[1] / 160

    def soft(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.asarray(cv2.GaussianBlur(gray, (0, 0), blur), np.float32)

    def shown(rgb: NDArray[np.uint8], ignore: NDArray[np.bool_] | None) -> NDArray[np.uint8]:
        off = on_grid(ignore, rgb.shape)
        return np.ones(rgb.shape[:2], np.uint8) if off is None else (~off).astype(np.uint8)

    seen = shown(a, ignore_a) * cv2.warpPerspective(shown(b, ignore_b), H, size)
    edge = np.ones((int(6 * blur) + 1,) * 2, np.uint8)  # what the blur draws in from outside
    both = cv2.erode(seen, edge, borderValue=0) > 0
    if not both.any():
        return False
    off = (soft(a) - cv2.warpPerspective(soft(b), H, size))[both]
    return bool((np.abs(off - np.median(off)) > SAME_GREY).mean() <= SAME_SHARE)
