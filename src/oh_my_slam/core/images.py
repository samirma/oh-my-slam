"""Image loading (EXIF orientation) and EXIF-derived intrinsics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import ExifTags, Image, ImageOps

from oh_my_slam.core.errors import InputError
from oh_my_slam.core.types import Intrinsics

# Diagonal of a 36 x 24 mm full-frame sensor.
FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)

def open_image(path: Path) -> Image.Image:
    """Open an image with EXIF orientation applied (not yet converted to RGB)."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"image not found: {path}")
    try:
        img = Image.open(path)
        img.load()
    except Exception as exc:  # PIL raises many types
        raise InputError(f"cannot read image {path}: {exc}") from exc
    return ImageOps.exif_transpose(img) or img


def open_header(path: Path) -> Image.Image:
    """``Image.open`` (header only, pixels not decoded) as a context manager; a file that is not a
    readable image is an input error naming it, as in ``open_image``."""
    try:
        return Image.open(path)
    except FileNotFoundError:
        raise InputError(f"image not found: {path}") from None
    except Exception as exc:  # PIL raises many types
        raise InputError(f"cannot read image {path}: {exc}") from exc


def load_rgb(path: Path, max_side: int | None = None) -> NDArray[np.uint8]:
    """RGB uint8 (H, W, 3), upright, optionally downscaled so the long side is <= max_side."""
    img = open_image(path).convert("RGB")
    if max_side is not None:
        img = resize_to_max_side(img, max_side)
    return np.asarray(img, dtype=np.uint8)


def size_at_max_side(w: int, h: int, max_side: int) -> tuple[int, int]:
    """(width, height) of a w x h image downscaled so its long side is <= max_side (never up)."""
    scale = max_side / max(w, h)
    if scale >= 1.0:
        return w, h
    return max(1, round(w * scale)), max(1, round(h * scale))


def resize_to_max_side(img: Image.Image, max_side: int) -> Image.Image:
    size = size_at_max_side(*img.size, max_side)
    if size == img.size:
        return img
    return img.resize(size, Image.Resampling.LANCZOS)


def upright_size(path: Path) -> tuple[int, int]:
    """(width, height) after EXIF orientation, without decoding pixels where possible."""
    path = Path(path)
    with open_header(path) as img:
        w, h = img.size
        orientation = img.getexif().get(ExifTags.Base.Orientation, 1)
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    return w, h


def _exif_dict(img: Image.Image) -> dict[str, Any]:
    exif = img.getexif()
    out: dict[str, Any] = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
    try:
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        out.update({ExifTags.TAGS.get(k, str(k)): v for k, v in sub.items()})
    except Exception:
        pass
    return out


def _as_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return f if math.isfinite(f) and f > 0 else None


def exif_focal_px(path: Path) -> float | None:
    """Focal length in pixels of the upright image, from EXIF, or None.

    Priority: 35 mm-equivalent focal length with the diagonal formula
    ``f_px = f35 * diag_px / 43.27``; else FocalLength with FocalPlaneXResolution.
    """
    path = Path(path)
    with open_header(path) as img:
        tags = _exif_dict(img)
        raw_w, raw_h = img.size
    diag_px = math.hypot(raw_w, raw_h)
    f35 = _as_float(tags.get("FocalLengthIn35mmFilm"))
    if f35 is not None:
        return f35 * diag_px / FULL_FRAME_DIAGONAL_MM
    f_mm = _as_float(tags.get("FocalLength"))
    res = _as_float(tags.get("FocalPlaneXResolution"))
    unit = tags.get("FocalPlaneResolutionUnit", 2)
    unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(int(unit) if unit else 2)
    if f_mm is not None and res is not None and unit_mm is not None:
        f_px = f_mm * res / unit_mm
        # Plausibility: horizontal FOV between 10 and 150 degrees.
        fov = 2 * math.degrees(math.atan(raw_w / (2 * f_px)))
        if 10.0 <= fov <= 150.0:
            return f_px
    return None


def exif_intrinsics(path: Path) -> Intrinsics | None:
    """Intrinsics of the upright image from EXIF (principal point at the centre), or None."""
    f = exif_focal_px(path)
    if f is None:
        return None
    w, h = upright_size(path)
    return Intrinsics(fx=f, fy=f, cx=w / 2.0, cy=h / 2.0, width=w, height=h, source="exif")


def save_jpeg(rgb: NDArray[np.uint8], path: Path, quality: int = 95) -> None:
    import io

    from oh_my_slam.core.atomic import atomic_write_bytes

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    atomic_write_bytes(path, buf.getvalue())


def png_bytes(array: NDArray[Any], text: dict[str, str] | None = None) -> bytes:
    """Lossless PNG without colour profile or gamma chunk: 8-bit RGB for an (H, W, 3) uint8 array,
    16-bit greyscale for an (H, W) uint16 one. ``text``: ``tEXt`` chunks (keyword → text)."""
    import io

    from PIL import PngImagePlugin

    info = PngImagePlugin.PngInfo()
    for key, value in (text or {}).items():
        info.add_text(key, value)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buf, format="PNG", optimize=False,
                                                      pnginfo=info)
    return buf.getvalue()


def on_grid(mask: NDArray[np.bool_] | None, shape: tuple[int, ...]) -> NDArray[np.bool_] | None:
    """An ignore mask resampled onto a grid of ``shape`` (nearest); None without ignored pixels."""
    if mask is None or not mask.any():
        return None
    if mask.shape[:2] == tuple(shape[:2]):
        return mask.astype(bool)
    import cv2

    out: NDArray[np.bool_] = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                                        interpolation=cv2.INTER_NEAREST) > 0
    return out


FILL_RADIUS_PX = 5  # ``filled``: cv2.inpaint's neighbourhood


def filled(rgb: NDArray[np.uint8], ignore: NDArray[np.bool_] | None) -> NDArray[np.uint8]:
    """The image a feature extractor gets (map.md §2 "Ignored pixels"): its ignored pixels
    (``ignore``, any grid of the image) filled from their surroundings (``cv2.inpaint``), so that
    no keypoint lies on the outline of the robot's body and no descriptor spans it; ``rgb``
    itself without ignored pixels. Only for keypoints: a model gets the image unaltered (a large
    filled region reads as a near, smooth surface whose depth bleeds past it)."""
    m = on_grid(ignore, rgb.shape)
    if m is None:
        return rgb
    import cv2

    out = cv2.inpaint(np.ascontiguousarray(rgb), m.astype(np.uint8), FILL_RADIUS_PX,
                      cv2.INPAINT_TELEA)
    return np.asarray(out, np.uint8)


def masked_views(corners: NDArray[Any], views: Sequence[tuple[NDArray[Any], Intrinsics,
                 NDArray[np.bool_] | None]]) -> NDArray[np.bool_]:
    """Which ``views`` (each a camera's pose, ``K`` and ignored pixels, any grid of the image) are
    no view of an object (map.md §2, §5 "Ignored pixels"): the object's box, its ``corners`` (map
    frame, N x 3) projected there (the corners in front of the camera; their bounding rectangle
    clipped to the image), lies on the view's ignored pixels by more than
    ``IGNORED_DETECTION_MAX_SHARE``, the share of the dropped-detection rule. Such a view enters
    no view count, vote denominator or extent evidence."""
    from oh_my_slam.core.constants import IGNORED_DETECTION_MAX_SHARE

    out = np.zeros(len(views), bool)
    some = [(i, T, K, ign) for i, (T, K, ign) in enumerate(views) if ign is not None]
    if not some:
        return out
    T = np.array([x[1] for x in some])
    c = (corners[None] - T[:, None, :3, 3]) @ T[:, :3, :3]
    front = c[..., 2] > 1e-6
    z = np.where(front, c[..., 2], 1.0)
    lens = np.array([[[K.fx, K.fy], [K.cx, K.cy], [K.width, K.height]] for _, _, K, _ in some])
    size = np.array([ign.shape[1::-1] for *_, ign in some])
    uv = lens[:, None, 0] * c[..., :2] / z[..., None] + lens[:, None, 1]
    scale = size / lens[:, 2]
    lo = np.where(front[..., None], uv, np.inf).min(1) * scale
    hi = np.where(front[..., None], uv, -np.inf).max(1) * scale
    lo, hi = np.clip(np.floor(lo), 0, size), np.clip(np.ceil(hi), 0, size)
    for k in np.flatnonzero((hi > lo).all(1)):  # the rectangle holds pixels of the image
        (x0, y0), (x1, y1) = lo[k].astype(int), hi[k].astype(int)
        i, *_, ign = some[k]
        box = ign[y0:y1, x0:x1]
        out[i] = np.count_nonzero(box) / box.size > IGNORED_DETECTION_MAX_SHARE
    return out
