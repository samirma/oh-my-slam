"""The bird's-eye image of a map (map.md §8; the service's versioned read ``GET birdseye.png``
draws each version with ``render``).

An orthographic projection along the map's up axis (+z) onto its horizontal plane, one scale for
both axes, as one 8-bit RGB PNG: image right is map +x, image up is map +y (seen from above). The
image always covers the whole map — every map point, every OBB footprint and every keyframe camera
centre — so one map gives one pixel grid. No camera is drawn: the keyframe cameras count only in
that extent and in the height the ceiling is sought above. From bottom to top:

* ``cloud`` — the map cloud in its photos' colours, each pixel the highest point that falls in it, without the ceiling or roof (``ceiling_cut``).
* ``obb`` — every object of the map as the footprint of its upright OBB, outlined opaque in its
  colour (``OUTLINE_PX``, no anti-aliasing: the colour contract's exact triple), with its id in
  that colour on a tag of the background colour above the footprint; the tags lie under every
  outline.

Scale: ``MIN_METRES_PER_PX`` (1 cm) per pixel, or the smallest 1-2-5 step that keeps the drawn
extent within ``MAX_SIDE_PX``; the grid is aligned to the scale, with ``MARGIN_PX`` around it. The
PNG's text metadata (``render``) maps pixels to map coordinates and records the ceiling cut and a
legend of the marks drawn (``MARKS``: shape, meaning)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.images import png_bytes

MIN_METRES_PER_PX = 0.01
MAX_SIDE_PX = 2000  # the drawn extent's long side at most (the margins come on top)
MARGIN_PX = 24  # around the drawn extent: room for the outlines and tags at its edge
BACKGROUND = (0x15, 0x17, 0x1C)  # a dark canvas, no object colour
OUTLINE_PX = 2
LABEL_PX = 12  # font size of the id tags (Pillow's default font)
TAG_PAD_PX = 2
# Ceiling or roof (ceiling_cut): over the points higher than every keyframe camera centre by
# CEILING_CLEARANCE_M, in CEILING_BIN_M bins, a layer is CEILING_SLAB_BINS consecutive bins holding
# at least CEILING_DENSITY times the median non-empty layer's points and covering at least
# CEILING_COVER of
# the map's footprint (its CEILING_CELL_M cells that hold any point). Everything from
# CEILING_MARGIN_M below the lowest such layer up is left out.
CEILING_CLEARANCE_M = 0.10
CEILING_BIN_M = 0.05
CEILING_SLAB_BINS = 3
CEILING_DENSITY = 2.0
CEILING_COVER = 0.35
CEILING_CELL_M = 0.25
CEILING_MARGIN_M = 0.15


# the legend: each mark the image draws, with its shape and what it shows, in the order it is drawn
MARKS: dict[str, dict[str, str]] = {
    "cloud": {"shape": "points", "text": "the map's points seen from above, in their own colours"},
    "obb": {"shape": "outline", "text": "an object's OBB footprint, outlined in the object's "
                                        "colour and tagged with its id"},
}


@dataclass(frozen=True)
class Grid:
    """The pixel grid: pixel (u, v) — continuous, (0, 0) the top-left corner of the top-left
    pixel, so pixel column i, row j has its centre at (i + 0.5, j + 0.5) — shows map (x0 + s u,
    y0 - s v)."""

    x0: float
    y0: float
    s: float
    width: int
    height: int

    def pixels(self, xy: NDArray[Any]) -> NDArray[np.float64]:
        """Continuous pixel coordinates (N, 2) of map points (N, 2+)."""
        xy = np.asarray(xy, np.float64).reshape(-1, np.shape(xy)[-1])
        return np.column_stack([(xy[:, 0] - self.x0) / self.s, (self.y0 - xy[:, 1]) / self.s])

    def pixel_to_map(self) -> list[list[float]]:
        return [[self.s, 0.0, self.x0], [0.0, -self.s, self.y0]]

    def map_to_pixel(self) -> list[list[float]]:
        return [[_r(1 / self.s), 0.0, _r(-self.x0 / self.s)],
                [0.0, _r(-1 / self.s), _r(self.y0 / self.s)]]


def _r(v: float) -> float:
    """``v`` without the noise of binary floating point (the grid is a whole number of pixels of
    a 1-2-5 scale)."""
    return round(v, 9) + 0.0  # + 0.0: never -0.0


def nice_scale(extent: float) -> float:
    """Metres per pixel: ``MIN_METRES_PER_PX``, or the smallest 1-2-5 step that draws ``extent``
    metres in at most ``MAX_SIDE_PX`` pixels."""
    need = max(MIN_METRES_PER_PX, extent / MAX_SIDE_PX)
    k = math.floor(math.log10(need))
    return next(s for s in (float(f"{step}e{k}") for step in (1, 2, 5, 10))
                if s >= need * (1 - 1e-9))


def grid_for(xy: NDArray[Any]) -> Grid:
    """The grid that covers the map points ``xy`` (N, 2; at least one), aligned to the scale,
    with ``MARGIN_PX`` around them."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    s = nice_scale(float(max(hi - lo)))
    i0, i1 = math.floor(lo[0] / s), math.floor(hi[0] / s)
    j0, j1 = math.floor(lo[1] / s), math.floor(hi[1] / s)
    return Grid(_r((i0 - MARGIN_PX) * s), _r((j1 + 1 + MARGIN_PX) * s), s,
                i1 - i0 + 1 + 2 * MARGIN_PX, j1 - j0 + 1 + 2 * MARGIN_PX)


def ceiling_cut(xyz: NDArray[Any], camera_top: float | None) -> float | None:
    """The height from which the points ``xyz`` are a ceiling or roof (see ``CEILING_*``), or
    None: no layer above the cameras (``camera_top``: the highest keyframe camera centre) is
    dense and wide enough."""
    if camera_top is None or not len(xyz):
        return None
    z = np.asarray(xyz[:, 2], np.float64)
    start = camera_top + CEILING_CLEARANCE_M
    above = z >= start
    if not above.any():
        return None
    b = np.floor((z[above] - start) / CEILING_BIN_M).astype(np.int64)
    counts = np.bincount(b)
    slabs = np.convolve(counts, np.ones(CEILING_SLAB_BINS, np.int64), "valid") \
        if len(counts) >= CEILING_SLAB_BINS else counts[:0]
    if not len(slabs):
        return None
    cells = np.floor(np.asarray(xyz[:, :2], np.float64) / CEILING_CELL_M).astype(np.int64)
    key = cells[:, 0] * (1 << 32) + cells[:, 1]
    footprint = len(np.unique(key))
    key_above = key[above]
    level = float(np.median(slabs[slabs > 0]))  # the bins over the highest point hold none
    for i in np.flatnonzero(slabs >= CEILING_DENSITY * level):
        layer = (b >= i) & (b < i + CEILING_SLAB_BINS)
        if len(np.unique(key_above[layer])) >= CEILING_COVER * footprint:
            return float(start + i * CEILING_BIN_M - CEILING_MARGIN_M)
    return None


def highest_rgb(grid: Grid, xyz: NDArray[Any], rgb: NDArray[Any]
                ) -> tuple[NDArray[np.int64], NDArray[np.uint8]]:
    """(flat pixel index, colour) of every pixel that points fall in: the colour of its highest
    point (equal heights: the later point)."""
    uv = np.floor(grid.pixels(np.asarray(xyz)[:, :2])).astype(np.int64)
    pix = uv[:, 1] * grid.width + uv[:, 0]
    order = np.lexsort((np.asarray(xyz)[:, 2], pix))
    p = pix[order]
    last = np.ones(len(p), bool)
    last[:-1] = p[1:] != p[:-1]
    return p[last], np.asarray(rgb, np.uint8)[order[last]]


def corners(centre: Any, size: Any, R2: Any) -> NDArray[np.float64]:
    """The four horizontal corners (4, 2) of an upright box: its centre (x, y), its size (x, y)
    and the 2 x 2 rotation of its horizontal axes, in order around it."""
    hw, hd = float(size[0]) / 2, float(size[1]) / 2
    local = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])
    return np.asarray(np.asarray(centre, np.float64)[:2] + local @ np.asarray(R2, np.float64).T,
                      np.float64)


@dataclass(frozen=True)
class Footprint:
    """An object as the image draws it: its id, its display colour and its footprint's corners
    (4, 2) in the map frame."""

    id: int
    color: tuple[int, int, int]
    corners: NDArray[np.float64]


def _font(size: int) -> Any:
    from PIL import ImageFont

    return ImageFont.load_default(size)


def _draw_objects(draw: Any, grid: Grid, objects: Sequence[Footprint]) -> None:
    """Every id tag, centred above its footprint (inside the image), then every footprint's
    outline over the tags: in a cluttered map a tag lands on other objects' footprints, and
    drawn last it would hide a small object's whole outline."""
    px = {o.id: grid.pixels(o.corners) - 0.5 for o in objects}
    font = _font(LABEL_PX)
    for o in objects:
        c = px[o.id]
        left, top, right, bottom = draw.textbbox((0, 0), str(o.id), font=font)
        w, h = right - left + 2 * TAG_PAD_PX, bottom - top + 2 * TAG_PAD_PX
        x = round(min(max(float(c[:, 0].mean()) - w / 2, 0), grid.width - w))
        y = round(min(max(float(c[:, 1].min()) - OUTLINE_PX - h, 0), grid.height - h))
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill=BACKGROUND, outline=tuple(o.color))
        draw.text((x + TAG_PAD_PX - left, y + TAG_PAD_PX - top), str(o.id), fill=tuple(o.color),
                  font=font)
    for o in objects:
        pts = [tuple(p) for p in px[o.id]]
        draw.line([*pts, pts[0]], fill=tuple(o.color), width=OUTLINE_PX, joint="curve")


def render(xyz: NDArray[Any], rgb: NDArray[Any], objects: Sequence[Footprint],
           keyframe_centres: NDArray[Any], name: str,
           extra_text: Callable[[Grid], dict[str, str]]) -> tuple[bytes, Grid]:
    """The bird's-eye image of a cloud (``xyz``, ``rgb`` in the map frame) and the objects'
    footprints, and its pixel grid. ``keyframe_centres`` (N, 3) are the map's
    keyframe camera centres: the image covers them and the ceiling cut starts above them.
    ``extra_text`` gives text metadata (key -> text) of the grid, added to or replacing the
    image's own."""
    from PIL import Image, ImageDraw

    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    centres = np.asarray(keyframe_centres, np.float64).reshape(-1, 3)
    shown = np.concatenate([xyz[:, :2], centres[:, :2], *(o.corners for o in objects)])
    grid = grid_for(shown if len(shown) else np.zeros((1, 2)))  # an empty map: its origin
    cut = ceiling_cut(xyz, float(centres[:, 2].max()) if len(centres) else None)
    img = np.empty((grid.height, grid.width, 3), np.uint8)
    img[:] = BACKGROUND
    if len(xyz):
        keep = slice(None) if cut is None else xyz[:, 2] < cut
        pix, colours = highest_rgb(grid, xyz[keep], np.asarray(rgb)[keep])
        img.reshape(-1, 3)[pix] = colours
    canvas = Image.fromarray(img)
    draw = ImageDraw.Draw(canvas)
    draw.fontmode = "1"  # no anti-aliasing: every pixel drawn is exactly its colour
    _draw_objects(draw, grid, objects)
    text = {
        "Description": description(name, grid.s),
        "pixel_to_map": _compact(grid.pixel_to_map()),
        "map_to_pixel": _compact(grid.map_to_pixel()),
        "metres_per_pixel": _compact(grid.s),
        "ceiling_cut_z": _compact(None if cut is None else round(cut, 6)),
        "legend": _compact([{"mark": k, **m} for k, m in MARKS.items()]),
    }
    text.update(extra_text(grid))
    return png_bytes(np.asarray(canvas), text=text), grid


def description(name: str, s: float) -> str:
    """The image's ``Description``, in words: the map, the projection and its axes, the scale and
    what it shows."""
    return (f"Bird's-eye image of the map {name}, seen from straight above (an orthographic "
            f"projection along the map's +z: image right is map +x, image up is map +y) at "
            f"{s:g} m per pixel, showing its point cloud and its objects' OBBs. Its text "
            "metadata maps its pixels to map coordinates.")


def _compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
