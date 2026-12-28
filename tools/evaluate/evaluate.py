#!/usr/bin/env python3
"""Reference evaluator of oh-my-slam (specs/evaluation.md "Reference evaluator"): runs the
reference captures of examples/ through the public HTTP API, camera-only (no priors), in one job
and split into several, and optionally replays recorded request sets (--requests), for regression
and latency without truth.

A client-side tool: Python 3.11+ standard library, numpy and requests (jsonschema when
present).
It imports nothing from the service; it shares the replay evaluator's HTTP client, schema check
and targets reader (tools/replay_eval/). Accuracy against truth comes only from the replay
evaluator: the metrics the captures cannot measure are reported ``not_measured`` with the reason.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import datetime as dt
import itertools
import json
import math
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay_eval"))

import numpy as np
import requests
from rpl_api import Api, ApiError, Log, Part
from rpl_console import PARAMETERS as CONSOLE
from rpl_console import Consoles, parameters
from rpl_floorplan import poly_distance
from rpl_geometry import umeyama
from rpl_keyframes import Ledger, held
from rpl_metrics import fusion_per_frame, grid_id_matches, layer
from rpl_reads import AtomicReads, commits, content
from rpl_targets import DEFAULT_TARGETS, Targets, compare, judge, reduce
from rpl_validate import DEFAULT_SCHEMA, Validator

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
DEFAULT_OUT = Path.home() / "oh-my-slam-data" / "evaluations"
BASELINE = "baseline_reference.json"  # beside the runs; the legacy baseline.json is not this
SERVING = "serving"  # --machine of the serving machine (high_level_spec.md section 10)
TERMINAL = {"committed", "rejected", "cancelled", "failed"}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
SPLITS = ("single", "halves", "interleaved", "per_frame")
MATCH_M = 0.3  # objects read before and after an update are the same within this distance
PAIR_M = 0.5  # objects of two runs (aligned) are paired within this distance
LOCATE_BATCH = 8

# How each metric is reduced, and why the reference captures cannot measure the others.
REDUCE = {
    "update.readable_latency": "p90", "fusion.time_per_frame": "p90", "reads.atomic": "share",
    "jobs.eta_accuracy": "share", "reads.latency": "max", "locate.latency_idle": "p90",
    "locate.recall": "share", "grid.id_stability": "share", "features.region_set": "share",
    "grid.camera_cells_free": "share", "objects.id_stability": "share",
    "objects.label_agreement": "share", "objects.centre_error": "median",
    "operator.lists_latency": "max",
}
PARTS = {
    "frame.shift": {"pos_m": "median", "rot_deg": "median"},
    "interactive.latency_under_load": {"ratio": "max", "abs_s": "p90"},
    "update.later_wins": {"cup_struck": "share", "ids_kept": "share",
                          "box_centre_delta_m": "median", "cup_points_left": "max"},
    "operator.console_load": {"ratio": "max", "locate_s": "p90", "reads_s": "max"},
}
# Parts reduced per group (evaluation.md "While an update runs"): the part's own samples are the
# pooled group (the updates without console sessions, reduced together as PARTS says); the key
# named here holds one already-reduced value per update beside the sessions, each over that
# update's locates alone. The worse (largest) of the groups is judged against the one target.
GROUPED = {
    "interactive.latency_under_load#abs_s": "interactive.latency_under_load#abs_s@beside_sessions",
}
BASIS = {
    "locate.recall": "the keyframes' own images (no truth poses)",
    "objects.centre_error": "split runs against the one-update run, aligned on shared keyframes "
                            "(no truth)",
    "objects.label_agreement": "split runs against the one-update run, paired by geometry",
    "frame.shift": "images of earlier updates located without a prior before each update and "
                   "after its commit, beyond the stated gauge shift; each run's frame_shift "
                   "states the images tried and left out per update",
    "objects.id_stability": "present objects at the same place before and after an update",
    "update.later_wins": "office_sequence split runs, examples/ground_truth absent objects",
    "operator.lists_latency": "GET /api/maps and GET /api/jobs (limit 100) after the data "
                              "folder was topped up to 50 maps (one-frame filler maps beside "
                              "the runs' maps, the largest standing for the house-sized one) "
                              "and 100 kept jobs (cancelled filler updates)",
    "operator.console_load": "two console sessions (ui.md section 9 reference session) on each "
                             "split run's map (several updates; its keyframes stated under the "
                             "run's console_load): locate of its keyframes and its grid and "
                             "objects reads, at least 5 times from the sessions' start, against "
                             "the same at least 5 times just before them",
}
TRUTH = "needs simulator truth: tools/replay_eval/replay_eval.py"
NOT_MEASURED = {
    "locate.median_pos_error": TRUTH, "locate.ambiguity_flagged": TRUTH,
    "locate.sigma_right_median": TRUTH, "locate.sigma_containment": TRUTH,
    "locate.sigma_tightness": TRUTH, "locate.sigma_tightness_bound": TRUTH,
    "update.sigma_tightness": TRUTH,
    "update.sigma_tightness_bound": TRUTH,
    "update.sigma_containment": TRUTH, "update.sigma_containment_kept": TRUTH,
    "scale.error_metric": TRUTH + " (metric priors)",
    "scale.error_camera_height": TRUTH, "inputs.reason_agreement": TRUTH,
    "scale.error_by_direction": TRUTH + " (truth positions in four directions)",
    "grid.unconfirmed_occupancy": TRUTH + " (floor plan, kept_at_prior frames' views)",
    "grid.drops": TRUTH + " (a worktop episode's extent of the drop)",
    "gate.warping_rejected": TRUTH + " (warping updates)", "gate.others_accepted": TRUTH,
    "grid.floor_plan_agreement": TRUTH + " (floor plan)",
    "passages.door_recall": TRUTH + " (floor plan)", "passages.geometry": TRUTH,
    "grid.floor_observed": TRUTH + " (floor plan)",
    "grid.floor_false_obstacles": TRUTH + " (floor plan)",
    "grid.band_occupied": TRUTH + " (floor plan)", "grid.floor_height": TRUTH,
    "objects.support_height": TRUTH, "objects.relations": TRUTH,
    "analysis.range_scan_error": TRUTH + " (floor-plan walls)",
    "analysis.label_match": TRUTH + " (the truth objects in view and their centres)",
    "fusion.intermediate_interval": "needs O3 (commits while fusing)",
}


# ---- the captures -----------------------------------------------------------------------------
@dataclass
class Capture:
    """A reference capture: its folder, its camera (intrinsics when the images carry no EXIF
    focal length) and the frames in capture order."""

    key: str
    folder: Path
    fx: float | None = None  # pixels; None: from EXIF, else hfov_deg
    hfov_deg: float = 60.0
    distortion: list[float] | None = None  # OpenCV coefficients (Camera.distortion); None: none
    splits_from_truth: list[list[int]] = field(default_factory=list)  # chunk sizes
    absent: list[str] = field(default_factory=list)  # labels gone by the sequence's end
    # a file name's commanded heading (degrees, positive to the left of the first frame), which
    # raises ValueError on a name off the capture's grammar; None: the names carry no heading
    heading: Callable[[str], float] | None = None
    same_heading: list[tuple[str, str]] = field(default_factory=list)  # NNN pairs, README
    # a file name's parse by the capture's grammar (README), raising ValueError on a name off
    # it; None: the names follow no grammar
    parse: Callable[[str], Any] | None = None

    def frames(self) -> list[Path]:
        return sorted(p for p in self.folder.iterdir()
                      if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))


# README "The ainex-captures file names": NNN_<motion>_<tilt>.jpg, the commanded head yaw
# relative to frame 001, positive to the left: bootstrap (0), bootstrap_side1/_side2 (0),
# bootstrap_leftYYY[_side] (+YYY), left_YYY (+YYY), right_to_YYY (+YYY, turning back towards 0)
# and right_YYY (-YYY); the tilt (level, up, down) leaves the heading as it is.
AINEX_NAME = re.compile(r"(?P<n>\d{3})_(?:bootstrap(?:_side[12])?|bootstrap_left(?P<bl>\d{3})"
                        r"(?:_side)?|left_(?P<l>\d{3})|right_to_(?P<rt>\d{3})|"
                        r"right_(?P<r>\d{3}))_(?:level|up|down)\.jpg")
AINEX_SAME_HEADING = [("001", "053"), ("026", "078")]  # 053 back to 001; left_210 = right_150


def ainex_heading(name: str) -> float:
    """The commanded heading (degrees) an ainex-captures file name encodes; ValueError when the
    name is off the grammar (README "The ainex-captures file names")."""
    m = AINEX_NAME.fullmatch(name)
    if m is None:
        raise ValueError(f"{name}: not an ainex-captures name (NNN_<motion>_<tilt>.jpg)")
    left = m["bl"] or m["l"] or m["rt"]
    return float(left) if left else -float(m["r"]) if m["r"] else 0.0


# README "The camera file names": img_NNN_pPP_<tilt>.jpg, the capture order, the pan position
# (the camera turns left as PP increases) and the tilt (floor, low, mid, high: increasing pitch).
CAMERA_NAME = re.compile(r"img_(?P<n>\d{3})_p(?P<p>\d{2})_(?P<tilt>floor|low|mid|high)\.jpg")


def camera_name(name: str) -> tuple[int, int, str]:
    """(capture order, pan position, tilt) a camera file name encodes; ValueError when the name
    is off the grammar (README "The camera file names")."""
    m = CAMERA_NAME.fullmatch(name)
    if m is None:
        raise ValueError(f"{name}: not a camera name (img_NNN_pPP_<tilt>.jpg)")
    return int(m["n"]), int(m["p"]), m["tilt"]


def wrap_deg(a: float) -> float:
    """``a`` in [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def map_yaw_deg(T: Any) -> float:
    """The heading of a camera in the map frame (gravity-aligned, z up): the yaw of its optical
    axis, counter-clockwise (to the left) from +x."""
    z = np.asarray(T, dtype=float)[:3, 2]
    return math.degrees(math.atan2(z[1], z[0]))


def headings(frames: dict[str, Any], heading: Callable[[str], float],
             pairs: list[tuple[str, str]]) -> dict[str, Any] | None:
    """Turning in place against the headings of the file names (evaluation.md "Reference
    captures"): the committed keyframes' map yaws against their commanded headings, the one
    unknown offset between the two (the map frame's yaw at heading 0) taken as the circular mean
    of their differences, and each keyframe's error the wrapped residual. ``same_heading``: the
    wrapped map-yaw difference of each pair of frames commanded to the same heading, both
    keyframes (None when one is not). None without keyframes."""
    yaw = {r["name"]: map_yaw_deg(r["T_map_cam"]) for r in frames["frames"]}
    if not yaw:
        return None
    diff = np.radians([yaw[n] - heading(n) for n in yaw])
    offset = math.degrees(math.atan2(float(np.mean(np.sin(diff))), float(np.mean(np.cos(diff)))))
    err = [abs(wrap_deg(yaw[n] - heading(n) - offset)) for n in yaw]
    by_n = {n[:3]: n for n in yaw}
    return {"keyframes": len(yaw), "median_error_deg": round(float(np.median(err)), 3),
            "max_error_deg": round(max(err), 3),
            "same_heading": {f"{a}/{b}": round(abs(wrap_deg(yaw[by_n[a]] - yaw[by_n[b]])), 3)
                             if a in by_n and b in by_n else None for a, b in pairs}}


# examples/camera's wide-angle lens (high_level_spec.md §11: the one reference capture through a
# distorting lens, which covers the camera model's distortion for C1 and C8). The images carry no
# EXIF and no calibration: a one-coefficient division model was fitted to the images themselves
# (focal length 1392 px at a width of 1920, coefficient -0.524, the principal point at the image
# centre). The coefficients are OpenCV's rational model (k1, k2, p1, p2, k3, k4, k5, k6) fitted to
# that division model over the radii up to a 1920x1080 image's corners (within 0.001 px of it).
# Override with --cameras when the lens is calibrated.
CAMERA_LENS_FX = 1392.0
CAMERA_LENS_OPENCV = [1.995316, 0.819515, 0.0, 0.0, 0.036361, 2.519306, 1.590713, 0.20375]
# examples/ainex-captures/: 640x480 photos without EXIF, fx = fy, principal point at the centre.
# The images' own matches fit 420-440 px (README "Reference captures' cameras"); the 270 px sent
# before, a nominal value, turned every pair 1.5 times too far.
AINEX_FX = 430.0


def default_captures(examples: Path = EXAMPLES) -> list[Capture]:
    """The three reference captures (evaluation.md): office_sequence (EXIF focal length; its
    absent objects and splits from examples/ground_truth), ainex-captures (640x480, ``AINEX_FX``) and camera (1920x1080, no EXIF: its wide-angle lens with its
    OpenCV distortion, ``CAMERA_LENS_FX`` and ``CAMERA_LENS_OPENCV``; override with --cameras)."""
    office = Capture("office_sequence", examples / "office_sequence")
    gt = examples / "ground_truth" / "office_sequence.json"
    if gt.is_file():
        data = json.loads(gt.read_text())
        office.splits_from_truth = [list(map(int, s)) for s in data.get("splits", [])]
        office.absent = [str(a["label"]) for a in data.get("absent", [])]
    return [office, Capture("ainex-captures", examples / "ainex-captures", fx=AINEX_FX,
                            heading=ainex_heading, same_heading=list(AINEX_SAME_HEADING),
                            parse=ainex_heading),
            Capture("camera", examples / "camera", fx=CAMERA_LENS_FX,
                    distortion=list(CAMERA_LENS_OPENCV), parse=camera_name)]


def jpeg_info(data: bytes) -> tuple[int, int, float | None]:
    """(width, height, 35 mm-equivalent focal length or None) of a JPEG, or of a PNG (no
    focal length), from its headers."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h), None
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG or PNG image")
    i, f35, size = 2, None, None
    while i + 4 <= len(data) and size is None:
        if data[i] != 0xFF:
            raise ValueError("malformed JPEG")
        marker = data[i + 1]
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        seg = data[i + 4:i + 2 + length]
        if marker == 0xE1 and seg[:6] == b"Exif\x00\x00":
            f35 = exif_focal35(seg[6:])
        elif marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", seg[1:5])
            size = (int(w), int(h))
        i += 2 + length
    if size is None:
        raise ValueError("JPEG without a frame header")
    return size[0], size[1], f35


def exif_focal35(tiff: bytes) -> float | None:
    """EXIF FocalLengthIn35mmFilm (tag 0xA405 of the Exif IFD), or None."""
    if len(tiff) < 8 or tiff[:2] not in (b"II", b"MM"):
        return None
    e = "<" if tiff[:2] == b"II" else ">"

    def entries(off: int) -> Iterator[tuple[int, int, int]]:
        if off + 2 > len(tiff):
            return
        n = struct.unpack(e + "H", tiff[off:off + 2])[0]
        for k in range(n):
            p = off + 2 + 12 * k
            if p + 12 > len(tiff):
                return
            tag, typ, _ = struct.unpack(e + "HHI", tiff[p:p + 8])
            val = struct.unpack(e + ("H" if typ == 3 else "I"), tiff[p + 8:p + (10 if typ == 3
                                                                                else 12)])[0]
            yield tag, typ, val

    ifd0 = struct.unpack(e + "I", tiff[4:8])[0]
    exif = next((v for t, _, v in entries(ifd0) if t == 0x8769), None)
    if exif is None:
        return None
    f35 = next((v for t, _, v in entries(exif) if t == 0xA405), None)
    return float(f35) if f35 else None


def camera_of(c: Capture, first: bytes, overrides: dict[str, Any]) -> dict[str, Any]:
    """The API camera of a capture: --cameras override, else its fx, else the EXIF 35 mm focal
    length (fx = f35 / 36 x the long side), else its field of view; with its OpenCV distortion
    when it has one."""
    if c.key in overrides:
        return dict(overrides[c.key])
    w, h, f35 = jpeg_info(first)
    fx = c.fx
    if fx is None and f35:
        fx = f35 / 36.0 * max(w, h)
    if fx is None:
        fx = w / 2.0 / math.tan(math.radians(c.hfov_deg) / 2.0)
    cam: dict[str, Any] = {"fx": fx, "fy": fx, "cx": w / 2.0, "cy": h / 2.0, "width": w,
                           "height": h}
    if c.distortion:
        cam["distortion"] = {"model": "opencv", "coefficients": list(c.distortion)}
    return cam


def split(n: int, how: str, chunks: list[int] | None = None) -> list[list[int]]:
    """Frame indices per job: ``single`` one job; ``halves`` two; ``per_frame`` one frame per
    job; ``interleaved`` three jobs dealt round-robin (job j holds frames j, j+3, ...), sent in
    that order; ``truth`` the chunk sizes of examples/ground_truth."""
    idx = list(range(n))
    if how == "single":
        return [idx]
    if how == "halves":
        return [idx[:n // 2], idx[n // 2:]] if n > 1 else [idx]
    if how == "per_frame":
        return [[i] for i in idx]
    if how == "interleaved":
        return [s for s in (idx[j::3] for j in range(3)) if s]
    if how == "truth":
        assert chunks is not None
        out, i = [], 0
        for k in chunks:
            out.append(idx[i:i + k])
            i += k
        return [s for s in out if s]
    raise ValueError(f"unknown split {how!r}")


# ---- measurement ------------------------------------------------------------------------------
@dataclass
class Samples:
    values: dict[str, list[float]] = field(default_factory=dict)
    contracts: dict[str, list[float]] = field(default_factory=dict)

    def add(self, key: str, v: float | bool) -> None:
        self.values.setdefault(key, []).append(float(v))

    def check(self, key: str, ok: bool) -> None:
        self.contracts.setdefault(key, []).append(float(ok))

    def merge(self, other: Samples) -> None:
        for k, v in other.values.items():
            self.values.setdefault(k, []).extend(v)
        for k, v in other.contracts.items():
            self.contracts.setdefault(k, []).extend(v)


def present(objs: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in objs["objects"] if o.get("state") != "struck"]


def object_ids(a: dict[str, Any], b: dict[str, Any], s: Samples) -> None:
    """objects.id_stability: a present object of the objects read ``a`` found at the same place with
    the same label in the one after the next update, ``b``, keeps its id."""
    for o in present(a):
        same = [p for p in present(b) if p["label"] == o["label"] and np.linalg.norm(
            np.asarray(p["centre_m"]) - np.asarray(o["centre_m"])) <= MATCH_M]
        if same:
            s.add("objects.id_stability", any(p["id"] == o["id"] for p in same))


def region_set(grid: dict[str, Any], objs: dict[str, Any] | None, s: Samples) -> None:
    cell = float(grid["cell_m"])
    polys = [np.asarray(r["polygon_m"], dtype=float) for r in grid["regions"]]
    for fr in grid["frontiers"]:
        c = np.asarray([fr["centre_m"]], dtype=float)
        if any(float(poly_distance(c, p)[0]) <= 2 * cell for p in polys):
            s.add("features.region_set", fr["region"] is not None)
    for o in present(objs) if objs else []:
        c = np.asarray([o["centre_m"][:2]], dtype=float)
        if any(float(poly_distance(c, p)[0]) <= cell for p in polys):
            s.add("features.region_set", o["region"] is not None)


def camera_cells(grid: dict[str, Any], frames: dict[str, Any], cams: dict[str, Any],
                 s: Samples) -> None:
    """grid.camera_cells_free: each keyframe camera's cell and its near blind disc on the floor
    (from its height above floor_z_m and its lower field-of-view edge) are free. Cells over a
    truth drop are excluded by the replay evaluator; the reference captures carry no truth, so
    none is known here and no cell is excluded."""
    state = layer(grid, "state")
    rows, cols = state.shape
    cell = float(grid["cell_m"])
    ox, oy = (float(v) for v in grid["origin_m"])
    fz = float(grid["floor_z_m"])
    gx, gy = np.meshgrid(ox + (np.arange(cols) + 0.5) * cell, oy + (np.arange(rows) + 0.5) * cell)
    for r in frames["frames"]:
        T = np.asarray(r["T_map_cam"])
        p = T[:3, 3]
        cam = cams.get(r["camera_id"])
        radius = 0.0
        if cam is not None:
            d = T[:3, :3] @ np.array([0.0, (cam["height"] - 1 - cam["cy"]) / cam["fy"], 1.0])
            if d[2] < -1e-6 and (fz - p[2]) / d[2] > 0:
                radius = float((fz - p[2]) / d[2] * math.hypot(d[0], d[1]))
        c, rr = math.floor((p[0] - ox) / cell), math.floor((p[1] - oy) / cell)
        if not (0 <= c < cols and 0 <= rr < rows):
            s.add("grid.camera_cells_free", False)
            continue
        disc = np.hypot(gx - p[0], gy - p[1]) <= max(0.0, radius - cell)
        disc[rr, c] = True
        s.add("grid.camera_cells_free", bool((state[disc] == 1).all()))


OUTLINE_REACH_PX = 2  # how far from a footprint's edge its outline may be drawn
OUTLINE_MIN_SHARE = 0.5  # of a footprint's edge, found drawn (another outline may cover a little)


def footprint(o: dict[str, Any]) -> Any:
    """The corners (4, 2) of an object's box on the horizontal plane, in order around it."""
    c, s = math.cos(math.radians(o["yaw_deg"])), math.sin(math.radians(o["yaw_deg"]))
    half = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array(o["size_m"][:2]) / 2
    return np.array(o["centre_m"][:2]) + half @ np.array([[c, s], [-s, c]])


def birdseye_agrees(meta: dict[str, Any], objs: dict[str, Any], png: bytes) -> bool:
    """The bird's-eye contract: through the inverse of ``pixel_to_map``, every present object's
    footprint falls inside the image (``png``, which must be readable: ``png_pixels``), and at least
    ``OUTLINE_MIN_SHARE`` of its edge lies within ``OUTLINE_REACH_PX`` of a pixel in the
    object's display colour, or in that of another present object, whose outline may cross
    over it."""
    M = np.vstack([np.asarray(meta["pixel_to_map"], dtype=float), [0.0, 0.0, 1.0]])
    try:
        inv, image = np.linalg.inv(M), png_pixels(png)
    except ValueError:  # LinAlgError too
        return False
    w, h, r = meta["width"], meta["height"], OUTLINE_REACH_PX
    if image.shape[:2] != (h, w):
        return False
    shown = present(objs)
    colours = {tuple(o["color"]) for o in shown}
    for o in shown:
        px = (inv[:2, :2] @ footprint(o).T).T + inv[:2, 2]
        if not ((px >= -0.5) & (px < [w - 0.5, h - 0.5])).all():
            return False
        found = total = 0
        for p, q in zip(px, np.roll(px, -1, axis=0), strict=True):
            n = max(1, math.ceil(float(np.abs(q - p).max())))
            for u, v in np.rint(p + (q - p) * (np.arange(n) / n)[:, None]).astype(int):
                near = image[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].reshape(-1, 3)
                seen = {tuple(c) for c in near.tolist()}
                total += 1
                found += bool(seen & colours)
        if found < OUTLINE_MIN_SHARE * total:
            return False
    return True


def png_pixels(data: bytes) -> Any:
    """The pixels (rows x columns x RGB) of an 8-bit RGB PNG without interlacing, as the
    service writes the bird's-eye image; ValueError for any other file."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    chunks: dict[bytes, bytes] = {}
    at = 8
    while at + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[at:at + 8])
        chunks[kind] = chunks.get(kind, b"") + data[at + 8:at + 8 + n]
        at += n + 12
    try:
        w, h, *form = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
        raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(h, 1 + 3 * w)
    except (KeyError, struct.error, zlib.error) as exc:
        raise ValueError(f"a damaged PNG: {exc!r}") from exc
    if form != [8, 2, 0, 0, 0] or raw[:, 0].max(initial=0) > 4:
        raise ValueError(f"not an 8-bit RGB PNG without interlacing: {form}")
    kinds, x = raw[:, :1], raw[:, 1:].reshape(h, w, 3)
    out = np.zeros((h + 1, w + 1, 3), np.int16)  # a row above and a column to the left of zeros
    for d in range(h + w - 1):  # a pixel needs its left, upper and upper left ones: by diagonals
        r = np.arange(max(0, d - w + 1), min(h, d + 1))
        c = d - r
        left, up, corner = out[r + 1, c], out[r, c + 1], out[r, c]
        dl, du, dc = abs(up - corner), abs(left - corner), abs(left + up - 2 * corner)
        paeth = np.where((dl <= du) & (dl <= dc), left, np.where(du <= dc, up, corner))
        guess = np.choose(kinds[r], [np.zeros_like(left), left, up, (left + up) // 2, paeth])
        out[r + 1, c + 1] = (x[r, c] + guess) & 255
    return out[1:, 1:].astype(np.uint8)


def align(a: dict[str, Any], b: dict[str, Any]) -> Any:
    """The similarity from run ``b``'s map frame to run ``a``'s, on their shared keyframes'
    centres, or None with fewer than three."""
    pa = {r["name"]: np.asarray(r["T_map_cam"])[:3, 3] for r in a["frames"]}
    shared = [r for r in b["frames"] if r["name"] in pa]
    if len(shared) < 3:
        return None
    src = np.array([np.asarray(r["T_map_cam"])[:3, 3] for r in shared])
    dst = np.array([pa[r["name"]] for r in shared])
    try:
        return umeyama(src, dst)[0]
    except ValueError:
        return None


def compare_runs(one: dict[str, Any], other: dict[str, Any], s: Samples) -> None:
    """objects.label_agreement and objects.centre_error of a split run against the one-update
    run: objects paired by geometry alone (nearest within PAIR_M after the alignment)."""
    sim = align(one["frames"], other["frames"])
    if sim is None or one["objects"] is None or other["objects"] is None:
        return
    ref = present(one["objects"])
    for o in present(other["objects"]):
        c = sim.point(o["centre_m"])
        d = [(float(np.linalg.norm(np.asarray(p["centre_m"]) - c)), i) for i, p in enumerate(ref)]
        if not d:
            return
        dist, i = min(d)
        if dist <= PAIR_M:
            s.add("objects.label_agreement", ref[i]["label"] == o["label"])
            s.add("objects.centre_error", dist)


Cloud = tuple[Any, Any]  # points (N, 3) in the map frame, and the object id of each


def in_upper_box(o: dict[str, Any], xyz: Any) -> Any:
    """Which points lie in an object's box, its bottom quarter (what it stands on) left out."""
    a = math.radians(float(o["yaw_deg"]))
    d = np.asarray(xyz, float).reshape(-1, 3) - np.asarray(o["centre_m"], float)
    local = np.stack([math.cos(a) * d[:, 0] + math.sin(a) * d[:, 1],
                      math.cos(a) * d[:, 1] - math.sin(a) * d[:, 0], d[:, 2]], 1)
    h = np.asarray(o["size_m"], float) / 2
    return (np.abs(local) <= h).all(axis=1) & (local[:, 2] > -h[2] / 2)


def later_wins(reads: list[dict[str, Any]], clouds: list[dict[int, Cloud]], absent: list[str],
               s: Samples, ended: bool = True) -> None:
    """update.later_wins on a split run in name order: its objects reads, one per committed
    update, and with each the points about every absent object the reads so far held, by its id.
    The last read before the final one that holds an absent object is the reference (none:
    failed, as is a run whose last update did not commit: not ``ended``). At the
    end no object is it, the others keep their ids and boxes, and its place holds a small share
    of the points that carried its id."""
    ref = max((k for k, r in enumerate(reads[:-1])
               if any(o["label"] in absent for o in present(r))), default=None)
    if ref is None or not ended:
        s.add("update.later_wins#cup_struck", False)
        return
    final = {o["id"]: o for o in present(reads[-1])}
    # neither under its name nor, renamed, under its id
    was = {o["id"] for r in reads[:-1] for o in present(r) if o["label"] in absent}
    s.add("update.later_wins#cup_struck",
          all(o["label"] not in absent and i not in was for i, o in final.items()))
    for o in present(reads[ref]):
        if o["label"] in absent:
            xyz, ids = clouds[ref][o["id"]]
            had = int(np.sum(in_upper_box(o, xyz) & (ids == o["id"])))
            if had:
                s.add("update.later_wins#cup_points_left",
                      float(np.sum(in_upper_box(o, clouds[-1][o["id"]][0]))) / had)
            continue
        s.add("update.later_wins#ids_kept", o["id"] in final)
        if o["id"] in final:
            s.add("update.later_wins#box_centre_delta_m", float(np.linalg.norm(
                np.asarray(final[o["id"]]["centre_m"]) - np.asarray(o["centre_m"]))))


def one_entry_each(names: list[str], entries: list[dict[str, Any]]) -> bool:
    """evaluation.md "Contracts": one entry per image sent, in request order, with a pose when,
    and only when, it is not rejected."""
    return [e["name"] for e in entries] == names and all(
        (e["T_map_cam"] is None) == (e["status"] == "rejected") for e in entries)


# ---- the runs ---------------------------------------------------------------------------------
@dataclass
class Options:
    wait_s: float = 0.5
    job_timeout_s: float = 3600.0
    cell_m: float = 0.05
    z_band_m: tuple[float, float] = (0.05, 1.8)
    eta_tolerance: float = 0.3
    # evaluation.md "Console load": the with-sessions timings start when the sessions start, so
    # their opening heavy reads fall inside the measurement (0: no warm-up)
    console_warmup_s: float = 0.0
    console_repeats: int = 5  # locate and read calls per measurement, with and without them (>= 5)
    lists_maps: int = 50  # operator.lists_latency: maps in the data folder (0: not measured)
    lists_jobs: int = 100  # and kept jobs
    # the console sessions of operator.console_load (evaluation.md: a measurement parameter)
    console: dict[str, float] = field(default_factory=lambda: dict(CONSOLE))


class Runner:
    """One capture split into jobs, as a fresh map."""

    def __init__(self, api: Api, caps: set[str], capture: Capture, camera: dict[str, Any],
                 how: str, map_name: str, opt: Options) -> None:
        self.api, self.caps, self.c, self.cam, self.how = api, caps, capture, camera, how
        self.name, self.path = map_name, f"/api/maps/{map_name}"
        self.opt = opt
        self.s = Samples()
        # after each committed job: the map's keyframes, and its objects and grid read then
        self.frames: list[dict[str, Any]] = []
        self.objects: list[dict[str, Any]] = []
        self.grids: list[dict[str, Any]] = []
        self.clouds: list[dict[int, Cloud]] = []  # the points about the absent objects, likewise
        self.idle_locate: list[float] = []
        self.busy_locate: list[float] = []  # locates during updates without console sessions
        # locates during the update that ran beside the two console sessions (evaluation.md
        # "While an update runs"): that update's own interactive.latency_under_load sample
        self.session_locate: list[float] = []
        # one-frame dry runs (O10) per frame, idle and during updates without console sessions:
        # the C12 latency target stays O10's test (high_level_spec.md §12)
        self.idle_dry: list[float] = []
        self.busy_dry: list[float] = []
        self.jobs: list[dict[str, Any]] = []
        self.probe: Path | None = None
        self.console_info: dict[str, Any] | None = None  # operator.console_load's map, stated
        self.ledger = Ledger(self.locate_again if "O5" in caps else None)
        self.shifts: list[dict[str, Any]] = []  # frame.shift: the images of each update, stated

    def body(self, paths: list[Path]) -> tuple[dict[str, Any], list[Part]]:
        parts = [(f"f{i}", p.name, p.read_bytes(),
                  "image/png" if p.suffix.lower() == ".png" else "image/jpeg")
                 for i, p in enumerate(paths)]
        return ({"cameras": {"cam": self.cam},
                 "frames": [{"name": p.name, "image": f"f{i}", "camera_id": "cam",
                             "prior": {"trust": "none"}} for i, p in enumerate(paths)]}, parts)

    def locate(self, paths: list[Path]) -> tuple[dict[str, Any], float]:
        body, parts = self.body(paths)
        res, sec = self.api.call("POST", self.path + "/locate", "POST locate", "Locate",
                                 body=body, parts=parts)
        self.s.check("contract.one_entry_per_image",
                     one_entry_each([p.name for p in paths], res["frames"]))
        return dict(res), sec / len(paths)

    def locate_only(self, paths: list[Path]) -> None:
        """Locate ``paths`` without ``update_map``: the map stays as it is (api.md §11)."""
        before = content(self.api, self.path, self.caps)
        self.locate(paths)
        self.s.check("contract.unchanged_without_commit",
                     content(self.api, self.path, self.caps) == before)

    def locate_again(self, names: list[str]) -> list[dict[str, Any]]:
        """Images of earlier updates located (evaluation.md "Camera poses")."""
        return list(self.locate([self.c.folder / n for n in names])[0]["frames"])

    def dry_run(self, paths: list[Path]) -> float:
        """A dry run of ``paths`` (O10), its seconds per frame."""
        body, parts = self.body(paths)
        _, sec = self.api.call("POST", self.path + "/updates", "POST dry run", "DryRun",
                               params={"dry_run": 1}, body=body, parts=parts)
        return sec / len(paths)

    def beside_job(self, job: dict[str, Any], sessions: bool, reads: AtomicReads | None) -> None:
        """One timed locate (and dry run) and a round of reads beside a job still running, before
        its next poll."""
        with contextlib.suppress(ApiError):  # the map may not exist yet
            if "O5" in self.caps and self.probe is not None and job["state"] not in TERMINAL:
                _, sec = self.locate([self.probe])
                if sessions:  # its own group (under_load_ratios)
                    self.session_locate.append(sec)
                else:
                    self.busy_locate.append(sec)
                    self.s.add("interactive.latency_under_load#abs_s", sec)
            if "O10" in self.caps and self.probe is not None and not sessions \
                    and job["state"] not in TERMINAL:
                sec = self.dry_run([self.probe])
                self.busy_dry.append(sec)
                self.s.add("interactive.latency_under_load#abs_s", sec)
        if reads is not None:
            reads.round(self.api, job["job_id"])

    def job(self, paths: list[Path], disconnect: bool, sessions: bool = False) -> dict[str, Any]:
        body, parts = self.body(paths)
        dry, before = None, content(self.api, self.path, self.caps)
        if "O10" in self.caps:
            dry, _ = self.api.call("POST", self.path + "/updates", "POST dry run", "DryRun",
                                   params={"dry_run": 1}, body=body, parts=parts)
            self.s.check("contract.unchanged_without_commit",
                         content(self.api, self.path, self.caps) == before)
        if "O5" in self.caps and self.probe is not None:
            _, sec = self.locate([self.probe])
            self.idle_locate.append(sec)
            self.s.add("locate.latency_idle", sec)
        if "O10" in self.caps and self.probe is not None:
            self.idle_dry.append(self.dry_run([self.probe]))
        self.ledger.before_update()
        reads = AtomicReads(self.api, self.path, self.caps) if before is not None else None
        t0 = time.monotonic()
        api = self.api
        if disconnect:  # the job must go on after its client hangs up
            api = self.api.clone()
        job, _ = api.call("POST", self.path + "/updates", "POST updates", "Job", body=body,
                          parts=parts, ok=(202,))
        if disconnect:
            api.session.close()
        t_post = time.monotonic()
        eta, job_id = job.get("eta_s"), str(job["job_id"])
        t_readable, t_fusing = None, None
        while job["state"] not in TERMINAL:
            if time.monotonic() - t0 > self.opt.job_timeout_s:
                break
            # measure beside the running job before the long poll: a job that ends during the
            # poll must not leave the update without a single timed locate
            self.beside_job(job, sessions, reads)
            job, _ = self.api.call("GET", f"/api/jobs/{job_id}", "GET job", "Job",
                                   params={"wait_s": self.opt.wait_s})
            if t_readable is None and job.get("updated_at"):
                t_readable = time.monotonic()
            if reads is not None:
                reads.reported(job.get("updated_at"))
            if t_fusing is None and job["state"] == "fusing":
                t_fusing = time.monotonic()
        t_end = time.monotonic()
        if disconnect:
            self.s.check("contract.job_survives_disconnect", job["state"] in TERMINAL - {"failed"})
        if reads is not None:  # until after the commit: the new state's reads twice
            for _ in range(2):
                reads.round(self.api)
            for ok in reads.results():
                self.s.add("reads.atomic", ok)
                self.s.check("contract.reads_atomic", ok)
        for name, ok in commits(job, before, content(self.api, self.path, self.caps)).items():
            self.s.check(name, ok)
        if job["state"] == "committed" or job.get("inputs") is not None:  # registration has run
            self.s.check("contract.one_entry_per_image",
                         one_entry_each([p.name for p in paths], job.get("inputs") or []))
        if t_readable is not None:
            self.s.add("update.readable_latency", t_readable - t0)
        kept = [i for i in job.get("inputs") or [] if i["status"] != "rejected"]
        if job["state"] == "committed":
            self.frames.append(self.ledger.commit(job, lambda _: "cam"))
            per = fusion_per_frame(job, t0, t_fusing, t_end, len(held(self.frames[-1])))
            if per is not None:
                self.s.add("fusion.time_per_frame", per)
            measured = t_end - t_post
            if eta is not None and measured > 0 and self.caps & {"O3", "O3-jobs"}:
                self.s.add("jobs.eta_accuracy",
                           abs(float(eta) - measured) <= self.opt.eta_tolerance * measured)
            if dry is not None:
                pred = float(dry["predicted_s"]["registration"]) + float(
                    dry["predicted_s"]["fusion"])
                self.s.add("jobs.eta_accuracy",
                           abs(pred - (t_end - t0)) <= self.opt.eta_tolerance * (t_end - t0))
        if kept:
            self.probe = next(p for p in paths if p.name == kept[-1]["name"])
        self.jobs.append({"frames": len(paths), "job_id": job_id, "state": job["state"],
                          "updated_at": job.get("updated_at"),
                          "seconds": round(t_end - t0, 3),
                          "rejected": {i["name"]: i["reason"] for i in job.get("inputs") or []
                                       if i["status"] == "rejected"},
                          "quality": job.get("quality")})
        return dict(job)

    def consoles(self, on: bool) -> contextlib.AbstractContextManager[Any]:
        """Two console sessions on this map (O11) while ``on``, else nothing."""
        return Consoles(self.api, self.name, self.caps, self.opt.console) \
            if on and "O11" in self.caps \
            else contextlib.nullcontext()

    def read_latencies(self) -> list[float]:
        """The seconds of the reads ``reads.latency`` times: objects and the grid."""
        out = []
        if "O8" in self.caps:
            _, sec = self.api.call("GET", self.path + "/objects", "GET objects", "Objects")
            out.append(sec)
        if "O6" in self.caps:
            lo, hi = self.opt.z_band_m
            _, sec = self.api.call("GET", self.path + "/grid", "GET grid", "Grid", params={
                "cell_m": self.opt.cell_m, "z_min": lo, "z_max": hi})
            out.append(sec)
        return out

    def console_load(self, mine: list[Path], keyframes: int) -> None:
        """operator.console_load (evaluation.md "Console load"): the locate latency per frame of
        ``mine`` and the read latencies of the map (one of several updates, ``keyframes``
        keyframes, stated in the result), timed at least 5 times just before two console sessions
        start and at least 5 times from the moment they start, as ratio of the medians (the
        larger of locate's and the reads') and absolute."""
        repeats = max(5, self.opt.console_repeats)
        self.console_info = {"keyframes": keyframes,
                             "located_frames": len(mine), "timings": repeats,
                             "warmup_s": self.opt.console_warmup_s}

        def measure() -> tuple[list[float], list[float]]:
            loc: list[float] = []
            rd: list[float] = []
            for _ in range(repeats):
                if mine and "O5" in self.caps:
                    loc.append(self.locate(mine)[1])
                rd.extend(self.read_latencies())
            return loc, rd

        idle = measure()
        with self.consoles(True):
            if self.opt.console_warmup_s > 0:
                time.sleep(self.opt.console_warmup_s)
            busy = measure()
        ratios = [float(np.median(b)) / float(np.median(a))
                  for a, b in zip(idle, busy, strict=True) if a and b and np.median(a) > 0]
        if ratios:
            self.s.add("operator.console_load#ratio", max(ratios))
        for sec in busy[0]:
            self.s.add("operator.console_load#locate_s", sec)
        for sec in busy[1]:
            self.s.add("operator.console_load#reads_s", sec)

    def operator_contracts(self) -> None:
        """The O11 contracts of evaluation.md on this run's map: the map list names it, and
        every job of the run is answered."""
        maps, _ = self.api.call("GET", "/api/maps", "GET maps", "Maps")
        self.s.check("contract.o11_maps_listed",
                     self.name in {m["name"] for m in maps["maps"]})
        for j in self.jobs:
            try:
                self.api.call("GET", f"/api/jobs/{j['job_id']}", "GET job", "Job")
                ok = True
            except ApiError:
                ok = False
            self.s.check("contract.o11_jobs_answered", ok)

    def reads(self) -> None:
        """The reads of a map just updated, timed and measured."""
        objs = None
        if "O8" in self.caps:
            objs, sec = self.api.call("GET", self.path + "/objects", "GET objects", "Objects")
            self.s.add("reads.latency", sec)
            self.objects.append(objs)
            if self.later_wins:
                self.clouds.append(self.about_absent())
        if "O6" in self.caps:
            lo, hi = self.opt.z_band_m
            grid, sec = self.api.call("GET", self.path + "/grid", "GET grid", "Grid", params={
                "cell_m": self.opt.cell_m, "z_min": lo, "z_max": hi})
            self.s.add("reads.latency", sec)
            self.grids.append(grid)
            region_set(grid, objs, self.s)
            self.ledger.place(self.frames[-1])
            camera_cells(grid, self.frames[-1], {"cam": self.cam}, self.s)
        if "O1" in self.caps and objs is not None:
            meta, _ = self.api.call("GET", self.path + "/birdseye", "GET birdseye", "Birdseye")
            png, _ = self.api.call("GET", self.path + "/birdseye.png", "GET birdseye.png")
            self.s.check("contract.birdseye_footprints", birdseye_agrees(meta, objs, png))

    @property
    def later_wins(self) -> bool:
        """Whether the run gives update.later_wins: several updates in name order of a capture
        with an object its last images show gone."""
        return bool(self.c.absent) and self.how not in ("single", "interleaved") \
            and {"O6", "O8"} <= self.caps

    def about_absent(self) -> dict[int, Cloud]:
        """The map's points now about each absent object the reads so far held, by its id."""
        out = {}
        for o in {o["id"]: o for r in self.objects for o in present(r)
                  if o["label"] in self.c.absent}.values():
            half = float(np.linalg.norm(o["size_m"])) / 2
            pts, _ = self.api.call("GET", self.path + "/points", "GET points", "Points", params={
                "min": ",".join(str(float(c) - half) for c in o["centre_m"]),
                "max": ",".join(str(float(c) + half) for c in o["centre_m"])})
            out[int(o["id"])] = (
                np.frombuffer(base64.b64decode(pts["xyz"]["data"]), "<f4").reshape(-1, 3),
                np.frombuffer(base64.b64decode(pts["object_id"]["data"]), "<u4"))
        return out

    def frame_shift(self) -> None:
        """frame.shift of the job just committed; its images stated in the result."""
        shift = self.ledger.shift()
        if shift is not None:
            for pos, rot in shift.pop("samples"):
                self.s.add("frame.shift#pos_m", pos)
                self.s.add("frame.shift#rot_deg", rot)
            self.shifts.append(shift)

    def under_load_ratios(self) -> dict[str, Any] | None:
        """interactive.latency_under_load#ratio over the run's idle median: one for the updates
        without console sessions, and one of its own for the update beside them (evaluation.md
        "While an update runs"), so the "max" reduction judges that one on its own. The update
        beside them also gives its own #abs_s value, the p90 of its locates alone (GROUPED).
        Returns that update's samples, stated in the result, or None when it timed no locate."""
        if self.idle_locate and self.busy_locate:
            self.s.add("interactive.latency_under_load#ratio",
                       float(np.median(self.busy_locate)) / float(np.median(self.idle_locate)))
        if self.idle_dry and self.busy_dry:  # O10: a dry run never waits behind fusion
            self.s.add("interactive.latency_under_load#ratio",
                       float(np.median(self.busy_dry)) / float(np.median(self.idle_dry)))
        busy = self.session_locate
        if not busy:
            return None
        p90 = float(np.percentile(busy, 90))
        self.s.add(GROUPED["interactive.latency_under_load#abs_s"], p90)
        out: dict[str, Any] = {"locates": len(busy), "median_s": round(float(np.median(busy)), 4),
                               "p90_s": round(p90, 4), "ratio": None}
        if self.idle_locate:
            ratio = float(np.median(busy)) / float(np.median(self.idle_locate))
            self.s.add("interactive.latency_under_load#ratio", ratio)
            out["ratio"] = round(ratio, 4)
        return out

    def run(self) -> dict[str, Any]:
        with contextlib.suppress(ApiError):
            self.api.call("DELETE", self.path, "DELETE map", None, ok=(204,))
        paths = self.c.frames()
        chunks = split(len(paths), self.how, self.c.splits_from_truth[0]
                       if self.how == "truth" else None)
        for k, idx in enumerate(chunks):
            # the last update of a split run runs beside two console sessions (evaluation.md
            # operator.console_load): interactive.latency_under_load must still hold
            beside = 0 < k == len(chunks) - 1
            if self.how == "truth" and k == 1 and "O5" in self.caps and self.frames:
                self.locate_only([paths[i] for i in idx[-2:]])
            with self.consoles(beside):
                job = self.job([paths[i] for i in idx], disconnect=k == 0,
                               sessions=beside and "O11" in self.caps)
            if job["state"] == "committed":
                self.reads()
                self.frame_shift()
        last = self.frames[-1] if self.frames else None  # the map's keyframes now
        if last is not None:
            self.ledger.place(last)
        for a, b in itertools.pairwise(self.grids):
            for ok in grid_id_matches(a, b):
                self.s.add("grid.id_stability", ok)
        for a, b in itertools.pairwise(self.objects):
            object_ids(a, b, self.s)
        beside_sessions = self.under_load_ratios()
        if last is not None and "O5" in self.caps:
            kf = set(held(last))
            mine = [p for p in paths if p.name in kf][:LOCATE_BATCH]
            if mine:
                res, sec = self.locate(mine)
                self.s.add("locate.latency_idle", sec)
                for r in res["frames"]:
                    self.s.add("locate.recall", r["status"] == "located")
        if last is not None and "O11" in self.caps:
            self.operator_contracts()
            if self.how != "single":  # on the maps of several updates
                kf = set(held(last))
                self.console_load([p for p in paths if p.name in kf][:LOCATE_BATCH], len(kf))
        if self.later_wins and len(chunks) > 1:
            later_wins(self.objects, self.clouds, self.c.absent, self.s,
                       job["state"] == "committed")
        turned = None
        if last is not None and self.c.heading is not None:
            turned = headings(last, self.c.heading, self.c.same_heading)
        return {"split": self.how, "jobs": self.jobs, "frames": last,
                "objects": self.objects[-1] if self.objects else None,
                "console_load": self.console_info, "update_beside_sessions": beside_sessions,
                "headings": turned, "frame_shift": self.shifts}

    def finish(self, keep: bool) -> None:
        if not keep:
            with contextlib.suppress(ApiError):
                self.api.call("DELETE", self.path, "DELETE map", None, ok=(204,))


# evaluation.md "Lists": below these counts operator.lists_latency is not measured
LISTS_MIN_MAPS, LISTS_MIN_JOBS = 50, 100


def operator_lists(api: Api, filler: Runner, prefix: str, s: Samples, ran: list[Runner]
                   ) -> dict[str, Any]:
    """operator.lists_latency (evaluation.md): ``GET /api/maps`` and ``GET /api/jobs`` timed
    on a data folder topped up to ``lists_maps`` maps and ``lists_jobs`` kept jobs. The maps are
    one-frame updates of ``filler``'s capture (its first frame) as fresh maps, the jobs updates
    of one more fresh map cancelled at once (a cancelled job is kept, api.md section 4). Each
    map it names joins ``ran`` for deletion. Returns the counts the lists answered, the run's
    largest map (it stands for the house-sized one) and its keyframes, and the timings; they
    become samples only when the lists held at least ``LISTS_MIN_MAPS`` maps and
    ``LISTS_MIN_JOBS`` jobs, else ``not_measured`` says why."""
    opt = filler.opt
    body, parts = filler.body(filler.c.frames()[:1])
    made: set[str] = set()

    def update(name: str, cancel: bool) -> None:
        job, _ = api.call("POST", f"/api/maps/{name}/updates", "POST updates", "Job",
                          body=body, parts=parts, ok=(202,))
        if name not in made:
            made.add(name)
            ran.append(Runner(api, filler.caps, filler.c, filler.cam, "lists", name, opt))
        if cancel:
            with contextlib.suppress(ApiError):  # it may have ended already
                job, _ = api.call("DELETE", f"/api/jobs/{job['job_id']}", "DELETE job", "Job")
        t0 = time.monotonic()
        while job["state"] not in TERMINAL and time.monotonic() - t0 < opt.job_timeout_s:
            job, _ = api.call("GET", f"/api/jobs/{job['job_id']}", "GET job", "Job",
                              params={"wait_s": opt.wait_s})

    maps, _ = api.call("GET", "/api/maps", "GET maps", "Maps")
    for k in range(opt.lists_maps - len(maps["maps"])):
        update(f"{prefix}{k}", cancel=False)
    jobs, _ = api.call("GET", "/api/jobs", "GET jobs", "Jobs", params={"limit": 500})
    for _ in range(opt.lists_jobs - len(jobs["jobs"])):
        update(f"{prefix}cancelled", cancel=True)
    timings = []
    for _ in range(max(1, opt.console_repeats)):
        maps, sec = api.call("GET", "/api/maps", "GET maps", "Maps")
        timings.append(sec)
        jobs, sec = api.call("GET", "/api/jobs", "GET jobs", "Jobs",
                             params={"limit": max(opt.lists_jobs, LISTS_MIN_JOBS)})
        timings.append(sec)
    n_maps, n_jobs = len(maps["maps"]), len(jobs["jobs"])
    names = {r.name for r in ran}
    largest = max((m for m in maps["maps"] if m["name"] in names), default=None,
                  key=lambda m: int(m["frames"]))
    reason = None
    if n_maps < LISTS_MIN_MAPS or n_jobs < LISTS_MIN_JOBS:
        reason = (f"the lists held {n_maps} maps and {n_jobs} jobs, fewer than "
                  f"{LISTS_MIN_MAPS} and {LISTS_MIN_JOBS} (evaluation.md Lists)")
    else:
        for sec in timings:
            s.add("operator.lists_latency", sec)
    return {"maps": n_maps, "jobs": n_jobs, "filler_maps": len(made),
            "house_map": None if largest is None else largest["name"],
            "house_map_keyframes": None if largest is None else int(largest["frames"]),
            "timed": len(timings), "max_s": round(max(timings), 4), "not_measured": reason}


def console_page(api: Api, s: Samples) -> None:
    """The O11 contract: ``GET /ui/`` answers the console's page (an HTML document)."""
    try:
        page, _ = api.call("GET", "/ui/", "GET ui", None)
        ok = isinstance(page, bytes) and page.lstrip()[:15].lower() == b"<!doctype html>"
    except ApiError:
        ok = False
    s.check("contract.o11_console_page", ok)


def replay_requests(api: Api, folder: Path, prefix: str, opt: Options, s: Samples
                    ) -> dict[str, Any]:
    """A recorded request set (``requests.jsonl`` and its ``files/``, written by replay_eval
    --record-requests): each request sent again in order, its maps renamed with ``prefix``. A
    job is followed to its end; recorded job reads are skipped (their ids are the recording's).
    Latencies per route, and update.readable_latency / locate.latency_idle samples."""
    lines = [json.loads(x) for x in (folder / "requests.jsonl").read_text().splitlines() if x]
    per: dict[str, list[float]] = {}
    errors = []
    for r in lines:
        if r["route"] in ("GET job", "DELETE job"):
            continue
        path = r["path"].replace("/api/maps/", f"/api/maps/{prefix}", 1)
        parts = None if r["parts"] is None else [
            (p["name"], p["file"], (folder / p["path"]).read_bytes(), p["media"])
            for p in r["parts"]]
        t0 = time.monotonic()
        try:
            body, sec = api.call(r["method"], path, r["route"], r["schema"], params=r["params"],
                                 body=r["body"], parts=parts, ok=tuple(r["ok"]))
        except ApiError as e:
            errors.append(f"{r['route']}: {e}")
            continue
        per.setdefault(r["route"], []).append(sec)
        if r["route"] == "POST updates":
            job = body
            while job["state"] not in TERMINAL and time.monotonic() - t0 < opt.job_timeout_s:
                job, _ = api.call("GET", f"/api/jobs/{job['job_id']}", "GET job", "Job",
                                  params={"wait_s": opt.wait_s})
                if job.get("updated_at"):
                    s.add("update.readable_latency", time.monotonic() - t0)
        elif r["route"] == "POST locate":
            s.add("locate.latency_idle", sec / max(1, len(r["body"]["frames"])))
    return {"set": folder.name, "requests": len(lines), "errors": errors[:50],
            "routes": {k: {"n": len(v), "median_s": float(np.median(v)),
                           "p90_s": float(np.percentile(v, 90))} for k, v in per.items()}}


# ---- results ----------------------------------------------------------------------------------
def grouped(s: Samples, key: str, how: str) -> float | None:
    """A part's value: its pooled samples reduced by ``how`` and, for a GROUPED part, each
    update beside the sessions reduced on its own; the worse (largest) of them, or None."""
    vals = [reduce(s.values.get(key, []), how), *s.values.get(GROUPED.get(key, ""), [])]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def metrics(s: Samples, targets: Targets, caps: set[str],
            reasons: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Each target's metric from the samples; ``reasons`` names why a metric without samples
    was not measured, where the run knows it better than the capabilities do."""
    out: dict[str, dict[str, Any]] = {}
    for mid in targets.metrics:
        t = targets.get(mid)
        entry: dict[str, Any] = {"target": t}
        if mid in BASIS:
            entry["basis"] = BASIS[mid]
        value: Any
        if mid in PARTS:
            value = {p: grouped(s, f"{mid}#{p}", how) for p, how in PARTS[mid].items()}
            n = sum(len(s.values.get(k, [])) for p in PARTS[mid]
                    for k in (f"{mid}#{p}", GROUPED.get(f"{mid}#{p}", "")))
            groups = {p: {"without_sessions": reduce(s.values.get(f"{mid}#{p}", []), how),
                          "beside_sessions": list(s.values.get(GROUPED[f"{mid}#{p}"], []))}
                      for p, how in PARTS[mid].items() if f"{mid}#{p}" in GROUPED}
            if groups:  # both groups' values stated, the larger judged (R1571)
                entry["groups"] = groups
            if not n:
                value = None
        elif mid in REDUCE:
            value = reduce(s.values.get(mid, []), REDUCE[mid])
            n = len(s.values.get(mid, []))
        else:
            out[mid] = {**entry, "value": None, "n": 0, "status": "not_measured",
                        "reason": NOT_MEASURED.get(mid, "not measured by the reference "
                                                        "evaluator")}
            continue
        status = judge(value, t)
        reason = None
        if value is None:
            status, reason = "not_measured", (reasons or {}).get(mid) or "no samples (a " \
                f"capability this service lacks: {', '.join(sorted(caps))} served)"
        out[mid] = {**entry, "value": value, "n": n, "status": status}
        if reason:
            out[mid]["reason"] = reason
    return out


def contracts(s: Samples, log: Log) -> dict[str, dict[str, Any]]:
    for c in log.calls:
        if c.schema is not None:
            s.check("contract.schema_valid", not c.schema_errors)
        s.check("contract.server_timing", c.server_timing)
    out = {}
    for k, v in sorted(s.contracts.items()):
        bad = int(len(v) - sum(v))
        out[k] = {"checked": len(v), "violations": bad, "status": "pass" if not bad else "fail"}
    return out


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, dict):
        return ", ".join(f"{k} {fmt(x)}" for k, x in v.items())
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def machine(label: str, health: dict[str, Any]) -> dict[str, Any]:
    """The machine that served the run (high_level_spec.md section 10): ``serving`` is the one
    where targets are measured; the others' numbers are reported separately."""
    return {"label": label, "serving": label == SERVING,
            "device": (health.get("inference") or {}).get("device")}


def machine_line(m: dict[str, Any]) -> str:
    if m["serving"]:
        return f"Machine: {m['label']} (the serving machine, where targets are measured)."
    return (f"Machine: {m['label']} (device {m['device']}): not the serving machine. Its numbers "
            "are reported separately from the serving machine's (high_level_spec.md section 10).")


def summary(result: dict[str, Any]) -> str:
    lines = [f"# Reference evaluation {result['started_at']}", "",
             f"Service {result['url']} ({result['health']['version']}), capabilities "
             f"{', '.join(result['health']['capabilities'])}.", "",
             machine_line(result["machine"]), "",
             "| Metric | Value | Target | n | Status | Baseline |", "| --- | --- | --- | --- | --- | --- |"]
    for mid, m in result["metrics"].items():
        t = m["target"] or {}
        target = "info" if t.get("info") else (
            " and ".join(f"{k} {p['op']} {p['value']}" for k, p in t["parts"].items())
            if "parts" in t else f"{t.get('op', '')} {t.get('value', '')}".strip())
        status = m["status"] + (f" ({m['reason']})" if m.get("reason") else "")
        base = m.get("baseline")
        cmp = "-" if base is None else fmt(base["baseline"]) + (
            " **regressed**" if base["regressed"] else "")
        lines.append(f"| `{mid}` | {fmt(m['value'])} | {target} | {m['n']} | {status} | {cmp} |")
    lines += ["", "| Contract | Checked | Violations |", "| --- | --- | --- |"]
    lines += [f"| {k} | {c['checked']} | {c['violations']} |"
              for k, c in result["contracts"].items()]
    turned = [(key, how, h) for key, run in result["runs"].items()
              for how, r in run["splits"].items() if (h := r.get("headings"))]
    if turned:  # evaluation.md "Reference captures": headings from the file names
        lines += ["", "| Turning in place | Split | Keyframes | Median heading error (deg) | "
                  "Max (deg) | Same-heading pairs (deg) |", "| --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {key} | {how} | {h['keyframes']} | {h['median_error_deg']} | "
                  f"{h['max_error_deg']} | " + ", ".join(
                      f"{k} {fmt(v)}" for k, v in h["same_heading"].items()) + " |"
                  for key, how, h in turned]
    if result["errors"]:
        lines += ["", "Errors:", ""] + [f"* {e}" for e in result["errors"]]
    return "\n".join(lines) + "\n"


# ---- the service --------------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def local_service(server_sh: Path, timeout_s: float = 900.0) -> Iterator[str]:
    """A service of this checkout on a free loopback port with a temporary data folder, stopped
    afterwards (``server.sh --stop`` stops the inference server only if it started it)."""
    data = Path(tempfile.mkdtemp(prefix="oms-eval-"))
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([str(server_sh), "--host", "127.0.0.1", "--port", str(port),
                             "--data", str(data)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"evaluate: {server_sh} exited with {proc.returncode}")
            try:
                if requests.get(url + "/api/health", timeout=5).ok:
                    break
            except requests.RequestException:
                pass
            if time.monotonic() > deadline:
                raise SystemExit(f"evaluate: no service at {url} after {timeout_s:.0f} s")
            time.sleep(1.0)
        yield url
    finally:
        subprocess.run([str(server_sh), "--stop", "--data", str(data)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(30)
        shutil.rmtree(data, ignore_errors=True)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="evaluate.py", description=__doc__.splitlines()[0])
    p.add_argument("--url", help="a running service; default: start one on a free port")
    p.add_argument("--out", type=Path, help="output folder (default "
                   "~/oh-my-slam-data/evaluations/<UTC>/)")
    p.add_argument("--baseline", type=Path, help="a stored result.json to compare with "
                   "(default ~/oh-my-slam-data/evaluations/baseline_reference.json when present; "
                   "baseline_reference-<machine>.json for another --machine); a baseline of "
                   "another machine is not compared")
    p.add_argument("--set-baseline", action="store_true",
                   help="store this run's result.json as the baseline")
    p.add_argument("--requests", type=Path, help="a folder of recorded request sets "
                   "(replay_eval.py --record-requests)")
    p.add_argument("--captures", default="office_sequence,ainex-captures,camera",
                   help="comma-separated captures of examples/ to run ('' for none)")
    p.add_argument("--splits", default=",".join((*SPLITS, "truth")),
                   help="single, halves, interleaved, per_frame, truth (office_sequence's "
                   "first ground-truth split: photos 1-9, then 10-13)")
    p.add_argument("--cameras", type=Path, help="JSON {capture: Camera} overriding intrinsics")
    p.add_argument("--examples", type=Path, default=EXAMPLES)
    p.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    p.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    p.add_argument("--keep", action="store_true", help="keep the maps (default: delete)")
    p.add_argument("--wait-s", type=float, default=0.5)
    p.add_argument("--timeout-s", type=float, default=600.0, help="per HTTP request")
    p.add_argument("--job-timeout-s", type=float, default=3600.0)
    p.add_argument("--console-warmup-s", type=float, default=0.0, help="how long the two "
                   "console sessions of operator.console_load run before it is measured "
                   "(default 0: from their start, so their opening reads are measured)")
    p.add_argument("--lists-maps", type=int, default=50, help="operator.lists_latency: the "
                   "maps the data folder is topped up to with one-frame maps (0 with "
                   "--lists-jobs 0: not measured)")
    p.add_argument("--lists-jobs", type=int, default=100, help="operator.lists_latency: the "
                   "kept jobs it is topped up to with cancelled updates")
    p.add_argument("--console-session", default="{}", help="JSON over the console sessions' "
                   "parameters (evaluation.md: measurement parameters, like the gate's; default "
                   + json.dumps(CONSOLE).replace("%", "%%") + ")")
    p.add_argument("--machine", default=SERVING, help="the machine that serves --url: "
                   f"'{SERVING}' (default) is the serving machine where targets are measured "
                   "(high_level_spec.md section 10); any other name (an M4 Max, a CUDA host) is "
                   "reported separately, against a baseline of its own")
    p.add_argument("--server-sh", type=Path, default=ROOT / "server.sh")
    return p.parse_args(argv)


def evaluate(args: argparse.Namespace, url: str) -> dict[str, Any]:
    targets = Targets.load(args.targets)
    validator = Validator(args.schema)
    log = Log()
    api = Api(url, validator, log, timeout_s=args.timeout_s)
    health, _ = api.call("GET", "/api/health", "GET health", "Health")
    caps = set(health["capabilities"])
    try:
        console = parameters(json.loads(args.console_session))
    except (ValueError, AttributeError) as e:
        raise SystemExit(f"evaluate: --console-session: {e}") from None
    opt = Options(wait_s=args.wait_s, job_timeout_s=args.job_timeout_s,
                  console_warmup_s=args.console_warmup_s, lists_maps=args.lists_maps,
                  lists_jobs=args.lists_jobs, console=console,
                  eta_tolerance=targets.param("jobs.eta_accuracy", "time_tolerance_rel", 0.3))
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S")
    wanted = [c for c in args.captures.split(",") if c]
    splits = [h for h in args.splits.split(",") if h]
    unknown = sorted(set(splits) - {*SPLITS, "truth"})
    if unknown:
        raise SystemExit(f"evaluate: unknown split {', '.join(unknown)}")
    total, runs, errors = Samples(), dict[str, Any](), list[str]()
    ran: list[Runner] = []  # their maps are kept until operator.lists_latency is measured
    try:
        lists = measure_all(args, api, caps, opt, stamp, wanted, splits, total, runs, errors,
                            ran)
    finally:
        for r in ran:
            r.finish(args.keep)
    if "O11" in caps:
        console_page(api, total)
    health_end, _ = api.call("GET", "/api/health", "GET health", "Health")
    return {"tool": "evaluate", "format": 1, "url": url, "targets": str(args.targets),
            "machine": machine(args.machine, health), "console_sessions": opt.console,
            "health": health, "health_end": health_end,
            "client": {"host": platform.node(), "python": platform.python_version(),
                       "jsonschema": validator.full},
            "metrics": metrics(total, targets, caps, {
                "operator.lists_latency": lists.get("not_measured") or ""}),
            "contracts": contracts(total, log),
            "runs": runs, "requests": lists.pop("requests"), "operator_lists": lists,
            "errors": errors}


def measure_all(args: argparse.Namespace, api: Api, caps: set[str], opt: Options, stamp: str,
                wanted: list[str], splits: list[str], total: Samples, runs: dict[str, Any],
                errors: list[str], ran: list[Runner]) -> dict[str, Any]:
    """The captures' runs, the request sets and operator.lists_latency; the runners' maps are
    left to the caller to delete."""
    overrides = json.loads(args.cameras.read_text()) if args.cameras else {}
    filler: Runner | None = None
    for cap in default_captures(args.examples):
        if cap.key not in wanted:
            continue
        try:
            paths = cap.frames()
            if cap.parse is not None:  # a name off the grammar ends this capture's part
                for p in paths:
                    cap.parse(p.name)
            cam = camera_of(cap, paths[0].read_bytes(), overrides)
        except (OSError, ValueError, IndexError) as e:
            errors.append(f"{cap.key}: {type(e).__name__}: {e}")
            continue
        results: dict[str, Any] = {}
        for how in splits:
            if how == "truth" and not cap.splits_from_truth:
                continue
            print(f"evaluate: {cap.key} {how} ...", file=sys.stderr, flush=True)
            r = Runner(api, caps, cap, cam, how, f"eval-{stamp}-{cap.key}-{how}", opt)
            ran.append(r)
            filler = filler or r
            try:
                results[how] = r.run()
            except ApiError as e:
                errors.append(f"{cap.key} {how}: {e}")
            total.merge(r.s)
        one = results.get("single")
        for how, res in results.items():
            if one is not None and how != "single":
                compare_runs(one, res, total)
        runs[cap.key] = {"camera": cam, "splits": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("frames", "objects")}
            for k, v in results.items()}}
    request_sets = []
    if args.requests is not None:
        sets = [args.requests] if (args.requests / "requests.jsonl").is_file() else sorted(
            p for p in args.requests.iterdir() if (p / "requests.jsonl").is_file())
        for k, folder in enumerate(sets):
            request_sets.append(replay_requests(api, folder, f"req{stamp}-{k}-", opt, total))
    out: dict[str, Any] = {"requests": request_sets}
    if "O11" in caps and filler is not None and (opt.lists_maps or opt.lists_jobs):
        try:
            got = operator_lists(api, filler, f"eval-{stamp}-lists-", total, ran)
        except ApiError as e:
            errors.append(f"operator.lists_latency: {e}")
        else:
            out.update(got)
    elif "O11" in caps and filler is not None:
        out["not_measured"] = "switched off (--lists-maps 0 --lists-jobs 0)"
    return out


def baseline_name(label: str) -> str:
    """The default baseline file of a machine: the serving machine's, else one of its own."""
    return BASELINE if label == SERVING else f"baseline_reference-{label}.json"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = dt.datetime.now(dt.UTC)
    out = args.out or DEFAULT_OUT / started.strftime("%Y%m%dT%H%M%SZ")
    if args.url:
        result = evaluate(args, args.url.rstrip("/"))
    else:
        with local_service(args.server_sh) as url:
            result = evaluate(args, url)
    result = {"started_at": started.isoformat(), "finished_at": dt.datetime.now(
        dt.UTC).isoformat(), **result}
    baseline_path = args.baseline or DEFAULT_OUT / baseline_name(args.machine)
    if baseline_path.is_file():
        base = json.loads(baseline_path.read_text())
        theirs = (base.get("machine") or {}).get("label", SERVING) \
            if isinstance(base, dict) else None
        if theirs is not None and theirs != args.machine:
            result["errors"].append(f"baseline {baseline_path}: measured on machine '{theirs}', "
                                    f"not '{args.machine}'; not compared (each machine's "
                                    "numbers are reported separately)")
        elif isinstance(base, dict) and isinstance(base.get("metrics"), dict):
            cmp = compare(result["metrics"], base["metrics"], Targets.load(args.targets))
            for mid, c in cmp.items():
                result["metrics"][mid]["baseline"] = c
            result["baseline"] = str(baseline_path)
        else:
            result["errors"].append(f"baseline {baseline_path}: not a result.json of this "
                                    "evaluator; not compared")
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    (out / "summary.md").write_text(summary(result))
    if args.set_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(result, indent=1, default=str))
    print(summary(result))
    print(f"evaluate: wrote {out}", file=sys.stderr)
    failed = any(m["status"] == "fail" for m in result["metrics"].values()) or any(
        c["status"] == "fail" for c in result["contracts"].values())
    return 1 if failed or result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
