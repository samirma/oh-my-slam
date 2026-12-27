"""The navigation and locate reads (O5, O6): ``POST locate`` and ``GET pose`` (api.md §6),
``GET grid`` and ``GET points`` (map.md §6-7), from the versions ``derived`` keeps.

Region, passage and frontier ids are stable across versions and requests: each map keeps a
registry (``derived/ids.json``) of the features it has answered, and a new feature takes the id of
the registered one of its kind that it matches (centre within ``ID_MATCH_M``, and for a region an
area within a factor ``ID_AREA_RATIO``), else the next free id."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.core.log import get_logger, log_context
from oh_my_slam.mapping import anchor, checks, navgrid, relocalize, sigmas
from oh_my_slam.mapping.anchored import AnchoredMap
from oh_my_slam.service.cameras import (
    Camera,
    decode_mask,
    decode_png16,
    decode_rgb,
    mapper_depth,
    same_camera,
)
from oh_my_slam.service.derived import Derived, DerivedVersion
from oh_my_slam.service.errors import ApiError, invalid
from oh_my_slam.service.store import Store, read_scale, utc

log = get_logger("oh_my_slam.service.nav")

DEFAULT_CELL_M = 0.05
MIN_CELL_M = 0.01
MAX_CELL_M = 1.0
MAX_GRID_CELLS = 16_000_000
DEFAULT_Z_BAND = (0.05, 1.8)
HEIGHT_CAP_M = navgrid.HEIGHT_CAP_M  # the height_m layer's default ceiling
DEFAULT_BLIND_DISC = navgrid.BLIND_DISCS[0]  # full: the whole near blind disc
# a grid request's parameters: cell, band, footprint, height cap, blind disc (``grid_answer``)
GridParams = tuple[float, float, float, float | None, float, str]
DEFAULT_GRID: GridParams = (DEFAULT_CELL_M, *DEFAULT_Z_BAND, None, HEIGHT_CAP_M, DEFAULT_BLIND_DISC)
DEFAULT_VOXEL_M = 0.01
DEFAULT_MAX_POINTS = 200_000
MAX_POINTS = 2_000_000
ID_MATCH_M = {"regions": 0.75, "passages": 0.3, "frontiers": 0.5}
ID_AREA_RATIO = 2.0


def binary(arr: NDArray[Any]) -> dict[str, Any]:
    """A ``Binary``: little-endian, row-major, base64."""
    a = np.ascontiguousarray(arr)
    dt = a.dtype.newbyteorder("<")
    return {"dtype": str(a.dtype.name), "shape": list(a.shape),
            "data": base64.b64encode(a.astype(dt).tobytes()).decode("ascii")}


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


# -- query parameters ----------------------------------------------------------------------------


def number(params: Any, name: str, default: float | None, lo: float | None = None,
           hi: float | None = None) -> float | None:
    raw = params.get(name)
    if raw is None:
        return default
    try:
        v = float(raw)
    except ValueError:
        v = math.nan
    if not math.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        rng = f" between {lo} and {hi}" if lo is not None and hi is not None else ""
        raise invalid(name, f"{name} must be a number{rng}, got {raw!r}")
    return v


def vec3(params: Any, name: str) -> NDArray[np.float64]:
    raw = params.get(name)
    if raw is None:
        raise invalid(name, f"{name} is required: x,y,z in metres (map frame)")
    try:
        v = np.array([float(x) for x in raw.split(",")], np.float64)
    except ValueError:
        v = np.zeros(0)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise invalid(name, f"{name} must be x,y,z in metres, got {raw!r}")
    return v


# -- stable ids ----------------------------------------------------------------------------------


class Ids:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._lock = threading.Lock()

    def assign(self, name: str, kind: str, items: list[tuple[NDArray[np.float64], float]]
               ) -> list[int]:
        """Ids of the features ``items`` (centre, area or 0) of one kind."""
        path = self.store.dir(name) / "derived" / "ids.json"
        with self._lock:
            try:
                reg = json.loads(path.read_text())
            except (OSError, ValueError):
                reg = {}
            known = reg.setdefault(kind, [])
            nxt = int(reg.get(f"next_{kind}", 1))
            used: set[int] = set()
            out = [0] * len(items)
            cands = []
            for i, (c, area) in enumerate(items):
                for e in known:
                    d = math.hypot(c[0] - e["c"][0], c[1] - e["c"][1])
                    if d > ID_MATCH_M[kind]:
                        continue
                    if kind == "regions" and not (1 / ID_AREA_RATIO <= area / max(e["a"], 1e-9)
                                                  <= ID_AREA_RATIO):
                        continue
                    cands.append((d, i, e["id"]))
            for _, i, eid in sorted(cands):
                if out[i] or eid in used:
                    continue
                out[i] = eid
                used.add(eid)
            for i, (c, area) in enumerate(items):
                if not out[i]:
                    out[i] = nxt
                    nxt += 1
                    known.append({"id": out[i], "c": [0.0, 0.0], "a": 0.0})
                for e in known:
                    if e["id"] == out[i]:
                        e["c"], e["a"] = [_r(c[0]), _r(c[1])], _r(area)
            reg[f"next_{kind}"] = nxt
            if path.parent.parent.is_dir():  # not a map deleted meanwhile, which it would recreate
                atomic_write_json(path, reg)
        return out


# -- grid ----------------------------------------------------------------------------------------


@dataclass
class GridAnswer:
    body: dict[str, Any]
    layers: navgrid.Layers
    features: navgrid.Features
    region_ids: list[int]


def blind_disc(params: Any, footprint: float | None) -> str:
    """The grid request's ``blind_disc`` (map.md §6, oms/2.9): ``full`` by default;
    ``invalid_request`` for another word, and for ``footprint`` without
    ``footprint_radius_m``."""
    raw = params.get("blind_disc")
    if raw is None:
        return DEFAULT_BLIND_DISC
    if raw not in navgrid.BLIND_DISCS:
        raise invalid("blind_disc", "blind_disc must be one of "
                      f"{', '.join(navgrid.BLIND_DISCS)}, got {raw!r}")
    if raw == "footprint" and footprint is None:
        raise invalid("footprint_radius_m", "blind_disc=footprint limits the blind disc to "
                      "footprint_radius_m, which the request does not give")
    return str(raw)


def grid_answer(dv: DerivedVersion, ids: Ids, cell: float, z_min: float, z_max: float,
                footprint: float | None, height_cap: float = HEIGHT_CAP_M,
                disc: str = DEFAULT_BLIND_DISC) -> GridAnswer:
    """``grid``, computed once per version and parameters (``DerivedVersion.answer``; the
    default blind disc's key is the one of before oms/2.9)."""
    key = ("grid", cell, z_min, z_max, footprint, height_cap)
    out: GridAnswer = dv.answer(
        key if disc == DEFAULT_BLIND_DISC else (*key, disc),
        lambda: grid(dv, ids, cell, z_min, z_max, footprint, height_cap, disc))
    return out


def grid(dv: DerivedVersion, ids: Ids, cell: float, z_min: float, z_max: float,
         footprint: float | None, height_cap: float = HEIGHT_CAP_M,
         disc: str = DEFAULT_BLIND_DISC) -> GridAnswer:
    """The ``Grid`` answer (map.md §6) on the version's floor estimate (``floor_z_m``,
    ``floor_sigma_m``), ``height_m`` capped at ``height_cap`` (relative to the floor), the
    near blind disc as ``disc`` asks (the request's ``blind_disc``)."""
    vol = dv.volume()
    floor, sigma = dv.floor_z, dv.floor_sigma
    # the features at the volume's resolution,
    base = navgrid.layers(vol, floor, z_min, z_max, sigma, height_cap)
    walls = navgrid.inflate_walls(base)  # whatever cell size is asked, on the walls as seen
    # the cells asked are marked on their own, from the grid before marking: a native cell's
    # marks resampled would reach past the disc asked (finer cells), or free a second cell for
    # one stand and keep a cell whose segment crosses a drop at the asked resolution (coarser
    # cells; map.md §6 Blind disc extent)
    lay = navgrid.resample(walls, cell)  # ``walls`` itself at the native cell
    navgrid.mark_stands(base, dv.stands, floor, footprint, disc)
    if lay.state.size > MAX_GRID_CELLS:
        raise invalid("cell_m", f"cell_m {cell} gives {lay.state.size} cells (at most "
                      f"{MAX_GRID_CELLS}): ask for larger cells")
    navgrid.mark_stands(lay, dv.stands, floor, footprint, disc)
    feat = navgrid.features(base, footprint, dv.meta.get("doors", []),
                            dv.meta.get("door_leaves", []))
    rid = ids.assign(dv.name, "regions", [(r.centroid, r.area_m2) for r in feat.regions])
    pid = ids.assign(dv.name, "passages", [(p.centre, 0.0) for p in feat.passages])
    fid = ids.assign(dv.name, "frontiers", [(f.centre, 0.0) for f in feat.frontiers])
    regions = [{"id": i, "area_m2": r.area_m2, "coverage_share": r.coverage_share,
                "polygon_m": r.polygon} for i, r in zip(rid, feat.regions, strict=True)]
    # oms/2.20: each passage's sigmas (map.md §6), from the version's frames with depth and its
    # scale sigma about the map origin
    seen = observers(dv.record["frames"])
    srel = float(dv.record["scale_sigma_rel"] or 0.0)
    passages = []
    for i, p in zip(pid, feat.passages, strict=True):
        sc, sw, sj = navgrid.passage_sigmas(p, base, cell, seen, srel)
        passages.append({"id": i, "centre_m": [_r(p.centre[0]), _r(p.centre[1])],
                         "width_m": _r(p.width), "normal_deg": _r(p.normal_deg, 2),
                         "regions": [rid[p.regions[0]],
                                     None if p.regions[1] is None else rid[p.regions[1]]],
                         "frontier": None if p.frontier is None else fid[p.frontier],
                         "kind": p.kind, "narrow": p.narrow,
                         "jambs_m": [[_r(j[0]), _r(j[1])] for j in p.jambs],
                         "sigma_centre_m": _r(sc), "sigma_width_m": _r(sw),
                         "sigma_jambs_m": _r(sj), "leaves": p.leaves, "leaf": p.leaf})
    frontiers = [{"id": i, "centre_m": [_r(f.centre[0]), _r(f.centre[1])],
                  "length_m": _r(f.length), "region": None if f.region is None else rid[f.region]}
                 for i, f in zip(fid, feat.frontiers, strict=True)]
    rows, cols = lay.shape
    body = {
        "map": dv.name, "map_version": dv.version,
        "origin_m": [_r(lay.origin[0]), _r(lay.origin[1])], "cell_m": cell,
        "shape": [rows, cols], "z_band_m": [z_min, z_max], "floor_z_m": _r(floor),
        "floor_sigma_m": _r(sigma), "height_cap_m": height_cap, "blind_disc": disc,
        "scale_source": dv.record["scale_source"],
        "scale_sigma_rel": dv.record["scale_sigma_rel"],
        "layers": {"state": binary(lay.state.astype(np.uint8)),
                   "observations": binary(lay.observations.astype(np.uint16)),
                   "height_m": binary(lay.height.astype(np.float32)),
                   "floor_observed": binary(lay.floor_observed.astype(np.uint8))},
        "regions": regions, "passages": passages, "frontiers": frontiers}
    return GridAnswer(body, base, feat, rid)


def observers(frames: list[dict[str, Any]]) -> list[navgrid.Observer]:
    """The frames of a version record as the passages' sigmas see them (``passage_sigmas``):
    those with depth, every
    frame when none has; a depth image's noise for ``sensor``, monocular depth's otherwise."""
    def one(f: dict[str, Any]) -> navgrid.Observer:
        return navgrid.Observer(np.asarray(f["T_map_cam"], np.float64)[:2, 3],
                                float(f.get("sigma_pos_m") or 0.0),
                                navgrid.SENSOR_DEPTH_REL if f.get("depth_kind") == "sensor"
                                else navgrid.MONO_DEPTH_REL)

    out = [one(f) for f in frames if f.get("depth_kind") != "none"]
    return out or [one(f) for f in frames]


def object_regions(answer: GridAnswer, objects: list[dict[str, Any]],
                   seen_from: dict[int, list[list[float]]] | None = None) -> dict[int, int | None]:
    """The ``region`` of each object record (map.md §5) on a grid answer: the hook the objects
    read (O8) calls with its records (``id``, ``centre_m``, ``size_m``, ``yaw_deg``) and, per
    object id, the map x, y of the cameras that saw it."""
    out: dict[int, int | None] = {}
    for o in objects:
        k = navgrid.object_region(answer.features, answer.layers, o["centre_m"], o["size_m"],
                                  float(o.get("yaw_deg", 0.0)), (seen_from or {}).get(o["id"], ()))
        out[o["id"]] = None if k is None else answer.region_ids[k]
    return out


# -- points --------------------------------------------------------------------------------------


def points(dv: DerivedVersion, lo: NDArray[np.float64], hi: NDArray[np.float64], voxel: float,
           max_points: int) -> dict[str, Any]:
    c = dv.cloud()
    xyz = c["xyz"]
    sel, truncated = navgrid.thin_points(xyz, lo, hi, voxel, max_points)
    return {"map": dv.name, "map_version": dv.version, "box_min_m": lo.tolist(),
            "box_max_m": hi.tolist(), "voxel_m": voxel, "truncated": truncated,
            "scale_source": dv.record["scale_source"],
            "scale_sigma_rel": dv.record["scale_sigma_rel"],
            "xyz": binary(xyz[sel].astype(np.float32)),
            "object_id": binary(c["object_id"][sel].astype(np.uint32)),
            "rgb": binary(c["rgb"][sel].astype(np.uint8))}


# -- locate --------------------------------------------------------------------------------------


@dataclass
class LocateFrame:
    name: str
    camera: Camera
    rgb: NDArray[np.uint8]
    mask: NDArray[np.bool_] | None
    prior: dict[str, Any] | None
    height_m: float | None
    height_sigma_m: float | None
    # its depth image as sent (oms/2.17: read with its camera's ``depth_scale_m``); None: none
    depth: NDArray[np.uint16] | None = None


def locate_frames(store: Store, name: str, req: dict[str, Any], parts: dict[str, bytes]
                  ) -> list[LocateFrame]:
    """The frames of a valid ``LocateRequest``; ``invalid_request`` or ``camera_conflict``."""
    from oh_my_slam.service.app import FileParts, _rotation_ok

    known = store.cameras(name)
    cams = dict(known)
    part = FileParts(parts)

    cam_masks: dict[str, NDArray[np.bool_] | None] = {}
    for cid, cam in (req.get("cameras") or {}).items():
        digest = None
        if "ignore_mask" in cam:
            data = part(f"cameras.{cid}.ignore_mask", cam["ignore_mask"])
            m = decode_mask(data, f"cameras.{cid}.ignore_mask")
            if m.shape != (cam["height"], cam["width"]):
                raise invalid(f"cameras.{cid}.ignore_mask", f"cameras.{cid}.ignore_mask is "
                              f"{m.shape[1]}x{m.shape[0]}, the camera "
                              f"{cam['width']}x{cam['height']}")
            digest = hashlib.sha256(data).hexdigest()
            cam_masks[cid] = m
        # its mask is one of its values, as in an update (api.md §3)
        if cid in known and (not same_camera(known[cid], cam) or (
                digest is not None and digest != store.mask_digest(name, cid))):
            raise ApiError("camera_conflict", f"camera {cid!r} of map {name!r} is already "
                           "defined with other values: omit it, or use a new camera id",
                           {"field": f"cameras.{cid}", "camera_id": cid, "known": known[cid]})
        cams[cid] = cam
    out, seen = [], set()
    for i, f in enumerate(req["frames"]):
        field = f"frames[{i}]"
        if f["name"] in seen:
            raise invalid(f"{field}.name", f"{field}.name {f['name']!r} is not unique in the "
                          "request")
        seen.add(f["name"])
        cam = cams.get(f["camera_id"])
        if cam is None:
            raise invalid(f"{field}.camera_id", f"{field}.camera_id {f['camera_id']!r} is "
                          "neither in the request's cameras nor known to the map")
        rgb = decode_rgb(part(f"{field}.image", f["image"]), f"{field}.image")
        if rgb.shape[:2] != (cam["height"], cam["width"]):
            raise invalid(f"{field}.image", f"{field}.image is {rgb.shape[1]}x{rgb.shape[0]}; "
                          f"camera {f['camera_id']!r} is {cam['width']}x{cam['height']}")
        depth = None
        if "depth" in f:  # as an update frame's (api.md §3, oms/2.17)
            depth = decode_png16(part(f"{field}.depth", f["depth"]), f"{field}.depth")
            if depth.shape != rgb.shape[:2]:
                raise invalid(f"{field}.depth", f"{field}.depth is {depth.shape[1]}x"
                              f"{depth.shape[0]}; camera {f['camera_id']!r} is "
                              f"{cam['width']}x{cam['height']}")
        mask = cam_masks.get(f["camera_id"])
        if mask is None and f["camera_id"] in known and store.mask_digest(name, f["camera_id"]):
            mask = decode_mask(store.mask_path(name, f["camera_id"]).read_bytes(),
                               f"cameras.{f['camera_id']}.ignore_mask")
        if "ignore_mask" in f:
            own = decode_mask(part(f"{field}.ignore_mask", f["ignore_mask"]),
                              f"{field}.ignore_mask")
            if own.shape != rgb.shape[:2]:
                raise invalid(f"{field}.ignore_mask", f"{field}.ignore_mask is "
                              f"{own.shape[1]}x{own.shape[0]}; camera {f['camera_id']!r} is "
                              f"{cam['width']}x{cam['height']}")
            mask = own if mask is None else (mask | own)
        prior = f.get("prior")
        if prior is not None and "T_map_cam" in prior and not _rotation_ok(prior["T_map_cam"]):
            raise invalid(f"{field}.prior.T_map_cam", f"{field}.prior.T_map_cam is not a rigid "
                          "transform (orthonormal rotation, last row 0 0 0 1)")
        out.append(LocateFrame(f["name"], Camera.from_json(cam), rgb, mask, prior,
                               f.get("height_above_floor_m"), f.get("height_sigma_m"), depth))
    part.unreferenced()  # last (api.md §1)
    return out


PLACERS_KEPT = 16  # versions whose prior placement locate keeps read (``placer``)


def _query(fr: LocateFrame, floor_z: float, height_scale: bool = False,
           placer: AnchoredMap | None = None) -> tuple[relocalize.Query, checks.Measures]:
    import cv2

    cam = fr.camera
    rgb = cam.rectify(fr.rgb)
    mask = None if fr.mask is None else cam.rectify(fr.mask.astype(np.uint8), nearest=True) > 0
    measures = checks.measure(rgb, mask)
    gray = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), np.uint8)
    uv, desc = relocalize.extract(gray, mask)
    K = cam.canonical()
    q = relocalize.Query(uv, desc, K.K(), K.width, K.height)
    if fr.depth is not None:  # metres on the canonical pinhole, none on ignored pixels
        q.depth = mapper_depth(fr.depth, cam, fr.mask)
    p = fr.prior
    if p is not None and p.get("trust") in ("metric", "drifting") and "T_map_cam" in p:
        q.prior = np.asarray(p["T_map_cam"], np.float64)
        # its own sigmas, else its trust's defaults (api.md §3)
        q.prior_sigma_pos_m, q.prior_sigma_rot_deg = anchor.prior_sigmas(p)
        got = None if placer is None else placer.place_prior(p)
        if got is not None:
            # as an update places it (api.md §6, oms/2.18): through the map's prior scale, a
            # drifting one through its drift estimate with the drift-grown sigmas
            q.prior = got[0]
            if p["trust"] == "drifting":
                q.prior_sigma_pos_m, q.prior_sigma_rot_deg = got[1], got[2]
        q.prior_sigma_tilt_deg = sigmas.tilt_sigma(p, anchor.MIN_SIGMA_ROT_DEG)
    # z_expected (api.md §6): the floor plus the frame's height above it, else its camera's
    # registered one; height_sigma the frame's own when it carries one, else the answer's
    # reference keyframes' (``relocalize.z_sigma``), else the README default
    h = fr.height_m if fr.height_m is not None else cam.height_above_floor_m
    if h is not None:
        sig = fr.height_sigma_m
        q.camera_z = floor_z + float(h)
        q.camera_z_sigma = float(sig if sig is not None else relocalize.DEFAULT_HEIGHT_SIGMA_M)
        q.camera_z_sigma_given = fr.height_sigma_m is not None
        q.height_scale = height_scale
    return q, measures


def locate(derived: Derived, dv: DerivedVersion, frames: list[LocateFrame]
           ) -> list[dict[str, Any]]:
    """One ``LocateResult`` per frame (api.md §6): ``plain`` and ``blur`` from the image checks,
    ``few_features`` below ``relocalize.MIN_INLIERS`` keypoints (fewer than a pose needs
    inliers), else the pose, ``prior_conflict``, or ``no_overlap`` with its ``nearest_view``.
    Each answer's sigmas and prior residual go to the service log (``locate_summary``)."""
    with log_context(f"locate {dv.name} v{dv.version}"):
        out = _locate(derived, dv, frames)
        for fr, res in zip(frames, out, strict=True):
            log.info("locate summary %s", json.dumps(locate_summary(fr, res),
                                                     separators=(",", ":")))
    return out


def locate_summary(fr: LocateFrame, res: dict[str, Any]) -> dict[str, Any]:
    """A locate answer's line in the service log: the frame's name, status and reason, its
    sigmas, and its residual against the prior sent (m, deg; null without a prior or a pose), so
    a client measures the located sigmas' containment against its own truth; whether it sent a
    depth part and its ``depth_check`` (pose, refused) when present, and its rivals: how many,
    and how many lie outside the prior's conflict bound (oms/2.18: log only)."""
    p = fr.prior
    dm, dd = prior_residual(fr, res["T_map_cam"])
    rivals = res.get("rivals") or []
    out = {"name": fr.name, "status": res["status"], "reason": res["reason"],
           "sigma_pos_m": res["sigma_pos_m"], "sigma_rot_deg": res["sigma_rot_deg"],
           "prior": None if p is None else p.get("trust"),
           "prior_residual_m": dm, "prior_residual_deg": dd,
           "depth": fr.depth is not None, "rivals": len(rivals),
           "rivals_outside_prior": sum(bool(r.get("outside_prior")) for r in rivals)}
    if "depth_check" in res:
        out["depth_check"] = dict(res["depth_check"])
    return out


def prior_residual(fr: LocateFrame, T: Any, placed: Any = None
                   ) -> tuple[float | None, float | None]:
    """A located pose ``T`` against the frame's prior as sent (m, deg; api.md §6
    ``prior_residual_*``, oms/2.13), or against ``placed``, the prior as placed (oms/2.18);
    nulls without a prior or a pose."""
    p = fr.prior
    if p is None or "T_map_cam" not in p or T is None:
        return None, None
    A = np.asarray(T, np.float64)
    B = np.asarray(p["T_map_cam"] if placed is None else placed, np.float64)
    c = (float(np.trace(A[:3, :3].T @ B[:3, :3])) - 1.0) / 2.0
    return (round(float(np.linalg.norm(A[:3, 3] - B[:3, 3])), 4),
            round(math.degrees(math.acos(max(-1.0, min(1.0, c)))), 3))


_PLACERS: dict[tuple[str, int], AnchoredMap | None] = {}
_PLACERS_LOCK = threading.Lock()


def placer(derived: Derived, dv: DerivedVersion) -> AnchoredMap | None:
    """What places a locate frame's prior in a version (api.md §6, oms/2.18): its mapper
    map's drift estimate and prior scale (``AnchoredMap.priors_only``), read once per version;
    None for a version without an anchored mapper map (priors used as sent)."""
    key = (str(derived.store.dir(dv.name)), dv.version)
    with _PLACERS_LOCK:
        if key not in _PLACERS:
            try:
                path = derived.store.mapper_for(dv.name, dv.version)
            except ApiError:
                path = None
            _PLACERS[key] = None if path is None else AnchoredMap.priors_only(path)
            while len(_PLACERS) > PLACERS_KEPT:
                del _PLACERS[next(iter(_PLACERS))]
        return _PLACERS[key]


def _locate(derived: Derived, dv: DerivedVersion, frames: list[LocateFrame]
            ) -> list[dict[str, Any]]:
    """``locate``'s answers."""
    index = derived.index(dv)
    place = placer(derived, dv)
    out = []
    for fr in frames:
        # with a camera-height scale, the camera height sent is the map's expected one there
        q, measures = _query(fr, dv.floor_z, dv.record["scale_source"] == "camera_height",
                             place)
        res: dict[str, Any] = {"name": fr.name, "status": "rejected", "reason": None,
                               "T_map_cam": None, "sigma_pos_m": None, "sigma_rot_deg": None,
                               "inlier_ratio": None, "ambiguity": None, "rivals": [],
                               "consistent_with_prior": None, "height_consistent": None,
                               "prior_residual_m": None, "prior_residual_deg": None,
                               "inlier_floor_share": None, "nearest_view": None}
        if fr.depth is not None:  # oms/2.17: present only for a frame that sent depth
            res["depth_check"] = {"pose": None, "refused": 0}
        reason = checks.reason(measures, None)
        if reason not in ("plain", "blur"):  # locate's few_features is its own keypoint count
            reason = "few_features" if len(q.uv) < relocalize.MIN_INLIERS else None
        if reason is not None:
            res["reason"] = reason
            out.append(res)
            continue
        o = relocalize.locate(q, index)
        if fr.depth is not None:
            res["depth_check"] = {"pose": o.depth_pose if o.located else None,
                                  "refused": o.depth_refused}
        if o.located:
            assert o.T is not None and o.sigma_pos_m is not None
            # api.md §6 "Camera-height scale": the height disagreement joins the position sigma
            res.update({"status": "located", "T_map_cam": np.round(o.T, 6).tolist(),
                        "sigma_pos_m": round(relocalize.height_sigma(q, o.T, o.sigma_pos_m), 4),
                        "height_consistent": relocalize.height_consistent(
                            q, o.T, o.sigma_pos_m, o.height_sigma_m),
                        "sigma_rot_deg": o.sigma_rot_deg,
                        "inlier_ratio": o.inlier_ratio, "ambiguity": o.ambiguity,
                        "rivals": o.rivals, "consistent_with_prior": o.consistent_with_prior,
                        "inlier_floor_share": o.floor_share})
            res["prior_residual_m"], res["prior_residual_deg"] = prior_residual(
                fr, res["T_map_cam"])
            if q.prior is not None:  # oms/2.18: against the prior as placed
                res["prior_residual_placed_m"], res["prior_residual_placed_deg"] = \
                    prior_residual(fr, res["T_map_cam"], q.prior)
        elif o.reason is not None:  # prior_conflict, depth_inconsistent
            res["reason"] = o.reason
        else:  # enough keypoints, no pose: no overlap with the map
            res["reason"] = "no_overlap"
            if o.nearest is not None:
                kf, turn = relocalize.nearest_view(q, index, o.nearest)
                # with that confirmed keyframe's committed sigmas (oms/2.20, api.md §6)
                res["nearest_view"] = {"name": kf.name, "T_map_cam": np.round(kf.T, 6).tolist(),
                                       "turn_deg": turn,
                                       "sigma_pos_m": round(kf.sigma_pos_m, 4),
                                       "sigma_rot_deg": round(kf.sigma_rot_deg, 3)}
        out.append(res)
    return out


def record_pose(store: Store, name: str, version: int, located: dict[str, Any],
                scale_source: str, scale_sigma_rel: float) -> None:
    """The map's recorded pose (api.md §6): the located frame, the version it was located in
    and that version's scale."""
    atomic_write_json(store.dir(name) / "pose.json", {
        "map_version": version, "name": located["name"], "recorded_at": utc(time.time()),
        "T_map_cam": located["T_map_cam"], "sigma_pos_m": located["sigma_pos_m"],
        "sigma_rot_deg": located["sigma_rot_deg"], "scale_source": scale_source,
        "scale_sigma_rel": scale_sigma_rel})


def recorded_pose(store: Store, name: str) -> dict[str, Any]:
    """The recorded pose; ``no_pose`` without one. A pose recorded before its scale was stored
    takes the scale of the version it was located in."""
    try:
        out: dict[str, Any] = json.loads((store.dir(name) / "pose.json").read_text())
    except (OSError, ValueError) as exc:
        raise ApiError("no_pose", f"map {name!r} has no recorded pose: locate a frame with "
                       "record: true first", {"map": name}) from exc
    if "scale_source" not in out:
        v = store.version(name, int(out["map_version"]))
        out["scale_source"], out["scale_sigma_rel"] = v["scale_source"], v["scale_sigma_rel"]
    return read_scale(out)
