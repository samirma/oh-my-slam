"""Frame analysis (O7): ``POST /api/frames/analyse`` (api.md §7) [``AnalyseRequest`` →
``Analysis``]. It analyses one frame and changes nothing: no map, camera or job.

* **The frame** is taken as an update takes one: rectified to its camera's canonical pinhole
  (``cameras``), its ignored pixels (the camera's mask and its own, and what the camera's image
  does not reach of that pinhole) shown to the models as they are and giving nothing anywhere. Its
  depth is its depth image (read with the camera's ``depth_scale_m``) when it holds a value,
  else the monocular model's (``Backend.infer``). The depth output is in millimetres
  (``DEPTH_OUTPUT_UNIT_M``), whatever the camera's scale.
* **The frame of the outputs** is the level camera frame (``mapping.analysis.gravity_pose``): the
  camera at the origin, z up along the gravity the image shows, refined by the floor plane of the
  frame's depth, x the camera's heading.
* **Scale** (``scale_source``, ``scale_sigma_rel``): ``depth`` with a depth image; else
  ``camera_height`` when the camera gives its height and its own floor plane is measurable
  (``height_factor``); else ``monocular``.
* **The floor** of the outputs: the frame's own floor plane (``mapping.analysis.own_floor_z``),
  else the camera's height below it, else unknown: no object is grounded and every beam of the
  range scan is ``unseen``.
* **Scale check**: the floor plane of the raw depth, its tilt from the gravity of the image alone.
* **Depth sigma** (``depth_sigma``): hypot(the scale's sigma, the depth's own relative noise:
  ``MONO_DEPTH_REL`` / ``SENSOR_DEPTH_REL``).
* **Prompts**: the default vocabulary, the map's (``map`` given) and the request's ``labels``;
  ``labels`` alone with ``labels_only``. A detection's label takes the client's form
  (``client_form``) and ``matches`` names the best object of each client label.
* **Inference** is asked as interactive (``Backend.interactive``): served before a job's fusion
  requests (inference.md, single worker): the monocular depth with the gravity of every frame,
  and the detections when objects are asked."""

from __future__ import annotations

import math
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core import rle
from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M, floor_band_m
from oh_my_slam.core.images import on_grid, save_jpeg
from oh_my_slam.core.log import get_logger
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import analysis
from oh_my_slam.mapping.anchored import (
    DEFAULT_HEIGHT_SIGMA_M,
    DEPTH_SIGMA_REL,
    MIN_SCALE_SIGMA_REL,
    MONOCULAR_SIGMA_REL,
    floor_band,
    own_floor_plane,
)
from oh_my_slam.mapping.anchored_objects import (
    MONO_DEPTH_REL,
    SENSOR_DEPTH_REL,
    View,
    regrid,
    unignored,
)
from oh_my_slam.reconstruction.api import level_up
from oh_my_slam.segmentation.api import (
    Detection,
    color_for_id,
    normalize_label,
    prompt_of,
    request_floor,
)
from oh_my_slam.segmentation.detect import order
from oh_my_slam.service.backend import Backend, Mono
from oh_my_slam.service.cameras import (
    Camera,
    decode_mask,
    decode_png16,
    decode_rgb,
    mapper_depth,
)
from oh_my_slam.service.errors import invalid
from oh_my_slam.service.nav import DEFAULT_Z_BAND, binary
from oh_my_slam.service.prior_first import detection_grid
from oh_my_slam.service.store import State, Store
from oh_my_slam.service.update import JPEG_QUALITY

log = get_logger("oh_my_slam.service.analyse")

DEFAULT_BEARING_STEP_DEG = 1.0
DEFAULT_VOXEL_M = 0.02
DEFAULT_MIN_SCORE = 0.5
MAX_DEPTH_UNITS = 65535
DEPTH_OUTPUT_UNIT_M = 0.001  # the depth output's unit, whatever the camera's depth_scale_m
SIGMA_OUTPUT_UNIT = 0.001  # depth_sigma's unit: sigma(ln z) = value x this

Array = NDArray[np.float64]


@dataclass
class Work:
    """A valid ``AnalyseRequest`` with its parts decoded."""

    camera: Camera
    image: bytes
    rgb: NDArray[np.uint8]
    depth: NDArray[np.uint16] | None
    mask: NDArray[np.bool_] | None  # ignored pixels of the image: the camera's and the frame's
    outputs: frozenset[str]
    labels: list[str] | None  # the client's labels, trimmed, in request order
    labels_only: bool
    z_band: tuple[float, float]
    step_deg: float
    voxel_m: float
    min_score: float
    map_labels: tuple[str, ...]  # the vocabulary of the map the request names

    @property
    def wants_objects(self) -> bool:
        """``masks`` and ``labels`` imply ``objects`` (api.md §7)."""
        return bool(self.outputs & {"objects", "masks"}) or self.labels is not None


def work(state: State | None, req: dict[str, Any], parts: dict[str, bytes]) -> Work:
    """The work of a valid ``AnalyseRequest``; ``invalid_request`` otherwise. ``state``: that of
    the map it names."""
    from oh_my_slam.service.app import FileParts

    part = FileParts(parts)

    def sized(field: str, got: NDArray[Any], cam: Camera) -> None:
        if got.shape[:2] != (cam.height, cam.width):
            raise invalid(field, f"{field} is {got.shape[1]}x{got.shape[0]}; the camera is "
                          f"{cam.width}x{cam.height}")

    mask = None
    if "camera" in req:
        body = req["camera"]
        if "ignore_mask" in body:
            mask = decode_mask(part("camera.ignore_mask", body["ignore_mask"]),
                               "camera.ignore_mask")
    else:
        assert state is not None  # the schema: a ``camera_id`` comes with its map
        cid, known = req["camera_id"], state.cameras
        if cid not in known:
            raise invalid("camera_id", f"camera_id {cid!r} is not a camera of map {state.map!r}: "
                          "send the camera inline, or one of " + ", ".join(sorted(known)))
        body = known[cid]
        stored = state.mask(cid)
        if stored is not None:
            mask = decode_mask(stored, "camera.ignore_mask")
    cam = Camera.from_json(body)
    if mask is not None:
        sized("camera.ignore_mask", mask, cam)
    image = part("image", req["image"])
    rgb = decode_rgb(image, "image")
    sized("image", rgb, cam)
    depth = None
    if "depth" in req:
        depth = decode_png16(part("depth", req["depth"]), "depth")
        sized("depth", depth, cam)
    if "ignore_mask" in req:
        own = decode_mask(part("ignore_mask", req["ignore_mask"]), "ignore_mask")
        sized("ignore_mask", own, cam)
        mask = own if mask is None else (mask | own)
    labels = [str(lab).strip() for lab in req["labels"]] if "labels" in req else None
    only = bool(req.get("labels_only", False))
    if only and not labels:
        raise invalid("labels_only", "labels_only prompts with labels alone: send labels with "
                      "it, or leave it out")
    lo, hi = (float(v) for v in req.get("z_band_m", DEFAULT_Z_BAND))
    if not hi > lo:
        raise invalid("z_band_m", f"z_band_m [{lo}, {hi}]: its top must be above its bottom")
    step = float(req.get("bearing_step_deg", DEFAULT_BEARING_STEP_DEG))  # >= 0.1: the schema
    part.unreferenced()  # last (api.md §1)
    return Work(cam, image, rgb, depth, mask, frozenset(req["outputs"]), labels, only,
                (lo, hi), step, float(req.get("voxel_m", DEFAULT_VOXEL_M)),
                float(req.get("min_score", DEFAULT_MIN_SCORE)),
                () if state is None else tuple(state.record["labels"]))


def client_form(label: str, client: list[str]) -> str:
    """A detection's label in the client's form (api.md §7): the first client label equal
    (map.md §5, ``normalize_label``) to it or to the prompt it was detected as (a default
    label's own wording for the detector, ``prompt_of``); else the label."""
    keys = {normalize_label(label), normalize_label(prompt_of(label))}
    return next((c for c in client if normalize_label(c) in keys), label)


def matches(labels: list[str], objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``matches`` (api.md §7): per client label, in request order, the returned object whose
    label equals it with the highest score (ties: the lower id), or nulls."""
    out = []
    for lab in labels:
        key = normalize_label(lab)
        best = min((o for o in objects if normalize_label(o["label"]) == key),
                   key=lambda o: (-o["score"], o["id"]), default=None)
        out.append({"label": lab, "object_id": None if best is None else best["id"],
                    "score": None if best is None else best["score"]})
    return out


def color_of(object_id: int) -> tuple[int, int, int]:
    """An analysis object's display colour, a pure function of its id: that of its rank among the
    answer's ids (``segmentation.api.color_for_id``; ``LOCAL_ID_START`` takes id 1's: the palette
    is built id by id, so the millionth colour is never asked)."""
    return color_for_id(object_id - analysis.LOCAL_ID_START + 1)


def _round(v: Any, nd: int = 4) -> list[float]:
    return [round(float(x), nd) for x in v]


def _scale_check(raw: NDArray[np.float32], K: Intrinsics, T: Array, T_image: Array, height: float,
                 kind: str, sigma_m: float | None) -> dict[str, Any]:
    """The ``scale_check`` of a frame's raw depth (api.md §7) for the sent camera ``height``: its
    floor plane at the level pose ``T``, the one the scale is taken on, and that plane's tilt from
    the up axis of ``T_image``, the level pose of the gravity of the image alone."""
    R, R_image = T[:3, :3], T_image[:3, :3]
    plane = own_floor_plane(raw, K, R, height, floor_band(kind, height, sigma_m))
    if plane is not None:
        plane = plane[0], R_image @ R.T @ plane[1]
    return analysis.checked(plane, raw, K, R_image, height,
                            "sensor" if kind == "sensor" else "monocular")


class Analyser:
    """Frame analysis on a backend's models (the tests' double: ``Backend``)."""

    def __init__(self, store: Store, backend: Backend) -> None:
        self.store = store
        self.backend = backend

    def run(self, w: Work) -> dict[str, Any]:
        """The ``Analysis`` body (without ``schema``) of ``w``."""
        cam = w.camera
        K = cam.canonical()
        ignore = cam.beyond()
        if w.mask is not None and w.mask.any():
            own = cam.rectify(w.mask.astype(np.uint8), nearest=True) > 0
            ignore = own if ignore is None else (ignore | own)
        sensor = None
        if w.depth is not None:
            sensor = mapper_depth(w.depth, cam, w.mask)
            if ignore is not None:
                sensor[ignore] = 0.0
            if not np.count_nonzero(sensor > 0):
                sensor = None  # a depth image without a value is none
        mono, dets, rgb = self._infer(w, K, ignore)
        assert mono.up_cam is not None and mono.image_up_cam is not None  # asked for
        if sensor is not None:
            raw, K_grid, kind, rel = sensor, K, "sensor", SENSOR_DEPTH_REL
            up = level_up(raw, K, mono.image_up_cam)
        else:
            raw, K_grid, kind, rel = mono.depth, mono.K_grid, "mono", MONO_DEPTH_REL
            up = mono.up_cam
            m = on_grid(ignore, raw.shape)
            if m is not None:
                raw = np.where(m, 0.0, raw).astype(np.float32)
        T = analysis.gravity_pose(up)
        # the camera's height above the floor, when it gives one that is a height
        height = cam.height_above_floor_m if (cam.height_above_floor_m or 0.0) > 0 else None
        scale_check = None if height is None else _scale_check(
            raw, K_grid, T, analysis.gravity_pose(mono.image_up_cam), height, kind,
            cam.height_sigma_m)
        factor, source, sigma = 1.0, "depth", DEPTH_SIGMA_REL
        if sensor is None:
            f = analysis.height_factor(raw, K_grid, T[:3, :3], height, cam.height_sigma_m)
            if f is None or height is None:
                source, sigma = "monocular", MONOCULAR_SIGMA_REL
            else:
                factor, source, sigma = f, "camera_height", max(
                    (cam.height_sigma_m or DEFAULT_HEIGHT_SIGMA_M) / height, MIN_SCALE_SIGMA_REL)
        depth = (raw * factor).astype(np.float32)
        # the plane the scale was taken on (``height_factor``, ``scale_check``): one band
        floor = analysis.own_floor_z(depth, K_grid, T, height, kind, cam.height_sigma_m)
        if floor is None and height is not None:
            floor = -height
        shape = (depth.shape[0], depth.shape[1])
        grid_ignore = on_grid(ignore, shape)
        if rgb.shape[:2] != shape:
            rgb = np.asarray(cv2.resize(rgb, (shape[1], shape[0]),
                                        interpolation=cv2.INTER_AREA), np.uint8)
        # the detections in their own order (score first), whatever the backend's: the local
        # ids follow it
        view = View("frame", T, 0.0, K_grid, depth, rgb,
                    unignored(regrid(order(dets), shape), grid_ignore), grid_ignore, rel)
        seen = analysis.objects(view, floor, FLOOR_SIGMA_DEFAULT_M, w.min_score, []) \
            if w.wants_objects else []
        out: dict[str, Any] = {"T_level_cam": T.tolist(), "scale_source": source,
                               "scale_sigma_rel": round(sigma, 5)}
        if scale_check is not None:
            out["scale_check"] = scale_check
        if w.wants_objects:
            out["objects"] = self._objects(w, seen, T)
            returned = {o["id"] for o in out["objects"]}
            seen = [s for s in seen if s.id in returned]  # the points name returned objects only
        if w.outputs & {"points", "range_scan"}:
            pts = analysis.frame_points(view, seen)
            if "points" in w.outputs:
                thin = analysis.thinned(pts, w.voxel_m)
                out["points"] = {"xyz": binary(thin.xyz.astype(np.float32)),
                                 "object_id": binary(thin.object_id.astype(np.uint32)),
                                 "rgb": binary(thin.rgb.astype(np.uint8))}
            if "range_scan" in w.outputs:
                # without a floor no point is an obstacle or floor: every beam is unseen
                held = pts.supported & (floor is not None)
                out["range_scan"] = analysis.range_scan(
                    pts.xyz, T[:3, 3], floor or 0.0, floor_band_m(FLOOR_SIGMA_DEFAULT_M),
                    w.z_band, w.step_deg, held)
        if w.outputs & {"depth", "depth_sigma"}:
            metres = np.nan_to_num(self._on_image(w, depth), nan=0.0, posinf=0.0, neginf=0.0)
            units = np.clip(np.rint(metres / DEPTH_OUTPUT_UNIT_M), 0, MAX_DEPTH_UNITS)
            if "depth" in w.outputs:
                out["depth"] = binary(units.astype(np.uint16))
            if "depth_sigma" in w.outputs:
                # api.md §7 "Depth sigma": the scale's sigma with the depth's own per pixel
                noise = round(math.hypot(sigma, rel) / SIGMA_OUTPUT_UNIT)
                out["depth_sigma"] = binary(np.where(units > 0, noise, 0).astype(np.uint16))
        if w.labels is not None:
            out["matches"] = matches(w.labels, out["objects"])
        log.info("analysed a frame: scale %s x%.3f, %d objects", source, factor, len(seen))
        return out

    def _infer(self, w: Work, K: Intrinsics, ignore: NDArray[np.bool_] | None
               ) -> tuple[Mono, list[Detection], NDArray[np.uint8]]:
        """The frame's monocular depth with its gravity, its detections (none unless objects are
        asked) and its image on the canonical pinhole, the two requests sent together as
        interactive ones."""
        cam = w.camera
        # the models get the image unaltered on its ignored pixels, which their outputs drop
        # afterwards (map.md §2 "Ignored pixels": a filled region reads as a near surface)
        plain = cam.is_canonical
        rgb = cam.rectify(w.rgb)
        backend = self.backend.interactive()
        backend.require_inference()
        shown = [*(() if w.labels_only else w.map_labels), *(w.labels or [])]
        workdir = self.store.work / f"analyse-{uuid.uuid4().hex}"
        workdir.mkdir(parents=True)
        try:
            path = workdir / "frame.jpg"
            if plain and w.image[:3] == b"\xff\xd8\xff":
                path.write_bytes(w.image)  # as sent: an update's detections of the same frame
            else:
                save_jpeg(rgb, path, quality=JPEG_QUALITY)
            with ThreadPoolExecutor(2) as pool:
                mono = pool.submit(backend.infer, path, K, True, ignore)
                # asked on an update's detection grid, down to the floor that keeps the objects
                # independent of min_score (``segmentation.detect.request_floor``)
                found = pool.submit(backend.detect, path, detection_grid(K), shown,
                                    request_floor(w.min_score), not w.labels_only
                                    ) if w.wants_objects else None
                return mono.result(), [] if found is None else found.result(), rgb
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    @staticmethod
    def _on_image(w: Work, grid: NDArray[Any]) -> NDArray[Any]:
        """A grid of the frame's canonical pinhole on the pixels of the image as sent (nearest),
        0 on its ignored pixels."""
        cam = w.camera
        if grid.shape[:2] != (cam.height, cam.width):
            grid = cv2.resize(grid, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
        out = cam.unrectify(grid)
        return out if w.mask is None else np.where(w.mask, 0, out)

    def _objects(self, w: Work, seen: list[analysis.Seen], T: Array) -> list[dict[str, Any]]:
        """The ``AnalysisObject`` of each object that has pixels in the image as sent."""
        out = []
        for s in seen:
            mask = self._on_image(w, s.mask.astype(np.uint8)) > 0
            rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
            if not len(rows):
                continue  # all of it beyond what the image shows
            label = s.label if w.labels is None else client_form(s.label, w.labels)
            o: dict[str, Any] = {
                "id": s.id, "label": label, "detected_as": [label],
                "score": round(min(max(s.score, 0.0), 1.0), 4),
                "centre_m": _round(s.box.centre), "size_m": _round(s.box.size),
                "yaw_deg": s.box.yaw_deg, "sigma_centre_m": round(s.sigma_centre_m, 4),
                "extent_seen": s.extent_seen, "mean_rgb": s.mean_rgb,
                "color": list(color_of(s.id)),
                "bbox_px": [float(cols[0]), float(rows[0]), float(cols[-1] + 1),
                            float(rows[-1] + 1)],
                "centre_cam_m": _round((s.box.centre - T[:3, 3]) @ T[:3, :3])}
            if "masks" in w.outputs:
                o["mask"] = rle.encode(mask)
            out.append(o)
        return out
