"""The Starlette application of ``server.sh`` (api.md): routes from ``routes.ENDPOINTS``, request
bodies validated against ``api.schema.json``, typed error bodies, and a ``Server-Timing`` header
on every response."""

from __future__ import annotations

import contextlib
import hashlib
import math
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from email.parser import BytesHeaderParser
from typing import Any, Protocol

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from oh_my_slam.core.log import get_logger
from oh_my_slam.mapping import body as bl
from oh_my_slam.service import analyse, console, nav, openapi, prior_level, schema
from oh_my_slam.service import birdseye as birdseye_read
from oh_my_slam.service import objects as objects_read
from oh_my_slam.service.backend import stored_image
from oh_my_slam.service.cameras import decode_mask, decode_png16, decode_rgb, same_camera
from oh_my_slam.service.derived import Derived, DerivedVersion
from oh_my_slam.service.errors import ApiError, invalid
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.prior_first import camera_only, classes
from oh_my_slam.service.routes import ENDPOINTS
from oh_my_slam.service.schema import SCHEMA_VERSION
from oh_my_slam.service.store import NAME, Store, check_name
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import FrameWork, UpdateWork

log = get_logger("oh_my_slam.service.app")

# the groups this service implements (high_level_spec.md §12)
CAPABILITIES = ["O1", "O2", "O3-jobs", "O4", "O5", "O6", "O7", "O8", "O9", "O10", "O11"]
JOB_LIST_LIMIT = (50, 500)  # the job list's default and largest limit (api.md §10)
UPLOAD_CAP_BYTES = 512 * 1024 * 1024  # one request's body
FREE_DISK_FACTOR = 3  # an upload needs this many times its size free on the data disk
ROTATION_TOLERANCE = 1e-3


class InferenceState(Protocol):
    def state(self) -> dict[str, Any]: ...


@dataclass
class Service:
    store: Store
    jobs: Jobs
    inference: InferenceState
    # ``inference_unavailable`` unless the inference server is ready (``inference.inference_ready``)
    require_inference: Callable[[], None]
    timings: Timings = field(default_factory=Timings)
    version: str = "unknown"
    upload_cap: int = UPLOAD_CAP_BYTES
    stopping: bool = False
    started_at: float = field(default_factory=time.time)
    # the dry run of an update request (``Updater.dry_run``), None: not served
    dry_run: Callable[[Any], dict[str, Any]] | None = None
    derived: Derived | None = None  # the grid, points and locate inputs of each version
    ids: nav.Ids | None = None
    # frame analysis on the backend's models (``analyse.Analyser``), None: not served
    analyser: analyse.Analyser | None = None


def body(data: dict[str, Any], status: int = 200, headers: dict[str, str] | None = None
         ) -> JSONResponse:
    return JSONResponse({"schema": SCHEMA_VERSION, **data}, status_code=status, headers=headers)


def error_response(exc: ApiError) -> JSONResponse:
    return JSONResponse({"schema": SCHEMA_VERSION, "error": exc.body()}, status_code=exc.status)


# -- Server-Timing -------------------------------------------------------------------------------


class ServerTiming:
    """Adds ``Server-Timing`` to every response: the stages a handler recorded in
    ``scope["oms_timings"]`` (name -> seconds) and the total."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":  # lifespan
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        stages: dict[str, float] = {}
        scope["oms_timings"] = stages

        async def timed(message: Message) -> None:
            if message["type"] == "http.response.start":
                parts = [f"{k};dur={v * 1000:.1f}" for k, v in stages.items()]
                parts.append(f"total;dur={(time.perf_counter() - t0) * 1000:.1f}")
                message.setdefault("headers", []).append(
                    (b"server-timing", ", ".join(parts).encode()))
            await send(message)

        await self.app(scope, receive, timed)


def _stage(request: Request, name: str, t0: float) -> None:
    request.scope.setdefault("oms_timings", {})[name] = time.perf_counter() - t0


# -- request bodies ------------------------------------------------------------------------------


async def read_body(request: Request, cap: int) -> bytes:
    """The body, ``payload_too_large`` beyond ``cap`` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > cap:
        raise ApiError("payload_too_large", f"the request is {int(declared)} bytes; the cap is "
                       f"{cap} bytes — send fewer frames per update", {"cap_bytes": cap})
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > cap:
            raise ApiError("payload_too_large", f"the request exceeds the cap of {cap} bytes — "
                           "send fewer frames per update", {"cap_bytes": cap})
        chunks.append(chunk)
    return b"".join(chunks)


def parse_multipart(content_type: str, data: bytes) -> dict[str, bytes]:
    """The parts of a ``multipart/form-data`` body by name."""
    header = BytesHeaderParser().parsebytes(b"Content-Type: " + content_type.encode("latin-1")
                                            + b"\r\n\r\n")
    boundary = header.get_param("boundary")
    if header.get_content_type() != "multipart/form-data" or not isinstance(boundary, str):
        raise invalid("body", "the body must be multipart/form-data with a boundary: a part "
                      "named 'request' (the JSON body) and one part per file")
    delim = b"\r\n--" + boundary.encode("latin-1")
    sections = (b"\r\n" + data).split(delim)
    if len(sections) < 2 or not sections[-1].startswith(b"--"):
        raise invalid("body", "malformed multipart body (no closing boundary)")
    parts: dict[str, bytes] = {}
    for sec in sections[1:-1]:
        head, sep, payload = sec.partition(b"\r\n\r\n")
        if not sep:
            raise invalid("body", "malformed multipart part (no header end)")
        h = BytesHeaderParser().parsebytes(head.lstrip(b"\r\n") + b"\r\n\r\n")
        name = h.get_param("name", header="content-disposition")
        if not isinstance(name, str) or not name:
            raise invalid("body", "a multipart part has no name")
        if name in parts:
            raise invalid(name, f"the part {name!r} is sent twice")
        parts[name] = payload
    return parts


class FileParts:
    """The file parts of a multipart request (api.md §1), looked up by the JSON's ``PartName``
    fields (``image``, ``depth``, ``ignore_mask``); ``unreferenced`` then refuses a part none of
    them named."""

    def __init__(self, parts: dict[str, bytes]) -> None:
        self.parts = parts
        self.used: set[str] = set()

    def __call__(self, field: str, part_name: str) -> bytes:
        """The part ``part_name`` that the field ``field`` names; ``invalid_request`` on
        ``field`` without one."""
        if part_name not in self.parts:
            raise invalid(field, f"{field}: no multipart part named {part_name!r}")
        self.used.add(part_name)
        return self.parts[part_name]

    def unreferenced(self) -> None:
        """``invalid_request`` on the first part (multipart order) other than ``request`` that
        no file field of the request named, once the request and its parts were checked."""
        for name in self.parts:
            if name != "request" and name not in self.used:
                raise invalid(name, f"the multipart part {name!r} is named by no image, depth or "
                              "ignore_mask field of the request: name it there, or do not send "
                              "it")


def suspect_version(f: dict[str, Any]) -> dict[str, Any]:
    """A frames read entry's ``depth_suspect_version`` (oms/2.16, map.md §4): the version that
    marked the keyframe suspect, when one did."""
    got = f.get("depth_suspect")
    return {} if not got else {"depth_suspect_version": int(got["version"])}


def whole(raw: str) -> int | None:
    """A query value as a whole number: 1 to 18 ASCII digits, else None (``str.isdigit``
    alone takes digits ``int`` refuses, such as a superscript)."""
    return int(raw) if raw.isascii() and raw.isdigit() and len(raw) <= 18 else None


def _rotation_ok(T: list[list[float]]) -> bool:
    M = np.asarray(T, np.float64)
    R = M[:3, :3]
    return (bool(np.allclose(M[3], [0, 0, 0, 1], atol=ROTATION_TOLERANCE))
            and bool(np.allclose(R.T @ R, np.eye(3), atol=ROTATION_TOLERANCE))
            and float(np.linalg.det(R)) > 0 and bool(np.isfinite(M).all()))


def _usable(image: bytes, cam: dict[str, Any]) -> bool:
    """Whether a frame's image decodes as RGB at its camera's size."""
    try:
        rgb = decode_rgb(image, "image")
    except ApiError:
        return False
    return bool(rgb.shape[:2] == (cam["height"], cam["width"]))


def _stored_frames(store: Store, name: str) -> dict[str, str]:
    """The frames the map's latest version stores, name to camera id."""
    latest = store.latest(name)
    if latest is None:
        return {}
    return {str(r["name"]): str(r.get("camera_id", "")) for r in
            store.version(name, latest)["frames"]}


def check_bodies(req: dict[str, Any], cameras: dict[str, dict[str, Any]],
                 stored: dict[str, str], pending: dict[str, Any]) -> dict[int, bl.Body]:
    """The request's frames' body records (oms/2.15, api.md §4 "Body links"), each resolved
    with its camera's ``body_mount``; ``invalid_request`` naming the field when a mount is
    missing or not rigid, a motion is not rigid, its ``from`` names the frame itself, a frame
    of another camera, a request frame without ``body`` or no known frame (the request, the
    map's latest version, a queued or running job: ``pending``, name to its ``FrameWork``), the
    request's links form a cycle, or a ``none`` motion moved or is not standing at both ends."""
    frames = req["frames"]
    first: dict[str, int] = {}
    for i, f in enumerate(frames):
        first.setdefault(f["name"], i)
    out: dict[int, bl.Body] = {}
    for i, f in enumerate(frames):
        b = f.get("body")
        if b is None:
            continue
        field = f"frames[{i}].body"
        cam_mount = cameras[f["camera_id"]].get("body_mount")
        if b.get("mount") is None and cam_mount is None:
            raise invalid(f"{field}.mount", f"{field} needs a mount: camera "
                          f"{f['camera_id']!r} has no body_mount")
        if b.get("mount") is not None and not _rotation_ok(b["mount"]["T_body_cam"]):
            raise invalid(f"{field}.mount.T_body_cam", f"{field}.mount.T_body_cam is not a "
                          "rigid transform (orthonormal rotation, last row 0 0 0 1)")
        m = b.get("motion")
        if m is not None:
            _check_motion(f, b, m, field, frames, first, stored, pending)
        out[i] = bl.body_of(f["name"], f["camera_id"], b, cam_mount)
    # the request's links form no cycle
    parent = {f["name"]: f["body"]["motion"]["from"] for f in frames
              if (f.get("body") or {}).get("motion") is not None}
    for i, f in enumerate(frames):
        seen, cur = {f["name"]}, f["name"]
        while cur in parent:
            cur = parent[cur]
            if cur in seen:
                raise invalid(f"frames[{i}].body.motion.from", f"frames[{i}].body.motion.from: "
                              "the request's links form a cycle")
            seen.add(cur)
    return out


def _check_motion(f: dict[str, Any], b: dict[str, Any], m: dict[str, Any], field: str,
                  frames: list[dict[str, Any]], first: dict[str, int], stored: dict[str, str],
                  pending: dict[str, Any]) -> None:
    """One frame's ``body.motion`` (``check_bodies``)."""
    if not _rotation_ok(m["T_from_body"]):
        raise invalid(f"{field}.motion.T_from_body", f"{field}.motion.T_from_body is not a "
                      "rigid transform (orthonormal rotation, last row 0 0 0 1)")
    frm = m["from"]
    at = f"{field}.motion.from"
    if frm == f["name"]:
        raise invalid(at, f"{at} names the frame itself")
    standing: bool | None = None  # a stored frame's: checked when the job runs
    if frm in first:
        g = frames[first[frm]]
        cam, other = g["camera_id"], g.get("body")
        if other is None:
            raise invalid(at, f"{at} {frm!r} is a frame of the request without body")
        standing = bool(other["standing"])
    elif frm in pending:
        # a queued or running job's frame without body is a valid source, as a stored frame
        # without mount (judged when the job runs: ``from_no_mount``); never standing, so a
        # ``none`` motion from it is refused (api.md §4 Body links, Validation)
        cam, pb = pending[frm].camera_id, pending[frm].body
        standing = pb is not None and pb.standing
    elif frm in stored:
        cam = stored[frm]
    else:
        raise invalid(at, f"{at} {frm!r} is neither in the request, nor stored in the map, nor "
                      "a frame of a queued or running job of the map")
    if cam and cam != f["camera_id"]:
        raise invalid(at, f"{at} {frm!r} is a frame of camera {cam!r}, not "
                      f"{f['camera_id']!r}")
    sources = (m["yaw_source"], m["translation_source"])
    if "none" in sources and (
            sources != ("none", "none") or not b["standing"] or standing is False
            or not bl.is_still(np.asarray(m["T_from_body"], np.float64))):
        raise invalid(f"{field}.motion", f"{field}.motion: source none means the body did not "
                      f"move: both sources none, T_from_body the identity within {bl.NONE_MAX_M} "
                      f"m and {bl.NONE_MAX_DEG} deg, both frames standing")


def without_bodies(req: Any) -> Any:
    """The request without its frames' ``body``: validated first, so that an error of another
    field of the frames keeps its precedence over a body's (api.md §4 Body links)."""
    frames = req.get("frames") if isinstance(req, dict) else None
    if not isinstance(frames, list):
        return req
    return {**req, "frames": [{k: v for k, v in f.items() if k != "body"}
                              if isinstance(f, dict) else f for f in frames]}


def update_work(store: Store, name: str, req: dict[str, Any], parts: dict[str, bytes],
                pending: dict[str, dict[str, Any]] | None = None,
                pending_frames: dict[str, Any] | None = None) -> UpdateWork:
    """The job of a valid ``UpdateRequest``, with the cameras (and ignore masks) it adds to the
    map, recorded when the job commits; ``invalid_request`` or ``camera_conflict`` otherwise. A
    frame may name a camera that an earlier job of the map, still queued or running, adds
    (``pending``): the job fails if that one does not commit it."""
    known = store.cameras(name)
    new: dict[str, dict[str, Any]] = {}
    masks: dict[str, tuple[str, bytes]] = {}
    part = FileParts(parts)
    for cid, cam in (req.get("cameras") or {}).items():
        field = f"cameras.{cid}"
        digest = None
        if "ignore_mask" in cam:
            data = part(f"{field}.ignore_mask", cam["ignore_mask"])
            mask = decode_mask(data, f"{field}.ignore_mask")
            if mask.shape != (cam["height"], cam["width"]):
                raise invalid(f"{field}.ignore_mask", f"{field}.ignore_mask is "
                              f"{mask.shape[1]}x{mask.shape[0]}, the camera "
                              f"{cam['width']}x{cam['height']}")
            digest = hashlib.sha256(data).hexdigest()
        if "body_mount" in cam and not _rotation_ok(cam["body_mount"]["T_body_cam"]):
            raise invalid(f"{field}.body_mount.T_body_cam", f"{field}.body_mount.T_body_cam is "
                          "not a rigid transform (orthonormal rotation, last row 0 0 0 1)")
        if cid in known:
            if not same_camera(known[cid], cam) or (
                    digest is not None and digest != store.mask_digest(name, cid)):
                raise ApiError("camera_conflict", f"camera {cid!r} of map {name!r} is already "
                               "defined with other values: omit it, or use a new camera id",
                               {"field": field, "camera_id": cid, "known": known[cid]})
            continue
        if digest is not None:
            masks[cid] = (digest, parts[cam["ignore_mask"]])
        new[cid] = cam
    cameras = {**(pending or {}), **known, **new}
    seen: set[str] = set()
    frames = []
    for i, f in enumerate(req["frames"]):
        field = f"frames[{i}]"
        # a repeated name is the frame's input status, not an error (api.md §3-§4)
        reject = "duplicate" if f["name"] in seen else None
        seen.add(f["name"])
        cam = cameras.get(f["camera_id"])
        if cam is None:
            raise invalid(f"{field}.camera_id", f"{field}.camera_id {f['camera_id']!r} is "
                          "neither in the request's cameras nor known to the map")
        image = part(f"{field}.image", f["image"])
        if reject is None and not _usable(image, cam):
            reject = "unusable_image"  # it does not decode, or is not its camera's size
        depth = None
        if "depth" in f:
            depth = part(f"{field}.depth", f["depth"])
            d = decode_png16(depth, f"{field}.depth")
            if d.shape != (cam["height"], cam["width"]):
                raise invalid(f"{field}.depth", f"{field}.depth is {d.shape[1]}x{d.shape[0]}; "
                              f"camera {f['camera_id']!r} is {cam['width']}x{cam['height']}")
        frame_mask = None
        if "ignore_mask" in f:
            frame_mask = part(f"{field}.ignore_mask", f["ignore_mask"])
            m = decode_mask(frame_mask, f"{field}.ignore_mask")
            if m.shape != (cam["height"], cam["width"]):
                raise invalid(f"{field}.ignore_mask", f"{field}.ignore_mask is "
                              f"{m.shape[1]}x{m.shape[0]}; camera {f['camera_id']!r} is "
                              f"{cam['width']}x{cam['height']}")
        prior = f.get("prior")
        if prior is not None and "T_map_cam" in prior and not _rotation_ok(prior["T_map_cam"]):
            raise invalid(f"{field}.prior.T_map_cam", f"{field}.prior.T_map_cam is not a rigid "
                          "transform (orthonormal rotation, last row 0 0 0 1)")
        frames.append(FrameWork(i, f["name"], f["camera_id"], image, depth, prior,
                                f.get("height_above_floor_m"), f.get("height_sigma_m"), frame_mask,
                                reject))
    # the bodies last (oms/2.15), their schema first: every earlier error keeps its precedence
    schema.validate("UpdateRequest", req)
    bodies = check_bodies(req, cameras, _stored_frames(store, name), pending_frames or {})
    for fw in frames:
        fw.body = bodies.get(fw.index)
    part.unreferenced()  # last: every other error keeps its precedence (api.md §1)
    return UpdateWork(name, frames, req.get("accept_if"), new, masks,
                      [str(lab).strip() for lab in req.get("labels") or []])


# -- the API -------------------------------------------------------------------------------------


class Api:
    def __init__(self, service: Service) -> None:
        self.s = service
        # each map's last grid request with parameters of its own, computed again for every new
        # version once it is published (map.md §6 "Prepared answers"); in memory only
        self.grid_asked: dict[str, nav.GridParams] = {}

    async def health(self, request: Request) -> Response:
        inference = await run_in_threadpool(self.s.inference.state)
        running = self.s.jobs.running
        queued = self.s.jobs.queued()
        now = time.time()
        oldest = None
        if running:
            oldest = now - self.s.jobs.get(running).created
        elif queued:
            oldest = now - queued[0].created
        return body({
            "version": self.s.version, "service": "stopping" if self.s.stopping else "ready",
            "inference": inference, "capabilities": CAPABILITIES,
            "timings": self.s.timings.body(),
            # no lanes: one lane, the service's single job worker (inference.md)
            "lanes": {"worker": {"state": "busy" if running else "idle",
                                 "queued": len(queued),
                                 "oldest_s": None if oldest is None else round(oldest, 3)}}})

    async def openapi(self, request: Request) -> Response:
        return JSONResponse(openapi.build(self.s.version))

    async def get_maps(self, request: Request) -> Response:
        """The map list (O11, api.md §10), from the store's index."""
        out = []
        for e in await run_in_threadpool(self.s.store.map_list):
            job = self.s.jobs.active_for(e["name"])
            out.append({**e, "running_job": None if job is None else job.id,
                        "active_jobs": len(self.s.jobs.active_jobs(e["name"]))})
        return body({"maps": out})

    async def get_jobs(self, request: Request) -> Response:
        """The job list (O11, api.md §10)."""
        q = request.query_params
        name = q.get("map")
        if name is not None and not NAME.fullmatch(name):
            raise invalid("map", f"map {name!r} is not a map name: 1-64 characters of letters, "
                          "digits, '.', '_' and '-', starting with a letter or digit")
        limit = whole(q.get("limit", str(JOB_LIST_LIMIT[0])))
        if limit is None or not 1 <= limit <= JOB_LIST_LIMIT[1]:
            raise invalid("limit", f"limit must be an integer from 1 to {JOB_LIST_LIMIT[1]}")
        jobs, truncated = self.s.jobs.entries(name, limit)
        return body({"jobs": jobs, "truncated": truncated})

    async def get_frame_image(self, request: Request) -> Response:
        """A keyframe's stored image (O11, api.md §10): the stored file's bytes, with an ETag."""
        name, _, v = self._version(request)
        frame = request.query_params.get("frame")
        if not frame:
            raise invalid("frame", "frame (the keyframe's name) is required")
        n = int(v["version"])
        rec = next((f for f in v["frames"] if f["name"] == frame), None)
        if rec is None:
            raise ApiError("frame_not_found", f"version {n} of map {name!r} holds no keyframe "
                           f"named {frame!r} (the map keeps images of keyframes only, not of "
                           "rejected frames)", {"map": name, "version": n, "frame": frame})
        data = await run_in_threadpool(self._frame_image, name, n, rec)
        etag = f'"{hashlib.sha256(data).hexdigest()[:32]}"'
        if etag in request.headers.get("if-none-match", ""):
            return Response(status_code=304, headers={"ETag": etag})
        media = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
        return Response(data, media_type=media, headers={"ETag": etag})

    def _frame_image(self, name: str, n: int, rec: dict[str, Any]) -> bytes:
        """The bytes of a keyframe's stored image; ``version_gone`` when the mapper map of
        version ``n`` no longer holds them."""
        mapper = self.s.store.mapper_for(name, n)  # version_gone when it is no longer kept
        path = None if mapper is None else stored_image(mapper, str(rec["internal"]))
        if path is None:
            raise ApiError("version_gone", f"version {n} of map {name!r} no longer holds its "
                           "stored images", {"map": name, "version": n,
                                             "latest_version": self.s.store.latest(name)})
        return path.read_bytes()

    def _own_name(self, name: str) -> None:
        """``invalid_request`` for a new map whose name differs only in case from a map's or a
        waiting job's: a disk that ignores case would keep both in one folder."""
        names = self.s.jobs.map_names()  # first: a job that commits meanwhile leaves its map
        names |= self.s.store.names()
        if name not in names:
            for other in sorted(names):
                if other.lower() == name.lower():
                    raise invalid("name", f"map name {name!r} differs only in case from the map "
                                  f"{other!r}: use that name, or another one")

    async def post_update(self, request: Request) -> Response:
        name = check_name(request.path_params["name"])
        flag = request.query_params.get("dry_run", "0")
        if flag not in ("0", "1"):
            raise invalid("dry_run", f"dry_run must be 0 or 1, got {flag!r}")
        dry = flag == "1"
        self._own_name(name)
        await run_in_threadpool(self.s.require_inference)
        if dry and self.s.dry_run is None:
            raise invalid("dry_run", "dry runs (?dry_run=1) are not served by this service")
        t0 = time.perf_counter()
        data = await read_body(request, self.s.upload_cap)
        free = shutil.disk_usage(self.s.store.root).free
        if free < FREE_DISK_FACTOR * len(data):
            raise ApiError("payload_too_large", f"only {free} bytes are free on the data disk "
                           "for this upload — free disk space or send fewer frames",
                           {"free_bytes": free})
        parts = parse_multipart(request.headers.get("content-type", ""), data)
        _stage(request, "upload", t0)
        t0 = time.perf_counter()
        if "request" not in parts:
            raise invalid("request", "no multipart part named 'request' (the JSON body)")
        try:  # the frames' bodies are validated last, in ``update_work`` (api.md §4 Body links)
            req = schema.parse(parts["request"], "the 'request' part", "request")
            schema.validate("UpdateRequest", without_bodies(req))
        except ApiError as exc:
            raise schema.label_error(exc) from exc
        pending: dict[str, dict[str, Any]] = {}
        pending_frames: dict[str, Any] = {}
        for j in self.s.jobs.active_jobs(name):
            pending.update(getattr(j.work, "cameras", None) or {})
            pending_frames.update({fw.name: fw for fw in getattr(j.work, "frames", None) or []})
        work = await run_in_threadpool(update_work, self.s.store, name, req, parts,
                                       None if dry else pending, pending_frames)
        _stage(request, "validate", t0)
        if dry:
            assert self.s.dry_run is not None
            t0 = time.perf_counter()
            out = await run_in_threadpool(self.s.dry_run, work)
            _stage(request, "dry_run", t0)
            return body(out)
        latest = self.s.store.latest(name)
        keyframes = len(self.s.store.version(name, latest)["frames"]) if latest else 0
        self._own_name(name)  # again: nothing runs between this and the job that takes the name
        job = self.s.jobs.submit(name, work, len(work.frames), camera_only(work), classes(work),
                                 keyframes)
        return JSONResponse(job.queued_view, 202, {"Location": f"/api/jobs/{job.id}"})

    async def get_job(self, request: Request) -> Response:
        raw = request.query_params.get("wait_s")
        wait = 0.0
        if raw is not None:
            try:
                wait = float(raw)
            except ValueError:
                wait = math.nan
            if not 0 <= wait <= 30:
                raise invalid("wait_s", "wait_s must be a number of seconds between 0 and 30")
        job_id = request.path_params["id"]
        job = await self.s.jobs.wait(job_id, wait) if wait else self.s.jobs.get(job_id)
        return JSONResponse(self.s.jobs.view(job))

    async def delete_job(self, request: Request) -> Response:
        """Cancel a job (map.md §3 Cancel), answered as it is then."""
        job = self.s.jobs.cancel(request.path_params["id"])
        return JSONResponse(self.s.jobs.view(job))

    def _version(self, request: Request) -> tuple[str, dict[str, Any], dict[str, Any]]:
        name = check_name(request.path_params["name"])
        raw = request.query_params.get("version")
        n = None
        if raw is not None:
            n = whole(raw)
            if n is None or n < 1:
                raise invalid("version", "version must be a positive integer")
        self.s.store.require(name)
        n = self._hold(request, name, n)
        return name, self.s.store.require(name), self.s.store.version(name, n)

    def _hold(self, request: Request, name: str, n: int | None) -> int:
        """Retention keeps version ``n`` (None: the latest, read and held in one step) until the
        request ends (map.md §2 Holds, ``_wrap``); returns it."""
        stack = request.scope.setdefault("oms_holds", contextlib.ExitStack())
        if n is not None:
            stack.enter_context(self.s.store.hold(name, n))
            return n
        latest = stack.enter_context(self.s.store.hold_latest(name, required=True))
        assert latest is not None  # else map_not_found
        return int(latest)

    async def get_map(self, request: Request) -> Response:
        name, meta, v = self._version(request)
        return body(self._summary(name, meta, v))

    def _summary(self, name: str, meta: dict[str, Any], v: dict[str, Any]) -> dict[str, Any]:
        """A version's ``MapSummary`` (without ``schema``)."""
        job = self.s.jobs.active_for(name)
        return ({
            "map": name, "map_version": v["version"], "latest_version": meta["latest_version"],
            "created_at": meta["created_at"], "frames": len(v["frames"]),
            "provisional_frames": sum(f["pose_state"] == "provisional" for f in v["frames"]),
            "objects": v["objects"], "cameras": v.get("cameras", meta["cameras"]),
            "bounds_m": v["bounds_m"],
            "floor_z_m": v["floor_z_m"], "running_job": None if job is None else job.id,
            # the version's label vocabulary (oms/2.3, map.md §5), without the defaults
            "labels": list(v.get("labels") or []),
            "scale_source": v["scale_source"], "scale_sigma_rel": v["scale_sigma_rel"],
            **self._prior_gravity(name, meta)})

    def _prior_gravity(self, name: str, meta: dict[str, Any]) -> dict[str, Any]:
        """The summary's ``prior_gravity`` (map.md §1, oms/2.24): what the map's first update
        found; for a map made before the check, the angle that update's job reported while the
        job is kept. Nothing for a map without priors, or when no angle is known."""
        level = meta.get("prior_gravity")
        if level is None:
            info = meta.get("index", {}).get("1") or {}
            angle = self.s.jobs.first_gravity(info.get("job_id"))
            level = None if angle is None else prior_level.recorded(angle)
        return {} if level is None else {"prior_gravity": level}

    async def get_versions(self, request: Request) -> Response:
        name = check_name(request.path_params["name"])
        if "version" in request.query_params:
            raise invalid("version", "GET …/versions takes no ?version: it lists every kept "
                          "version, and latest_version names the newest")
        # one version answers (high_level_spec.md §5): the latest, held so retention keeps it,
        # and the versions kept up to it, never one a concurrent commit adds meanwhile
        latest = self._hold(request, name, None)
        versions = await run_in_threadpool(self.s.store.versions, name, latest)
        return body({"map": name, "latest_version": latest, "versions": versions})

    async def post_revert(self, request: Request) -> Response:
        name = check_name(request.path_params["name"])
        self.s.store.require(name)
        media = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if media != "application/json":  # a request without images (api.md §1)
            raise invalid("body", f"the body must be application/json, got {media or 'none'}")
        data = await read_body(request, self.s.upload_cap)
        req = schema.parse(data, "the body", "body")
        schema.validate("RevertRequest", req)
        with self.s.jobs.holding(name):  # map_busy while a job registers or fuses
            n = await run_in_threadpool(self.s.store.revert, name, int(req["to_version"]))
        self._hold(request, name, n)
        return body(self._summary(name, self.s.store.require(name),
                                  self.s.store.version(name, n)))

    async def get_frames(self, request: Request) -> Response:
        name, _, v = self._version(request)
        keys = ("name", "camera_id", "T_map_cam", "sigma_pos_m", "sigma_rot_deg", "pose_state",
                "added_version")
        return body({"map": name, "map_version": v["version"],
                     "scale_source": v["scale_source"], "scale_sigma_rel": v["scale_sigma_rel"],
                     "frames": [{**{k: f[k] for k in keys}, **suspect_version(f)}
                                for f in v["frames"]]})

    def _derived(self) -> Derived:
        assert self.s.derived is not None, "the service derives versions (main.serve)"
        return self.s.derived

    def _ids(self) -> nav.Ids:
        if self.s.ids is None:
            self.s.ids = nav.Ids(self.s.store)
        return self.s.ids

    async def get_grid(self, request: Request) -> Response:
        t0 = time.perf_counter()
        name, _, v = self._version(request)
        q = request.query_params
        cell = nav.number(q, "cell_m", nav.DEFAULT_CELL_M, nav.MIN_CELL_M, nav.MAX_CELL_M)
        z_min = nav.number(q, "z_min", nav.DEFAULT_Z_BAND[0])
        z_max = nav.number(q, "z_max", nav.DEFAULT_Z_BAND[1])
        foot = nav.number(q, "footprint_radius_m", None, 0.0)
        disc = nav.blind_disc(q, foot)
        # the height_m layer's ceiling (map.md §6): as asked, else the band's z_max when the
        # request gives one, else the default
        cap = nav.number(q, "height_cap_m", z_max if "z_max" in q else nav.HEIGHT_CAP_M)
        assert cell is not None and z_min is not None and z_max is not None and cap is not None
        if z_max <= z_min:
            raise invalid("z_max", f"z_max ({z_max}) must be above z_min ({z_min})")
        if cap <= 0:
            raise invalid("height_cap_m", f"height_cap_m ({cap}) must be above the floor (> 0)")
        dv = await run_in_threadpool(self._derived().get, name, v["version"])
        _stage(request, "derive", t0)
        t1 = time.perf_counter()
        asked = (cell, z_min, z_max, foot, cap, disc)
        answer = await run_in_threadpool(nav.grid_answer, dv, self._ids(), *asked)
        if asked != nav.DEFAULT_GRID:  # the default one is computed before every publication
            self.grid_asked[name] = asked
        out = body(answer.body)
        _stage(request, "grid", t1)
        # what the client waits for: the whole read, the body serialised, a cold read too
        self.s.timings.add("grid_read", time.perf_counter() - t0)
        return out

    async def get_objects(self, request: Request) -> Response:
        t0 = time.perf_counter()
        name, _, v = self._version(request)
        derived = self._derived()
        dv = await run_in_threadpool(derived.get, name, v["version"])
        got = await run_in_threadpool(objects_read.body, self.s.store, derived, self._ids(), dv)
        out = body(got)
        _stage(request, "objects", t0)
        self.s.timings.add("objects_read", time.perf_counter() - t0)  # as the client waits
        return out

    async def get_points(self, request: Request) -> Response:
        name, _, v = self._version(request)
        q = request.query_params
        lo, hi = nav.vec3(q, "min"), nav.vec3(q, "max")
        if (hi < lo).any():
            raise invalid("max", "max must be at least min on every axis")
        voxel = nav.number(q, "voxel_m", nav.DEFAULT_VOXEL_M, 0.001, 1.0)
        cap = nav.number(q, "max_points", nav.DEFAULT_MAX_POINTS, 1, nav.MAX_POINTS)
        assert voxel is not None and cap is not None
        if cap != int(cap):
            raise invalid("max_points", "max_points must be an integer")
        dv = await run_in_threadpool(self._derived().get, name, v["version"])
        return body(await run_in_threadpool(nav.points, dv, lo, hi, voxel, int(cap)))

    async def _birdseye(self, request: Request) -> tuple[bytes, dict[str, Any]]:
        t0 = time.perf_counter()
        name, _, v = self._version(request)
        derived = self._derived()
        dv = await run_in_threadpool(derived.get, name, v["version"])
        objects = await run_in_threadpool(objects_read.body, self.s.store, derived, self._ids(),
                                          dv)
        out = await run_in_threadpool(birdseye_read.read, dv, objects)
        _stage(request, "birdseye", t0)
        return out

    async def get_birdseye_png(self, request: Request) -> Response:
        png, _ = await self._birdseye(request)
        return Response(png, media_type="image/png")

    async def get_birdseye(self, request: Request) -> Response:
        _, meta = await self._birdseye(request)
        return body(meta)

    async def post_locate(self, request: Request) -> Response:
        name = check_name(request.path_params["name"])
        self.s.store.require(name)
        t0 = time.perf_counter()
        data = await read_body(request, self.s.upload_cap)
        parts = parse_multipart(request.headers.get("content-type", ""), data)
        _stage(request, "upload", t0)
        t0 = time.perf_counter()
        if "request" not in parts:
            raise invalid("request", "no multipart part named 'request' (the JSON body)")
        req = schema.parse(parts["request"], "the 'request' part", "request")
        schema.validate("LocateRequest", req)
        # the version it answers from, held from now until it ends (map.md §2 Holds)
        # (JSON Schema's integer takes 8.0 too)
        n = self._hold(request, name, int(req["version"]) if "version" in req else None)
        frames = await run_in_threadpool(nav.locate_frames, self.s.store, name, req, parts)
        v = self.s.store.version(name, n)
        dv = await run_in_threadpool(self._derived().get, name, v["version"])
        _stage(request, "prepare", t0)
        t0 = time.perf_counter()
        results = await run_in_threadpool(nav.locate, self._derived(), dv, frames)
        dt = time.perf_counter() - t0
        _stage(request, "locate", t0)
        self.s.timings.add("locate_per_frame", dt / len(frames), len(frames))
        located = [r for r in results if r["status"] == "located"]
        if req.get("record") and located:
            nav.record_pose(self.s.store, name, v["version"], located[-1], v["scale_source"],
                            v["scale_sigma_rel"])
        return body({"map": name, "map_version": v["version"],
                     "scale_source": v["scale_source"], "scale_sigma_rel": v["scale_sigma_rel"],
                     "frames": results})

    async def get_pose(self, request: Request) -> Response:
        name = check_name(request.path_params["name"])
        if "version" in request.query_params:
            raise invalid("version", "GET …/pose takes no ?version: the recorded pose lives "
                          "outside the versions, and its map_version is the version it was "
                          "located in")
        self.s.store.require(name)
        return body({"map": name, **nav.recorded_pose(self.s.store, name)})

    async def post_analyse(self, request: Request) -> Response:
        analyser = self.s.analyser
        if analyser is None:
            raise invalid("path", "frame analysis is not served by this service")
        t0 = time.perf_counter()
        data = await read_body(request, self.s.upload_cap)
        parts = parse_multipart(request.headers.get("content-type", ""), data)
        _stage(request, "upload", t0)
        t0 = time.perf_counter()
        if "request" not in parts:
            raise invalid("request", "no multipart part named 'request' (the JSON body)")
        try:
            req = schema.parse(parts["request"], "the 'request' part", "request")
            schema.validate("AnalyseRequest", req)
        except ApiError as exc:
            raise schema.label_error(exc) from exc
        dv = records = None
        if "map" in req:
            # the map's latest version, held until the answer ends (map.md §2 Holds): its
            # cameras, vocabulary, scale, floor and objects
            name = check_name(req["map"])
            self.s.store.require(name)
            n = self._hold(request, name, None)
        work = await run_in_threadpool(analyse.work, self.s.store, req, parts)
        if "map" in req:
            derived = self._derived()
            dv = at = await run_in_threadpool(derived.get, name, n)

            def records() -> list[dict[str, Any]]:
                got: list[dict[str, Any]] = objects_read.body(self.s.store, derived,
                                                              self._ids(), at)["objects"]
                return got

        _stage(request, "validate", t0)
        t0 = time.perf_counter()
        out = await run_in_threadpool(analyser.run, work, dv, records)
        _stage(request, "analyse", t0)
        self.s.timings.add("analyse_per_frame", time.perf_counter() - t0)
        return body(out)

    async def delete_map(self, request: Request) -> Response:
        name = check_name(request.path_params["name"])
        job = self.s.jobs.active_for(name)
        if job is not None:
            raise ApiError("map_busy", f"job {job.id} of map {name!r} is {job.state}; delete the "
                           "map once it has ended", {"job_id": job.id, "state": job.state})
        if not await run_in_threadpool(self.s.store.delete, name):
            raise ApiError("map_not_found", f"no map named {name!r}", {"map": name})
        self.grid_asked.pop(name, None)
        return Response(status_code=204)


def _wrap(handler: Callable[[Request], Awaitable[Response]]
          ) -> Callable[[Request], Awaitable[Response]]:
    async def run(request: Request) -> Response:
        try:
            return await handler(request)
        except ApiError as exc:
            return error_response(exc)
        except Exception as exc:
            log.exception("%s %s failed", request.method, request.url.path)
            return error_response(ApiError("internal", f"internal error: {type(exc).__name__}: "
                                           f"{exc}", {"stage": handler.__name__}))
        finally:
            holds = request.scope.pop("oms_holds", None)
            if holds is not None:  # the versions the read used (``Api._hold``)
                holds.close()
    return run


async def _http_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    what = "no such endpoint" if exc.status_code == 404 else f"HTTP {exc.status_code}"
    if exc.status_code == 405:
        what = f"{request.method} is not allowed on {request.url.path}"
    resp = error_response(ApiError("invalid_request", f"{what}: see /api/openapi.json",
                                   {"field": "path", "path": request.url.path},
                                   status=exc.status_code))
    if exc.status_code == 405:  # every method of the path, whichever route has it (RFC 9110)
        allowed = {m for r in request.app.routes
                   if r.path_regex.match(request.url.path) for m in r.methods}
        resp.headers["Allow"] = ", ".join(sorted(allowed))
    if console.under_ui(request.url.path):  # every /ui/ answer carries them (ui.md §2)
        console.stamp(resp)
    return resp


def create_app(service: Service) -> ASGIApp:
    api = Api(service)
    if service.derived is not None:
        derived = service.derived

        def reads(dv: DerivedVersion, files: dict[str, Any]) -> None:
            """A version's default grid (5 cm) and objects answers, before it is published."""
            nav.grid_answer(dv, api._ids(), *nav.DEFAULT_GRID)
            objects_read.body(service.store, derived, api._ids(), dv, files)

        def asked_grid(dv: DerivedVersion) -> None:
            """The grid the map's client last asked for, on its new version (map.md §6)."""
            asked = api.grid_asked.get(dv.name)
            if asked is not None:
                nav.grid_answer(dv, api._ids(), *asked)

        derived.prepared.append(reads)
        derived.published.append(asked_grid)
    routes = [Route(e.path, _wrap(getattr(api, e.handler)), methods=[e.method])
              for e in ENDPOINTS] + console.routes()
    app = Starlette(routes=routes, exception_handlers={HTTPException: _http_error})
    app.router.redirect_slashes = False  # a path with a slash too many is an unknown route
    return ServerTiming(app)
