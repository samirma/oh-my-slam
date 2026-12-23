"""What the service asks of the inference server, and the stored map as its reads see it.

``InferenceBackend`` sends the requests of update jobs, dry runs and frame analysis (monocular
depth, multi-view registration, detection) and reads a map's engine folder
(``mapping.anchored``). Tests replace it with a double (the ``Backend`` protocol)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.client.protocol import INTERACTIVE
from oh_my_slam.core.errors import (
    DeviceMemoryError,
    MultiviewEngineError,
    OhMySlamError,
    ServerUnavailableError,
)
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping.register_ma import JointFailedError, MvView
from oh_my_slam.service.errors import ApiError

if TYPE_CHECKING:
    from oh_my_slam.reconstruction.multiview import MultiviewResult
    from oh_my_slam.segmentation.api import Detection, Region

MONO_GRID_SIDE = 640  # the monocular depth grid of an anchored map's keyframes (README)
# a map update keeps detections from this score: below the default threshold (0.5), an object
# needs two keyframes to be listed (``mapping.anchored_objects.TRUSTED_SCORE``)
MAP_MIN_SCORE = 0.2


@dataclass
class InternalFrame:
    """A keyframe of a map, in its internal frame."""

    name: str
    source: str
    T: NDArray[np.float64]  # 4x4 T_internal_cam
    fx: float


@dataclass
class InternalMap:
    frames: list[InternalFrame]
    floor_z: float | None
    bounds: tuple[list[float], list[float]] | None
    # a keyframe's depth on its grid (internal units), None if it has none
    depth: Callable[[str], NDArray[np.float32] | None]
    # what the derived reads (``derived``: grid, points, locate) need beyond registration; each
    # answers None (or nothing) when the map has no such data
    image: Callable[[str], Path | None] = field(default=lambda name: None)  # the keyframe image
    cloud: Callable[[], Cloud | None] = field(default=lambda: None)  # the fused cloud
    objects: Callable[[], list[dict[str, Any]]] = field(default=lambda: [])  # internal frame
    # a keyframe's ignored pixels (map.md §2 "Ignored pixels"), on its image, None: none
    ignore: Callable[[str], NDArray[np.bool_] | None] = field(default=lambda name: None)
    # the relative noise of a keyframe's depth as its content takes it (with its own scale's sigma,
    # map.md §1 "Keyframe depth scale"), None: monocular depth's
    depth_rel: Callable[[str], float | None] = field(default=lambda name: None)


@dataclass
class Cloud:
    """The fused cloud in the internal frame: positions, sRGB colours and object ids (0: none)."""

    xyz: NDArray[np.float32]
    rgb: NDArray[np.uint8]
    object_id: NDArray[np.uint32]


@dataclass
class Mono:
    """A frame's monocular depth: grid (metres, 0: none), its intrinsics, the retrieval
    descriptor and the camera's up direction (when asked), as ``mapping.anchored`` takes it."""

    depth: NDArray[np.float32]
    K_grid: Intrinsics
    descriptor: NDArray[np.float32] | None
    up_cam: NDArray[np.float64] | None

    def as_tuple(self) -> tuple[NDArray[np.float32], Intrinsics, Any, Any]:
        return self.depth, self.K_grid, self.descriptor, self.up_cam


class Backend(Protocol):
    def require_inference(self) -> None:
        """``inference_unavailable`` unless the inference server is ready."""

    def interactive(self) -> Backend:
        """This backend with its inference requests served ahead of fusion (dry runs:
        inference.md, single worker)."""

    def infer(self, image: Path, K: Intrinsics, gravity: bool = False,
              ignore: NDArray[np.bool_] | None = None) -> Mono:
        """The monocular depth of a canonical image with its intrinsics ``K`` (and the camera's
        up direction when ``gravity``, to which the ignored pixels ``ignore`` give nothing)."""

    def geometry_views(self, images: list[Path], intrinsics: list[Intrinsics],
                       poses: list[NDArray[np.float64] | None], out_dir: Path) -> list[MvView]:
        """MapAnything over ``images`` with their intrinsics and the given camera-to-world
        poses; ``ApiError`` ``out_of_memory`` when the call does not fit."""

    def joint_views(self, engine: str, images: list[Path], intrinsics: list[Intrinsics],
                    out_dir: Path, stop: Callable[[], bool] = lambda: False) -> list[MvView]:
        """The external multi-view ``engine`` over ``images`` in call order with their
        intrinsics: poses and depth in one world and scale of its own. ``JointFailedError`` when
        it gives no answer, soon after ``stop()`` turns true included; ``ApiError``
        ``out_of_memory`` when the call does not fit."""

    def detect(self, image: Path, grid: tuple[int, int], labels: Sequence[str] = (),
               min_score: float = MAP_MIN_SCORE, defaults: bool = True) -> list[Detection]:
        """The detections of an image scoring at least ``min_score``, masks on ``grid`` (width,
        height); ``labels``: the map's vocabulary, prompted with the defaults
        (``segmentation.detect.prompts``), or alone without ``defaults`` (frame analysis with
        ``labels_only``)."""

    def look_closer(self, image: Path, regions: list[Region], dets: list[Detection],
                    grid: tuple[int, int], labels: Sequence[str] = ()) -> list[Detection]:
        """The detections ``dets`` of an image looking down at its support (masks on ``grid``),
        looked at closer (``segmentation.api.look_closer``): its raised areas ``regions`` that
        they leave uncovered labelled, the other labels of each."""

    def read(self, mapper_dir: Path) -> InternalMap:
        """The map of the engine folder ``mapper_dir``."""

    def terminate(self) -> None:
        """End the external engine's call of a running job (the service stops)."""


def stored_image(mapper_dir: Path, internal: str) -> Path | None:
    """A keyframe's stored colour image (the frame image read, api.md §10; README "Operator
    console"), found without reading the map; None when the map no longer holds it."""
    from oh_my_slam.mapping.anchored import KF_DIR

    path = mapper_dir / KF_DIR / f"{internal}.jpg"
    return path if path.is_file() else None


def read_anchored(mapper_dir: Path) -> InternalMap:
    """A stored map as the derived reads see it: its frame is the map frame (metres), its
    keyframes' ids are the internal names, the depth of a keyframe is its grid at the map's depth
    scale, the cloud its fused voxels, each with the id of the listed object whose box holds it
    (the smallest), and the listed objects that are not struck (``mapping.anchored_objects``)."""
    from oh_my_slam.mapping.anchored import AnchoredMap
    from oh_my_slam.mapping.anchored_objects import ObjectMap

    am = AnchoredMap.load(mapper_dir)
    frames = [InternalFrame(k.id, k.name, k.T.copy(), float(k.K.fx)) for k in am.keyframes]
    floor, pts = am.floor_and_bounds()
    bounds = (pts.min(0).tolist(), pts.max(0).tolist()) if len(pts) else None
    xyz = am.cloud.points()
    live = [o for o in ObjectMap.load(mapper_dir).live() if o.box is not None]

    def cloud() -> Cloud | None:
        if not len(xyz):
            return None
        rgb = am.cloud.rgb / np.maximum(am.cloud.count, 1)[:, None]
        ids = np.zeros(len(xyz), np.uint32)
        vol = np.full(len(xyz), np.inf)
        for o in live:
            assert o.box is not None
            v = float(np.prod(o.box.size))
            r = float(np.linalg.norm(o.box.size)) / 2
            near = np.flatnonzero(np.all(np.abs(xyz - o.box.centre) <= r, axis=1))
            hit = near[o.box.contains(xyz[near]) & (vol[near] > v)]
            ids[hit], vol[hit] = o.id, v
        return Cloud(xyz.astype(np.float32), np.clip(np.round(rgb), 0, 255).astype(np.uint8),
                     ids)

    def objects() -> list[dict[str, Any]]:
        out = []
        for o in live:
            assert o.box is not None
            out.append({"id": o.id, "label": o.label, "center": o.box.centre.tolist(),
                        "R": o.box.R.tolist(), "size": o.box.size.tolist()})
        return out

    return InternalMap(frames, floor, bounds, am.content_depth, am.image_path, cloud,
                       objects, am.ignore_of,
                       depth_rel=lambda kid: None if (k := am.keyframe(kid)) is None
                       else k.content_rel)


def api_error(exc: OhMySlamError) -> ApiError:
    """The API error of a pipeline error: the inference server down or short of memory."""
    if isinstance(exc, DeviceMemoryError):
        return ApiError("out_of_memory", f"{exc}; the inference server recovers by itself — send "
                        "the request again", {"stage": "inference"})
    if isinstance(exc, ServerUnavailableError):
        return ApiError("inference_unavailable", f"{exc}; it is restarted by server.sh — retry "
                        "in a moment", {"stage": "inference"})
    return ApiError("internal", f"internal error: {exc}", {"stage": "mapper"})


def _views(res: list[MultiviewResult]) -> list[MvView]:
    return [MvView(r.pose.matrix(), np.load(str(r.depth_path)).astype(np.float32), r.K,
                   r.fx_px) for r in res]


CANCEL_POLL_S = 0.5


class InferenceBackend:
    def __init__(self, priority: str | None = None) -> None:
        self.priority = priority  # of its inference requests (``protocol.PRIORITY_HEADER``)
        self._stopping = threading.Event()  # ``terminate``: the service stops

    def interactive(self) -> InferenceBackend:
        """A backend whose inference requests the server serves before fusion's (a dry run's)."""
        return InferenceBackend(INTERACTIVE)

    def require_inference(self) -> None:
        from oh_my_slam.service.inference import inference_ready

        inference_ready()

    def infer(self, image: Path, K: Intrinsics, gravity: bool = False,
              ignore: NDArray[np.bool_] | None = None) -> Mono:
        from oh_my_slam.reconstruction.api import connect_server, reconstruct_image

        try:
            # a client of its own: jobs ask for several frames at once, and the shared client
            # is not for use from several threads
            client = connect_server().clone(self.priority)
            try:
                fr = reconstruct_image(image, intrinsics=K, max_side=MONO_GRID_SIDE,
                                       want_gravity=gravity, want_descriptor=True, ignore=ignore,
                                       client=client)
            finally:
                client.close()
        except OhMySlamError as exc:
            raise api_error(exc) from exc
        up = None if fr.gravity is None else np.asarray(fr.gravity.up_cam, np.float64)
        return Mono(np.where(fr.valid, fr.depth, 0.0).astype(np.float32), fr.K_grid,
                    None if fr.descriptor is None else np.asarray(fr.descriptor, np.float32), up)

    def geometry_views(self, images: list[Path], intrinsics: list[Intrinsics],
                       poses: list[NDArray[np.float64] | None], out_dir: Path) -> list[MvView]:
        from oh_my_slam.core.types import Pose
        from oh_my_slam.reconstruction.api import connect_server
        from oh_my_slam.reconstruction.multiview import run_multiview

        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            client = connect_server().clone(self.priority)
            try:
                res, _ = run_multiview(
                    images, out_dir, intrinsics=list(intrinsics),
                    poses=[None if T is None else Pose.from_matrix(T) for T in poses],
                    want_depth=True, client=client)
            finally:
                client.close()
        except OhMySlamError as exc:
            raise api_error(exc) from exc
        return _views(res)

    def joint_views(self, engine: str, images: list[Path], intrinsics: list[Intrinsics],
                    out_dir: Path, stop: Callable[[], bool] = lambda: False) -> list[MvView]:
        from oh_my_slam.client.protocol import CANCEL_FILE
        from oh_my_slam.reconstruction.api import connect_server
        from oh_my_slam.reconstruction.multiview import run_joint

        out_dir.mkdir(parents=True, exist_ok=True)
        done = threading.Event()

        def watch() -> None:  # a call takes up to minutes: a cancel ends it (map.md §3)
            while not done.wait(CANCEL_POLL_S):
                if stop() or self._stopping.is_set():
                    (out_dir / CANCEL_FILE).touch()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            client = connect_server().clone(self.priority)
            try:
                return _views(run_joint(engine, images, out_dir, intrinsics, client))
            finally:
                client.close()
        except MultiviewEngineError as exc:
            if self._stopping.is_set():  # no engine takes over
                raise ApiError("internal", "the service stopped while this job ran; send the "
                               "update again", {"stage": "service_stop"}) from exc
            raise JointFailedError(str(exc)) from exc
        except OhMySlamError as exc:
            raise api_error(exc) from exc
        finally:
            done.set()
            watcher.join()

    def detect(self, image: Path, grid: tuple[int, int], labels: Sequence[str] = (),
               min_score: float = MAP_MIN_SCORE, defaults: bool = True) -> list[Detection]:
        from oh_my_slam.reconstruction.api import connect_server
        from oh_my_slam.segmentation.api import detect_on_grid

        try:
            client = connect_server().clone(self.priority)
            try:
                return detect_on_grid(image, grid, client, min_score=min_score,
                                      labels=labels, defaults=defaults)
            finally:
                client.close()
        except OhMySlamError as exc:
            raise api_error(exc) from exc

    def look_closer(self, image: Path, regions: list[Region], dets: list[Detection],
                    grid: tuple[int, int], labels: Sequence[str] = ()) -> list[Detection]:
        from oh_my_slam.reconstruction.api import connect_server
        from oh_my_slam.segmentation.api import look_closer

        try:
            client = connect_server().clone(self.priority)
            try:
                return look_closer(image, regions, dets, grid, client, MAP_MIN_SCORE, labels)
            finally:
                client.close()
        except OhMySlamError as exc:
            raise api_error(exc) from exc

    def read(self, mapper_dir: Path) -> InternalMap:
        return read_anchored(mapper_dir)

    def terminate(self) -> None:
        self._stopping.set()  # an external engine's call ends (``joint_views``)
