"""What the service asks of the inference server, and the stored map as its reads see it.

``InferenceBackend`` sends the requests of update jobs, dry runs, locates and frame analysis
(where images were taken, monocular depth, detection) and reads a map's mapper folder
(``mapping.fused_map``). Tests replace it with a double (the ``Backend`` protocol)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.client.protocol import CANCEL_FILE, INTERACTIVE
from oh_my_slam.core.errors import DeviceMemoryError, OhMySlamError, ServerUnavailableError
from oh_my_slam.core.images import size_at_max_side
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping.fused_map import FusedMap
from oh_my_slam.mapping.map_objects import ObjectMap
from oh_my_slam.reconstruction import multiview
from oh_my_slam.reconstruction.multiview import Answer
from oh_my_slam.service.errors import ApiError

if TYPE_CHECKING:
    from oh_my_slam.segmentation.api import Detection, Region

MONO_GRID_SIDE = 640  # the longer side of the monocular depth's grid (README)
# a map update keeps detections from this score: below the default threshold (0.5), an object
# needs two keyframes to be listed (``mapping.map_objects.TRUSTED_SCORE``)
MAP_MIN_SCORE = 0.2
CANCEL_POLL_S = 0.5


def detection_grid(K: Intrinsics) -> tuple[int, int]:
    """The (width, height) of an image's detection masks: that of its monocular depth."""
    return size_at_max_side(K.width, K.height, MONO_GRID_SIDE)


@dataclass
class Cloud:
    """The fused cloud: positions, sRGB colours and object ids (0: none)."""

    xyz: NDArray[np.float32]
    rgb: NDArray[np.uint8]
    object_id: NDArray[np.uint32]


@dataclass
class InternalMap:
    """What the derived reads (``derived``: grid, points) need of a map's mapper folder: a
    keyframe's depth by its id (metres, 0: none), and the fused cloud."""

    depth: Callable[[str], NDArray[np.float32] | None]
    cloud: Callable[[], Cloud | None] = field(default=lambda: None)


@dataclass
class Mono:
    """An image's monocular depth: its grid (metres, 0: none), the grid's intrinsics and the
    camera's up direction (when asked); ``image_up_cam``: that direction as the image alone shows
    it, before the floor plane of the depth refined it."""

    depth: NDArray[np.float32]
    K_grid: Intrinsics
    up_cam: NDArray[np.float64] | None = None
    image_up_cam: NDArray[np.float64] | None = None


class Backend(Protocol):
    def require_inference(self) -> None:
        """``inference_unavailable`` unless the inference server is ready."""

    def interactive(self) -> Backend:
        """This backend with its inference requests served ahead of fusion (dry runs, locates:
        inference.md, Health: the lanes)."""

    def views(self, images: list[Path], out_dir: Path,
              stop: Callable[[], bool] = lambda: False) -> list[Answer]:
        """The multi-view model's answer on ``images``, in the same order. ``ApiError`` without
        one, soon after ``stop()`` turns true included. ``out_dir``: a folder of the call's
        own."""

    def infer(self, image: Path, K: Intrinsics, gravity: bool = False,
              ignore: NDArray[np.bool_] | None = None) -> Mono:
        """The monocular depth of a canonical image with its intrinsics ``K`` (and the camera's
        up direction when ``gravity``, to which the ignored pixels ``ignore`` give nothing)."""

    def detect(self, image: Path, grid: tuple[int, int], labels: Sequence[str] = (),
               min_score: float = MAP_MIN_SCORE, defaults: bool = True,
               scored: Sequence[str] = ()) -> list[Detection]:
        """The detections of an image scoring at least ``min_score``, masks on ``grid`` (width,
        height); ``labels``: the map's vocabulary, prompted with the defaults
        (``segmentation.detect.prompts``), or alone without ``defaults`` (frame analysis with
        ``labels_only``). Each comes with its scores under those of the labels that are ``scored``
        (``Detection.alternatives``)."""

    def look_closer(self, image: Path, regions: list[Region], dets: list[Detection],
                    grid: tuple[int, int], labels: Sequence[str] = ()) -> list[Detection]:
        """The detections ``dets`` of an image looking down at its support (masks on ``grid``),
        looked at closer (``segmentation.api.look_closer``): its raised areas ``regions`` that
        they leave uncovered labelled, the other labels of each."""

    def read(self, mapper_dir: Path) -> InternalMap:
        """The map of the mapper folder ``mapper_dir``."""

    def terminate(self) -> None:
        """End the multi-view call of a running job (the service stops)."""


def read_map(mapper_dir: Path) -> InternalMap:
    """A stored map as the derived reads see it: each point of the cloud with the id of the
    listed object whose box holds it (the smallest)."""
    fm = FusedMap.load(mapper_dir)
    xyz = fm.cloud.points()
    live = [o for o in ObjectMap.load(mapper_dir).live() if o.box is not None]

    def depth(kid: str) -> NDArray[np.float32] | None:
        k = fm.keyframe(kid)
        return None if k is None else fm.depth_of(k)

    def cloud() -> Cloud | None:
        if not len(xyz):
            return None
        rgb = fm.cloud.rgb / np.maximum(fm.cloud.count, 1)[:, None]
        ids = np.zeros(len(xyz), np.uint32)
        vol = np.full(len(xyz), np.inf)
        along = np.argsort(xyz[:, 0])  # the points in x: an object is asked about those near it
        x = xyz[along, 0]
        for o in live:
            assert o.box is not None
            v = float(np.prod(o.box.size))
            r = float(np.linalg.norm(o.box.size)) / 2
            lo, hi = np.searchsorted(x, [o.box.centre[0] - r, o.box.centre[0] + r])
            near = along[lo:hi]
            hit = near[o.box.contains(xyz[near]) & (vol[near] > v)]
            ids[hit], vol[hit] = o.id, v
        return Cloud(xyz.astype(np.float32), np.clip(np.round(rgb), 0, 255).astype(np.uint8),
                     ids)

    return InternalMap(depth, cloud)


def api_error(exc: OhMySlamError) -> ApiError:
    """The API error of a pipeline error: the inference server down or short of memory."""
    if isinstance(exc, DeviceMemoryError):
        return ApiError("out_of_memory", f"{exc}; the inference server recovers by itself — send "
                        "the request again", {"stage": "inference"})
    if isinstance(exc, ServerUnavailableError):
        return ApiError("inference_unavailable", f"{exc}; retry once it runs again: server.sh "
                        "starts it, and its log tells why it ended", {"stage": "inference"})
    return ApiError("internal", f"internal error: {exc}", {"stage": "mapper"})


class InferenceBackend:
    def __init__(self, priority: str | None = None) -> None:
        self.priority = priority  # of its inference requests (``protocol.PRIORITY_HEADER``)
        self._stopping = threading.Event()  # ``terminate``: the service stops

    def interactive(self) -> InferenceBackend:
        """A backend whose inference requests the server serves before fusion's."""
        return InferenceBackend(INTERACTIVE)

    def require_inference(self) -> None:
        from oh_my_slam.service.inference import inference_ready

        inference_ready()

    def _ask[T](self, call: Callable[[Any], T]) -> T:
        """``call`` with a client of its own: a job asks from several threads, and the shared
        client is not for that."""
        from oh_my_slam.reconstruction.api import connect_server

        try:
            client = connect_server().clone(self.priority)
            try:
                return call(client)
            finally:
                client.close()
        except OhMySlamError as exc:
            raise api_error(exc) from exc

    def views(self, images: list[Path], out_dir: Path,
              stop: Callable[[], bool] = lambda: False) -> list[Answer]:
        out_dir.mkdir(parents=True)
        done = threading.Event()

        def watch() -> None:  # a call takes up to a minute: a cancel ends it (map.md §3)
            while not done.wait(CANCEL_POLL_S):
                if stop() or self._stopping.is_set():
                    (out_dir / CANCEL_FILE).touch()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            return self._ask(lambda client: multiview.views(images, out_dir, client))
        except ApiError as exc:
            if self._stopping.is_set():
                raise ApiError("internal", "the service stopped while this job ran; send the "
                               "update again", {"stage": "service_stop"}) from exc
            raise
        finally:
            done.set()
            watcher.join()

    def infer(self, image: Path, K: Intrinsics, gravity: bool = False,
              ignore: NDArray[np.bool_] | None = None) -> Mono:
        from oh_my_slam.reconstruction.api import reconstruct_image

        fr = self._ask(lambda client: reconstruct_image(
            image, intrinsics=K, max_side=MONO_GRID_SIDE, want_gravity=gravity, ignore=ignore,
            client=client))
        return Mono(np.where(fr.valid, fr.depth, 0.0).astype(np.float32), fr.K_grid,
                    *(None if g is None else np.asarray(g.up_cam, np.float64)
                      for g in (fr.gravity, fr.image_gravity)))

    def detect(self, image: Path, grid: tuple[int, int], labels: Sequence[str] = (),
               min_score: float = MAP_MIN_SCORE, defaults: bool = True,
               scored: Sequence[str] = ()) -> list[Detection]:
        from oh_my_slam.segmentation.api import detect_on_grid

        return self._ask(lambda client: detect_on_grid(
            image, grid, client, min_score=min_score, labels=labels, defaults=defaults,
            scored=scored))

    def look_closer(self, image: Path, regions: list[Region], dets: list[Detection],
                    grid: tuple[int, int], labels: Sequence[str] = ()) -> list[Detection]:
        from oh_my_slam.segmentation.api import look_closer

        return self._ask(lambda client: look_closer(image, regions, dets, grid, client,
                                                    MAP_MIN_SCORE, labels))

    def read(self, mapper_dir: Path) -> InternalMap:
        return read_map(mapper_dir)

    def terminate(self) -> None:
        self._stopping.set()
