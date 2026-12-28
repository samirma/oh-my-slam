"""Test doubles of the service's backend (``oh_my_slam.service.backend.Backend``) and helpers to
build update requests.

``FakeBackend`` plays the inference server: each image's bytes name its true camera pose in a
world frame (``truth``), its depth and its detections."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.service.backend import (
    Cloud,
    InternalMap,
    Mono,
    MvView,
)
from oh_my_slam.service.store import STATE, State, Store, clone_tree


def state(store: Store, name: str = "m") -> State:
    """The map's state now (its files stay until the next commit)."""
    with store.reading(name) as now:
        return now


def record(store: Store, name: str = "m") -> dict[str, Any]:
    """What the map's state stores of its keyframes and their poses, which no request returns."""
    return state(store, name).record


def recommit(store: Store, name: str, change: Callable[[dict[str, Any]], Any],
             to: str | None = None) -> str:
    """Commit a copy of the map's state with its record changed by ``change``, to the map ``to``
    (default: the same map); its ``updated_at``."""
    with store.reading(name) as now:
        rec, mapper = copy.deepcopy(now.record), store.work / uuid.uuid4().hex
        clone_tree(now.mapper, mapper)
        change(rec)
        masks = {c: (d, now.mask(c) or b"") for c, d in rec["masks"].items()}
        return store.commit(to or name, rec, mapper, now.objects(), rec["cameras"], masks)


def rewrite(service: Any, name: str, change: Callable[[dict[str, Any]], Any]) -> Path:
    """The map's state's record changed on disk, as an earlier release stored it, and read again
    as after a restart; the file."""
    path = state(service.store, name).dir / STATE
    rec = json.loads(path.read_text())
    change(rec)
    path.write_text(json.dumps(rec))
    with service.derived._lock:
        service.derived._states.clear()
    return path


def commit(store: Store, name: str, rec: dict[str, Any], cameras: dict[str, Any] | None = None,
           masks: dict[str, tuple[str, bytes]] | None = None) -> str:
    """Commit a state without content: its record as given, an empty mapper map, no object."""
    mapper = store.work / uuid.uuid4().hex
    mapper.mkdir()
    return store.commit(name, rec, mapper, {"objects": [], "surfaces": []}, cameras, masks)


def textured(seed: int, w: int = 320, h: int = 240) -> bytes:
    """A sharp, textured JPEG (features and texture well above the rejection thresholds)."""
    import cv2

    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (h // 4, w // 4, 3), dtype=np.uint8)
    img = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(25):
        x, y = (int(v) for v in rng.integers(0, [w, h]))
        cv2.circle(img, (x, y), int(rng.integers(3, 20)), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def sparse(seed: int, w: int = 320, h: int = 240) -> bytes:
    """A sharp JPEG with few features (a few dozen), which no other seed's image matches."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for _ in range(18):
        x, y = (int(v) for v in rng.integers(10, [w - 40, h - 40]))
        a, b = (int(v) for v in rng.integers(12, 34, 2))
        cv2.rectangle(img, (x, y), (x + a, y + b), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


TRUTH: dict[str, np.ndarray] = {}  # the pixels of an image ``FakeBackend.add`` took -> its pose


def _pixels(rgb: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def placed_at_truth(monkeypatch: Any) -> None:
    """The geometric engine alone, which registers every image ``FakeBackend.add`` took at the
    pose given there, the map frame being that of these poses: for the tests of what the service
    does with a map, on images that show nothing of the scene."""
    from oh_my_slam.core.multiview_engines import NONE_ENGINE_ENV
    from oh_my_slam.mapping import standpoint
    from oh_my_slam.mapping.anchored import AnchoredMap, Placement

    monkeypatch.setenv(NONE_ENGINE_ENV, "geometric")
    real_place, real_origin = AnchoredMap.place, AnchoredMap._origin

    def place(self: Any, f: Any, feats: Any, cands: Any) -> Placement:
        T = TRUTH.get(_pixels(f.rgb))
        if T is None:
            return real_place(self, f, feats, cands)
        depth, K = (f.depth, f.K) if f.depth is not None else f.mono()[:2]
        v, u = (a.ravel() for a in np.mgrid[8:K.height:24, 8:K.width:24])
        z = depth[v, u].astype(np.float64)
        ok = z > 0
        cam = np.column_stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z])[ok]
        uv = np.column_stack([u, v])[ok] * [f.K.width / K.width, f.K.height / K.height]
        return Placement(f.name, "registered", None, T.copy(), 0.02, 0.2, 100, "pnp",
                         align_T=T.copy(), map_residual=(0.0, 0.0),
                         lifted=(cam @ T[:3, :3].T + T[:3, 3], uv.astype(np.float64)))

    def origin(self: Any, f: Any) -> Placement:
        pl, T = real_origin(self, f), TRUTH.get(_pixels(f.rgb))
        if T is not None:
            pl.T = T.copy()
        return pl

    monkeypatch.setattr(standpoint, "join_standpoint", lambda am, pairs, f, feats, pl: pl)
    monkeypatch.setattr(AnchoredMap, "place", place)
    monkeypatch.setattr(AnchoredMap, "_origin", origin)


def plain(w: int = 320, h: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 198, 190)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _thumb(image: bytes) -> np.ndarray:
    """A normalised 32 x 24 grey thumbnail of an image."""
    g = np.asarray(Image.open(io.BytesIO(image)).convert("L").resize((32, 24)), np.float64)
    g -= g.mean()
    return g / max(float(np.linalg.norm(g)), 1e-9)


def png16(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint16)).save(buf, format="PNG")
    return buf.getvalue()


def pose(yaw_deg: float, x: float, y: float, z: float = 1.0, tilt_deg: float = 0.0) -> np.ndarray:
    """A camera looking horizontally along ``yaw`` (map frame, z up), centre (x, y, z), tilted
    down by ``tilt``: optical z forward, x right, y down."""
    a, t = math.radians(yaw_deg), math.radians(tilt_deg)
    fwd = np.array([math.cos(a) * math.cos(t), math.sin(a) * math.cos(t), -math.sin(t)])
    right = np.array([math.sin(a), -math.cos(a), 0.0])
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, down, fwd])
    T[:3, 3] = [x, y, z]
    return T


CAMERA = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}


@dataclass
class FakeBackend:
    truth: dict[str, np.ndarray] = field(default_factory=dict)  # sha256 of the image -> T_world_cam
    ready: bool = True
    mono_depth: dict[str, np.ndarray] = field(default_factory=dict)  # sha -> true z-depth
    mono_scale: float = 1.0
    descriptors: dict[str, np.ndarray] = field(default_factory=dict)
    infers: list[tuple[str, bool]] = field(default_factory=list)
    infer_ignores: list[np.ndarray | None] = field(default_factory=list)
    infer_error: bool = False
    # set: what every map's cloud and objects are (map frame), in place of the engine's own
    cloud: Cloud | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)  # center/R/size
    # MapAnything (``geometry_views``): each image's pose (sha -> T_world_cam, else ``truth``,
    # else the identity) relative to the call's first view, its depth ``mono_depth`` (else a
    # flat 2 m), both times ``mv_scale``; out of memory above ``mv_oom`` views. An image whose
    # bytes are unknown (a keyframe's re-encoded JPEG) is the known one it looks like
    # (``mv_add``)
    mv_pose: dict[str, np.ndarray] = field(default_factory=dict)
    mv_thumbs: dict[str, np.ndarray] = field(default_factory=dict)
    mv_scale: float = 1.0
    mv_oom: int | None = None
    mv_calls: list[list[str]] = field(default_factory=list)
    # an external engine (``joint_views``): as MapAnything's double, without poses
    joint_calls: list[list[str]] = field(default_factory=list)
    joint_error: Exception | None = None
    joint_fx: float | None = None  # the focal length it estimates for every view
    # sha256 of an image -> its detections (masks on any grid: resampled to the one asked)
    detections: dict[str, list[Any]] = field(default_factory=dict)
    detected: list[tuple[str, tuple[int, int]]] = field(default_factory=list)
    prompted: list[list[str]] = field(default_factory=list)  # each call's map labels
    looked: list[tuple[str, list[Any]]] = field(default_factory=list)
    closer: Any = lambda image, regions, dets: dets
    detect_error: bool = False
    # frame analysis: each detect call's score floor and whether the defaults were prompted; the
    # up direction ``infer`` answers with gravity; the detections and the monocular depth of an
    # image whose bytes are unknown (a frame the service encoded again)
    asked: list[tuple[float, bool]] = field(default_factory=list)
    # the up direction of every image; None: that of single images by their sha256 (``ups``),
    # else a known image's true one, else a level camera's; ``image_up``: that of the image alone
    # (None: the same)
    up: Any = None
    image_up: Any = None
    ups: dict[str, Any] = field(default_factory=dict)
    other_detections: list[Any] = field(default_factory=list)
    other_depth: np.ndarray | None = None
    # the bytes of every image a model got (``infer``, ``detect``), in
    # call order: map.md §2 "Ignored pixels", a model sees the image unaltered
    received: list[bytes] = field(default_factory=list)

    def add(self, image: bytes, T: np.ndarray, depth_m: float | None = None) -> bytes:
        """``image`` seen from ``T``; ``depth_m``: its flat monocular depth (else 2 m)."""
        sha = hashlib.sha256(image).hexdigest()
        self.truth[sha] = T
        with Image.open(io.BytesIO(image)) as img:
            TRUTH[_pixels(np.asarray(img.convert("RGB")))] = T
        if depth_m is not None:
            with Image.open(io.BytesIO(image)) as img:
                self.mono_depth[sha] = np.full((img.height, img.width), depth_m)
        return image

    def interactive(self) -> FakeBackend:
        """Itself, its interactive calls counted (a dry run's)."""
        self.interactive_calls = getattr(self, "interactive_calls", 0) + 1
        return self

    def require_inference(self) -> None:
        from oh_my_slam.service.errors import ApiError

        if not self.ready:
            raise ApiError("inference_unavailable", "down (test)")

    def infer(self, image: Path, K: Intrinsics, gravity: bool = False,
              ignore: np.ndarray | None = None) -> Mono:
        """Monocular depth: ``mono_depth`` of the image's bytes (times ``mono_scale``), else a
        flat 2 m; the retrieval descriptor ``descriptors`` gives; up when asked."""
        from oh_my_slam.service.errors import ApiError

        self.infers.append((image.name, gravity))
        self.infer_ignores.append(ignore)
        self.received.append(image.read_bytes())
        if self.infer_error:
            raise ApiError("inference_unavailable", "down (test)")
        sha = hashlib.sha256(image.read_bytes()).hexdigest()
        d = self.mono_depth.get(sha, self.other_depth)
        depth = (np.full((K.height, K.width), 2.0) if d is None else d * self.mono_scale)
        if depth.shape != (K.height, K.width):  # a depth grid smaller than the image
            K = K.resized(depth.shape[1], depth.shape[0])
        up = self._up(sha) if gravity else None
        return Mono(depth.astype(np.float32), K, self.descriptors.get(sha), up,
                    up if self.image_up is None else np.asarray(self.image_up, np.float64))

    def _up(self, sha: str) -> np.ndarray:
        up = self.ups.get(sha) if self.up is None else self.up
        if up is None and sha in self.truth:
            up = self.truth[sha][2, :3]  # T_world_cam's rotation, transposed, times z
        return np.asarray((0.0, -1.0, 0.0) if up is None else up, np.float64)

    def mv_add(self, image: bytes, T: np.ndarray) -> None:
        sha = hashlib.sha256(image).hexdigest()
        self.mv_pose[sha] = T
        self.mv_thumbs[sha] = _thumb(image)

    def _mv_sha(self, path: Path) -> str:
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in self.mv_pose or not self.mv_thumbs:
            return sha
        t = _thumb(data)
        best = max(self.mv_thumbs, key=lambda k: float((self.mv_thumbs[k] * t).sum()))
        return best if float((self.mv_thumbs[best] * t).sum()) > 0.99 else sha

    def geometry_views(self, images: list[Path], intrinsics: list[Intrinsics],
                       poses: list[np.ndarray | None], out_dir: Path) -> list[MvView]:
        from oh_my_slam.service.errors import ApiError

        self.mv_calls.append([p.name for p in images])
        if self.mv_oom is not None and len(images) > self.mv_oom:
            raise ApiError("out_of_memory", "out of memory (test)")
        shas = [self._mv_sha(p) for p in images]
        Ts = [self.mv_pose.get(h, self.truth.get(h, np.eye(4))) for h in shas]
        ref = np.linalg.inv(Ts[0])
        out = []
        for h, T, K in zip(shas, Ts, intrinsics, strict=True):
            rel = ref @ T
            rel[:3, 3] *= self.mv_scale
            d = self.mono_depth.get(h)
            depth = np.full((K.height, K.width), 2.0) if d is None else d
            out.append(MvView(rel, (depth * self.mv_scale).astype(np.float32), K.K()))
        return out

    def joint_views(self, engine: str, images: list[Path], intrinsics: list[Intrinsics],
                    out_dir: Path, stop: Any = None) -> list[MvView]:
        self.joint_calls.append([p.name for p in images])
        if self.joint_error is not None:
            raise self.joint_error
        out = self.geometry_views(images, intrinsics, [None] * len(images), out_dir)
        self.mv_calls.pop()
        for v in out:
            v.fx_px = self.joint_fx
        return out

    def detect(self, image: Path, grid: tuple[int, int], labels: Any = (),
               min_score: float | None = None, defaults: bool = True) -> list[Any]:
        from oh_my_slam.segmentation.api import Detection
        from oh_my_slam.service.errors import ApiError

        self.detected.append((image.name, grid))
        self.received.append(image.read_bytes())
        self.prompted.append(list(labels))
        self.asked.append((min_score or 0.0, defaults))
        if self.detect_error:
            raise ApiError("inference_unavailable", "down (test)")
        out = []
        for d in self.detections.get(hashlib.sha256(image.read_bytes()).hexdigest(),
                                     self.other_detections):
            if min_score is not None and d.score < min_score:
                continue
            m = cv2.resize(d.mask.astype(np.uint8), grid, interpolation=cv2.INTER_NEAREST) > 0
            sx, sy = grid[0] / d.mask.shape[1], grid[1] / d.mask.shape[0]
            b = d.box
            out.append(Detection(d.label, d.score, d.source, m,
                                 (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy)))
        return out

    def look_closer(self, image: Path, regions: list[Any], dets: list[Any],
                    grid: tuple[int, int], labels: Any = ()) -> list[Any]:
        """``closer(image, regions, dets)``: a test's closer look (the detections as they are by
        default)."""
        self.looked.append((image.name, [r.box for r in regions]))
        return list(self.closer(image, regions, dets))

    def read(self, mapper_dir: Path) -> InternalMap:
        from oh_my_slam.service.backend import read_anchored

        m = read_anchored(mapper_dir)
        if self.cloud is not None:
            m.cloud = lambda: self.cloud
        if self.objects:
            m.objects = lambda: self.objects
        return m

    def terminate(self) -> None:
        pass


class FakeInference:
    def __init__(self, state: str = "ready") -> None:
        self.value = state

    def state(self) -> dict[str, Any]:
        return {"state": self.value, "device": "mps", "memory_used_gb": 1.0,
                "memory_cap_gb": 20.0, "error": None}


def multipart(request: dict[str, Any], files: dict[str, bytes],
              extra: tuple[tuple[str, bytes], ...] = ()) -> tuple[bytes, str]:
    """A multipart/form-data body and its content type (``extra`` parts may repeat a name)."""
    boundary = "----omsboundary7MA4YWxkTrZu0gW"
    out = io.BytesIO()
    for name, data, ctype in [("request", json.dumps(request).encode(), "application/json"),
                              *((n, d, "application/octet-stream") for n, d in files.items()),
                              *((n, d, "application/octet-stream") for n, d in extra)]:
        out.write(f"--{boundary}\r\n".encode())
        out.write(f'Content-Disposition: form-data; name="{name}"; filename="{name}"\r\n'.encode())
        out.write(f"Content-Type: {ctype}\r\n\r\n".encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def named(request: Any, files: dict[str, bytes]) -> dict[str, bytes]:
    """The files a request's ``PartName`` fields (``image``, ``depth``, ``ignore_mask``, at any
    depth) name: a request sends no other part (api.md §1)."""
    names: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("image", "depth", "ignore_mask") and isinstance(v, str):
                    names.add(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(request)
    return {k: v for k, v in files.items() if k in names}
