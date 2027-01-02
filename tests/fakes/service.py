"""Test doubles of the service's backend (``oh_my_slam.service.backend.Backend``) and helpers to
build update requests.

``FakeBackend`` plays the inference server: each image's bytes name its true camera pose in a
world frame (``truth``), its depth and its detections. Its multi-view answer has the true poses, so
every image it was given (``add``) holds together with every other one, and no other image does."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping.placement import natural_key
from oh_my_slam.reconstruction.multiview import Answer
from oh_my_slam.segmentation.api import normalize_label
from oh_my_slam.service.backend import Cloud, InternalMap, Mono
from oh_my_slam.service.store import State, Store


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
        rec = copy.deepcopy(now.record)
        change(rec)
        masks = {c: (d, now.mask(c) or b"") for c, d in rec["masks"].items()}
        with store.reading_if_any(to or name) as base:
            at = store.commit(to or name, base, rec, now.mapper, now.objects(), rec["cameras"],
                              masks)
    assert at is not None
    return at


def commit(store: Store, name: str, rec: dict[str, Any], cameras: dict[str, Any] | None = None,
           masks: dict[str, tuple[str, bytes]] | None = None) -> str:
    """Commit a state without content: its record as given, an empty mapper map, no object."""
    mapper = store.work / uuid.uuid4().hex
    mapper.mkdir()
    with store.reading_if_any(name) as base:
        at = store.commit(name, base, rec, mapper, {"objects": [], "surfaces": []}, cameras, masks)
    assert at is not None
    mapper.rmdir()
    return at


def written_by(store: Store, name: str, version: str) -> None:
    """Make the map one that a service of the schema ``version`` wrote."""
    for path in (state(store, name).dir / "state.json", store.dir(name) / "map.json"):
        path.write_text(json.dumps({**json.loads(path.read_text()), "schema": version}))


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
    """A sharp JPEG with few features (a hundred or two), which no other seed's image matches."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for _ in range(60):
        x, y = (int(v) for v in rng.integers(10, [w - 40, h - 40]))
        a, b = (int(v) for v in rng.integers(12, 34, 2))
        cv2.rectangle(img, (x, y), (x + a, y + b), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def plain(w: int = 320, h: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 198, 190)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def listed_objects(monkeypatch: Any, backend: FakeBackend) -> None:
    """Every commit lists ``backend.objects``: the images show none to detect."""
    from oh_my_slam.mapping.map_objects import ObjectMap

    def records(self: ObjectMap) -> dict[str, Any]:
        return {"surfaces": [], "objects": [
            {"id": o["id"], "label": o["label"], "detected_as": [], "score": o.get("score", 0.8),
             "centre_m": o["center"], "size_m": o["size"], "yaw_deg": 0.0, "sigma_centre_m": 0.02,
             "extent_seen": {a: "full" for a in "xyz"}, "mean_rgb": [200, 40, 40],
             "detection_votes": o.get("votes", []), "state": "confirmed", "moved_from_m": None,
             "supported_by": None, "inside_of": None}
            for o in backend.objects]}

    monkeypatch.setattr(ObjectMap, "records", records)


def placed_at_truth(monkeypatch: Any, backend: FakeBackend) -> None:
    """A map's frame is that of the poses ``FakeBackend.add`` was given, for the tests of what the
    service does with a map: its first image stands where they say, and the others with it. Of
    ``backend`` alone: the services of several fixtures live side by side."""
    from oh_my_slam.service import update

    real = update.register

    def register(fm: Any, photos: Any, models: Any) -> Any:
        out = real(fm, photos, models)
        placed = [p.keyframe for p in out.placed.values() if p.keyframe is not None]
        if not fm.keyframes and placed and models.backend is backend:
            first = min(placed, key=lambda k: natural_key(k.name))
            onto = backend.truth[backend.known(first.path) or ""] @ np.linalg.inv(first.T)
            for k in placed:
                k.T = onto @ k.T
        return out

    monkeypatch.setattr(update, "register", register)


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
    infers: list[tuple[str, bool]] = field(default_factory=list)
    infer_ignores: list[np.ndarray | None] = field(default_factory=list)
    infer_error: bool = False
    # set: what every map's cloud and objects are (map frame), in place of the engine's own
    cloud: Cloud | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)  # center/R/size
    # the multi-view model (``views``): its unit in metres; the focal length it finds over the
    # image's width; the images each call held; what it raises; and by image (sha) a rotation (deg)
    # its last pass turns it by, without which every image added is placed at its truth
    unit: float = 0.5
    focal: float = 300.0 / 320.0
    calls: list[list[str]] = field(default_factory=list)
    views_error: Exception | None = None
    turned: dict[str, float] = field(default_factory=dict)
    thumbs: dict[str, np.ndarray] = field(default_factory=dict)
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
    scored: list[list[str]] = field(default_factory=list)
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
        self.thumbs[sha] = _thumb(image)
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
        flat 2 m; up when asked."""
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
        return Mono(depth.astype(np.float32), K, up,
                    up if self.image_up is None else np.asarray(self.image_up, np.float64))

    def _up(self, sha: str) -> np.ndarray:
        up = self.ups.get(sha) if self.up is None else self.up
        if up is None and sha in self.truth:
            up = self.truth[sha][2, :3]  # T_world_cam's rotation, transposed, times z
        return np.asarray((0.0, -1.0, 0.0) if up is None else up, np.float64)

    def known(self, path: Path) -> str | None:
        """The image added that a file shows (a keyframe's is encoded again), None: none."""
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in self.truth or not self.thumbs:
            return sha if sha in self.truth else None
        t = _thumb(data)
        best = max(self.thumbs, key=lambda k: float((self.thumbs[k] * t).sum()))
        return best if float((self.thumbs[best] * t).sum()) > 0.95 else None

    def views(self, images: list[Path], out_dir: Path,
              stop: Callable[[], bool] = lambda: False) -> list[Answer]:
        self.calls.append([p.name for p in images])
        if self.views_error is not None:
            raise self.views_error
        out = []
        for i, path in enumerate(images):
            sha = self.known(path)
            T = np.array(self.truth[sha] if sha else np.eye(4), np.float64)
            T[:3, 3] /= self.unit
            before = T.copy()
            deg = self.turned.get(sha or "", 0.0) if sha else 20.0 + 10.0 * i
            before[:3, :3] = before[:3, :3] @ pose(deg, 0, 0)[:3, :3].T @ pose(0, 0, 0)[:3, :3]
            depth = self.mono_depth.get(sha or "")
            if depth is None:
                with Image.open(path) as img:
                    depth = np.full((img.height // 4, img.width // 4), 2.0)
            depth = (np.where(depth > 0, depth, 10.0) / self.unit).astype(np.float32)
            out.append(Answer(before, T, self.focal * depth.shape[1], depth))
        return out

    def detect(self, image: Path, grid: tuple[int, int], labels: Any = (),
               min_score: float | None = None, defaults: bool = True, scored: Any = ()
               ) -> list[Any]:
        from oh_my_slam.service.errors import ApiError

        self.detected.append((image.name, grid))
        self.received.append(image.read_bytes())
        self.prompted.append(list(labels))
        self.asked.append((min_score or 0.0, defaults))
        self.scored.append(list(scored))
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
            out.append(replace(d, mask=m, box=(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy),
                               alternatives={normalize_label(k): d.alternatives.get(k, 0.0)
                                             for k in scored}))
        return out

    def look_closer(self, image: Path, regions: list[Any], dets: list[Any],
                    grid: tuple[int, int], labels: Any = ()) -> list[Any]:
        """``closer(image, regions, dets)``: a test's closer look (the detections as they are by
        default)."""
        self.looked.append((image.name, [r.box for r in regions]))
        return list(self.closer(image, regions, dets))

    def read(self, mapper_dir: Path) -> InternalMap:
        from oh_my_slam.service.backend import read_map

        m = read_map(mapper_dir)
        if self.cloud is not None:
            m.cloud = lambda: self.cloud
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
