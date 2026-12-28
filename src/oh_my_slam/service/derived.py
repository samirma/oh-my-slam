"""What the grid, points and locate reads need of a map's state, derived once, before the commit
that makes it takes effect.

In the state's own folder (``store.State.derived``):

* ``volume.npz`` — the occupancy volume (``mapping.navgrid.Volume``): that of the state before it
  plus the rays of its frames that are new or moved (all of them again when a stored frame moved);
* ``cloud.npz`` — the fused cloud in the map frame (``xyz`` float32, ``rgb``, ``object_id``);
* ``locate.npz`` — per keyframe, the map-frame points of its keypoints and, for a keyframe
  with a sensor depth image, that depth on a reduced grid (``s<i>``, oms/2.17: what a locate
  query's own depth is tested against);
* ``meta.json`` — the floor, door positions and objects in the map frame (written last: a state is
  derived once it exists);
* ``features/<key>.npz`` — each keyframe image's SIFT keypoints and descriptors, those of the
  state before it cloned.

``Derived`` subscribes to ``Store.preparing`` and derives each new state in the job, before the
map names it (``prepare``): the files above, its locate index (``index``, built once) and the
answers of the ``prepared`` hooks (the objects read's, with the default grid it uses), so a read
never waits for a derivation and no locate builds an index (high_level_spec.md §8). A state's
loaded parts and read answers stay in memory (``DerivedState``) until the store deletes it
(``Store.dropped``). Derivations of one state are serialised by that state's own lock; a state
that preparation did not derive (an error) is derived by its first read.

Everything it needs comes through two interfaces: the state's record (``frames[]`` with ``name``,
``camera_id``, ``internal``, ``T_map_cam``, ``sigma_pos_m``, ``sigma_rot_deg``, ``sha256``;
``sim3``; ``floor_z_m``) and its mapper map read by the backend (``backend.InternalMap``:
``depth``, ``image``, ``cloud``, ``objects`` by internal frame name)."""

from __future__ import annotations

import functools
import hashlib
import io
import json
import math
import queue
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.atomic import atomic_write_bytes, atomic_write_json
from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M
from oh_my_slam.core.errors import OhMySlamError
from oh_my_slam.core.images import on_grid
from oh_my_slam.core.log import get_logger
from oh_my_slam.mapping import navgrid, relocalize
from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.mapping.anchored import AnchoredMap, recorded_scale_sigma, valid_depth
from oh_my_slam.mapping.anchored_objects import (
    CARVE_GROW_M,
    Clearing,
    seen_through,
    witness,
)
from oh_my_slam.reconstruction.pointcloud import pixel_points
from oh_my_slam.segmentation.api import DOOR_LABEL, door_leaf
from oh_my_slam.service.backend import InternalMap
from oh_my_slam.service.cameras import Camera
from oh_my_slam.service.store import (
    DEPTH_UNUSED,
    NO_STAND,
    OWN_SCALE_SIGMA,
    State,
    Store,
    clone_tree,
    cloud_box,
)

log = get_logger("oh_my_slam.service.derived")

FEATURES = "features"  # the folder of the keyframes' features
ANSWERS = 16  # read answers kept per state (grid parameters, objects)
DEFAULT_CAMERA_HEIGHT_M = 1.0  # a map with no floor at all: this far below its lowest camera


@dataclass
class DerivedState:
    """A derived state, its parts loaded on first use."""

    state: State
    meta: dict[str, Any]
    stands: list[navgrid.Stand]
    _volume: navgrid.Volume | None = None
    _cloud: dict[str, NDArray[Any]] | None = None
    _box: dict[str, list[float]] | None = None
    _index: relocalize.Index | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # read answers by key (``answer``) and the locks that compute each once
    _answers: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    _answer_locks: dict[Any, threading.Lock] = field(default_factory=dict)
    _index_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def name(self) -> str:
        return self.state.map

    @property
    def record(self) -> dict[str, Any]:
        return self.state.record

    @property
    def dir(self) -> Path:
        return self.state.derived

    @property
    def floor_z(self) -> float:
        return float(self.meta["floor_z"])

    @property
    def floor_sigma(self) -> float:
        """The floor's height sigma (a state derived before oms/2.2: the default)."""
        return float(self.meta.get("floor_sigma", FLOOR_SIGMA_DEFAULT_M))

    def answer(self, key: Any, compute: Callable[[], Any]) -> Any:
        """A read's answer of this state for ``key`` (its parameters): computed once, by the
        first read that needs it (the others wait for it), then kept (the ``ANSWERS`` most
        recent keys)."""
        with self._lock:
            if key in self._answers:
                self._answers.move_to_end(key)
                return self._answers[key]
            lock = self._answer_locks.setdefault(key, threading.Lock())
        with lock:
            with self._lock:
                if key in self._answers:
                    return self._answers[key]
            out = compute()
            with self._lock:
                self._answers[key] = out
                while len(self._answers) > ANSWERS:
                    gone, _ = self._answers.popitem(last=False)
                    self._answer_locks.pop(gone, None)
            return out

    def volume(self) -> navgrid.Volume:
        with self._lock:
            if self._volume is None:
                self._volume = navgrid.Volume.from_bytes((self.dir / "volume.npz").read_bytes())
            return self._volume

    def cloud(self) -> dict[str, NDArray[Any]]:
        with self._lock:
            if self._cloud is None:
                p = self.dir / "cloud.npz"
                if p.exists():
                    z = np.load(p)
                    self._cloud = {k: z[k] for k in ("xyz", "rgb", "object_id")}
                else:
                    self._cloud = {"xyz": np.zeros((0, 3), np.float32),
                                   "rgb": np.zeros((0, 3), np.uint8),
                                   "object_id": np.zeros(0, np.uint32)}
            return self._cloud

    def box(self) -> dict[str, list[float]]:
        """The cloud's box (``cloud_box``), computed once: the console reads it every 2 s."""
        if self._box is None:
            self._box = cloud_box(self.cloud()["xyz"])
        return self._box

    @functools.cached_property
    def placer(self) -> AnchoredMap | None:
        """What places a locate frame's prior in the state (api.md §6, oms/2.18): its mapper
        map's drift estimate and prior scale; None without them (priors used as sent)."""
        return AnchoredMap.priors_only(self.state.mapper)


def sensor_grid(f: dict[str, Any], internal: InternalMap | None, sim: Sim3
                ) -> NDArray[np.float32] | None:
    """A state's frame's sensor depth image in map metres on the locate index's reduced grid
    (``relocalize.reduced_depth``), its ignored pixels without value (api.md §6 "Query depth",
    oms/2.17); None for a frame without one (monocular, a depth left unused, or none stored)."""
    if f.get("depth_kind") != "sensor" or f.get(DEPTH_UNUSED) or internal is None \
            or not f.get("internal"):
        return None
    raw = internal.depth(f["internal"])
    if raw is None:
        return None
    d = np.asarray(raw, np.float32) * np.float32(sim.s)
    ignore = on_grid(internal.ignore(f["internal"]), d.shape)
    if ignore is not None:
        d = np.where(ignore, np.float32(0.0), d)
    return relocalize.reduced_depth(d)


def _occupies(f: dict[str, Any]) -> bool:
    """Whether a state's frame feeds occupancy and heights: confirmed by the images, or kept at
    its prior under the too-close exception (``content``, api.md §4), and not left out by the
    height gate (``height_inconsistent``) or the floor check (``floor_inconsistent``, map.md
    §2)."""
    if f.get("height_inconsistent") or f.get("floor_inconsistent"):
        return False
    return f.get("pose_state") != "kept_at_prior" or bool(f.get("content"))


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def yaw_of(R: NDArray[Any]) -> float:
    """The yaw (deg, in (-90, 90]) of an upright box's x axis."""
    a = math.degrees(math.atan2(float(R[1][0]), float(R[0][0])))
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


class Derived:
    def __init__(self, store: Store, read_map: Callable[[Path], InternalMap]) -> None:
        self.store = store
        self.read_map = read_map
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._states: dict[str, DerivedState] = {}  # by state id
        self._state_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self._pairs: dict[tuple[str, str], NDArray[np.int64]] = {}  # keyframe matches by image
        # what preparation also computes for each state (the objects read's answer:
        # ``objects.content``)
        self.prepared: list[Callable[[DerivedState], Any]] = []
        # what the worker computes for a map's state once it is committed (the grids last asked
        # for: ``app``); no job or commit waits for it
        self.published: list[Callable[[DerivedState], Any]] = []
        store.preparing.append(self.prepare)
        store.listeners.append(self._queue.put)
        store.dropped.append(self.forget)

    # -- worker ---------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._work, name="oms-derived", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout)
            self._thread = None

    def _work(self) -> None:
        while (name := self._queue.get()) is not None:
            try:
                with self.store.reading_if_any(name) as state:  # None: deleted meanwhile
                    if state is not None:
                        ds = self.get(state)  # derived now if preparation did not
                        self.index(ds)
                        for hook in self.published:
                            hook(ds)
            except Exception:
                log.exception("deriving map %s failed", name)

    def prepare(self, state: State, base: State | None) -> None:
        """A state derived before the map names it: its files, extending those of ``base``, the
        state it replaces, its locate index and the ``prepared`` hooks' answers."""
        ds = self.get(state, base)
        self.index(ds)
        for hook in self.prepared:
            try:
                hook(ds)
            except Exception:
                log.exception("preparing map %s: a read answer failed", state.map)

    def forget(self, sid: str) -> None:
        """A state was deleted: out of memory too."""
        with self._lock:
            self._states.pop(sid, None)
            self._state_locks.pop(sid, None)

    # -- reads ----------------------------------------------------------------------------------

    def get(self, state: State, base: State | None = None) -> DerivedState:
        """A state its caller holds (``Store.reading``), derived (now, if it was not yet)."""
        with self._lock:
            lock = self._state_locks.setdefault(state.id, threading.Lock())
        with lock:  # held by a derivation of this state only
            with self._lock:
                ds = self._states.get(state.id)
            if ds is None:
                meta = state.derived / "meta.json"
                if not meta.exists():
                    self._derive(state, base)
                ds = DerivedState(state, json.loads(meta.read_text()),
                                  self._stands(state.record, state.cameras))
                with self._lock:
                    self._states[state.id] = ds
            return ds

    def _stands(self, record: dict[str, Any], cams: dict[str, Any]) -> list[navgrid.Stand]:
        """The state's camera stands (map.md §6 free-by-rule cells): every frame's, those whose
        content is withheld included, but a frame kept at a prior its images contradict
        (``NO_STAND``, P30b/P30c)."""
        out = []
        for f in record["frames"]:
            cam = cams.get(f["camera_id"])
            if cam is None or f.get(NO_STAND):
                continue
            c = Camera.from_json(cam)
            K = c.canonical()
            h = f.get("height_above_floor_m", c.height_above_floor_m)
            out.append(navgrid.Stand(np.asarray(f["T_map_cam"], np.float64), K.K(), K.width,
                                     K.height, None if h is None else float(h)))
        return out

    # -- derivation -----------------------------------------------------------------------------

    def _read(self, state: State) -> InternalMap | None:
        """The state's mapper map, None when it cannot be read."""
        try:
            return self.read_map(state.mapper)
        except (OSError, OhMySlamError):
            return None

    @staticmethod
    def _base_volume(base: State | None) -> navgrid.Volume:
        """The volume of the state before, which this one extends; an empty one when there is
        none or it holds no surface heights (derived before oms/2.4, no ``hit_dz``): this
        state's is then rebuilt from all its frames, so its grid classifies by the surfaces'
        heights, never by voxel centres (map.md §6 Floor band)."""
        p = None if base is None else base.derived / "volume.npz"
        if p is None or not p.exists():
            return navgrid.Volume()
        vol = navgrid.Volume.from_bytes(p.read_bytes())
        return vol if vol.hit_dz is not None else navgrid.Volume()

    def _derive(self, state: State, base: State | None) -> None:
        """Derive a state into its folder (meta.json last) from its record, its mapper map and
        its cameras, extending what ``base`` holds."""
        record, vdir = state.record, state.derived
        sim = Sim3.from_dict(record["sim3"])
        internal = self._read(state)
        cams = {cid: Camera.from_json(c) for cid, c in state.cameras.items()}
        frames = [f for f in record["frames"] if f.get("camera_id") in cams]
        if base is not None and (base.derived / FEATURES).exists():
            clone_tree(base.derived / FEATURES, vdir / FEATURES)
        vol = self._base_volume(base)
        by_name = {f["name"]: f for f in frames}
        stale = [k for k, T in vol.frames.items()
                 if k not in by_name or not _occupies(by_name[k])
                 or navgrid.pose_moved(T, np.asarray(
                     by_name[k]["T_map_cam"]).reshape(-1).tolist())]
        depth_of: dict[str, NDArray[np.float32] | None] = {}

        def depth(f: dict[str, Any]) -> NDArray[np.float32] | None:
            if f["name"] not in depth_of:
                d = None
                if internal is not None and f.get("internal"):
                    raw = internal.depth(f["internal"])
                    if raw is not None:
                        d = (np.asarray(raw, np.float32) * np.float32(sim.s))
                depth_of[f["name"]] = d
            return depth_of[f["name"]]

        def usable(f: dict[str, Any]) -> NDArray[np.bool_] | None:
            """The pixels of a frame's depth that give grid evidence, None without any: occupancy
            and heights come only from image-confirmed frames; a kept frame counts for the
            free-by-rule cells alone (``_stands``, map.md §6), but for the too-close exception
            (api.md §4: its depth in the valid range, at its prior)."""
            d = depth(f) if _occupies(f) else None
            if d is None:
                return None
            ok: NDArray[np.bool_] = valid_depth(d) if f.get("content") else d > 0
            return ok if ok.any() else None

        # the places the updates cleared (map.md §5 "Movement and removal"), those the volume
        # has not cleared yet: what each witness sees through, once its own frame is in, but for
        # what later frames show there. A frame to add from before a witness it has cleared by
        # (re-registered since) would bring back what stood there: the volume is rebuilt
        cleared = [Clearing.from_json(c) for c in record.get("cleared", [])]
        centres = {f["internal"]: np.asarray(f["T_map_cam"], np.float64)[:3, 3]
                   for f in frames if f.get("internal")}
        done = {k for c in cleared[:vol.cleared] for k in c.frames}
        upto = max((i for i, f in enumerate(frames) if f.get("internal") in done), default=0)
        if stale or any(f["name"] not in vol.frames and usable(f) is not None
                        for f in frames[:upto]):
            vol = navgrid.Volume()
        # where the cameras that give it evidence stood (map.md §3 "contributing"), whatever
        # disc a request asks for; without a floor, their own cells (and the disc of a camera
        # whose height was sent)
        stands = self._stands(
            {"frames": [f for f in frames if f["name"] in vol.frames or usable(f) is not None]},
            state.cameras)
        floor_z = record.get("floor_z_m")
        stood = navgrid.stood_places(stands, math.inf if floor_z is None else float(floor_z))

        def surface(f: dict[str, Any]) -> NDArray[np.int64]:
            """The volume's voxels (flat index) that a frame's depth has a surface in."""
            d, ok = depth(f), usable(f)
            assert d is not None and ok is not None  # it is in the volume
            K = cams[f["camera_id"]].canonical().resized(d.shape[1], d.shape[0])
            pts, _ = pixel_points(d, K, ok)
            T = np.asarray(f["T_map_cam"], np.float64)
            at, inside = vol._index(pts @ T[:3, :3].T + T[:3, 3])
            return at[inside]

        for i, f in enumerate(frames):
            ok = None if f["name"] in vol.frames else usable(f)
            d = depth_of.get(f["name"])
            if ok is not None and d is not None:
                K = cams[f["camera_id"]].canonical().resized(d.shape[1], d.shape[0])
                assert internal is not None  # its depth came from it
                rel = internal.depth_rel(f["internal"]) or navgrid.MONO_DEPTH_REL
                # in the order of addition: what a later frame contradicts is removed (map.md §3)
                vol.integrate(f["name"], d, K.K(), np.asarray(f["T_map_cam"], np.float64), ok, rel,
                              float(f.get("sigma_pos_m") or 0.0), stood)
            for c in cleared[vol.cleared:]:
                if f.get("internal") in c.frames and (d := depth(f)) is not None \
                        and not vol.empty:
                    K = cams[f["camera_id"]].canonical().resized(d.shape[1], d.shape[0])
                    saw = witness(f["internal"], np.asarray(f["T_map_cam"], np.float64), K, d)
                    at, P = vol.hits()
                    at = at[seen_through(c.place(centres), [saw], P,
                                         max(CARVE_GROW_M, vol.voxel / math.sqrt(2)))]
                    for later in frames[i + 1:]:
                        if len(at) and later["name"] in vol.frames:
                            at = at[~np.isin(at, surface(later))]
                    vol.unhit(at)
        vol.cleared = len(cleared)
        # every camera stands inside the grid, even one whose depth gave nothing (all unknown)
        # (a frame kept at a prior its images contradict stands nowhere: map.md §6, P30b)
        placed = [f for f in frames if not f.get(NO_STAND)]
        C: NDArray[np.float64] = np.array(
            [np.asarray(f["T_map_cam"])[:3, 3] for f in placed]) if placed else np.zeros((1, 3))
        vol.ensure(C.min(0) - np.array([0.0, 0.0, navgrid.BELOW_CAMERA_M]),
                   C.max(0) + np.array([0.0, 0.0, navgrid.ABOVE_CAMERA_M]))
        vdir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(vdir / "volume.npz", vol.to_bytes())
        # the cloud, in the map frame
        cloud = internal.cloud() if internal is not None else None
        if cloud is not None and len(cloud.xyz):
            buf = io.BytesIO()
            np.savez(buf, xyz=sim.point(np.asarray(cloud.xyz, np.float64)).astype(np.float32),
                     rgb=cloud.rgb, object_id=cloud.object_id)
            atomic_write_bytes(vdir / "cloud.npz", buf.getvalue())
        # keyframe features and their points: triangulated with the stored poses, else depth
        kfs: list[relocalize.Keyframe] = []
        keys: dict[str, str] = {}
        sensor: dict[int, NDArray[np.float32]] = {}
        for f in frames:
            if f.get("pose_state") == "kept_at_prior" or f.get("depth_suspect"):
                # a pose the images did not confirm, or a keyframe the depth consistency marked
                # suspect (map.md §4, oms/2.16): never a locate reference
                continue
            img = internal.image(f["internal"]) if internal is not None and f.get("internal") \
                else None
            if img is None or not img.exists():
                continue
            # no keypoint on its ignored pixels (map.md §2): the mask is part of the key
            ignore = internal.ignore(f["internal"]) if internal is not None else None
            key = f"{f.get('sha256') or _sha_file(img)}-{relocalize.FEATURES_TAG}"
            if ignore is not None and ignore.any():
                key += "-m" + hashlib.sha256(np.packbits(ignore).tobytes()).hexdigest()[:12]
            feat = self._features(vdir, key, img, ignore)
            if feat is None:
                continue
            uv, desc, w, h = feat
            Kf = cams[f["camera_id"]].canonical().resized(w, h).K()
            T = np.asarray(f["T_map_cam"], np.float64)
            # a keyframe the floor check did not judge: its features without its depth, which
            # lifts no located frame (api.md §6, P30d)
            kfs.append(relocalize.Keyframe(f["name"], T, Kf, uv, desc, relocalize.keyframe_points(
                uv, Kf, None if f.get(DEPTH_UNUSED) else depth(f), T)))
            keys[f["name"]] = key
            grid = sensor_grid(f, internal, sim)
            if grid is not None:
                sensor[len(kfs) - 1] = grid

        def pair(i: int, j: int) -> NDArray[np.int64]:
            k = (keys[kfs[i].name], keys[kfs[j].name])
            with self._lock:
                hit = self._pairs.get(k)
            if hit is None:
                hit = relocalize._pair(kfs[i], kfs[j])
                with self._lock:
                    self._pairs[k] = hit
            return hit

        points, lifted = relocalize.triangulated(kfs, pair)
        buf = io.BytesIO()
        # the points, and which of them are lifted from the stored depth as it is (api.md §6
        # "Reference scale", oms/2.12)
        arrays: dict[str, Any] = {f"p{i}": p for i, p in enumerate(points)}
        arrays.update({f"l{i}": m for i, m in enumerate(lifted)})
        # the keyframes' sensor depth (oms/2.17); ``sensor`` marks an index that says
        arrays.update({f"s{i}": g.astype(np.float16) for i, g in sensor.items()})
        arrays["sensor"] = np.ones(1, np.uint8)
        np.savez(buf, **arrays)
        atomic_write_bytes(vdir / "locate.npz", buf.getvalue())
        # the floor: the state's one estimate (map.md §5), which its objects used, when its
        # record holds it (``floor_sigma_m``: oms/2.2 records); for an older record, the plane of
        # the volume's flat points below the cameras that the record's floor names — else the
        # lowest; else the record's; else from the camera heights
        # (a flat floor's 0 is its spread: map.md §6 Floor sigma; the default only without one)
        floor_sigma = FLOOR_SIGMA_DEFAULT_M if record.get("floor_sigma_m") is None \
            else float(record["floor_sigma_m"])
        floor = record.get("floor_z_m") if "floor_sigma_m" in record else None
        if floor is None and frames:
            floor = vol.estimate_floor(float(C[:, 2].min()), record.get("floor_z_m"))
        if floor is None:
            floor = record.get("floor_z_m")
        if floor is None:
            heights = [np.asarray(f["T_map_cam"])[2, 3] - cams[f["camera_id"]].height_above_floor_m
                       for f in frames if cams[f["camera_id"]].height_above_floor_m is not None]
            floor = float(np.median(heights)) if heights else (
                min(np.asarray(f["T_map_cam"])[2, 3] for f in frames) - DEFAULT_CAMERA_HEIGHT_M
                if frames else 0.0)
        objects = []
        for o in (internal.objects() if internal is not None else []):
            R = np.asarray(o.get("R") or np.eye(3), np.float64)
            size = np.asarray(o.get("size") or [0.0, 0.0, 0.0], np.float64) * sim.s
            objects.append({"id": o.get("id"), "label": o["label"],
                            "centre_m": sim.point(np.asarray(o["center"], np.float64)).tolist(),
                            "size_m": size.tolist(), "yaw_deg": yaw_of(sim.R @ R)})
        atomic_write_json(vdir / "meta.json", {
            "floor_z": float(floor), "floor_sigma": floor_sigma, "objects": objects,
            "doors": [o["centre_m"][:2] for o in objects if "door" in o["label"].lower()],
            # the door leaves a passage names (map.md §5-§6): door objects shaped as leaves
            "door_leaves": [{k: o[k] for k in ("id", "centre_m", "size_m", "yaw_deg")}
                            for o in objects if o["label"].lower() == DOOR_LABEL and o.get("id")
                            and door_leaf(o["size_m"])],
            "keyframes": [k.name for k in kfs], "keys": keys})

    @staticmethod
    def _features(vdir: Path, key: str, img: Path, ignore: NDArray[np.bool_] | None = None
                  ) -> tuple[NDArray[np.float32], NDArray[np.uint8], int, int] | None:
        p = vdir / FEATURES / f"{key}.npz"
        if p.exists():
            z = np.load(p)
            return z["uv"], z["desc"], int(z["size"][0]), int(z["size"][1])
        import cv2

        gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return None
        mask = on_grid(ignore, gray.shape)
        uv, desc = relocalize.extract(np.asarray(gray, np.uint8), mask)
        buf = io.BytesIO()
        np.savez(buf, uv=uv, desc=desc, size=np.array([gray.shape[1], gray.shape[0]]))
        atomic_write_bytes(p, buf.getvalue())
        return uv, desc, gray.shape[1], gray.shape[0]

    # -- locate index ---------------------------------------------------------------------------

    def _sensor_grids(self, dv: DerivedState) -> dict[str, NDArray[np.float32]]:
        """The sensor depth of a state's keyframes (``sensor_grid``) from its mapper map, for a
        locate index written before oms/2.17."""
        internal = self._read(dv.state)
        if internal is None:
            return {}
        sim = Sim3.from_dict(dv.record["sim3"])
        by_name = {f["name"]: f for f in dv.record["frames"]}
        out = {}
        for kname in dv.meta["keyframes"]:
            grid = sensor_grid(by_name[kname], internal, sim)
            if grid is not None:
                out[kname] = grid
        return out

    def index(self, dv: DerivedState) -> relocalize.Index:
        """The state's locate index, built once (the first caller builds it, the others wait):
        at commit by ``prepare``, else by the worker or the first locate."""
        with dv._index_lock:
            if dv._index is None:
                dv._index = self._build_index(dv)
            return dv._index

    def _build_index(self, dv: DerivedState) -> relocalize.Index:
        cams = {cid: Camera.from_json(c) for cid, c in dv.state.cameras.items()}
        z = np.load(dv.dir / "locate.npz")
        by_name = {f["name"]: f for f in dv.record["frames"]}
        # the scale sigma of the state's stored depth (api.md §6 "Reference scale", oms/2.12):
        # the map's, or a monocular keyframe's own
        scale = recorded_scale_sigma(str(dv.record["scale_source"]),
                                     dv.record["scale_sigma_rel"])
        # the keyframes' sensor depth: from the index, else (an index written before oms/2.17)
        # from the state's mapper map
        sensor = {kname: z[f"s{i}"].astype(np.float32)
                  for i, kname in enumerate(dv.meta["keyframes"]) if f"s{i}" in z.files} \
            if "sensor" in z.files else self._sensor_grids(dv)
        kfs = []
        for i, kname in enumerate(dv.meta["keyframes"]):
            f = by_name[kname]
            z_f = np.load(dv.dir / FEATURES / f"{dv.meta['keys'][kname]}.npz")
            uv, desc = z_f["uv"], z_f["desc"]
            w, h = int(z_f["size"][0]), int(z_f["size"][1])
            kfs.append(relocalize.Keyframe(
                kname, np.asarray(f["T_map_cam"], np.float64),
                cams[f["camera_id"]].canonical().resized(w, h).K(), uv, desc, z[f"p{i}"],
                float(f.get("sigma_pos_m") or 0.0), float(f.get("sigma_rot_deg") or 0.0),
                f.get("depth_kind") == "sensor", f.get("height_sigma_m"),
                f.get("pose_state", "fused") != "kept_at_prior",
                float(f.get(OWN_SCALE_SIGMA, scale)),
                # a locate index written before oms/2.12 does not say: every point lifted
                z[f"l{i}"] if f"l{i}" in z.files else None))
            grid = sensor.get(kname)
            if grid is not None:
                kfs[-1].sensor = grid
                kfs[-1].sensor_K = cams[f["camera_id"]].canonical().resized(
                    grid.shape[1], grid.shape[0]).K()
        # its map floor (api.md §6 "Floor points", oms/2.13): only a state whose record holds one
        idx = relocalize.Index(kfs, None if dv.record.get("floor_z_m") is None
                               else (dv.floor_z, dv.floor_sigma),
                               0.0 if dv.record["scale_source"] == "monocular" else scale)
        idx.prepare()  # its nearest-neighbour index too: the first locate does not build it
        return idx
