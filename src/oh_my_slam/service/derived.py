"""What the grid and points reads need of a map's state, derived once, before the commit
that makes it takes effect.

In the state's own folder (``store.State.derived``):

* ``volume.npz`` — the occupancy volume (``mapping.navgrid.Volume``): that of the state before it
  plus the rays of its new frames;
* ``cloud.npz`` — the fused cloud in the map frame (``xyz`` float32, ``rgb``, ``object_id``);
* ``meta.json`` — the floor and the objects labelled door in the map frame (written last: a state is
  derived once it exists).

``Derived`` subscribes to ``Store.preparing`` and derives each new state in the job, before the
map names it (``prepare``): the files above and the answers of the ``prepared`` hooks (the objects
read's, with the default grid it uses), so a read never waits for a derivation
(high_level_spec.md §8). A state's loaded parts and read answers stay in memory
(``DerivedState``) until the store deletes it (``Store.dropped``). Derivations of one state are
serialised by that state's own lock; a state that preparation did not derive (an error) is derived
by its first read.

Everything it needs comes from the state's record (``frames[]`` with ``name``, ``camera_id``,
``internal``, ``T_map_cam``, ``sigma_pos_m``, ``contributes``, ``height_above_floor_m``;
``floor_z_m``, ``scale_source``) and its mapper map
read by the backend (``backend.InternalMap``)."""

from __future__ import annotations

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
from oh_my_slam.core.errors import OhMySlamError
from oh_my_slam.core.log import get_logger
from oh_my_slam.mapping import navgrid
from oh_my_slam.mapping.fused_map import FusedMap
from oh_my_slam.mapping.map_objects import (
    CARVE_GROW_M,
    Clearing,
    seen_through,
    witness,
)
from oh_my_slam.reconstruction.pointcloud import pixel_points
from oh_my_slam.segmentation.detect import DOOR_LABEL, normalize_label
from oh_my_slam.service.backend import InternalMap
from oh_my_slam.service.cameras import Camera
from oh_my_slam.service.labels import chosen_label
from oh_my_slam.service.store import State, Store

log = get_logger("oh_my_slam.service.derived")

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
    _fused: FusedMap | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # read answers by key (``answer``) and the locks that compute each once
    _answers: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    _answer_locks: dict[Any, threading.Lock] = field(default_factory=dict)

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
        """The floor's height sigma."""
        return float(self.meta["floor_sigma"])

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

    def fused(self) -> FusedMap:
        """Its mapper map, which locate places images on."""
        with self._lock:
            if self._fused is None:
                self._fused = FusedMap.load(self.state.mapper)
            return self._fused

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


def _stands(record: dict[str, Any], frames: list[dict[str, Any]], cams: dict[str, Any]
            ) -> list[navgrid.Stand]:
    """Where the cameras of a state's ``frames`` stand (map.md §6 "Where the robot stood is free";
    those whose content is withheld do too), with the heights sent for them on a map whose metres
    come from such heights: on another they change nothing (map.md §1 "Scale")."""
    sent = record["scale_source"] == "camera_height"
    out = []
    for f in frames:
        K = Camera.from_json(cams[f["camera_id"]]).canonical()
        out.append(navgrid.Stand(np.asarray(f["T_map_cam"], np.float64), K.K(), K.width, K.height,
                                 f["height_above_floor_m"] if sent else None))
    return out


class Derived:
    def __init__(self, store: Store, read_map: Callable[[Path], InternalMap]) -> None:
        self.store = store
        self.read_map = read_map
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._states: dict[str, DerivedState] = {}  # by state id
        self._state_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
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
                        for hook in self.published:
                            hook(ds)
            except Exception:
                log.exception("deriving map %s failed", name)

    def prepare(self, state: State, base: State | None) -> None:
        """A state derived before the map names it: its files, extending those of ``base``, the
        state it replaces, and the ``prepared`` hooks' answers."""
        ds = self.get(state, base)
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
                                  _stands(state.record, state.record["frames"], state.cameras))
                with self._lock:
                    self._states[state.id] = ds
            return ds

    # -- derivation -----------------------------------------------------------------------------

    def _read(self, state: State) -> InternalMap | None:
        """The state's mapper map, None when it cannot be read."""
        try:
            return self.read_map(state.mapper)
        except (OSError, OhMySlamError):
            return None

    def _derive(self, state: State, base: State | None) -> None:
        """Derive a state into its folder (meta.json last) from its record, its mapper map and
        its cameras, extending what ``base`` holds."""
        record, vdir = state.record, state.derived
        internal = self._read(state)
        cams = {cid: Camera.from_json(c) for cid, c in state.cameras.items()}
        frames = record["frames"]
        vol = navgrid.Volume()  # the volume of the state before, which this one extends
        if base is not None and (base.derived / "volume.npz").exists():
            vol = navgrid.Volume.from_bytes((base.derived / "volume.npz").read_bytes())
        depth_of: dict[str, NDArray[np.float32] | None] = {}

        def depth(f: dict[str, Any]) -> NDArray[np.float32] | None:
            if f["name"] not in depth_of:
                depth_of[f["name"]] = None if internal is None else internal.depth(f["internal"])
            return depth_of[f["name"]]

        def usable(f: dict[str, Any]) -> NDArray[np.bool_] | None:
            """The pixels of a frame's depth that give grid evidence, None without any."""
            d = depth(f) if f["contributes"] else None
            if d is None:
                return None
            ok: NDArray[np.bool_] = d > 0
            return ok if ok.any() else None

        # the places the updates cleared (map.md §5 "Movement and removal"), those the volume
        # has not cleared yet: what each witness sees through, once its own frame is in, but for
        # what later frames show there
        cleared = [Clearing.from_json(c) for c in record.get("cleared", [])]
        # where the cameras that give it evidence stood, whatever disc a request asks for;
        # without a floor, their own cells (and the disc of a camera whose height was sent)
        stands = _stands(record, [f for f in frames if f["name"] in vol.frames
                                  or usable(f) is not None], state.cameras)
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
                # in the order of addition: what a later frame contradicts is removed (map.md §3)
                vol.integrate(f["name"], d, K.K(), np.asarray(f["T_map_cam"], np.float64), ok,
                              f["sigma_pos_m"], stood)
            for c in cleared[vol.cleared:]:
                if f["internal"] in c.frames and (d := depth(f)) is not None \
                        and not vol.empty:
                    K = cams[f["camera_id"]].canonical().resized(d.shape[1], d.shape[0])
                    saw = witness(f["internal"], np.asarray(f["T_map_cam"], np.float64), K, d)
                    at, P = vol.hits()
                    at = at[seen_through(c.box, [saw], P,
                                         max(CARVE_GROW_M, vol.voxel / math.sqrt(2)))]
                    for later in frames[i + 1:]:
                        if len(at) and later["name"] in vol.frames:
                            at = at[~np.isin(at, surface(later))]
                    vol.unhit(at)
        vol.cleared = len(cleared)
        # every camera stands inside the grid, even one whose depth gave nothing (all unknown)
        C: NDArray[np.float64] = np.array(
            [np.asarray(f["T_map_cam"])[:3, 3] for f in frames])
        vol.ensure(C.min(0) - np.array([0.0, 0.0, navgrid.BELOW_CAMERA_M]),
                   C.max(0) + np.array([0.0, 0.0, navgrid.ABOVE_CAMERA_M]))
        vdir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(vdir / "volume.npz", vol.to_bytes())
        # the cloud, in the map frame
        cloud = internal.cloud() if internal is not None else None
        if cloud is not None and len(cloud.xyz):
            buf = io.BytesIO()
            np.savez(buf, xyz=cloud.xyz, rgb=cloud.rgb, object_id=cloud.object_id)
            atomic_write_bytes(vdir / "cloud.npz", buf.getvalue())
        # the floor: the state's one estimate (map.md §5), which its objects used; without one,
        # the lowest plane of the volume's flat points below the cameras, else from the camera
        # heights
        floor = floor_z
        if floor is None:
            floor = vol.estimate_floor(float(C[:, 2].min()))
        if floor is None:
            heights = [st.T_map_cam[2, 3] - st.height_m
                       for st in _stands(record, frames, state.cameras) if st.height_m is not None]
            floor = float(np.median(heights)) if heights else \
                float(C[:, 2].min()) - DEFAULT_CAMERA_HEIGHT_M
        labels = record.get("labels") or []
        # the objects read's (``service.objects``): a passage's leaves name them (map.md §6)
        doors = [{k: o[k] for k in ("id", "centre_m", "size_m", "yaw_deg")}
                 for o in state.objects()["objects"] if o["state"] != "struck"
                 and normalize_label(chosen_label(o, labels)) == DOOR_LABEL]
        atomic_write_json(vdir / "meta.json", {
            "floor_z": float(floor), "floor_sigma": float(record["floor_sigma_m"]),
            "doors": doors})
