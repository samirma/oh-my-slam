"""Maps on disk: each map's current state (map.md §2).

* ``<data>/oms/maps/<name>/map.json`` — the schema version it was written under (``schema``), which
  state is the map's (``state``, its folder's name below), the instants of its first and last
  commits (``created_at``, ``updated_at``), the job that made the last one and the counts of the
  map list. Replacing this file is the commit;
* ``<data>/oms/maps/<name>/ids.json`` — the ids the grid gave regions, passages and frontiers
  (``nav.Ids``);
* ``<data>/oms/maps/<name>/places.txt`` — what clients wrote on it, no part of its state
  (``places``);
* ``<data>/oms/states/<id>/`` — a state, whole and never changed once its map names it:
  ``state.json`` (``schema``, its frames with their map-frame poses and sigmas, the similarity from the
  mapper's internal frame (``anchor.Sim3``), the scale and its source, the cameras (``Camera``
  bodies as sent) with their ignore masks' digests, the counts), ``objects.json`` (its object
  records and surfaces), ``masks/<camera_id>.png``, ``mapper/`` (the mapper's map,
  ``mapping.anchored``; an update works on a clone of it) and ``derived/`` (``derived``).

A commit writes a new state's folder, then replaces ``map.json``: a service stopped at any point
of it restarts with the old state or the new one, and deletes the folder no map names
(``clean``). A state that a commit replaced, or whose map was deleted, stays while a read or a
job uses it (``reading``) and is deleted when the last one ends. A map written under another major
schema version, or whose files are missing or damaged, keeps its files: listed, deletable, and
``map_unreadable`` to every other use."""

from __future__ import annotations

import calendar
import contextlib
import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.atomic import atomic_write_bytes, atomic_write_json
from oh_my_slam.core.log import get_logger
from oh_my_slam.service.errors import ApiError, invalid
from oh_my_slam.service.routes import MAP_NAME
from oh_my_slam.service.schema import SCHEMA_VERSION, same_major

log = get_logger("oh_my_slam.service.store")

NAME = re.compile(MAP_NAME)  # matched in full: ``$`` alone would take a final newline
ROOT = "oms"  # under --data, beside what the earlier tools keep there
MAP, IDS = "map.json", "ids.json"  # a map's files
STATE, OBJECTS, MASKS = "state.json", "objects.json", "masks"  # a state's

# a state's frame row's key: a keyframe the floor check did not judge (``floor_not_judged``),
# whose depth lifts no located frame (api.md §6; ``derived``)
DEPTH_UNUSED = "depth_unused"


def depth_unused(unjudged: bool) -> dict[str, bool]:
    """A state's frame row's ``DEPTH_UNUSED`` entry: present only on such a frame."""
    return {DEPTH_UNUSED: True} if unjudged else {}


# a state's frame row's key: the relative sigma of a monocular keyframe's own depth scale (the
# floor check's, ``Keyframe.own_scale_sigma``), which locate's reference scale takes in place of
# the map's (api.md §6 "Reference scale"; ``derived``)
OWN_SCALE_SIGMA = "depth_scale_sigma_rel"


def own_scale_sigma(sigma: float | None) -> dict[str, float]:
    """A state's frame row's ``OWN_SCALE_SIGMA`` entry: present only on such a frame."""
    return {} if sigma is None else {OWN_SCALE_SIGMA: round(sigma, 5)}


def cloud_box(xyz: NDArray[Any]) -> dict[str, list[float]]:
    """``MapSummary.bounds_m`` of a map whose cloud is ``xyz`` (N, 3); without points, the empty
    box at the map's origin, as its bird's-eye image is drawn around it (map.md §8)."""
    pts = np.asarray(xyz, np.float64).reshape(-1, 3) if len(xyz) else np.zeros((1, 3))
    return {"min": pts.min(0).round(4).tolist(), "max": pts.max(0).round(4).tolist()}


def _utc_ms(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ms // 1000)) + f".{ms % 1000:03d}Z"


def utc(t: float) -> str:
    return _utc_ms(int(t * 1000))


def commit_instant(last: str | None) -> str:
    """The ``updated_at`` of a commit made now, after the map's ``last`` one: now, but at least
    a millisecond after ``last``, whatever the clock does (map.md §2)."""
    now = int(time.time() * 1000)
    if last is not None:
        t = calendar.timegm(time.strptime(last[:19], "%Y-%m-%dT%H:%M:%S")) * 1000
        now = max(now, t + int(last[20:23]) + 1)
    return _utc_ms(now)


def check_name(name: str) -> str:
    if not NAME.fullmatch(name):
        raise invalid("name", f"map name {name!r}: 1-64 characters of letters, digits, '.', '_' "
                      "and '-', starting with a letter or digit")
    return name


def clone_tree(src: Path, dst: Path) -> None:
    """Copy a folder as APFS clones (``cp -c``: instant, no extra space), else a plain copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["cp", "-c", "-R", str(src), str(dst)], capture_output=True).returncode:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=True)


@dataclass
class State:
    """One state of a map: everything a read of it answers from (``Store.reading``)."""

    map: str
    dir: Path
    record: dict[str, Any]  # ``state.json``

    @property
    def id(self) -> str:
        return self.dir.name

    @property
    def updated_at(self) -> str:
        return str(self.record["updated_at"])

    @property
    def cameras(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = self.record["cameras"]
        return out

    def mask_digest(self, camera_id: str) -> str | None:
        out: str | None = self.record["masks"].get(camera_id)
        return out

    def mask(self, camera_id: str) -> bytes | None:
        """A camera's ignore mask (PNG), None without one."""
        if self.mask_digest(camera_id) is None:
            return None
        return (self.dir / MASKS / f"{camera_id}.png").read_bytes()

    @property
    def mapper(self) -> Path:
        return self.dir / "mapper"

    @property
    def derived(self) -> Path:
        return self.dir / "derived"

    def objects(self) -> dict[str, Any]:
        """Its object records and surfaces as committed (``ObjectMap.records``)."""
        try:
            return _json(self.dir / OBJECTS)
        except ValueError as exc:
            raise _unreadable(self.map) from exc

    def header(self) -> dict[str, Any]:
        """What every answer about the map says of the state it comes from."""
        return {"map": self.map, "updated_at": self.updated_at,
                "scale_source": self.record["scale_source"],
                "scale_sigma_rel": self.record["scale_sigma_rel"]}


class Store:
    def __init__(self, data: Path) -> None:
        self.root = Path(data).expanduser() / ROOT
        self.maps = self.root / "maps"
        self.states = self.root / "states"
        self.jobs = self.root / "jobs"
        self.work = self.root / "work"
        # state id -> the reads and jobs using it now, and those of them that are no map's any
        # more. Their lock is never held across slow file work: a read never waits for a commit
        self._holds: dict[str, int] = {}
        self._replaced: set[str] = set()
        self._lock = threading.Lock()
        # called with (new state, the one it replaces or None) before the commit takes effect
        # (``derived`` derives it there, so a read never derives: high_level_spec.md §8); then
        # with the map's name once it has; and with a state's id once it was deleted. A
        # listener's failure never fails a commit
        self.preparing: list[Callable[[State, State | None], None]] = []
        self.listeners: list[Callable[[str], None]] = []
        self.dropped: list[Callable[[str], None]] = []

    def create(self) -> None:
        for d in (self.maps, self.states, self.jobs, self.work):
            d.mkdir(parents=True, exist_ok=True)

    def clean(self) -> None:
        """At the service's start: delete what a stopped one left in ``work``, and the states no
        map names (replaced ones still in use then, those of a commit that did not end), and log
        each map that is ``map_unreadable``. While a map's file does not name its state, no
        state is deleted: it may be that map's."""
        shutil.rmtree(self.work, ignore_errors=True)
        self.work.mkdir(parents=True, exist_ok=True)
        maps = self.committed()
        for name in maps:
            try:
                with self.reading(name) as state:
                    state.objects()
            except ApiError:
                log.warning("map %s was not read: its files stay until it is deleted", name)
        named = {m.get("state") for m in maps.values()}
        for d in self.states.iterdir():
            if d.name not in named and None not in named:
                shutil.rmtree(d, ignore_errors=True)

    # -- maps ----------------------------------------------------------------------------------

    def dir(self, name: str) -> Path:
        return self.maps / check_name(name)

    def names(self) -> set[str]:
        """The names of the map folders, as they are spelled on the disk."""
        return {p.name for p in self.maps.iterdir()} if self.maps.is_dir() else set()

    def meta(self, name: str) -> dict[str, Any] | None:
        """The map's ``map.json``, None without such a map; what one of another format or a
        damaged one does not say of the map list (its instants, the counts) comes from its
        file's time, and 0. A disk may ignore case (macOS): ``HOME`` then opens the folder of
        ``home``, which is another map's."""
        path = self.dir(name) / MAP
        try:
            written = utc(path.stat().st_mtime)
            got = _json(path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except ValueError:
            got = {}
        if name not in self.names():
            return None
        at = got.get("created_at", written)
        return {"created_at": at, "updated_at": at, "frames": 0, "objects": 0, **got}

    def require(self, name: str, created_at: str | None = None) -> dict[str, Any]:
        """The map's ``map.json``; ``map_not_found`` without one, or when the map is not the one
        made at ``created_at`` (deleted, then made again under its name); ``map_unreadable`` for
        a map written under another major schema version, or damaged."""
        meta = self.meta(name)
        if meta is None:
            raise ApiError("map_not_found", f"no map named {name!r}: an update creates it "
                           f"(POST /api/maps/{name}/updates)", {"map": name})
        if not same_major(meta):
            raise _unreadable(name)
        if created_at is not None and meta["created_at"] != created_at:
            raise ApiError("map_not_found", f"the map {name!r} made at {created_at} was deleted; "
                           "another one has its name now", {"map": name})
        return meta

    def committed(self) -> dict[str, dict[str, Any]]:
        """The ``map.json`` of every map, ascending by name, the ``map_unreadable`` ones
        included."""
        out = {}
        for name in sorted(n for n in self.names() if NAME.fullmatch(n)):
            meta = self.meta(name)  # None: a first commit under way, or deleted meanwhile
            if meta is not None:
                out[name] = meta
        return out

    def map_list(self) -> list[dict[str, Any]]:
        """The map list (api.md §10), from each ``map.json`` alone."""
        return [{"name": name, **{k: m[k] for k in ("created_at", "updated_at", "frames",
                                                    "objects")}}
                for name, m in self.committed().items()]

    def commits(self) -> dict[str, str]:
        """The job that made each map's last commit, with the commit's ``updated_at``."""
        return {str(m.get("job_id")): m["updated_at"] for m in self.committed().values()}

    # -- states --------------------------------------------------------------------------------

    @contextlib.contextmanager
    def reading(self, name: str, take: Callable[[Path], None] | None = None) -> Iterator[State]:
        """The map's current state, kept until the caller ends, whatever is committed or deleted
        meanwhile (map.md §2 Reads): reading which one it is and taking it are one step, with
        ``take``, when given, called on the map's folder (it opens a file there: ``places``).
        ``map_not_found``, or ``map_unreadable`` for a map in a format the service does not
        read."""
        with self._lock:
            sid = str(self.require(name)["state"])
            if take is not None:
                take(self.dir(name))
            self._holds[sid] = self._holds.get(sid, 0) + 1
        try:
            yield self._load(name, sid)
        finally:
            with self._lock:
                self._holds[sid] -= 1
                last = not self._holds[sid]
                if last:
                    del self._holds[sid]
                    last = sid in self._replaced
                    self._replaced.discard(sid)
            if last:
                self._drop(sid)

    @contextlib.contextmanager
    def reading_if_any(self, name: str) -> Iterator[State | None]:
        """``reading``, None for a map that is not there: an update then makes it."""
        with contextlib.ExitStack() as stack:
            try:
                state = stack.enter_context(self.reading(name))
            except ApiError as exc:
                if exc.code != "map_not_found":
                    raise
                state = None
            yield state

    def _load(self, name: str, sid: str) -> State:
        d = self.states / sid
        try:
            record = _json(d / STATE)
        except (OSError, ValueError):
            record = {}
        if not (same_major(record) and (d / OBJECTS).is_file() and (d / "mapper").is_dir()):
            raise _unreadable(name)
        return State(name, d, record)

    def is_current(self, state: State) -> bool:
        return (self.meta(state.map) or {}).get("state") == state.id

    def commit(self, name: str, record: dict[str, Any], mapper: Path, objects: dict[str, Any],
               cameras: dict[str, dict[str, Any]] | None = None,
               masks: dict[str, tuple[str, bytes]] | None = None) -> str:
        """Replace the map's state (creating the map), and return its new ``updated_at``. The
        new state is ``record``, the ``objects`` records, the mapper map ``mapper`` moved into
        place, and the cameras and ignore masks of the state it replaces with the job's new
        ``cameras`` and ``masks`` (``camera_id -> (digest, PNG bytes)``). One job commits at a
        time (``jobs``)."""
        d = self.states / uuid.uuid4().hex
        with self.reading_if_any(name) as base:
            d.mkdir(parents=True)
            self.dir(name).mkdir(exist_ok=True)  # the ids its first grid gives (``nav.Ids``)
            if base is None:  # a first commit that a stop cut short may have given some
                (self.dir(name) / IDS).unlink(missing_ok=True)
            try:
                at = self._write(State(name, d, record), base, mapper, objects, cameras or {},
                                 masks or {})
            except BaseException:
                self._drop(d.name)
                if base is None:
                    shutil.rmtree(self.dir(name), ignore_errors=True)
                raise
            if base is not None:
                self._retire(base.id)
        _tell(self.listeners, name)
        return at

    def _write(self, state: State, base: State | None, mapper: Path, objects: dict[str, Any],
               cameras: dict[str, dict[str, Any]], masks: dict[str, tuple[str, bytes]]) -> str:
        """``commit``: the new state's folder, then the map's ``map.json`` that names it."""
        d = state.dir
        old: dict[str, Any] = {} if base is None else base.record
        if base is not None and (base.dir / MASKS).exists():
            clone_tree(base.dir / MASKS, d / MASKS)
        for cid, (_, data) in masks.items():
            atomic_write_bytes(d / MASKS / f"{cid}.png", data)
        mapper.rename(state.mapper)
        atomic_write_json(d / OBJECTS, objects)
        state.record = {
            "schema": SCHEMA_VERSION, **state.record,
            "cameras": {**old.get("cameras", {}), **cameras},
            "masks": {**old.get("masks", {}), **{c: digest for c, (digest, _) in masks.items()}}}
        _tell(self.preparing, state, base)
        at = commit_instant(old.get("updated_at"))
        state.record.update(created_at=old.get("created_at", at), updated_at=at)
        atomic_write_json(d / STATE, state.record)
        atomic_write_json(self.dir(state.map) / MAP, map_entry(state))
        return at

    def delete(self, name: str) -> bool:
        """Remove a map; False when there is none. A read of it already running ends with its
        answer."""
        gone = self.work / f"deleted-{uuid.uuid4().hex}"
        with self._lock:
            if name not in self.names():  # not only another spelling of it (``meta``)
                return False
            sid = (self.meta(name) or {}).get("state")
            self.dir(name).rename(gone)
        shutil.rmtree(gone, ignore_errors=True)
        if sid is not None:
            self._retire(sid)
        return True

    def put(self, name: str, created_at: str, file: str, data: bytes) -> str | None:
        """Replace a file in the folder of the map made at ``created_at``, whole; None once
        done. A deletion comes wholly before or after it: when another map has the name now,
        that one's ``created_at``, and nothing is written; ``map_not_found`` without one."""
        new = self.work / f"{file}-{uuid.uuid4().hex}"
        atomic_write_bytes(new, data)
        try:
            with self._lock:
                present = str(self.require(name)["created_at"])
                if present != created_at:
                    return present
                new.replace(self.dir(name) / file)
                return None
        finally:
            new.unlink(missing_ok=True)

    def _retire(self, sid: str) -> None:
        """A state no map names any more: deleted now, or once its last use ends."""
        with self._lock:
            used = sid in self._holds
            if used:
                self._replaced.add(sid)
        if not used:
            self._drop(sid)

    def _drop(self, sid: str) -> None:
        shutil.rmtree(self.states / sid, ignore_errors=True)
        _tell(self.dropped, sid)


def _json(path: Path) -> dict[str, Any]:
    """The JSON object in a file; ``ValueError`` when it holds none."""
    out = json.loads(path.read_bytes())
    if not isinstance(out, dict):
        raise ValueError(f"{path.name} holds no JSON object")
    return out


def _unreadable(name: str) -> ApiError:
    return ApiError("map_unreadable", f"map {name!r} is stored in a format this service "
                    "does not read: delete it and send its images again", {"map": name})


def map_entry(state: State) -> dict[str, Any]:
    """The ``map.json`` that makes ``state`` its map's."""
    r = state.record
    return {"schema": SCHEMA_VERSION, "state": state.id, "created_at": r["created_at"],
            "updated_at": r["updated_at"], "job_id": r["job_id"], "frames": len(r["frames"]),
            "objects": r["objects"]}


def _tell(listeners: list[Callable[..., None]], *args: Any) -> None:
    for listener in listeners:
        try:
            listener(*args)
        except Exception:
            log.exception("a listener of the map store failed")
