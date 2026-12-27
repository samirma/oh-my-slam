"""What a service before oms/3.0 stored, when maps had versions, brought to the store's format at
the service's start (map.md §1, "Maps with versions").

Under ``maps/<name>/`` such a service kept ``versions/<n>.json`` with ``versions/<n>.objects.json``,
``mapper/`` (the newest version's mapper map), ``mappers/<k>/`` (earlier ones'), ``masks/`` and
``derived/<n>/``, and ``map.json`` named the newest version. That version becomes the map's state
and the rest is deleted. ``map.json`` is replaced once the state is complete, so a start that is
stopped begins again. A map of the removed COLMAP mapper, one with a file missing or damaged, and
one whose conversion failed (a full disk) keep their files: listed, ``map_unreadable``, and deleted
on request only. The next start tries them again."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.core.log import get_logger
from oh_my_slam.mapping.anchored import ENGINE
from oh_my_slam.service.store import (
    IDS,
    MAP,
    MASKS,
    NAME,
    OBJECTS,
    STATE,
    State,
    Store,
    clone_tree,
    map_entry,
    utc,
)

log = get_logger("oh_my_slam.service.adopt")


def adopt(store: Store) -> None:
    """Every stored job and map, the jobs first: they read the versions."""
    for p in sorted(store.jobs.glob("*.json")):
        try:
            _job(store, p)
        except Exception:  # a damaged record: ``Jobs.load`` deletes it
            log.exception("the stored job %s was not read", p.stem)
    for name in sorted(n for n in store.names() if NAME.fullmatch(n)):
        meta = store.meta(name) or {}
        if meta.get("latest_version") and "state" not in meta:
            try:
                meta = _map(store, name, meta)
            except Exception:  # damaged files, a full disk: the service starts all the same
                log.exception("map %s was not read: its files stay, the next start tries again", name)
                try:
                    _unreadable(store, name, meta)
                except OSError:  # not listed, but still ``map_unreadable`` (``Store.require``)
                    log.exception("map %s is not listed", name)
        if "state" in meta:
            for p in store.dir(name).iterdir():
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
    shutil.rmtree(store.root / "trash", ignore_errors=True)


def _read(p: Path) -> dict[str, Any]:
    """The JSON object in ``p``; empty when there is none to read."""
    try:
        out = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _job(store: Store, p: Path) -> None:
    """A job that committed a version gets that commit's instant, or the job's end when the
    version is no longer stored."""
    d = _read(p)
    n = d.pop("result_version", None)
    if n is None or "updated_at" in d:
        return
    v = _read(store.dir(d["map"]) / "versions" / f"{n}.json")
    d["updated_at"] = (v.get("created_at") if v.get("job_id") == d["job_id"] else None
                       ) or d["ended_at"]
    atomic_write_json(p, d)


def _unreadable(store: Store, name: str, meta: dict[str, Any]) -> dict[str, Any]:
    """A map left as it is: its ``map.json`` gets what the map list shows of it, as far as its
    files tell, and names no state, so every use of it answers ``map_unreadable``."""
    root = store.dir(name)
    record = _read(root / "versions" / f"{meta['latest_version']}.json")
    at, frames, objects = (record.get(k) for k in ("created_at", "frames", "objects"))
    created = meta.get("created_at") or at or utc((root / MAP).stat().st_mtime)
    entry = {**meta, "created_at": created, "updated_at": at or created,
             "frames": len(frames) if isinstance(frames, list) else 0,
             "objects": objects if isinstance(objects, int) else 0}
    atomic_write_json(root / MAP, entry)
    return entry


def _map(store: Store, name: str, meta: dict[str, Any]) -> dict[str, Any]:
    """The newest version of a map as its state; returns the map's new ``map.json``."""
    root = store.dir(name)
    n = meta["latest_version"]
    record = _read(root / "versions" / f"{n}.json")
    objects = _read(root / "versions" / f"{n}.{OBJECTS}")
    if record.get("engine") != ENGINE or not objects or not (root / "mapper").exists():
        log.info("map %s is in a format this service does not read: left as it is", name)
        return _unreadable(store, name, meta)
    if record.pop("pose_states", None) is None:
        # before oms/2.2 a frame kept at its prior was named ``provisional``
        for r in record["frames"]:
            if r.get("pose_state") == "provisional":
                r["pose_state"] = "kept_at_prior"
    for k in ("version", "kind", "reverted_to"):
        record.pop(k, None)
    record.update(created_at=meta["created_at"], updated_at=record["created_at"],
                  cameras=meta["cameras"], masks=meta["masks"],
                  prior_gravity=meta.get("prior_gravity"))
    for o in objects["objects"]:
        for k in ("first_seen_version", "last_seen_version"):
            o.pop(k, None)
        for k in ("supported_by", "inside_of"):
            (o.get(k) or {}).pop("verified_version", None)
    state = State(name, store.states / uuid.uuid4().hex, record)
    try:
        entry = _convert(root, n, state, objects)
    except Exception:
        shutil.rmtree(state.dir, ignore_errors=True)
        raise
    log.info("map %s: its newest version is its state, the older ones are deleted", name)
    return entry


def _convert(root: Path, n: int, state: State, objects: dict[str, Any]) -> dict[str, Any]:
    """Version ``n``'s files in ``state``'s folder, then the ``map.json`` that names it."""
    derived = root / "derived"
    for src, dst in [(root / "mapper", state.mapper), (root / MASKS, state.dir / MASKS),
                     (derived / str(n), state.derived),
                     (derived / "features", state.derived / "features")]:
        if src.exists():
            clone_tree(src, dst)
    for f in (OBJECTS, "birdseye.png", "birdseye.json"):  # answers, which named the version
        (state.derived / f).unlink(missing_ok=True)
    if (derived / IDS).exists():
        shutil.copyfile(derived / IDS, root / IDS)
    atomic_write_json(state.dir / OBJECTS, objects)
    atomic_write_json(state.dir / STATE, state.record)
    entry = map_entry(state)
    atomic_write_json(root / MAP, entry)
    return entry
