"""A map's places (O12, api.md §12): what clients write on a map for each other. The service keeps
them and moves them with the map; nothing else reads them.

They are no part of the map's state (map.md §2): ``maps/<name>/places.txt``, beside ``map.json``,
absent until the first write, a line per place: its id, a tab, its record as JSON. A write reads
and replaces one line and copies the others. A record is the ``Place`` as written with ``ties``:
``keyframes``, the keyframes near its points with their camera centres at the write, and
``points``, for each point (``position_m``, then ``stand``'s, then ``route_m``'s) which of those it
is tied to. A read moves each point by the median shift of its keyframes since then
(``mapping.anchored_objects.Clearing.place`` moves a cleared box likewise)."""

from __future__ import annotations

import contextlib
import json
import math
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from oh_my_slam.core.atomic import json_payload_bytes
from oh_my_slam.service.errors import ApiError, invalid
from oh_my_slam.service.routes import MAP_NAME
from oh_my_slam.service.store import NAME, State, Store, commit_instant

PLACES = "places.txt"
MAX_PLACES = 1000  # of a map
BODY_CAP_BYTES = 256 * 1024  # a write's body
KEYFRAMES = 5  # a point is tied to at most so many,
NEAR_M = 5.0  # none farther than this, horizontally
# a ``PlaceWrite``'s fields but ``map_created_at``, in a ``Place``'s order, with what one left
# out is (None for the required ones too, which are always there)
FIELDS: dict[str, Any] = {"name": None, "kind": None, "position_m": None, "other_names": [],
                          "size_m": None, "stand": None, "route_m": None, "confirmed_by": None,
                          "robot": None}


def check_id(place_id: str) -> str:
    if not NAME.fullmatch(place_id):
        raise invalid("id", f"place id {place_id!r}: it must match {MAP_NAME}")
    return place_id


def centres(state: State) -> dict[str, list[float]]:
    """The camera centre of each keyframe of a state, by its id."""
    return {f["internal"]: [row[3] for row in f["T_map_cam"][:3]]
            for f in state.record["frames"] if f.get("internal")}


def _points(rec: dict[str, Any]) -> list[list[float]]:
    """A place's points, in the order of its ``ties``; a horizontal one with z 0."""
    flat = [rec["stand"]["position_m"]] if rec["stand"] else []
    return [rec["position_m"], *([x, y, 0.0] for x, y in flat + (rec["route_m"] or []))]


def tie(rec: dict[str, Any], at: dict[str, list[float]]) -> dict[str, Any]:
    """The ``ties`` of a place written while the keyframes' cameras are at ``at``."""
    names = list(at)
    xy = np.array([at[k][:2] for k in names], np.float64).reshape(-1, 2)
    with np.errstate(over="ignore"):  # a point may be anywhere: then no keyframe is near
        away = np.array(_points(rec), np.float64)[:, None, :2] - xy[None]
        d = np.hypot(away[..., 0], away[..., 1])
    first = np.argsort(d, axis=1, kind="stable")[:, :KEYFRAMES]
    near = [[int(i) for i in row if d[n, i] <= NEAR_M] for n, row in enumerate(first)]
    used = sorted({i for row in near for i in row})
    index = {i: n for n, i in enumerate(used)}
    return {"keyframes": {names[i]: at[names[i]] for i in used},
            "points": [[index[i] for i in row] for row in near]}


def follow(recs: list[dict[str, Any]], at: dict[str, list[float]]) -> None:
    """Make stored records the ``Place`` they answer: each point moved to where the keyframes'
    cameras, now at ``at``, take it; one that they do not move keeps the numbers sent."""
    # every shift, that of a keyframe that is gone (and the first, of no keyframe) NaN; each
    # point's, by their index there; the points
    gone = [math.nan] * 3
    shifts, tied, points, moved = [gone], [], [], []
    for rec in recs:
        ties = rec.pop("ties")
        frames = ties["keyframes"].items()
        if all(at.get(k, c) == c for k, c in frames):
            continue
        n = len(shifts)
        shifts += [[now - then for now, then in zip(at[k], c, strict=True)] if k in at else gone
                   for k, c in frames]
        tied += [[n + i for i in t] + [0] * (KEYFRAMES - len(t)) for t in ties["points"]]
        points += _points(rec)
        moved.append(rec)
    if not moved:
        return
    s = np.sort(np.array(shifts)[tied], axis=1)  # NaN last: the median is of those before it
    count = np.isfinite(s[..., 0]).sum(axis=1)
    row = np.arange(len(s))
    move = np.nan_to_num((s[row, (count - 1) // 2] + s[row, count // 2]) / 2).round(6)
    pts = np.array(points, np.float64)
    to = pts + move
    with np.errstate(over="ignore"):  # rounding overflows for a huge number: it stays unrounded
        near = to.round(6)
    out = iter(np.where(move == 0, pts, np.where(np.isfinite(near), near, to)).tolist())
    for rec in moved:
        rec["position_m"] = next(out)
        if rec["stand"]:
            rec["stand"]["position_m"] = next(out)[:2]
        if rec["route_m"]:
            rec["route_m"] = [next(out)[:2] for _ in rec["route_m"]]


class Places:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._writes = threading.Lock()  # they take turns: each replaces the whole file

    @contextlib.contextmanager
    def _reading(self, name: str) -> Iterator[tuple[State, dict[str, bytes]]]:
        """The map's state and its places' stored records by id, both as they are at one
        instant: they are of one map, and tied to no later state's keyframes."""
        with contextlib.ExitStack() as files:
            found = []

            def take(folder: Path) -> None:
                with contextlib.suppress(FileNotFoundError):  # none was ever written
                    found.append(files.enter_context((folder / PLACES).open("rb")))

            with self.store.reading(name, take) as state:
                lines = found[0].read().splitlines() if found else []
                yield state, {k.decode(): v for k, v in (ln.split(b"\t", 1) for ln in lines)}

    def read(self, name: str) -> dict[str, Any]:
        """``Places``."""
        with self._reading(name) as (state, stored):
            recs = [json.loads(stored[k]) for k in sorted(stored)]
            follow(recs, centres(state))
            return {**state.header(), "created_at": state.record["created_at"], "places": recs}

    def write(self, name: str, place_id: str, req: dict[str, Any]) -> dict[str, Any]:
        """Make or replace a place from a valid ``PlaceWrite``; the ``Place`` as written."""
        meant = req["map_created_at"]
        with self._writes, self._reading(name) as (state, stored):
            created = state.record["created_at"]
            if created != meant:
                raise _replaced(name, meant, created)
            old = json.loads(stored[place_id]) if place_id in stored else {}
            if not old and len(stored) >= MAX_PLACES:
                raise invalid("id", f"map {name!r} holds {MAX_PLACES} places, the most it may: "
                              "delete one first", limit=MAX_PLACES)
            now = commit_instant(old.get("updated_at"))
            out = {"id": place_id, **{k: req.get(k, v) for k, v in FIELDS.items()},
                   "created_at": old.get("created_at", now), "updated_at": now}
            stored[place_id] = json_payload_bytes(
                {**out, "ties": tie(out, centres(state))}).rstrip(b"\n")
            present = self._put(name, meant, stored)
            if present is not None:
                raise _replaced(name, meant, present)
        return out

    def delete(self, name: str, place_id: str) -> None:
        with self._writes, self._reading(name) as (state, stored):
            if stored.pop(place_id, None) is None:
                raise ApiError("place_not_found", f"map {name!r} holds no place {place_id!r}",
                               {"map": name, "id": place_id})
            # (a map deleted and made again meanwhile took the place with it)
            self._put(name, state.record["created_at"], stored)

    def _put(self, name: str, created_at: str, stored: dict[str, bytes]) -> str | None:
        data = b"".join(k.encode() + b"\t" + v + b"\n" for k, v in stored.items())
        return self.store.put(name, created_at, PLACES, data)


def _replaced(name: str, meant: str, present: str) -> ApiError:
    return ApiError("map_replaced", f"the place is meant for a map {name!r} made at {meant}, "
                    f"but the map of that name was made at {present}: positions of another "
                    "map are void in it", {"map": name, "created_at": present})
