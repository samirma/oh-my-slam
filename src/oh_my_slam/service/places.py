"""A map's places (O12, api.md §12): what clients write on a map for each other. The service keeps
them and answers them as sent; nothing else reads them.

They are no part of the map's state (map.md §2): ``maps/<name>/places.txt``, beside ``map.json``,
absent until the first write, a line per place: its id, a tab, its record (a ``Place``) as JSON. A
write reads and replaces one line and copies the others."""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from oh_my_slam.core.atomic import json_payload_bytes
from oh_my_slam.service.errors import ApiError, invalid
from oh_my_slam.service.routes import MAP_NAME
from oh_my_slam.service.store import NAME, State, Store, commit_instant

PLACES = "places.txt"
MAX_PLACES = 1000  # of a map
BODY_CAP_BYTES = 256 * 1024  # a write's body

# a ``PlaceWrite``'s fields but ``map_created_at``, in a ``Place``'s order, with what one left
# out is (None for the required ones too, which are always there)
FIELDS: dict[str, Any] = {"name": None, "kind": None, "position_m": None, "other_names": [],
                          "size_m": None, "stand": None, "route_m": None, "confirmed_by": None,
                          "robot": None}


def check_id(place_id: str) -> str:
    if not NAME.fullmatch(place_id):
        raise invalid("id", f"place id {place_id!r}: it must match {MAP_NAME}")
    return place_id


class Places:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._writes = threading.Lock()  # they take turns: each replaces the whole file

    @contextlib.contextmanager
    def _reading(self, name: str) -> Iterator[tuple[State, dict[str, bytes]]]:
        """The map's state and its places' stored records by id, both as they are at one
        instant: they are of one map."""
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
            return {**state.header(), "created_at": state.record["created_at"],
                    "places": [json.loads(stored[k]) for k in sorted(stored)]}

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
            stored[place_id] = json_payload_bytes(out).rstrip(b"\n")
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
