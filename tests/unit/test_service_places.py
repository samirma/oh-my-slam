"""A map's places (O12, specs/api.md §12; map.md §2 "Places"): written, replaced, read and deleted
through the API; the map they are meant for, whatever happens to it; moving with the keyframes
near them; no commit and no job; the time limits."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.service import places as pl
from oh_my_slam.service import store as store_mod
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.places import Places
from oh_my_slam.service.store import Store
from tests.fakes.service import commit, recommit, state
from tests.unit.test_service_api import Client, client, frames_of  # noqa: F401

URL = "/api/maps/m/places"
EMPTY = {"other_names": [], "size_m": None, "stand": None, "route_m": None,
         "confirmed_by": None, "robot": None}


def rec(centres: dict[str, tuple[float, float, float]]) -> dict[str, Any]:
    """A state's record with a keyframe at each centre."""
    frames = []
    for k, c in centres.items():
        T = np.eye(4)
        T[:3, 3] = c
        frames.append({"name": f"image {k}", "internal": k, "T_map_cam": T.tolist(),
                       "pose_state": "fused"})
    return {"engine": "anchored", "job_id": None, "scale_source": "priors",
            "scale_sigma_rel": 0.01, "objects": 0, "frames": frames, "floor_z_m": None,
            "bounds_m": store_mod.cloud_box(np.zeros((0, 3))),
            "bounds_of": store_mod.BOUNDS_OF_CLOUD}


THREE = {"k0": (0.0, 0.0, 1.0), "k1": (1.0, 0.0, 1.0), "k2": (20.0, 0.0, 1.0)}


@pytest.fixture
def m(client: Client) -> Client:  # noqa: F811
    commit(client.service.store, "m", rec(THREE))
    return client


def move(c: Client, centres: dict[str, tuple[float, float, float]]) -> None:
    """An update that leaves the map's keyframes at ``centres``."""
    recommit(c.service.store, "m", lambda r: r.update(frames=rec(centres)["frames"]))


def body(c: Client, **fields: Any) -> dict[str, Any]:
    created = c.service.store.require("m")["created_at"]
    return {"map_created_at": created, "name": "freezer", "kind": "thing",
            "position_m": [0.5, 0.2, 0.9], **fields}


def put(c: Client, pid: str, req: Any, status: int = 200, name: str = "m") -> Any:
    raw = {"content": req} if isinstance(req, bytes) else {"json": req}
    r = c.http.put(f"/api/maps/{name}/places/{pid}", **raw)
    assert r.status_code == status, r.text
    return c.check(r, "Place")


def delete(c: Client, pid: str, status: int = 204, name: str = "m") -> Any:
    r = c.http.delete(f"/api/maps/{name}/places/{pid}")
    assert r.status_code == status, r.text
    return c.check(r, None)


def listed(c: Client) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = c.get(URL, "Places")["places"]
    return out


def error(doc: Any) -> tuple[str, Any]:
    assert doc["error"]["retryable"] is False
    return doc["error"]["code"], doc["error"]["details"].get("field")


# -- write, read, replace, delete ------------------------------------------------------------------


def test_a_place_is_written_read_replaced_and_deleted(
        m: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1_800_000_000.0]
    monkeypatch.setattr(store_mod.time, "time", lambda: clock[0])
    summary = m.get("/api/maps/m", "MapSummary")
    head = {k: summary[k] for k in ("schema", "map", "created_at", "updated_at", "scale_source",
                                    "scale_sigma_rel")}
    assert m.get(URL, "Places") == {**head, "places": []}
    full = {"name": "Gefrierschrank\t\n\u2028é", "kind": "thing", "position_m": [1, 0.25, 0.9],
            "other_names": ["freezer", ""], "size_m": [0.6, 0.7, 1.8],
            "stand": {"position_m": [0.1, 0.123456789], "yaw_deg": -190.5},
            "route_m": [[0, 0], [0.1, 0.1]], "confirmed_by": "photo", "robot": "r1"}
    one = put(m, "b", body(m, **full))
    first = "2027-01-15T08:00:00.000Z"
    assert one == {"schema": head["schema"], "id": "b", **full, "created_at": first,
                   "updated_at": first}
    room = put(m, "B", body(m, name="kitchen", kind="room", size_m=None, route_m=[]))
    assert room == {"schema": head["schema"], "id": "B", **EMPTY, "name": "kitchen",
                    "kind": "room", "position_m": [0.5, 0.2, 0.9], "route_m": [],
                    "created_at": first, "updated_at": first}
    for p in (one, room):
        del p["schema"]
    # ascending by id, matched exactly (whatever the disk does with case); the map as it was
    assert m.get(URL, "Places") == {**head, "places": [room, one]}
    assert m.get("/api/maps/m", "MapSummary") == summary
    # a replacement is whole and keeps ``created_at``; ``updated_at`` goes on, whatever the clock
    clock[0] -= 60
    two = put(m, "b", body(m))
    assert two == {"schema": head["schema"], "id": "b", "name": "freezer", "kind": "thing",
                   "position_m": [0.5, 0.2, 0.9], **EMPTY, "created_at": first,
                   "updated_at": "2027-01-15T08:00:00.001Z"}
    assert m.http.head(URL).status_code == 200
    delete(m, "b")
    assert listed(m) == [room]
    assert error(delete(m, "b", 404))[0] == "place_not_found"
    clock[0] += 120
    assert put(m, "b", body(m))["created_at"] == "2027-01-15T08:01:00.000Z"  # another one


# -- refused ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("fields", "field"), [
    ({"stand": {"position_m": [0, 0], "yaw_deg": "north"}}, "stand.yaw_deg"),
    ({"stand": {"position_m": [0, 0]}}, "stand.yaw_deg"),
    ({"stand": {"position_m": [0, 0, 0], "yaw_deg": 0}}, "stand.position_m"),
    ({"stand": {"position_m": [0, 0], "yaw_deg": 0, "z": 1}}, "stand.z"),
    ({"colour": "red"}, "colour"), ({"id": "x"}, "id"), ({"updated_at": "x"}, "updated_at"),
    ({"name": ""}, "name"), ({"name": "x" * 201}, "name"), ({"kind": "shop"}, "kind"),
    ({"position_m": [0, 0]}, "position_m"), ({"position_m": [0, 0, True]}, "position_m[2]"),
    ({"other_names": None}, "other_names"), ({"other_names": [1]}, "other_names[0]"),
    ({"size_m": [1, 1, 0]}, "size_m[2]"), ({"kind": "room", "size_m": [1, 1, 1]}, "size_m"),
    ({"route_m": [[0, 0]] * 1001}, "route_m"), ({"route_m": [[0, 0], [0]]}, "route_m[1]"),
    ({"robot": 7}, "robot"), ({"map_created_at": None}, "map_created_at")])
def test_a_fault_of_a_write_names_its_field(m: Client, fields: dict[str, Any], field: str) -> None:
    put(m, "p", body(m, name="kept"))
    before = listed(m)
    assert error(put(m, "p", body(m, **fields), 400)) == ("invalid_request", field)
    assert listed(m) == before


@pytest.mark.parametrize("key", ["map_created_at", "name", "kind", "position_m"])
def test_a_required_field(m: Client, key: str) -> None:
    req = body(m)
    del req[key]
    assert error(put(m, "p", req, 400)) == ("invalid_request", key)


def test_a_body_that_is_no_place(m: Client) -> None:
    assert error(put(m, "p", b"{", 400)) == ("invalid_request", "body")
    assert error(put(m, "p", [], 400)) == ("invalid_request", "body")
    nan = json.dumps(body(m, position_m=[0, 0, float("nan")])).encode()
    assert error(put(m, "p", nan, 400)) == ("invalid_request", "position_m[2]")
    doc = put(m, "p", body(m, robot="x" * pl.BODY_CAP_BYTES), 413)
    assert error(doc)[0] == "payload_too_large" and "shorter place" in doc["error"]["message"]
    assert listed(m) == []


def test_the_limit_of_places_holds_for_a_new_one(m: Client, monkeypatch: pytest.MonkeyPatch
                                                 ) -> None:
    monkeypatch.setattr(pl, "MAX_PLACES", 2)
    put(m, "a", body(m))
    put(m, "b", body(m))
    assert error(put(m, "c", body(m), 400)) == ("invalid_request", "id")
    put(m, "a", body(m, name="again"))  # a replacement is no new one
    delete(m, "b")
    put(m, "c", body(m))
    assert [p["id"] for p in listed(m)] == ["a", "c"]


def test_the_first_error_that_applies_is_the_answer(m: Client) -> None:
    """api.md §12 "Which error"."""
    bad_id, long_id = "-x", "x" * 65
    for pid in (bad_id, long_id, "a%20b", "a%0A"):
        assert error(put(m, pid, b"{", 400, name="none")) == ("invalid_request", "id")
        assert error(delete(m, pid, 400, name="none")) == ("invalid_request", "id")
    assert error(put(m, bad_id, b"{", 400, name="-m")) == ("invalid_request", "name")
    assert error(delete(m, bad_id, 400, name="-m")) == ("invalid_request", "name")
    assert m.get("/api/maps/-m/places", status=400)["error"]["details"]["field"] == "name"
    stale = body(m, map_created_at="2020-01-01T00:00:00.000Z")
    # the body, then the map, then the map meant
    assert error(put(m, "p", {**stale, "kind": "x"}, 400, name="none"))[0] == "invalid_request"
    assert error(put(m, "p", stale, 404, name="none"))[0] == "map_not_found"
    assert error(delete(m, "p", 404, name="none"))[0] == "map_not_found"
    assert m.get("/api/maps/none/places", status=404)["error"]["code"] == "map_not_found"
    assert m.service.store.names() == {"m"}  # no map was made
    put(m, "p", body(m))
    before = listed(m)
    for pid in ("p", "new"):
        doc = put(m, pid, stale, 409)
        assert error(doc)[0] == "map_replaced"
        assert doc["error"]["details"]["created_at"] == m.get(URL)["created_at"]
    assert listed(m) == before


def test_a_map_in_an_earlier_format(m: Client) -> None:
    commit(m.service.store, "old", {**rec(THREE), "engine": "colmap"})
    assert m.get("/api/maps/old/places", status=410)["error"]["code"] == "map_unreadable"
    assert error(put(m, "p", body(m), 410, name="old"))[0] == "map_unreadable"
    assert error(delete(m, "p", 410, name="old"))[0] == "map_unreadable"


# -- moving with the map ---------------------------------------------------------------------------


def test_each_point_moves_with_the_keyframes_near_it(m: Client) -> None:
    sent = {"position_m": [0.5, 0.2, 0.9], "size_m": [1, 1, 1],
            "stand": {"position_m": [19.0, 1.0], "yaw_deg": 30.0},
            "route_m": [[20.0, 0.0], [10.5, 0.0], [0.0, 0.0]]}
    written = put(m, "p", body(m, **sent))
    del written["schema"]
    put(m, "room", body(m, kind="room", position_m=[20.0, 0.0, 0.0]))
    put(m, "far", body(m, position_m=[1e308, -1e308, 0], route_m=[[0, 0]]))
    move(m, {**THREE, "k9": (0.5, 0.0, 1.0)})  # none moved, one added
    assert listed(m)[1] == written
    # k0 and k1 by 0.2 and 0.4 (the median 0.3), k2 by itself; no keyframe is near [10.5, 0]
    move(m, {"k0": (0.2, 0.0, 1.1), "k1": (1.4, 0.0, 1.3), "k2": (20.0, -0.5, 1.0),
             "k9": (9.0, 9.0, 9.0)})
    far, p, room = listed(m)
    assert p == {**written, "position_m": [0.8, 0.2, 1.1],
                 "stand": {"position_m": [19.0, 0.5], "yaw_deg": 30.0},
                 "route_m": [[20.0, -0.5], [10.5, 0.0], [0.3, 0.0]]}  # its updated_at too
    assert room["position_m"] == [20.0, -0.5, 0.0] and room["stand"] is None
    assert far["position_m"] == [1e308, -1e308, 0] and far["route_m"] == [[0.3, 0.0]]
    # k1 is gone: k0 alone; with none left a point is where it was written
    move(m, {"k0": (0.2, 0.0, 1.1)})
    p = listed(m)[1]
    assert p["position_m"] == [0.7, 0.2, 1.0]
    assert p["stand"] == sent["stand"] and p["route_m"] == [[20.0, 0.0], [10.5, 0.0], [0.2, 0.0]]
    move(m, {"k5": (7.0, 7.0, 7.0)})
    assert listed(m)[1] == written
    # written again, it is tied to the keyframes as they are now
    put(m, "p", body(m, position_m=[7.0, 7.0, 7.0]))
    move(m, {"k5": (7.0, 7.0, 7.5)})
    assert listed(m)[1]["position_m"] == [7.0, 7.0, 7.5]


@pytest.mark.parametrize("z", [1e305, -1.797e308])
def test_a_huge_height_beside_moving_keyframes_can_be_read(m: Client, z: float) -> None:
    """The bound of a tie is horizontal: such a point is tied and moves in z."""
    put(m, "high", body(m, position_m=[0.5, 0.2, z]))
    put(m, "p", body(m))
    move(m, {**THREE, "k0": (0.0, 0.0, 1.5), "k1": (1.0, 0.0, 1.5)})
    assert [p["position_m"] for p in listed(m)] == [[0.5, 0.2, z], [0.5, 0.2, 1.4]]


def test_a_point_follows_the_nearest_few_and_none_beyond_the_bound() -> None:
    at = {f"k{i}": [i * 0.5, 0.0, 0.0] for i in range(12)}
    at["edge"], at["beyond"] = [-pl.NEAR_M, 0.0, 50.0], [-pl.NEAR_M - 0.001, 0.0, 0.0]
    here = {"position_m": [0.0, 0.0, 0.0], "stand": None, "route_m": None}
    ties = pl.tie(here, at)
    assert list(ties["keyframes"]) == [f"k{i}" for i in range(pl.KEYFRAMES)]
    assert ties["points"] == [[0, 1, 2, 3, 4]]
    edge = pl.tie(here, {k: at[k] for k in ("beyond", "edge")})  # horizontally near
    assert list(edge["keyframes"]) == ["edge"]
    assert pl.tie(here, {}) == {"keyframes": {}, "points": [[]]}
    # one keyframe re-registered alone among five moves nothing
    alone = {**here, "ties": ties}
    pl.follow([alone], {**at, "k2": [9.0, 9.0, 9.0]})
    assert alone == here


# -- no commit, no job; what becomes of the map ----------------------------------------------------


def test_places_last_over_updates_and_restarts_and_go_with_the_map(m: Client) -> None:
    store = m.service.store
    put(m, "p", body(m))
    kept = listed(m)
    ident = state(store).id
    move(m, {**THREE, "k3": (3.0, 0.0, 1.0)})
    assert listed(m) == kept and state(store).id != ident
    again = Store(store.root.parent)  # the next start
    again.clean()
    assert Places(again).read("m")["places"] == kept
    old = body(m)
    assert m.http.delete("/api/maps/m").status_code == 204
    assert error(put(m, "p", old, 404))[0] == "map_not_found"
    time.sleep(0.002)
    commit(store, "m", rec(THREE))
    assert listed(m) == []
    assert error(put(m, "p", old, 409))[0] == "map_replaced"
    assert listed(m) == []


def test_the_requests_answer_while_an_update_runs(client: Client,  # noqa: F811
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """A write waits for no job and takes the state before its commit; the commit keeps it."""
    frames, files, _ = frames_of(client, 2)
    from tests.fakes.service import CAMERA

    assert client.update("m", frames, files, {"cam": CAMERA})["state"] == "committed"
    held, go = threading.Event(), threading.Event()
    real = Store.commit

    def slow(self: Store, *a: Any, **k: Any) -> str:
        held.set()
        assert go.wait(20)
        return real(self, *a, **k)

    monkeypatch.setattr(Store, "commit", slow)
    more, files, _ = frames_of(client, 1, start=2)
    job = client.post_update("m", {"frames": more}, files)
    assert held.wait(20)
    at = client.updated_at()
    put(client, "p", body(client))
    put(client, "q", body(client))
    delete(client, "q")
    kept = listed(client)
    assert [p["id"] for p in kept] == ["p"] and client.updated_at() == at
    go.set()
    assert client.wait(job["job_id"])["state"] == "committed"
    assert client.updated_at() > at and listed(client) == kept


def remade(store: Store) -> str:
    """The map deleted, then made again under its name."""
    assert store.delete("m")
    time.sleep(0.002)
    return commit(store, "m", rec({"k0": (5.0, 5.0, 5.0)}))


def before_put(monkeypatch: pytest.MonkeyPatch, what: Callable[[], Any]) -> None:
    """``what`` happens once the next write's new file is ready, before it takes its place."""
    real = store_mod.atomic_write_bytes

    def write(path: Path, data: bytes) -> None:
        real(path, data)
        monkeypatch.setattr(store_mod, "atomic_write_bytes", real)
        what()

    monkeypatch.setattr(store_mod, "atomic_write_bytes", write)


def test_a_write_or_delete_that_meets_the_map_s_deletion(m: Client,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    store = m.service.store
    put(m, "p", body(m))
    new: list[str] = []
    before_put(monkeypatch, lambda: new.append(remade(store)))
    doc = put(m, "p", body(m), 409)
    assert error(doc)[0] == "map_replaced" and doc["error"]["details"]["created_at"] == new[0]
    assert listed(m) == []
    # a delete: the map took the place with it, and the new map's own stays
    put(m, "p", body(m))

    def again() -> None:
        remade(store)
        put(m, "p", body(m, name="the new map's"))

    before_put(monkeypatch, again)
    Places(store).delete("m", "p")  # (its own lock: ``again`` writes within it)
    assert [p["name"] for p in listed(m)] == ["the new map's"]
    # deleted only: nothing is made anew
    before_put(monkeypatch, lambda: store.delete("m"))
    assert error(put(m, "p", body(m), 404))[0] == "map_not_found"
    assert store.names() == set() and list(store.work.iterdir()) == []


def test_a_read_that_meets_the_map_s_deletion(m: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its places are those of the map its ``created_at`` names, and tied to no later state."""
    store = m.service.store
    put(m, "p", body(m))
    whole = m.get(URL, "Places")
    del whole["schema"]
    real = Store._load

    def load(self: Store, name: str, sid: str) -> Any:
        out = real(self, name, sid)
        monkeypatch.setattr(Store, "_load", real)
        remade(store)
        put(m, "p", body(m, name="the new map's"))
        return out

    monkeypatch.setattr(Store, "_load", load)
    assert Places(store).read("m") == whole
    assert [p["name"] for p in listed(m)] == ["the new map's"]


class Stopped(BaseException):
    """The service stops here."""


@pytest.mark.parametrize("before", [True, False])
def test_a_stop_in_the_middle_of_a_write_leaves_the_old_places_or_the_new_ones(
        m: Client, monkeypatch: pytest.MonkeyPatch, before: bool) -> None:
    store = m.service.store
    put(m, "p", body(m, name="old"))
    req = body(m, name="new")
    with monkeypatch.context() as stop:
        if before:
            def ready(path: Path, data: bytes) -> None:
                path.write_bytes(data[:10])  # cut short
                raise Stopped

            stop.setattr(store_mod, "atomic_write_bytes", ready)
        else:
            def gone(self: Path, missing_ok: bool = False) -> None:
                raise Stopped

            stop.setattr(Path, "unlink", gone)
        with pytest.raises(Stopped):
            Places(store).write("m", "p", req)
    again = Store(store.root.parent)
    again.clean()
    assert list(again.work.iterdir()) == []
    assert [p["name"] for p in Places(again).read("m")["places"]] == ["old" if before else "new"]


def test_writes_of_different_places_never_undo_each_other(m: Client) -> None:
    places, req = Places(m.service.store), body(m)
    threads = [threading.Thread(target=places.write, args=("m", f"p{i}", req)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(listed(m)) == 16


def test_a_place_not_found_changes_no_file(m: Client) -> None:
    with pytest.raises(ApiError):
        Places(m.service.store).delete("m", "p")
    assert not (m.service.store.dir("m") / pl.PLACES).exists()


# -- the time limits -------------------------------------------------------------------------------


@pytest.fixture
def busy() -> Iterator[list[int]]:
    """Another thread of the process finds SIFT features all the while, as an update's
    registration does; an entry per image it has finished."""
    noise = np.random.default_rng(1).integers(0, 255, (480, 640), np.uint8)
    image, sift = cv2.GaussianBlur(noise, (0, 0), 2), cv2.SIFT_create()
    found: list[int] = []
    stop = threading.Event()

    def work() -> None:
        while not stop.is_set():
            found.append(len(sift.detectAndCompute(image, None)[0]))

    thread = threading.Thread(target=work)
    thread.start()
    yield found
    stop.set()
    thread.join()


@pytest.mark.parametrize("route", [10, 1000])
def test_the_time_of_a_large_map(m: Client, busy: list[int], route: int) -> None:
    """api.md §12 "Time": 300 keyframes, 1 000 places, features found meanwhile as an update
    does; the best of three (a busy machine)."""
    store, rng = m.service.store, np.random.default_rng(0)
    centres = {f"k{i:06d}": tuple(rng.uniform(0, 12, 3)) for i in range(300)}
    move(m, centres)
    req = body(m, route_m=rng.uniform(0, 12, (route, 2)).round(4).tolist())
    put(m, "p0", req)
    line = (store.dir("m") / pl.PLACES).read_bytes().split(b"\t", 1)[1]
    (store.dir("m") / pl.PLACES).write_bytes(
        b"".join(b"p%d\t" % i + line.replace(b'"p0"', b'"p%d"' % i, 1) for i in range(1000)))
    move(m, {k: (x + 0.1, y, z) for k, (x, y, z) in centres.items()})

    def best(call: Callable[[], Any]) -> float:
        took = []
        for _ in range(3):
            t0 = time.perf_counter()
            call()
            took.append(time.perf_counter() - t0)
        return min(took)

    ids, before = iter(range(3)), len(busy)
    assert best(lambda: put(m, "p500", req)) < 0.2
    assert best(lambda: delete(m, f"p{next(ids)}")) < 0.2
    if route == 10:
        assert best(lambda: m.http.get(URL)) < 0.2
        assert len(listed(m)) == 997
    assert len(busy) > before
