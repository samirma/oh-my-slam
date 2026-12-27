"""What a service before oms/3.0 stored, opened by this one (map.md §1): a map with versions
opens at its newest one and its older ones are deleted (``service.adopt``); its jobs read with
the instant they committed at; one whose conversion fails is kept, ``map_unreadable``, and tried
again at the next start; a map of the removed COLMAP-based mapper answers the typed error
``map_unreadable`` to every use, nothing is rebuilt, and the map stays listed and can be
deleted."""

from __future__ import annotations

import errno
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.service import adopt as adopt_mod
from oh_my_slam.service.adopt import adopt
from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store, clone_tree
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import multipart, state, textured
from tests.unit.test_service_nav import (  # noqa: F401
    CAM320,
    Nav,
    _png,
    nav,
    room_map,
    rooms_map,
    updated_at,
)

PRIOR = {"trust": "metric", "T_map_cam": np.eye(4).tolist()}
MASK = _png(np.zeros((240, 320), np.uint8))
OLD, NEWEST = "2026-01-02T03:04:05.000Z", "2026-01-03T03:04:05.678Z"


def as_before(store: Store, name: str, pose_states: str | None = "oms/2.2") -> None:
    """The map on disk as a service before oms/3.0 kept it, its state as version 2."""
    now = state(store, name)
    root = store.dir(name)
    rec = {k: v for k, v in now.record.items() if k not in (
        "cameras", "masks", "prior_gravity", "created_at", "updated_at")}
    objects = now.objects()
    for n, at in ((1, OLD), (2, NEWEST)):
        atomic_write_json(root / "versions" / f"{n}.json", {
            **rec, "version": n, "kind": "update", "created_at": at, "job_id": f"job{n}",
            **({} if pose_states is None else {"pose_states": pose_states})})
        atomic_write_json(root / "versions" / f"{n}.objects.json", objects)
        clone_tree(now.derived, root / "derived" / str(n))
        atomic_write_json(root / "derived" / str(n) / "objects.json", {"map_version": n})
        (root / "derived" / str(n) / "birdseye.json").write_text("{}")
    shutil.move(root / "derived" / "2" / "features", root / "derived" / "features")
    (root / "ids.json").rename(root / "derived" / "ids.json")
    clone_tree(now.mapper, root / "mapper")
    (root / "mappers" / "1").mkdir(parents=True)
    (root / "masks").mkdir()
    (root / "masks" / "new.png").write_bytes(MASK)
    (store.root / "trash" / "x").mkdir(parents=True)
    atomic_write_json(root / "map.json", {
        "created_at": OLD, "latest_version": 2, "mapper_version": 2, "mappers": [1, 2],
        "cameras": now.cameras, "masks": {"new": hashlib.sha256(MASK).hexdigest()}, "index": {},
        "next_object_id": 9,
        "prior_gravity": now.record["prior_gravity"]})
    shutil.rmtree(now.dir)


def restarted(app: Nav) -> None:
    """The service's start, on the same folder."""
    store = app.service.store
    adopt(store)
    store.clean()
    assert app.service.derived is not None
    with app.service.derived._lock:
        app.service.derived._states.clear()


READS = [("/grid", "Grid"), ("/objects", "Objects"), ("/birdseye", "Birdseye"),
         ("/points?min=-9,-9,-9&max=9,9,9", "Points")]


def test_a_map_with_versions_opens_at_its_newest(rooms_map: Nav,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    app = rooms_map
    store = app.service.store
    before = {p: app.get(f"/api/maps/house{p}", n) for p, n in READS}
    summary = app.get("/api/maps/house", "MapSummary")
    as_before(store, "house")
    restarted(app)
    assert store.map_list() == [{"name": "house", "created_at": OLD, "updated_at": NEWEST,
                                 "frames": summary["frames"], "objects": summary["objects"]}]
    # nothing is derived again, and every read answers as before
    monkeypatch.setattr(app.service.derived, "_derive", lambda *a: 1 / 0)
    assert app.get("/api/maps/house", "MapSummary") == {
        **summary, "created_at": OLD, "updated_at": NEWEST}
    for p, n in READS:
        assert app.get(f"/api/maps/house{p}", n) == {**before[p], "updated_at": NEWEST}, p
    now = state(store, "house")
    assert now.mask("new") == MASK
    assert not {"version", "kind", "pose_states", "latest_version"} & set(now.record)
    assert "ersion" not in (now.dir / "objects.json").read_text()
    # what was of the versions is gone
    assert sorted(p.name for p in store.dir("house").iterdir()) == ["ids.json", "map.json"]
    assert [p.name for p in store.states.iterdir()] == [now.id]
    assert not (store.root / "trash").exists()
    monkeypatch.undo()
    # a second start changes nothing, and the next update goes on from it
    restarted(app)
    assert state(store, "house").id == now.id
    from tests.synth import rooms
    from tests.unit.test_service_nav import scene_frames

    frames, files = scene_frames(app, rooms.two_rooms(), rooms.tour()[:1], start=500)
    frames[0]["prior"]["T_map_cam"][0][3] += 0.4
    job = app.update("house", frames, files, {"new": CAM320})
    assert job["state"] == "committed", job["error"]
    assert job["updated_at"] == updated_at(app, "house") > NEWEST
    assert app.get("/api/maps/house", "MapSummary")["frames"] == summary["frames"] + 1


def test_the_records_lose_their_versions_and_what_is_missing_is_derived(
        rooms_map: Nav) -> None:  # noqa: F811
    """A map without ignore masks, derived files or grid ids opens too; its object records keep
    all but the numbers of versions."""
    store = rooms_map.service.store
    grid = rooms_map.get("/api/maps/house/grid", "Grid")
    as_before(store, "house")
    root = store.dir("house")
    seen = {"first_seen_version": 1, "last_seen_version": 2}
    records = [{"id": 3, "supported_by": {"kind": "surface", "id": 1, "verified_version": 2},
                "inside_of": None, **seen},
               {"id": 4, "supported_by": None, "inside_of": {"id": 3, "verified_version": 1}, **seen}]
    atomic_write_json(root / "versions" / "2.objects.json", {"objects": records, "surfaces": []})
    shutil.rmtree(root / "derived")
    shutil.rmtree(root / "masks")
    restarted(rooms_map)
    assert state(store, "house").objects() == {"surfaces": [], "objects": [
        {"id": 3, "supported_by": {"kind": "surface", "id": 1}, "inside_of": None},
        {"id": 4, "supported_by": None, "inside_of": {"id": 3}}]}
    atomic_write_json(state(store, "house").dir / "objects.json", {"objects": [], "surfaces": []})
    again = rooms_map.get("/api/maps/house/grid", "Grid")
    assert again["layers"] == grid["layers"] and again["updated_at"] == NEWEST


def test_a_start_that_is_stopped_begins_again(rooms_map: Nav,  # noqa: F811
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    store = rooms_map.service.store
    as_before(store, "house")
    listed = store.dir("house") / "map.json"

    class Stopped(BaseException):
        pass

    def stop(path: Path, obj: Any) -> None:
        if path == listed:
            raise Stopped
        atomic_write_json(path, obj)

    with monkeypatch.context() as m:
        m.setattr(adopt_mod, "atomic_write_json", stop)
        with pytest.raises(Stopped):
            adopt(store)
    assert json.loads(listed.read_text())["latest_version"] == 2
    restarted(rooms_map)
    assert store.require("house")["updated_at"] == NEWEST
    assert len(list(store.states.iterdir())) == 1


def test_frames_kept_before_oms_2_2_read_as_kept_at_prior(rooms_map: Nav) -> None:  # noqa: F811
    store = rooms_map.service.store
    for old, now in ((None, "kept_at_prior"), ("oms/2.2", "provisional")):  # the O3 state
        as_before(store, "house", old)
        p = store.dir("house") / "versions" / "2.json"
        rec = json.loads(p.read_text())
        rec["frames"][1]["pose_state"] = "provisional"
        p.write_text(json.dumps(rec))
        adopt(store)
        got = [f["pose_state"] for f in state(store, "house").record["frames"]]
        assert got[:2] == ["fused", now]


def test_jobs_read_with_the_instant_they_committed_at(rooms_map: Nav) -> None:  # noqa: F811
    store = rooms_map.service.store
    as_before(store, "house")
    now = time.time()
    body = {"map": "house", "progress": 1.0, "eta_s": 0.0, "inputs": [], "quality": None,
            "error": None, "created": now, "ended": now, "ended_at": "ended"}
    for jid, st, n in (("job1", "committed", 1), ("job2", "committed", 2),
                       ("pruned", "committed", 7), ("other", "committed", 1),
                       ("failed", "failed", None)):
        atomic_write_json(store.jobs / f"{jid}.json", {
            **body, "job_id": jid, "state": st, "base_version": 1, "result_version": n})
    (store.jobs / "bad.json").write_text("{")
    for _ in range(2):  # a second start: as the first left them
        adopt(store)
        jobs = Jobs(store.jobs, lambda job, changed: None)
        jobs.load(store.commits())
        got = {j: jobs.get(j).updated_at for j in ("job1", "job2", "pruned", "other", "failed")}
        assert got == {"job1": OLD, "job2": NEWEST, "pruned": "ended", "other": "ended",
                       "failed": None}


def test_a_damaged_job_does_not_stop_the_service(rooms_map: Nav) -> None:  # noqa: F811
    """It is deleted, as any job file that cannot be read; one whose version's record is damaged
    reads with its own end."""
    store = rooms_map.service.store
    kept = {p.name for p in store.jobs.iterdir()}
    as_before(store, "house")
    atomic_write_json(store.dir("house") / "versions" / "1.json", {"job_id": "job1"})
    now = time.time()
    body = {"job_id": "job1", "map": "house", "state": "committed", "progress": 1.0, "eta_s": 0.0,
            "inputs": [], "quality": None, "error": None, "created": now, "ended": now,
            "ended_at": "ended", "result_version": 1}
    atomic_write_json(store.jobs / "job1.json", body)
    for lost in ("map", "job_id"):
        atomic_write_json(store.jobs / f"no_{lost}.json",
                          {k: v for k, v in body.items() if k != lost})
    (store.jobs / "list.json").write_text("[]")
    adopt(store)
    jobs = Jobs(store.jobs, lambda job, changed: None)
    jobs.load(store.commits())
    assert {p.name for p in store.jobs.iterdir()} == kept | {"job1.json"}
    assert jobs.get("job1").updated_at == "ended"
    assert state(store, "house").updated_at == NEWEST


def sent(app: Nav, name: str) -> Any:
    """The answer to an update of map ``name``."""
    body, ctype = multipart({"cameras": {"new": CAM320}, "frames": [
        {"name": "b", "image": "i", "camera_id": "new", "prior": PRIOR}]}, {"i": textured(1)})
    return app.http.post(f"/api/maps/{name}/updates", content=body,
                         headers={"content-type": ctype})


@pytest.mark.parametrize("lost", [None, "created_at"])
def test_a_map_with_a_damaged_version_is_listed_and_unreadable(
        rooms_map: Nav, lost: str | None) -> None:  # noqa: F811
    app = rooms_map
    store = app.service.store
    as_before(store, "house")
    listed = store.dir("house") / "map.json"
    meta = json.loads(listed.read_text())
    meta.pop(lost, None)
    atomic_write_json(listed, meta)
    version = store.dir("house") / "versions" / "2.json"
    version.write_text(json.dumps({"engine": "anchored", "objects": "many"}))
    (store.maps / "none").mkdir()
    atomic_write_json(store.maps / "none" / "map.json", {"created_at": OLD, "latest_version": None})
    restarted(app)
    (m,) = app.get("/api/maps", "Maps")["maps"]
    assert (m["name"], m["frames"], m["objects"]) == ("house", 0, 0)
    assert m["updated_at"] == m["created_at"] and (lost or m["created_at"] == OLD)
    gone(app.http.get("/api/maps/house"), "house")
    gone(sent(app, "house"), "house")
    assert version.exists() and (store.dir("house") / "mapper").is_dir()
    assert app.http.delete("/api/maps/house").status_code < 300
    assert store.names() == {"none"}


@pytest.mark.parametrize("full", [False, True])
def test_a_map_whose_conversion_failed_opens_at_the_next_start(
        rooms_map: Nav, monkeypatch: pytest.MonkeyPatch, full: bool) -> None:  # noqa: F811
    """A disk that is full for once, or too full even for ``map.json`` (``full``): no update may
    begin another map under the name, whose first commit would cost the old one's files."""
    app = rooms_map
    store = app.service.store
    summary = app.get("/api/maps/house", "MapSummary")
    as_before(store, "house")
    before = files_of(app, "house")

    def no_space(*args: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    def half(src: Path, dst: Path) -> None:
        clone_tree(src, dst)
        no_space()

    with monkeypatch.context() as m:
        m.setattr(adopt_mod, "clone_tree", half)
        if full:
            m.setattr(adopt_mod, "atomic_write_json", no_space)
        restarted(app)
    entry = {"name": "house", "created_at": OLD, "updated_at": NEWEST,
             "frames": summary["frames"], "objects": summary["objects"]}
    assert store.map_list() == ([] if full else [entry])
    assert list(store.states.iterdir()) == []
    gone(app.http.get("/api/maps/house"), "house")
    gone(sent(app, "house"), "house")
    after = files_of(app, "house")
    assert {**after, "map.json": b""} == {**before, "map.json": b""}
    restarted(app)
    assert store.map_list() == [entry]
    assert app.get("/api/maps/house", "MapSummary") == {
        **summary, "created_at": OLD, "updated_at": NEWEST}
    assert not (store.dir("house") / "versions").exists()


# -- a map of the removed mapper -------------------------------------------------------------------


@pytest.fixture
def old(nav: Nav) -> Nav:  # noqa: F811
    """A map as that mapper left it on disk: one version, its record without ``engine``."""
    store = nav.service.store
    root = store.dir("old")
    (root / "mapper" / "sfm").mkdir(parents=True)
    (root / "mapper" / "map.json").write_text("{}")
    frame = {"name": "a", "camera_id": "cam", "internal": "f000001", "T_map_cam": PRIOR["T_map_cam"],
             "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1, "pose_state": "fused", "added_version": 1}
    atomic_write_json(root / "versions" / "1.json", {
        "version": 1, "created_at": NEWEST, "kind": "update", "scale_source": "priors",
        "scale_sigma_rel": 0.01, "frames": [frame], "objects": 0, "floor_z_m": 0.0,
        "bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]}})
    atomic_write_json(root / "map.json", {"created_at": OLD, "latest_version": 1,
                                          "cameras": {"cam": CAM320}, "masks": {}})
    restarted(nav)
    return nav


def gone(r: Any, name: str = "old") -> None:
    assert r.status_code == 410, r.text
    e = r.json()["error"]
    assert e["code"] == "map_unreadable" and e["retryable"] is False
    assert e["details"] == {"map": name}


def files_of(app: Nav, name: str = "old") -> dict[str, bytes]:
    m = app.service.store.dir(name)
    return {str(p.relative_to(m)): p.read_bytes() for p in m.rglob("*") if p.is_file()}


@pytest.mark.parametrize("path", [
    "", "/objects", "/grid", "/birdseye", "/birdseye.png", "/points?min=0,0,0&max=1,1,1"])
def test_every_read_answers_map_unreadable(old: Nav, path: str) -> None:
    before = files_of(old)
    gone(old.http.get(f"/api/maps/old{path}"))
    assert files_of(old) == before


def test_every_request_that_opens_it_answers_map_unreadable(old: Nav) -> None:
    old.service.dry_run = Updater(old.service.store, old.backend, Timings()).dry_run
    old.service.analyser = Analyser(old.service.store, old.backend)
    before = files_of(old)
    img = {"i": textured(1)}
    frames = [{"name": "b", "image": "i", "camera_id": "cam", "prior": PRIOR}]
    for path, req in (("updates", {"frames": frames}),
                      ("updates?dry_run=1", {"frames": frames}),
                      ("locate", {"frames": [{"name": "q", "image": "i", "camera_id": "cam"}]})):
        body, ctype = multipart(req, img)
        gone(old.http.post(f"/api/maps/old/{path}", content=body, headers={"content-type": ctype}))
    body, ctype = multipart({"camera": CAM320, "image": "i", "outputs": ["objects"], "map": "old",
                             "T_map_cam": PRIOR["T_map_cam"]}, img)
    gone(old.http.post("/api/frames/analyse", content=body, headers={"content-type": ctype}))
    assert files_of(old) == before


def test_the_openapi_document_names_map_unreadable(old: Nav) -> None:
    """api.md §3: the document is generated from the definitions, which name every such answer."""
    paths = old.get("/api/openapi.json", None)["paths"]
    for method, path in (("post", "/api/maps/{name}/updates"), ("post", "/api/frames/analyse"),
                         ("get", "/api/maps/{name}/grid"), ("post", "/api/maps/{name}/locate")):
        assert "map_unreadable" in paths[path][method]["responses"]["410"]["description"], path
    update = paths["/api/maps/{name}/updates"]["post"]["responses"]["503"]["description"]
    assert "out_of_memory" in update and "inference_unavailable" in update


def test_it_is_still_listed_and_can_be_deleted(old: Nav) -> None:
    before = files_of(old)
    restarted(old)  # a later start leaves it as it is too
    assert files_of(old) == before and "versions/1.json" in before
    (m,) = old.get("/api/maps", "Maps")["maps"]
    assert (m["name"], m["created_at"], m["updated_at"]) == ("old", OLD, NEWEST)
    assert (m["frames"], m["objects"]) == (1, 0)
    assert old.http.delete("/api/maps/old").status_code < 300
    assert old.get("/api/maps", "Maps")["maps"] == []
