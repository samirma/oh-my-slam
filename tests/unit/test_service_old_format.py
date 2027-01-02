"""What the service reads and does not read of an earlier one's data (map.md §1, §2 "Map state",
api.md §4): a map made since oms/4.0 is read, updated and located in, without the camera heights it
may hold and without what they kept out of it; a map
written under another major schema version, or damaged, answers the typed error
``map_unreadable`` to every use, is logged at the start, stays listed as it is on disk and can be
deleted; a job of another major is gone."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.service import schema
from oh_my_slam.service import store as store_mod
from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import commit, listed_objects, multipart, state, textured, written_by
from tests.unit.test_service_nav import CAM320, Nav, _png, nav  # noqa: F401
from tests.unit.test_service_update import CAM, Robot, robot, statuses  # noqa: F401

OLD, NEWEST = "2026-01-02T03:04:05.000Z", "2026-01-03T03:04:05.678Z"
FRAME = {"name": "a", "camera_id": "cam", "internal": "f000001", "T_map_cam": np.eye(4).tolist(),
         "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1, "pose_state": "fused",
         "contributes": True}
RECORD = {"job_id": "job1", "frames": [FRAME], "objects": 0, "floor_z_m": 0.0,
          "floor_sigma_m": 0.02, "labels": [], "scale_sigma_rel": 0.01,
          "bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]}}


def change(path: Path, **fields: Any) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


@pytest.fixture
def old(nav: Nav) -> Nav:  # noqa: F811
    """A map as a service of another major left it: its own ``map.json``, a state under it."""
    store = nav.service.store
    commit(store, "old", RECORD, {"cam": CAM320}, {"cam": ("d", _png(np.zeros((240, 320),
                                                                             np.uint8)))})
    change(state(store, "old").dir / "state.json", schema="oms/3.4")
    change(store.dir("old") / "map.json", schema="oms/3.4", created_at=OLD, updated_at=NEWEST)
    return nav


def gone(r: Any, name: str = "old") -> None:
    assert r.status_code == 410, r.text
    e = r.json()["error"]
    assert schema.problems("ErrorBody", r.json()) == []
    assert e["code"] == "map_unreadable" and e["retryable"] is False
    assert e["details"] == {"map": name}


def files_of(app: Nav) -> dict[str, bytes]:
    root = app.service.store.root
    return {str(p.relative_to(root)): p.read_bytes() for d in ("maps", "states")
            for p in (root / d).rglob("*") if p.is_file()}


@pytest.mark.parametrize("path", [
    "", "/objects", "/grid", "/birdseye", "/birdseye.png", "/points?min=0,0,0&max=1,1,1",
    "/places"])
def test_every_read_answers_map_unreadable(old: Nav, path: str) -> None:
    before = files_of(old)
    gone(old.http.get(f"/api/maps/old{path}"))
    assert files_of(old) == before


def test_every_request_that_opens_it_answers_map_unreadable(old: Nav) -> None:
    old.service.dry_run = Updater(old.service.store, old.backend, Timings()).dry_run
    old.service.analyser = Analyser(old.service.store, old.backend)
    before = files_of(old)
    img = {"i": textured(1)}
    frames = [{"name": "b", "image": "i", "camera_id": "cam"}]
    for path in ("updates", "updates?dry_run=1", "locate"):
        body, ctype = multipart({"frames": frames}, img)
        gone(old.http.post(f"/api/maps/old/{path}", content=body, headers={"content-type": ctype}))
    for camera in ({"camera": CAM320}, {"camera_id": "cam"}):  # for its labels, for its camera
        body, ctype = multipart({**camera, "image": "i", "outputs": ["objects"], "map": "old"}, img)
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


def test_it_is_logged_and_listed_and_can_be_deleted(old: Nav,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    store, before = old.service.store, files_of(old)
    lines: list[str] = []
    monkeypatch.setattr(store_mod.log, "warning", lambda m, *a: lines.append(m % a))
    commit(store, "new", RECORD)
    store.clean()  # the next start
    assert len(lines) == 1 and "old" in lines[0]
    after = files_of(old)
    assert before.items() <= after.items()
    (_, m) = old.get("/api/maps", "Maps")["maps"]
    assert m == {"name": "old", "created_at": OLD, "updated_at": NEWEST, "frames": 1, "objects": 0,
                 "active_jobs": 0, "running_job": None}
    assert old.http.delete("/api/maps/old").status_code < 300
    assert [m["name"] for m in old.get("/api/maps", "Maps")["maps"]] == ["new"]
    assert not any("old" in p for p in files_of(old))
    assert len(list(store.states.iterdir())) == 1


@pytest.mark.parametrize("damage", ["map", "map_no_object", "state", "state_gone", "objects",
                                    "objects_gone", "mapper"])
def test_a_damaged_map_is_kept_and_unreadable(nav: Nav, damage: str) -> None:  # noqa: F811
    store = nav.service.store
    commit(store, "old", RECORD, {"cam": CAM320})
    commit(store, "other", RECORD, {"cam": CAM320})
    here = state(store, "old").dir
    if damage == "map":
        (store.dir("old") / "map.json").write_text("{")
    elif damage == "map_no_object":
        (store.dir("old") / "map.json").write_text("[]")
    elif damage == "state":
        (here / "state.json").write_text("{")
    elif damage == "state_gone":
        (here / "state.json").unlink()
    elif damage == "objects":
        (here / "objects.json").write_text("{")
    elif damage == "objects_gone":
        (here / "objects.json").unlink()
    else:
        (here / "mapper").rmdir()
    shutil.rmtree(here / "derived")  # what it answered before
    before = files_of(nav)
    again = Store(store.root.parent)  # the next start
    again.clean()
    nav.service.derived.forget(here.name)
    assert files_of(nav) == before and here.is_dir()
    gone(nav.http.get("/api/maps/old/objects"))
    assert nav.get("/api/maps/other", "MapSummary")["frames"] == 1
    rows = nav.get("/api/maps", "Maps")["maps"]
    assert [m["name"] for m in rows] == ["old", "other"]
    if damage.startswith("map_") or damage == "map":  # its own file says nothing of it
        assert rows[0]["frames"] == 0 and rows[0]["created_at"] == rows[0]["updated_at"]
    assert nav.http.delete("/api/maps/old").status_code < 300
    assert store.names() == {"other"}


@pytest.fixture
def of_4(robot: Robot, monkeypatch: pytest.MonkeyPatch) -> Robot:  # noqa: F811
    """A map as a service of oms/4.0 left it: its camera and frames with their heights, its true
    metres from them, its third frame's content withheld, no client label."""
    listed_objects(monkeypatch, robot.backend)
    robot.backend.objects = [{"id": 1, "label": "mug", "center": [1.0, 0.0, 0.1],
                              "size": [0.1, 0.1, 0.1]}]
    robot.update(robot.turn(3), cameras={"cam": CAM}, labels=["Red Mug"])
    here = state(robot.store).dir
    rec = json.loads((here / "state.json").read_text())
    del rec["label_choice"]
    rec.update(scale_source="camera_height", scale_sigma_rel=0.03)
    rec["cameras"]["cam"].update(height_above_floor_m=0.5, height_sigma_m=0.02)
    for f, contributes in zip(rec["frames"], (True, True, False), strict=True):
        f.update(height_above_floor_m=0.5, contributes=contributes)
    (here / "state.json").write_text(json.dumps(rec))
    mapper = json.loads((here / "mapper/state.json").read_text())
    mapper.update(scale_source="camera_height", scale_sigma_rel=0.03)
    for k, unjudged in zip(mapper["keyframes"], (False, False, True), strict=True):
        del k["withheld"]
        k.update(height_above_floor_m=0.5, height_wrong=False, floor_unjudged=unjudged)
    (here / "mapper/state.json").write_text(json.dumps(mapper))
    shutil.rmtree(here / "derived")
    written_by(robot.store, "m", "oms/4.0")
    robot.derived.forget(here.name)
    return robot


def test_a_map_of_4_is_read_with_its_own_scale_and_without_its_heights(of_4: Robot) -> None:
    summary = of_4.get("/api/maps/m", "MapSummary")
    assert (summary["schema"], summary["scale_sigma_rel"]) == (schema.SCHEMA_VERSION, 0.03)
    assert summary["cameras"] == {"cam": CAM} and summary["labels"] == ["Red Mug"]
    assert "scale_source" not in summary
    (o,) = of_4.get("/api/maps/m/objects", "Objects")["objects"]
    assert (o["label"], o["client_label"]) == ("mug", None)
    # the frame withheld gives the grid nothing but the place where its camera stood
    assert of_4.get("/api/maps/m/grid", "Grid")["scale_sigma_rel"] == 0.03
    with of_4.store.reading("m") as now:
        dv = of_4.derived.get(now)
    assert (len(dv.volume().frames), len(dv.stands)) == (2, 3)


def test_a_map_of_4_is_updated_and_located_in(of_4: Robot) -> None:
    before = state(of_4.store).record
    # its camera's heights are not compared: the same camera without them is the same one
    got = of_4.post("locate", of_4.turn(1, 3), "Locate", cameras={"cam": CAM})
    assert got["frames"][0]["status"] == "located" and got["scale_sigma_rel"] == 0.03
    other = {**CAM, "fx": 300.0}
    assert of_4.post("locate", ["f3"], "ErrorBody", 409, cameras={"cam": other})["error"][
        "code"] == "camera_conflict"
    job = of_4.update(["f3"], cameras={"cam": CAM})
    assert job["state"] == "committed" and statuses(job["inputs"]) == [("registered", None)]
    assert job["scale_sigma_rel"] == 0.03
    now = state(of_4.store)
    assert now.record["frames"][:3] == before["frames"]  # what is placed stays, as it was
    assert [k["withheld"] for k in json.loads((now.mapper / "state.json").read_text())[
        "keyframes"]] == [False, False, True, False]
    assert now.record["schema"] == schema.SCHEMA_VERSION
    assert of_4.get("/api/maps/m", "MapSummary")["cameras"] == {"cam": CAM}
