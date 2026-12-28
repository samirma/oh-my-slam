"""What the service does not read of an earlier one's data (map.md §2 "Map state", api.md §4): a map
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

from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.service import schema
from oh_my_slam.service import store as store_mod
from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import commit, multipart, state, textured
from tests.unit.test_service_nav import CAM320, Nav, _png, nav  # noqa: F401

OLD, NEWEST = "2026-01-02T03:04:05.000Z", "2026-01-03T03:04:05.678Z"
FRAME = {"name": "a", "camera_id": "cam", "internal": "f000001", "T_map_cam": np.eye(4).tolist(),
         "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1, "pose_state": "fused"}
RECORD = {"job_id": "job1", "frames": [FRAME], "objects": 0, "floor_z_m": 0.0,
          "floor_sigma_m": 0.02, "labels": [], "sim3": Sim3().to_dict(), "scale_source": "depth", "scale_sigma_rel": 0.01,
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
