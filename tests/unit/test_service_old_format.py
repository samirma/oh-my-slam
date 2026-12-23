"""Maps of the removed COLMAP-based mapper (README "Anchored map frame": their version records
name no engine): every use answers the typed error ``version_gone``, nothing is rebuilt, and the
map stays listed and can be deleted."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import multipart, textured
from tests.unit.test_service_nav import CAM320, Nav, nav  # noqa: F401

PRIOR = {"trust": "metric", "T_map_cam": np.eye(4).tolist()}


@pytest.fixture
def old(nav: Nav) -> Nav:  # noqa: F811
    """A map as that mapper left it on disk: one version, its record without ``engine``."""
    store = nav.service.store
    store.add_cameras("old", {"cam": CAM320}, {})
    mapper = store.work / "m1"
    (mapper / "sfm").mkdir(parents=True)
    (mapper / "map.json").write_text("{}")
    frame = {"name": "a", "camera_id": "cam", "internal": "f000001", "T_map_cam": PRIOR["T_map_cam"],
             "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1, "pose_state": "fused", "added_version": 1}
    store.commit("old", {"kind": "update", "scale_source": "priors", "scale_sigma_rel": 0.01,
                         "frames": [frame], "objects": 0, "floor_z_m": 0.0,
                         "bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]}}, mapper)
    return nav


def gone(r: Any, **more: str) -> None:
    assert r.status_code == 410, r.text
    e = r.json()["error"]
    assert e["code"] == "version_gone" and e["retryable"] is False
    assert e["details"] == {"map": "old", "version": 1, "latest_version": 1,
                            "reason": "old_format", **more}


def files_of(nav: Nav) -> dict[str, bytes]:  # noqa: F811
    m = nav.service.store.dir("old")
    return {str(p.relative_to(m)): p.read_bytes() for p in m.rglob("*") if p.is_file()}


@pytest.mark.parametrize("path", [
    "", "?version=1", "/frames", "/objects", "/grid", "/birdseye", "/birdseye.png",
    "/frames/image?frame=a",
    "/points?min=0,0,0&max=1,1,1"])
def test_every_read_answers_version_gone(old: Nav, path: str) -> None:
    before = files_of(old)
    gone(old.http.get(f"/api/maps/old{path}"))
    assert files_of(old) == before


def test_every_request_that_opens_it_answers_version_gone(old: Nav) -> None:
    old.service.dry_run = Updater(old.service.store, old.backend, Timings()).dry_run
    old.service.analyser = Analyser(old.service.store, old.backend)
    before = files_of(old)
    img = {"i": textured(1)}
    frames = [{"name": "b", "image": "i", "camera_id": "cam", "prior": PRIOR}]
    for path, req in (("updates", {"frames": frames}),
                      ("updates?dry_run=true", {"frames": frames}),
                      ("locate", {"frames": [{"name": "q", "image": "i", "camera_id": "cam"}]})):
        body, ctype = multipart(req, img)
        gone(old.http.post(f"/api/maps/old/{path}", content=body, headers={"content-type": ctype}))
    body, ctype = multipart({"camera": CAM320, "image": "i", "outputs": ["objects"], "map": "old",
                             "T_map_cam": PRIOR["T_map_cam"]}, img)
    gone(old.http.post("/api/frames/analyse", content=body, headers={"content-type": ctype}))
    gone(old.http.post("/api/maps/old/revert", json={"to_version": 1}), field="to_version")
    assert files_of(old) == before


def test_the_openapi_document_names_version_gone(old: Nav) -> None:
    """api.md §3: the document is generated from the definitions, which name every such answer."""
    paths = old.get("/api/openapi.json", None)["paths"]
    for method, path in (("post", "/api/maps/{name}/updates"), ("post", "/api/frames/analyse"),
                         ("get", "/api/maps/{name}/pose"), ("post", "/api/maps/{name}/locate")):
        assert "version_gone" in paths[path][method]["responses"]["410"]["description"], path
    update = paths["/api/maps/{name}/updates"]["post"]["responses"]["503"]["description"]
    assert "out_of_memory" in update and "inference_unavailable" in update


def test_it_is_still_listed_and_can_be_deleted(old: Nav) -> None:
    (m,) = old.get("/api/maps", "Maps")["maps"]
    assert (m["name"], m["latest_version"]) == ("old", 1)
    assert [v["version"] for v in old.get("/api/maps/old/versions", "Versions")["versions"]] == [1]
    assert json.loads((old.service.store.dir("old") / "map.json").read_text())["latest_version"] == 1
    assert old.http.delete("/api/maps/old").status_code < 300
    assert old.get("/api/maps", "Maps")["maps"] == []
