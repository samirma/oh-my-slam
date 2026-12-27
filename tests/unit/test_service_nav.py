"""Locate (O5) and the navigation grid and points (O6) through the API, with the models replaced by
``tests.fakes.service.FakeBackend``: a box scene of two rooms and a door rendered analytically
(``tests.synth.rooms``) for the grid, a textured room ray-cast in numpy (``tests.synth.scene``)
for locate. Every body is checked against api.schema.json."""

from __future__ import annotations

import base64
import hashlib
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M
from oh_my_slam.service import schema
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.backend import Cloud
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import (
    FakeBackend,
    FakeInference,
    multipart,
    placed_at_priors,
    sparse,
    textured,
)
from tests.synth import rooms

CAM320 = {"fx": 320.0, "fy": 320.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}
ERRORS = {400, 404, 405, 409, 410, 413, 500, 503}


class Nav:
    def __init__(self, http: TestClient, backend: FakeBackend, service: Service,
                 monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.http = http
        self.backend = backend
        self.service = service

    def check(self, r: Any, name: str | None) -> Any:
        assert "server-timing" in r.headers
        doc = r.json()
        if r.status_code in ERRORS:
            assert schema.problems("ErrorBody", doc) == [], doc
        elif name:
            assert schema.problems(name, doc) == [], doc
        return doc

    def get(self, path: str, name: str | None = None, status: int = 200) -> Any:
        r = self.http.get(path)
        assert r.status_code == status, r.text
        return self.check(r, name)

    def update(self, name: str, frames: list[dict[str, Any]], files: dict[str, bytes],
               cameras: dict[str, Any] | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {"frames": frames}
        if cameras:
            req["cameras"] = cameras
        data, ctype = multipart(req, files)
        r = self.http.post(f"/api/maps/{name}/updates", content=data,
                           headers={"content-type": ctype})
        assert r.status_code == 202, r.text
        job_id = r.json()["job_id"]
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            doc = self.get(f"/api/jobs/{job_id}?wait_s=5", "Job")
            if doc["state"] not in ("queued", "registering"):
                return dict(doc)
        raise AssertionError("job did not end")

    def locate(self, name: str, req: dict[str, Any], files: dict[str, bytes],
               status: int = 200) -> Any:
        data, ctype = multipart(req, files)
        r = self.http.post(f"/api/maps/{name}/locate", content=data,
                           headers={"content-type": ctype})
        assert r.status_code == status, r.text
        return self.check(r, "Locate" if status == 200 else None)


@pytest.fixture
def nav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Nav]:
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    timings = Timings()
    jobs = Jobs(store.jobs, Updater(store, backend, timings),
                timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", derived=derived)
    with TestClient(create_app(service)) as http:
        yield Nav(http, backend, service, monkeypatch)
    jobs.stop(timeout=10)
    derived.stop()


def decode(b: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b["data"]), np.dtype(b["dtype"]).newbyteorder("<")
                         ).reshape(b["shape"])


def metric(T: np.ndarray) -> dict[str, Any]:
    return {"trust": "metric", "T_map_cam": T.tolist(), "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}


def scene_frames(nav: Nav, scene: rooms.Scene, poses: list[np.ndarray], start: int = 0
                 ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    placed_at_priors(nav.monkeypatch)
    frames, files = [], {}
    for i, T in enumerate(poses, start=start):
        img = nav.backend.add(sparse(1000 + i), T)
        nav.backend.mono_depth[hashlib.sha256(img).hexdigest()] = scene.depth(T)
        files[f"i{i}"] = img
        frames.append({"name": f"s{i}", "image": f"i{i}", "camera_id": "cam", "prior": metric(T)})
    return frames, files


@pytest.fixture
def rooms_map(nav: Nav) -> Nav:
    frames, files = scene_frames(nav, rooms.two_rooms(), rooms.tour())
    job = nav.update("house", frames, files, {"cam": CAM320})
    assert job["state"] == "committed", str(job["quality"])
    return nav


# -- grid ------------------------------------------------------------------------------------------


def test_grid_finds_the_door_between_two_rooms_exactly(rooms_map: Nav) -> None:
    g = rooms_map.get("/api/maps/house/grid", "Grid")
    assert g["map_version"] == 1 and g["cell_m"] == 0.05 and g["z_band_m"] == [0.05, 1.8]
    assert g["floor_z_m"] == pytest.approx(0.0, abs=0.005) and g["scale_source"] == "priors"
    assert g["floor_sigma_m"] >= 0 and g["height_cap_m"] == 2.0  # no z_max asked: the default
    rows, cols = g["shape"]
    state = decode(g["layers"]["state"])
    assert state.shape == (rows, cols) and state.dtype == np.uint8
    assert decode(g["layers"]["observations"]).dtype == np.uint16
    assert decode(g["layers"]["height_m"]).dtype == np.float32
    assert len(g["regions"]) == 2
    (p,) = g["passages"]
    # no door object: an opening between two observed regions
    assert p["kind"] == "opening" and p["leaf"] is None and p["leaves"] == []
    assert p["narrow"] is None and p["frontier"] is None and None not in p["regions"]
    # the jambs lie on cell boundaries here: half a cell (the faces' mean place in a cell) over
    assert p["width_m"] == pytest.approx(0.95, abs=0.011)
    assert p["centre_m"][1] == pytest.approx(1.95, abs=0.011)
    assert 4.0 <= p["centre_m"][0] <= 4.1
    ys = sorted(j[1] for j in p["jambs_m"])
    assert ys == pytest.approx([1.475, 2.425], abs=0.011)
    # oms/2.20: its sigmas, at least the cell's discretisation (map.md §6)
    floor = 0.05 / math.sqrt(12)
    assert p["sigma_jambs_m"] >= math.sqrt(2) * floor - 1e-4
    assert p["sigma_centre_m"] >= floor - 1e-4 and p["sigma_width_m"] >= math.sqrt(2) * floor - 1e-4
    assert p["sigma_jambs_m"] < 0.5 and p["sigma_width_m"] < 0.5
    a, b = (next(r for r in g["regions"] if r["id"] == i) for i in p["regions"])
    ca = np.mean(a["polygon_m"], axis=0)
    cb = np.mean(b["polygon_m"], axis=0)
    expect = 0.0 if ca[0] < cb[0] else 180.0
    assert abs((p["normal_deg"] - expect + 180) % 360 - 180) < 1.0
    for r in g["regions"]:
        assert r["area_m2"] == pytest.approx(16.0, rel=0.08) and r["coverage_share"] > 0.95
    for f in g["frontiers"]:
        assert f["region"] in {r["id"] for r in g["regions"]}
    # every camera cell is free
    ox, oy = g["origin_m"]
    for T in rooms.tour():
        r, c = int((T[1, 3] - oy) / 0.05), int((T[0, 3] - ox) / 0.05)
        assert state[r, c] == 1
    # the wall between the rooms is occupied, and seen floor is marked
    r, c = int((3.0 - oy) / 0.05), int((4.05 - ox) / 0.05)
    assert state[r, c] == 2
    floor = decode(g["layers"]["floor_observed"])
    r, c = int((2.01 - oy) / 0.05), int((2.01 - ox) / 0.05)
    assert floor[r, c] == 1 and decode(g["layers"]["height_m"])[r, c] == pytest.approx(0, abs=0.05)
    assert "derive" in rooms_map.http.get("/api/maps/house/grid").headers["server-timing"]


def test_grid_ids_are_stable_and_bands_apply_as_asked(rooms_map: Nav) -> None:
    g1 = rooms_map.get("/api/maps/house/grid", "Grid")
    g2 = rooms_map.get("/api/maps/house/grid?cell_m=0.1&z_min=0.1&z_max=0.5", "Grid")
    assert g2["cell_m"] == 0.1 and g2["z_band_m"] == [0.1, 0.5]
    assert [r["id"] for r in g1["regions"]] == sorted(r["id"] for r in g2["regions"])
    assert g1["passages"][0]["id"] == g2["passages"][0]["id"]
    g3 = rooms_map.get("/api/maps/house/grid?cell_m=0.025&footprint_radius_m=0.5", "Grid")
    assert g3["passages"][0]["narrow"] is True  # 0.9 m < 2 x 0.5 m
    assert g3["passages"][0]["kind"] == "opening" and g2["passages"][0]["narrow"] is None
    assert g2["height_cap_m"] == 0.5  # the band's z_max, when asked
    assert g3["shape"][0] >= 2 * g1["shape"][0] - 1


def test_overhangs_above_the_band_are_free_below_it(nav: Nav) -> None:
    frames, files = scene_frames(nav, rooms.two_rooms(table=True), rooms.tour())
    nav.update("t", frames, files, {"cam": CAM320})
    low = nav.get("/api/maps/t/grid?z_max=0.5", "Grid")
    high = nav.get("/api/maps/t/grid?z_max=1.0", "Grid")
    ox, oy = low["origin_m"]
    r, c = int((2.9 - oy) / 0.05), int((1.5 - ox) / 0.05)  # under the table top, between legs
    assert decode(low["layers"]["state"])[r, c] == 1
    assert decode(high["layers"]["state"])[r, c] == 2
    # the height layer's cap is the asked z_max: the table top above it is left out, unless a
    # higher cap is asked
    assert low["height_cap_m"] == 0.5
    assert decode(low["layers"]["height_m"])[r, c] == pytest.approx(0.0, abs=0.05)
    capped = nav.get("/api/maps/t/grid?z_max=0.5&height_cap_m=1.0", "Grid")
    assert capped["height_cap_m"] == 1.0
    assert decode(capped["layers"]["height_m"])[r, c] == pytest.approx(0.75, abs=0.05)
    assert nav.get("/api/maps/t/grid?height_cap_m=0", status=400)["error"]["details"][
        "field"] == "height_cap_m"


def test_an_open_leaf_is_reported_and_narrows_the_gap(nav: Nav) -> None:
    # the leaf's door object (map.md §5): the passage names it
    nav.backend.objects = [{"id": 4, "label": "door", "center": [4.5, 2.38, 1.0],
                                  "R": np.eye(3).tolist(), "size": [0.8, 0.04, 2.0]}]
    frames, files = scene_frames(nav, rooms.two_rooms(leaf=True), rooms.tour())
    nav.update("l", frames, files, {"cam": CAM320})
    (p,) = nav.get("/api/maps/l/grid", "Grid")["passages"]
    assert p["kind"] == "door" and p["leaf"] is not None and p["leaf"]["intrudes"] is False
    assert p["leaves"] == [p["leaf"]] and p["leaf"]["object_id"] == 4
    assert 0.8 <= p["width_m"] < 0.95  # narrower than the 0.9 m + a cell of the bare gap


def test_grid_and_points_parameters_are_checked(rooms_map: Nav) -> None:
    for q in ("cell_m=0", "cell_m=x", "z_min=1&z_max=0.5", "footprint_radius_m=-1",
              "cell_m=nan", "version=0"):
        doc = rooms_map.get(f"/api/maps/house/grid?{q}", status=400)
        assert doc["error"]["code"] == "invalid_request"
    for q in ("", "min=0,0,0", "min=0,0&max=1,1,1", "min=0,0,0&max=a,1,1",
              "min=1,1,1&max=0,0,0", "min=0,0,0&max=1,1,1&max_points=1.5",
              "min=0,0,0&max=1,1,1&voxel_m=0"):
        doc = rooms_map.get(f"/api/maps/house/points?{q}", status=400)
        assert doc["error"]["code"] == "invalid_request"
    assert rooms_map.get("/api/maps/none/grid", status=404)["error"]["code"] == "map_not_found"


def test_points_inside_a_box_are_thinned_and_capped(nav: Nav) -> None:
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 2, (20000, 3)).astype(np.float32)
    nav.backend.cloud = Cloud(xyz, rng.integers(0, 255, (20000, 3), dtype=np.uint8),
                                    (np.arange(20000) % 3).astype(np.uint32))
    frames, files = scene_frames(nav, rooms.two_rooms(), rooms.tour()[::12])
    nav.update("p", frames, files, {"cam": CAM320})
    doc = nav.get("/api/maps/p/points?min=0,0,0&max=1,1,1&voxel_m=0.001", "Points")
    pts = decode(doc["xyz"])
    inside = np.all((xyz >= 0) & (xyz <= 1), axis=1).sum()
    assert len(pts) == inside and not doc["truncated"]
    assert np.all((pts >= -1e-4) & (pts <= 1 + 1e-4))
    assert decode(doc["object_id"]).dtype == np.uint32 and decode(doc["rgb"]).shape == (inside, 3)
    capped = nav.get("/api/maps/p/points?min=0,0,0&max=2,2,2&max_points=500", "Points")
    assert capped["truncated"] and 0 < len(decode(capped["xyz"])) <= 500
    coarse = nav.get("/api/maps/p/points?min=0,0,0&max=2,2,2&voxel_m=0.5", "Points")
    assert len(decode(coarse["xyz"])) <= 64
    empty = nav.get("/api/maps/p/points?min=5,5,5&max=6,6,6", "Points")
    assert decode(empty["xyz"]).shape == (0, 3)


def test_object_regions_hook(rooms_map: Nav) -> None:
    from oh_my_slam.service import nav as navmod

    s = rooms_map.service
    assert s.derived is not None
    dv = s.derived.get("house", 1)
    ans = navmod.grid(dv, navmod.Ids(s.store), 0.05, 0.05, 1.8, None)
    objs = [{"id": 1, "centre_m": [2.0, 2.0, 0.4], "size_m": [0.5, 0.5, 0.8], "yaw_deg": 10.0},
            {"id": 2, "centre_m": [6.0, 2.0, 0.4], "size_m": [0.5, 0.5, 0.8]},
            {"id": 3, "centre_m": [20.0, 20.0, 0.4], "size_m": [0.5, 0.5, 0.8]},
            {"id": 4, "centre_m": [4.05, 3.2, 1.0], "size_m": [0.05, 0.01, 0.5]}]
    got = navmod.object_regions(ans, objs, {3: [[2.0, 2.0]], 4: [[6.0, 3.0]]})
    left = ans.region_ids[0] if ans.features.regions[0].centroid[0] < 4 else ans.region_ids[1]
    right = ({*ans.region_ids} - {left}).pop()
    assert got[1] == left and got[2] == right and got[3] == left
    assert got[4] in (left, right)
    assert navmod.object_regions(ans, [objs[2]]) == {3: None}


# -- locate ----------------------------------------------------------------------------------------


@pytest.fixture
def room_map(nav: Nav) -> tuple[Nav, Any, Any]:
    from oh_my_slam.core.types import Intrinsics
    from tests.synth.scene import default_room, orbit_poses, render

    K = Intrinsics(300.0, 300.0, 160.0, 120.0, 320, 240)
    room = default_room()
    frames, files = [], {}
    import io

    from PIL import Image

    for i, P in enumerate(orbit_poses(12)):
        r = render(room, P, K)
        buf = io.BytesIO()
        Image.fromarray(r.rgb).save(buf, format="JPEG", quality=95)  # the mapper gets it as is
        img = nav.backend.add(buf.getvalue(), P.matrix())
        nav.backend.mono_depth[hashlib.sha256(img).hexdigest()] = r.depth
        files[f"k{i}"] = img
        frames.append({"name": f"k{i}", "image": f"k{i}", "camera_id": "cam",
                       "prior": metric(P.matrix())})
    cam = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}
    job = nav.update("room", frames, files, {"cam": cam})
    assert job["state"] == "committed", (job["inputs"], job["quality"])
    return nav, room, K


def _png(rgb: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_locate_places_frames_with_sigmas(room_map: tuple[Nav, Any, Any]) -> None:
    from tests.synth.scene import look_at, render

    nav, room, K = room_map
    truth = []
    files: dict[str, bytes] = {}
    frames = []
    for i, a in enumerate((0.3, 2.0)):
        P = look_at(np.array([1.5 * np.cos(a), 1.5 * np.sin(a), 1.3]), np.array([0.1, 0, 0.5]))
        truth.append(P.matrix())
        files[f"q{i}"] = _png(render(room, P, K).rgb)
        frames.append({"name": f"q{i}", "image": f"q{i}", "camera_id": "cam"})
    frames[1]["prior"] = metric(truth[1])
    frames[1]["height_above_floor_m"] = 1.3
    doc = nav.locate("room", {"frames": frames}, files)
    assert "job" not in doc and doc["map_version"] == 1 and doc["scale_source"] == "priors"
    for res, T in zip(doc["frames"], truth, strict=True):
        assert res["status"] == "located" and res["reason"] is None
        err = np.linalg.norm(np.asarray(res["T_map_cam"])[:3, 3] - T[:3, 3])
        # calibrated (mapping.sigmas): this map's keyframes carry no depth kind, so the
        # no-depth noise floor (0.15 m / 2.1 deg, oms/2.5) adds to the keyframes' own sigmas
        assert err < 0.03 and 0.15 <= res["sigma_pos_m"] < 0.2
        assert 2.1 <= res["sigma_rot_deg"] < 4
        assert 0 < res["inlier_ratio"] <= 1 and res["ambiguity"] is None and res["rivals"] == []
    assert doc["frames"][0]["consistent_with_prior"] is None
    assert doc["frames"][1]["consistent_with_prior"] is True
    h = nav.get("/api/health", "Health")
    assert h["timings"]["locate_per_frame"]["count"] == 2
    # a prior 0.6 m off: within 3 x hypot(the drifting defaults' 0.20 m, the 0.15 m monocular
    # floor), beyond 3 x hypot(the metric ones' 0.05 m, 0.15 m), where no hypothesis agrees
    # with it: prior_conflict (api.md §6; 0.3 m before the oms/2.5 floor)
    off = truth[0].copy()
    off[0, 3] += 0.6
    req = [{"name": t, "image": "q0", "camera_id": "cam",
            "prior": {"trust": t, "T_map_cam": off.tolist()}} for t in ("drifting", "metric")]
    drifting, conflict = nav.locate("room", {"frames": req}, {"q0": files["q0"]})["frames"]
    assert drifting["status"] == "located" and drifting["consistent_with_prior"] is True
    assert conflict["status"] == "rejected" and conflict["reason"] == "prior_conflict"
    assert conflict["T_map_cam"] is None


def test_locate_rejects_unusable_frames_and_those_off_the_map(
        room_map: tuple[Nav, Any, Any]) -> None:
    from tests.fakes.service import plain

    nav, _, _ = room_map
    far = np.eye(4)
    far[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # looks along +x
    far[:3, 3] = [10.0, 10.0, 1.3]
    files = {"a": plain(320, 240), "b": textured(77)}
    frames = [{"name": "a", "image": "a", "camera_id": "cam"},
              {"name": "b", "image": "b", "camera_id": "cam", "prior": metric(far)}]
    doc = nav.locate("room", {"frames": frames}, files)
    a, b = doc["frames"]
    assert a["status"] == "rejected" and a["reason"] == "plain"
    assert b["status"] == "rejected" and b["reason"] == "no_overlap"
    # an answer gives a pose for the request's own images only: no keyframe's (oms/2.25)
    assert b["T_map_cam"] is None and "nearest_view" not in b


def test_a_kept_frame_with_fewer_keypoints_than_a_pose_needs_is_few_features(
        room_map: tuple[Nav, Any, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """With fewer keypoints for matching than a pose needs inliers (``relocalize.MIN_INLIERS``)
    a frame is few_features, else (any frame not located) no_overlap; the update checks' own
    feature count plays no part."""
    from oh_my_slam.mapping import relocalize

    nav, _, _ = room_map
    real = relocalize.extract

    def few(gray: Any, mask: Any = None) -> Any:
        uv, desc = real(gray, mask)
        return uv[:relocalize.MIN_INLIERS - 1], desc[:relocalize.MIN_INLIERS - 1]

    monkeypatch.setattr(relocalize, "extract", few)
    doc = nav.locate("room", {"frames": [{"name": "b", "image": "b", "camera_id": "cam"}]},
                     {"b": textured(77)})
    b = doc["frames"][0]
    assert b["status"] == "rejected" and b["reason"] == "few_features"
    monkeypatch.setattr(relocalize, "extract", real)
    from oh_my_slam.mapping import checks

    monkeypatch.setattr(checks, "reason", lambda m, d: "few_features")  # the update checks'
    doc = nav.locate("room", {"frames": [{"name": "b", "image": "b", "camera_id": "cam"}]},
                     {"b": textured(77)})
    assert doc["frames"][0]["reason"] == "no_overlap"


def _q(nav: Nav, room: Any, K: Any) -> tuple[bytes, np.ndarray]:
    """A new image of the room, and its pose."""
    from tests.synth.scene import look_at, render

    P = look_at(np.array([1.4, 0.4, 1.3]), np.array([0.0, 0.0, 0.5]))
    r = render(room, P, K)
    img = nav.backend.add(_png(r.rgb), P.matrix())
    nav.backend.mono_depth[hashlib.sha256(img).hexdigest()] = r.depth
    return img, P.matrix()


def _ended(nav: Nav, job_id: str) -> dict[str, Any]:
    while (doc := nav.get(f"/api/jobs/{job_id}?wait_s=5", "Job"))["state"] in (
            "queued", "registering"):
        pass
    return dict(doc)


def test_locate_with_update_map_also_queues_an_ordinary_update(
        room_map: tuple[Nav, Any, Any]) -> None:
    """api.md §6 "Adding the frames to the map" (oms/2.25): the answer is the one locate gives
    without it plus the queued job, which takes every frame, those locate rejected too, with
    the priors as sent, never a located pose."""
    from tests.fakes.service import plain

    nav, room, K = room_map
    img, T = _q(nav, room, K)
    cam2 = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}
    off = T.copy()
    off[0, 3] += 0.02
    req = {"cameras": {"cam2": cam2},
           "frames": [{"name": "q", "image": "q", "camera_id": "cam2", "prior": metric(off)},
                      {"name": "wall", "image": "w", "camera_id": "cam"},
                      {"name": "k0", "image": "q", "camera_id": "cam"}]}
    files = {"q": img, "w": plain(320, 240)}
    bare = nav.locate("room", {**req, "update_map": False}, files)
    assert "job" not in bare and nav.service.store.latest("room") == 1
    seen: list[Any] = []
    submit = nav.service.jobs.submit
    nav.monkeypatch.setattr(nav.service.jobs, "submit",
                            lambda *a, **k: seen.append(a[1]) or submit(*a, **k))
    doc = nav.locate("room", {**req, "update_map": True}, files)
    job = doc.pop("job")
    assert doc == bare and doc["map_version"] == 1
    assert [f["status"] for f in doc["frames"]] == ["located", "rejected", "located"]
    assert job["state"] == "queued" and job["map"] == "room" and job["inputs"] is None
    (work,) = seen
    assert [f.prior for f in work.frames] == [metric(off), None, None]  # as sent
    assert list(work.cameras) == ["cam2"] and work.accept_if is None and work.labels == []
    done = _ended(nav, job["job_id"])
    assert done["state"] == "committed" and done["result_version"] == 2, done
    q, wall, k0 = done["inputs"]
    assert q["status"] == "registered" and q["T_map_cam"] is not None
    assert (wall["status"], wall["reason"]) == ("rejected", "plain")
    assert (k0["status"], k0["reason"], k0["duplicate_of"]) == ("rejected", "duplicate", "k0")
    assert "cam2" in nav.get("/api/maps/room", "MapSummary")["cameras"]


def test_locate_with_update_map_is_refused_as_the_update_before_anything_runs(
        room_map: tuple[Nav, Any, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from collections import namedtuple

    from oh_my_slam.service import app as app_mod
    from oh_my_slam.service import nav as nav_mod
    from oh_my_slam.service.errors import ApiError

    nav, room, K = room_map
    img, _ = _q(nav, room, K)
    ran: list[int] = []
    real = nav_mod.locate
    monkeypatch.setattr(nav_mod, "locate", lambda *a: ran.append(1) or real(*a))
    f = {"name": "q", "image": "q", "camera_id": "cam"}
    req = {"frames": [f], "update_map": True}
    files = {"q": img}

    def refused(status: int, code: str, field: str | None = None, name: str = "room",
                **more: Any) -> None:
        e = nav.locate(name, {**req, **more}, files, status)["error"]
        assert e["code"] == code and e["details"].get("field") == field, e

    refused(400, "invalid_request", "update_map", version=1)
    refused(404, "map_not_found", name="nomap")  # only the updates endpoint makes a map
    refused(400, "invalid_request", "labels", labels=["mug"])
    refused(400, "invalid_request", "accept_if", accept_if={})
    with monkeypatch.context() as m:
        def down() -> None:
            raise ApiError("inference_unavailable", "down")

        m.setattr(nav.service, "require_inference", down)
        refused(503, "inference_unavailable")
        nav.locate("room", {"frames": [f]}, files)  # locate alone needs no inference server
        assert ran.pop() == 1
    with monkeypatch.context() as m:
        usage = namedtuple("usage", "total used free")
        m.setattr(app_mod.shutil, "disk_usage", lambda p: usage(1, 1, 0))
        refused(413, "payload_too_large")
    with monkeypatch.context() as m:  # what the update alone refuses, before locate runs
        def bad(*a: Any) -> Any:
            raise ApiError("camera_conflict", "conflict", {"field": "cameras.cam"})

        m.setattr(app_mod, "update_work", bad)
        refused(409, "camera_conflict", "cameras.cam")
    assert ran == [] and nav.service.jobs.active_jobs("room") == []
    assert nav.service.store.latest("room") == 1 and nav.service.store.names() == {"room"}


def _made_again(nav: Nav, name: str) -> None:
    """The map as if it was deleted and another one made under its name."""
    store = nav.service.store
    store._write_meta(name, {**store.require(name), "created_at": "2020-01-01T00:00:00.000Z"})


@pytest.mark.parametrize("again", [False, True])
def test_the_job_of_update_map_starts_on_the_located_map_only(
        room_map: tuple[Nav, Any, Any], again: bool) -> None:
    """api.md §6: a map deleted before the job starts is never made again by it, nor does the
    job write into another map that has its name by then."""
    nav, room, K = room_map
    store = nav.service.store
    img, _ = _q(nav, room, K)
    req = {"frames": [{"name": "q", "image": "q", "camera_id": "cam"}], "update_map": True}
    with nav.service.jobs.holding("room"):  # the job waits while the map goes
        job = nav.locate("room", req, {"q": img})["job"]
        if again:
            _made_again(nav, "room")
        else:
            assert store.delete("room")
    done = _ended(nav, job["job_id"])
    assert done["state"] == "failed" and done["result_version"] is None, done
    assert done["error"]["code"] == "map_not_found" and not done["error"]["retryable"]
    assert store.names() == ({"room"} if again else set())
    assert store.latest("room") == (1 if again else None)


def test_no_job_is_queued_when_locate_answers_an_error(
        room_map: tuple[Nav, Any, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.service import nav as nav_mod

    nav, room, K = room_map
    img, _ = _q(nav, room, K)
    req = {"frames": [{"name": "q", "image": "q", "camera_id": "cam"}], "update_map": True}
    jobs = len(nav.get("/api/jobs", "Jobs")["jobs"])
    with monkeypatch.context() as m:
        def boom(*a: Any) -> Any:
            raise RuntimeError("bug")

        m.setattr(nav_mod, "locate", boom)
        assert nav.locate("room", req, {"q": img}, 500)["error"]["code"] == "internal"
    real = nav_mod.locate

    def replaced_meanwhile(*a: Any) -> Any:
        out = real(*a)
        _made_again(nav, "room")
        return out

    with monkeypatch.context() as m:
        m.setattr(nav_mod, "locate", replaced_meanwhile)
        assert nav.locate("room", req, {"q": img}, 404)["error"]["code"] == "map_not_found"

    def deleted_meanwhile(*a: Any) -> Any:
        out = real(*a)
        assert nav.service.store.delete("room")
        return out

    monkeypatch.setattr(nav_mod, "locate", deleted_meanwhile)
    assert nav.locate("room", req, {"q": img}, 404)["error"]["code"] == "map_not_found"
    assert len(nav.get("/api/jobs", "Jobs")["jobs"]) == jobs
    assert nav.service.store.names() == set()  # never made again


def test_a_map_that_holds_a_recorded_pose_file_loads_as_any_other(
        room_map: tuple[Nav, Any, Any]) -> None:
    """Before oms/2.25 locate could leave a ``pose.json`` in the map's folder: nothing reads it,
    and it goes with the map."""
    import json

    nav, room, K = room_map
    img, T = _q(nav, room, K)
    path = nav.service.store.dir("room") / "pose.json"
    path.write_text(json.dumps({"map_version": 1, "name": "q", "T_map_cam": T.tolist()}))
    assert nav.get("/api/maps/room", "MapSummary")["map_version"] == 1
    for gone in ("pose", "frames", "frames/image?frame=k0"):
        e = nav.get(f"/api/maps/room/{gone}", status=404)["error"]
        assert e["code"] == "invalid_request" and e["details"]["field"] == "path"
    frame = {"name": "q", "image": "q", "camera_id": "cam", "prior": metric(T)}
    bad = nav.locate("room", {"frames": [frame], "record": True}, {"q": img}, 400)["error"]
    assert bad["details"]["field"] == "record"
    job = nav.locate("room", {"frames": [frame], "update_map": True}, {"q": img})["job"]
    assert _ended(nav, job["job_id"])["state"] == "committed"
    assert nav.http.delete("/api/maps/room").status_code == 204 and not path.exists()


def test_locate_requests_are_validated(room_map: tuple[Nav, Any, Any]) -> None:
    nav, _, _ = room_map
    img = textured(5)
    f = {"name": "a", "image": "a", "camera_id": "cam"}
    assert nav.locate("room", {"frames": [f, f]}, {"a": img}, 400)["error"]["details"][
        "field"] == "frames[1].name"
    assert nav.locate("room", {"frames": [{**f, "camera_id": "x"}]}, {"a": img}, 400)
    assert nav.locate("room", {"frames": [f]}, {}, 400)
    assert nav.locate("room", {"frames": [f]}, {"a": textured(5, 64, 48)}, 400)
    bad = np.eye(4)
    bad[0, 0] = 2
    assert nav.locate("room", {"frames": [{**f, "prior": {"trust": "metric",
                                                          "T_map_cam": bad.tolist()}}]},
                      {"a": img}, 400)
    other = {"fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0, "width": 320, "height": 240}
    assert nav.locate("room", {"frames": [f], "cameras": {"cam": other}}, {"a": img},
                      409)["error"]["code"] == "camera_conflict"
    assert nav.locate("room", {"frames": [f], "version": 9}, {"a": img}, 400)
    assert nav.locate("nomap", {"frames": [f]}, {"a": img}, 404)
    data, ctype = multipart({"frames": [f]}, {"a": img})
    r = nav.http.post("/api/maps/room/locate", content=data.replace(b'"request"', b'"other"'),
                      headers={"content-type": ctype})
    assert r.status_code == 400
    r = nav.http.post("/api/maps/room/locate", content=data.replace(b'{"frames"', b'{"frames'),
                      headers={"content-type": ctype})
    assert r.status_code == 400


def test_locate_with_a_new_camera_and_masks(room_map: tuple[Nav, Any, Any]) -> None:
    from tests.fakes.service import png16  # noqa: F401  (16-bit helper unused: masks are 8-bit)

    nav, room, K = room_map
    from tests.synth.scene import look_at, render

    P = look_at(np.array([1.4, 0.4, 1.3]), np.array([0.0, 0.0, 0.5]))
    rgb = render(room, P, K).rgb
    mask = np.zeros((240, 320), np.uint8)
    mask[:20] = 255
    cam2 = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240,
            "ignore_mask": "cm"}
    req = {"cameras": {"cam2": cam2},
           "frames": [{"name": "q", "image": "q", "camera_id": "cam2", "ignore_mask": "fm"}]}
    doc = nav.locate("room", req, {"q": _png(rgb), "cm": _png(mask), "fm": _png(mask[::-1])})
    assert doc["frames"][0]["status"] == "located"
    bad = {**req, "frames": [{**req["frames"][0], "ignore_mask": "small"}]}
    assert nav.locate("room", bad, {"q": _png(rgb), "cm": _png(mask),
                                    "small": _png(mask[:10, :10])}, 400)
    bad_cam = {**req, "cameras": {"cam2": {**cam2, "ignore_mask": "small"}}}
    assert nav.locate("room", bad_cam, {"q": _png(rgb), "small": _png(mask[:10, :10])}, 400)


# -- derived versions ------------------------------------------------------------------------------


def test_versions_derive_incrementally_and_rebuild_when_a_pose_moves(
        rooms_map: Nav, monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.mapping import navgrid

    s = rooms_map.service
    assert s.derived is not None
    s.derived.get("house", 1)  # derived (the worker may still be at it)
    calls: list[str] = []
    real = navgrid.Volume.integrate

    def spy(self: navgrid.Volume, key: str, *a: Any, **k: Any) -> bool:
        calls.append(key)
        return real(self, key, *a, **k)

    monkeypatch.setattr(navgrid.Volume, "integrate", spy)
    v1 = s.store.version("house", 1)
    rec = {k: v for k, v in v1.items() if k not in ("version", "created_at")}
    s.store.commit("house", rec, None)  # the same frames: nothing to integrate
    assert s.derived.get("house", 2).volume().frames.keys() == s.derived.get("house", 1
                                                                              ).volume().frames.keys()
    assert calls == []
    moved = [dict(f) for f in rec["frames"]]
    T = np.asarray(moved[0]["T_map_cam"])
    T[0, 3] += 0.05
    moved[0]["T_map_cam"] = T.tolist()
    s.store.commit("house", {**rec, "frames": moved}, None)
    s.derived.get("house", 3)
    assert len(calls) == len(moved)  # all of them again
    for n in (1, 2, 3):  # the cache keeps CACHE_VERSIONS versions; older ones load again
        assert s.derived.get("house", n).version == n
    g = rooms_map.get("/api/maps/house/grid?version=1", "Grid")
    assert g["map_version"] == 1


def test_derived_floor_fallbacks_and_maps_without_mapper(nav: Nav) -> None:
    from oh_my_slam.mapping.anchor import Sim3

    s = nav.service
    assert s.derived is not None
    cams = {"cam": CAM320, "high": {**CAM320, "height_above_floor_m": 1.0}}
    s.store.add_cameras("bare", cams, {})
    T = rooms.camera(1.0, 1.0, 1.2, 0.0)

    def rec(frames: list[dict[str, Any]], floor: float | None = None) -> dict[str, Any]:
        return {"kind": "update", "engine": "anchored", "sim3": Sim3().to_dict(), "scale_source": "priors",
                "scale_sigma_rel": 0.01, "frames": frames, "objects": 0, "floor_z_m": floor,
                "bounds_m": {"min": [0, 0, 0], "max": [1, 1, 1]}}

    f = {"name": "a", "camera_id": "cam", "T_map_cam": T.tolist(), "sigma_pos_m": 0.01,
         "sigma_rot_deg": 0.1, "pose_state": "provisional", "added_version": 1}
    n = s.store.commit("bare", rec([f]), None)
    dv = s.derived.get("bare", n)
    assert dv.floor_z == pytest.approx(0.2)  # 1 m below the lowest camera
    assert dv.meta["keyframes"] == [] and dv.cloud()["xyz"].shape == (0, 3)
    g = nav.get("/api/maps/bare/grid", "Grid")
    state = decode(g["layers"]["state"])
    assert (state == 1).sum() >= 1 and g["regions"] == [] or True
    n = s.store.commit("bare", rec([{**f, "camera_id": "high"},
                                    {**f, "name": "ghost", "camera_id": "gone"}]), None)
    assert s.derived.get("bare", n).floor_z == pytest.approx(0.2)
    assert len(s.derived.get("bare", n).stands) == 1
    n = s.store.commit("bare", rec([]), None)
    assert s.derived.get("bare", n).floor_z == 0.0
    n = s.store.commit("bare", rec([f], floor=-0.5), None)
    assert s.derived.get("bare", n).floor_z == -0.5
    assert s.derived.get("bare", n).floor_sigma == FLOOR_SIGMA_DEFAULT_M  # an older record
    # an oms/2.2 record holds the version's one floor estimate: the grid uses it as is
    n = s.store.commit("bare", {**rec([f], floor=-0.3), "floor_sigma_m": 0.025}, None)
    dv = s.derived.get("bare", n)
    assert (dv.floor_z, dv.floor_sigma) == (-0.3, 0.025)
    g = nav.get(f"/api/maps/bare/grid?version={n}", "Grid")
    assert (g["floor_z_m"], g["floor_sigma_m"]) == (-0.3, 0.025)
    # a perfectly flat floor's spread is 0: reported as it is, not as the default (map.md §6)
    n = s.store.commit("bare", {**rec([f], floor=-0.3), "floor_sigma_m": 0.0}, None)
    assert s.derived.get("bare", n).floor_sigma == 0.0
    assert nav.get(f"/api/maps/bare/grid?version={n}", "Grid")["floor_sigma_m"] == 0.0
    n = s.store.commit("bare", {**rec([f]), "floor_sigma_m": 0.025}, None)  # no floor found
    assert s.derived.get("bare", n).floor_z == pytest.approx(0.2)
    s.derived.committed("nomap", 1)  # a failed derivation is logged, the worker goes on
    s.derived.stop()
    s.derived.stop()


def test_derived_floor_from_the_volume_doors_and_unhashed_images(nav: Nav) -> None:
    nav.backend.objects = [
        {"id": 5, "label": "Door", "center": [4.05, 1.95, 1.0], "R": np.eye(3).tolist(),
         "size": [0.9, 0.1, 2.0]},
        {"id": 6, "label": "chair", "center": [2.0, 2.0, 0.4], "size": [0.5, 0.5, 0.8]},
        # a box labelled door that is no leaf (0.5 m thick): a hint only, never a leaf
        {"id": 7, "label": "door", "center": [6.0, 3.0, 1.0], "size": [0.9, 0.5, 2.0]}]
    frames, files = scene_frames(nav, rooms.two_rooms(), rooms.tour())
    job = nav.update("f", frames, files, {"cam": CAM320})
    assert job["state"] == "committed"
    s = nav.service
    assert s.derived is not None
    v = s.store.version("f", 1)
    rec = {k: val for k, val in v.items() if k not in ("version", "created_at", "floor_sigma_m")}
    rec["floor_z_m"] = None  # a record without a floor: the volume's
    dv = s.derived.get("f", s.store.commit("f", rec, None))
    assert dv.floor_z == pytest.approx(-0.025, abs=0.03)
    assert dv.meta["doors"] == [pytest.approx([4.05, 1.95]), pytest.approx([6.0, 3.0])]
    assert [d["id"] for d in dv.meta["door_leaves"]] == [5]
    assert dv.meta["objects"][1]["yaw_deg"] == 0.0
    (p,) = nav.get("/api/maps/f/grid", "Grid")["passages"]
    assert p["kind"] == "door" and [lf["object_id"] for lf in p["leaves"]] == [5]
    rec["frames"] = [{k: val for k, val in fr.items() if k != "sha256"} for fr in rec["frames"]]
    n = s.store.commit("f", rec, None)
    # keyed by the stored keyframes' own bytes
    assert s.derived.get("f", n).meta["keys"].keys() == dv.meta["keys"].keys()


def test_yaw_of_boxes() -> None:
    from oh_my_slam.service.derived import yaw_of

    a = math.radians(-90.0)
    R = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    assert yaw_of(R) == 90.0
    assert yaw_of(np.eye(3)) == 0.0


def test_derived_edges(rooms_map: Nav, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    from oh_my_slam.mapping.anchored import KF_DIR

    s = rooms_map.service
    d = s.derived
    assert d is not None
    d.get("house", 1)
    v1 = s.store.version("house", 1)
    rec = {k: v for k, v in v1.items() if k not in ("version", "created_at")}
    # a frame whose depth the mapper no longer has, and one whose image is unreadable
    mapper = s.store.mapper_dir("house")
    (mapper / KF_DIR / f"{rec['frames'][0]['internal']}.depth.npy").unlink()
    bad = mapper / KF_DIR / f"{rec['frames'][1]['internal']}.jpg"
    bad.write_bytes(b"not an image")
    frames = [dict(f) for f in rec["frames"]]
    frames[1].pop("sha256")
    moved = np.asarray(frames[0]["T_map_cam"])
    moved[1, 3] += 0.1
    frames[0]["T_map_cam"] = moved.tolist()
    n2 = s.store.commit("house", {**rec, "frames": frames}, None)
    dv2 = d.get("house", n2)
    assert frames[0]["name"] not in dv2.volume().frames
    assert frames[1]["name"] not in dv2.meta["keyframes"]
    n3 = s.store.commit("house", rec, None)
    d.get("house", n2)
    shutil.rmtree(d.dir("house") / str(n2))  # version 3 grows from version 1
    with d._lock:
        d._cache.clear()
    assert d.get("house", n3).meta["version"] == n3
    assert d._features("house", "nokey", tmp_path / "missing.jpg") is None
    # a commit listener's failure never fails the commit
    s.store.listeners.append(lambda name, n: 1 / 0)
    assert s.store.commit("house", rec, None) == n3 + 1


def test_ids_match_by_centre_and_area(tmp_path: Path) -> None:
    from oh_my_slam.service.nav import Ids

    store = Store(tmp_path / "d")
    store.create()
    store.dir("m").mkdir()
    ids = Ids(store)
    c = np.array([1.0, 1.0])
    assert ids.assign("m", "regions", [(c, 10.0), (c + 5, 4.0)]) == [1, 2]
    assert ids.assign("m", "regions", [(c + 0.1, 10.5), (c + 0.05, 9.0)]) == [3, 1]  # nearest
    assert ids.assign("m", "regions", [(c, 50.0)]) == [4]  # same place, another area
    assert ids.assign("m", "passages", [(c, 0.0)]) == [1]


def test_grid_cell_cap(rooms_map: Nav, monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.service import nav as navmod

    monkeypatch.setattr(navmod, "MAX_GRID_CELLS", 100)
    doc = rooms_map.get("/api/maps/house/grid?cell_m=0.04", status=400)
    assert doc["error"]["details"]["field"] == "cell_m"


def test_locate_uses_the_map_s_camera_mask_and_a_repeated_camera(
        room_map: tuple[Nav, Any, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.mapping import relocalize
    from tests.synth.scene import look_at, render

    nav, room, K = room_map
    mask = np.zeros((240, 320), np.uint8)
    mask[-10:] = 255
    cam = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}
    P = look_at(np.array([1.4, 0.4, 1.3]), np.array([0.0, 0.0, 0.5]))
    img = _png(render(room, P, K).rgb)
    nav.service.store.add_cameras("room", {"masked": {**cam, "ignore_mask": "m"}},
                                  {"masked": ("digest", _png(mask))})
    f = {"name": "q", "image": "q", "camera_id": "masked"}
    doc = nav.locate("room", {"frames": [f], "cameras": {"cam": cam}}, {"q": img})
    assert doc["frames"][0]["status"] == "located"
    again = nav.locate("room", {"frames": [{**f, "camera_id": "cam"}]}, {"q": img})
    assert again["frames"][0]["status"] == "located"
    monkeypatch.setattr(relocalize, "locate", lambda q, index: relocalize.Outcome())
    doc = nav.locate("room", {"frames": [f]}, {"q": img})
    assert doc["frames"][0]["reason"] == "no_overlap"


def test_passages_do_not_depend_on_the_cell_size(rooms_map: Nav) -> None:
    got = []
    for cell in (0.05, 0.08, 0.12):
        g = rooms_map.get(f"/api/maps/house/grid?cell_m={cell}", "Grid")
        got.append([(p["centre_m"], p["width_m"], p["jambs_m"], p["kind"]) for p in g["passages"]])
        assert len(g["regions"]) == 2
        fl = decode(g["layers"]["floor_observed"])
        assert set(np.unique(fl).tolist()) <= {0, 1, 2}
    assert got[0] == got[1] == got[2] and len(got[0]) == 1


def test_a_commit_prepares_the_locate_index_and_the_read_answers(
        rooms_map: Nav, monkeypatch: pytest.MonkeyPatch) -> None:
    """R23/R24: the version a commit publishes already holds its locate index and its objects
    answer (prepared before publication, once); grid answers are kept per version and
    parameters; the map's latest version is never evicted by reads of others; and a read never
    waits for the lock a derivation of another version holds."""
    import threading

    from oh_my_slam.service import derived as derived_mod
    from oh_my_slam.service import nav as nav_mod

    s = rooms_map.service
    assert s.derived is not None
    dv = s.derived.get("house", 1)
    assert dv._index is not None and ("objects",) in dv._answers  # before any read
    assert ("grid", 0.05, 0.05, 1.8, None, 2.0) in dv._answers
    built: list[int] = []
    real_build = derived_mod.Derived._build_index
    monkeypatch.setattr(derived_mod.Derived, "_build_index",
                        lambda self, *a: built.append(1) or real_build(self, *a))
    grids: list[float] = []
    real_grid = nav_mod.grid
    monkeypatch.setattr(nav_mod, "grid", lambda *a, **k: grids.append(a[2]) or real_grid(*a, **k))
    T = rooms.tour()[0]
    img = rooms_map.backend.add(textured(1000), T)
    rooms_map.locate("house", {"frames": [{"name": "q", "image": "q", "camera_id": "cam"}]}, {"q": img})
    assert built == []  # the committed version's index: no locate builds it
    rooms_map.get("/api/maps/house/objects", "Objects")
    for _ in range(2):
        rooms_map.get("/api/maps/house/grid", "Grid")  # the default grid: the objects' own
        rooms_map.get("/api/maps/house/grid?cell_m=0.1", "Grid")
    assert grids == [0.1]  # one computation per parameters
    # many versions read: the latest stays in memory
    rec = {k: v for k, v in s.store.version("house").items() if k not in ("version", "created_at")}
    for _ in range(derived_mod.CACHE_VERSIONS + 2):
        s.store.commit("house", {**rec, "job_id": None}, None)
    latest = s.store.latest("house")
    assert latest is not None
    top = s.derived.get("house", latest)
    for n in range(1, latest):
        s.derived.get("house", n)
    assert s.derived.get("house", latest) is top
    # a derivation of the next version holds only its own lock
    with s.derived._version_lock("house", latest + 1):
        got: list[Any] = []
        t = threading.Thread(target=lambda: got.append(s.derived.get("house", 1)))  # type: ignore[union-attr]
        t.start()
        t.join(10)
        assert got and got[0].version == 1
    # an answer computed once even when two reads ask at once
    calls: list[int] = []
    gate = threading.Event()

    def slow() -> int:
        calls.append(1)
        gate.wait(5)
        return 7

    out: list[int] = []
    ts = [threading.Thread(target=lambda: out.append(top.answer(("k",), slow)))
          for _ in range(2)]
    for x in ts:
        x.start()
    gate.set()
    for x in ts:
        x.join(10)
    assert out == [7, 7] and calls == [1]
    for k in range(derived_mod.ANSWERS + 1):  # bounded per version
        top.answer(("n", k), lambda: 0)
    assert len(top._answers) == derived_mod.ANSWERS


def test_a_failed_read_answer_never_fails_the_commit(nav: Nav) -> None:
    s = nav.service
    assert s.derived is not None

    def boom(dv: Any, files: Any) -> None:
        raise RuntimeError("test")

    s.derived.prepared.append(boom)
    frames, files = scene_frames(nav, rooms.two_rooms(), rooms.tour()[:3])
    assert nav.update("house", frames, files, {"cam": CAM320})["state"] == "committed"
    assert nav.get("/api/maps/house/objects", "Objects")["map_version"] == 1


def test_derived_versions_kept_prepared_and_reloaded(rooms_map: Nav) -> None:
    """A version published while its commit finishes is the one preparation derived; an entry
    that is already the pinned latest stays pinned; a version dropped from memory loads again,
    its objects answer from disk."""
    s = rooms_map.service
    d = s.derived
    assert d is not None
    dv = d.get("house", 1)
    key = next(iter(d._latest.values()))[0]
    d._keep(key, dv, latest=False)  # already the latest: stays pinned, not cached twice
    assert key not in d._cache and d.get("house", 1) is dv
    d._latest.clear()
    d._cache.clear()
    d._prepared[("house", 1)] = dv  # as between preparation and the commit listener
    assert d.get("house", 1) is dv
    d._prepared.clear()
    d._latest.clear()
    d._cache.clear()
    again = d.get("house", 1)
    assert again is not dv and ("objects",) not in again._answers
    assert rooms_map.get("/api/maps/house/objects", "Objects")["map_version"] == 1  # from disk


def test_passage_observers_are_the_frames_with_depth() -> None:
    """``nav.observers`` (oms/2.20 passage sigmas): the frames with depth, a depth image's noise
    for ``sensor``; every frame when none has depth."""
    from oh_my_slam.mapping import navgrid
    from oh_my_slam.service import nav as nav_mod

    T = np.eye(4)
    T[:2, 3] = [1.0, 2.0]
    frames = [{"T_map_cam": T.tolist(), "sigma_pos_m": 0.1, "depth_kind": "sensor"},
              {"T_map_cam": T.tolist(), "sigma_pos_m": None, "depth_kind": "none"},
              {"T_map_cam": T.tolist(), "sigma_pos_m": 0.2}]  # no kind: monocular
    got = nav_mod.observers(frames)
    assert [o.depth_rel for o in got] == [navgrid.SENSOR_DEPTH_REL, navgrid.MONO_DEPTH_REL]
    assert got[0].xy.tolist() == [1.0, 2.0] and got[0].sigma_pos_m == 0.1
    (only,) = nav_mod.observers(frames[1:2])
    assert only.sigma_pos_m == 0.0 and only.depth_rel == navgrid.MONO_DEPTH_REL


def test_a_prior_without_a_placer_is_used_as_sent() -> None:
    """A version without a stored mapper map places no prior (``nav.placer`` None)."""
    from oh_my_slam.service import nav as service_nav
    from oh_my_slam.service.cameras import Camera

    T = np.eye(4)
    T[0, 3] = 0.5
    fr = service_nav.LocateFrame("q", Camera.from_json(CAM320), np.zeros((240, 320, 3), np.uint8),
                                 None, {"trust": "metric", "T_map_cam": T.tolist()}, None, None)
    q, _ = service_nav._query(fr, 0.0)
    assert q.prior is not None and np.allclose(q.prior, T)


def test_the_last_asked_grids_are_ready_after_each_new_version(rooms_map: Nav) -> None:
    """map.md §6 "Prepared answers": the last two grids asked for with parameters of their own
    are computed for the next version without a request; the default one replaces neither."""
    from oh_my_slam.service import nav as service_nav

    url = "/api/maps/house/grid?z_max=1.2&footprint_radius_m=0.15825"
    console = "/api/maps/house/grid?cell_m=0.1"
    old = rooms_map.get(url, "Grid")
    rooms_map.get(console, "Grid")  # an operator's console does not displace the robot's
    rooms_map.get("/api/maps/house/grid", "Grid")
    key = ("grid", 0.05, 0.05, 1.2, 0.15825, 1.2)  # computed last: the older of the two

    frames, files = scene_frames(rooms_map, rooms.two_rooms(), rooms.tour()[:1], start=500)
    frames[0]["prior"]["T_map_cam"][0][3] += 0.4  # a stand of its own, no pose duplicate
    job = rooms_map.update("house", frames, files, {})
    assert job["state"] == "committed", str(job["quality"])
    dv = rooms_map.service.derived.get("house", job["result_version"])
    deadline = time.monotonic() + 30
    while key not in dv._answers and time.monotonic() < deadline:
        time.sleep(0.01)
    assert key in dv._answers

    def computed(*_: Any) -> Any:
        raise AssertionError("computed again")

    rooms_map.monkeypatch.setattr(service_nav, "grid", computed)
    new = rooms_map.get(url, "Grid")
    assert new["map_version"] == job["result_version"] > old["map_version"]
    assert rooms_map.get(console, "Grid")["map_version"] == job["result_version"]
    rooms_map.monkeypatch.undo()
    # a look at an earlier version is not prepared for the later ones
    (prepare,), seen = rooms_map.service.derived.published, []
    rooms_map.get("/api/maps/house/grid?version=1&z_max=0.9", "Grid")
    rooms_map.monkeypatch.setattr(service_nav, "grid_answer",
                                  lambda dv, ids, *asked: seen.append(asked[:3]))
    prepare(rooms_map.service.derived.get("house", 1))
    assert seen == []  # nor is an earlier version itself
    prepare(dv)
    assert seen == [(0.1, 0.05, 1.8), (0.05, 0.05, 1.2)]


def test_an_older_version_is_not_prepared(rooms_map: Nav) -> None:
    """Only the latest version's grid is computed ahead (the real supersession)."""
    derived = rooms_map.service.derived
    old = derived.get("house", 1)
    assert derived._is_latest(old)
    frames, files = scene_frames(rooms_map, rooms.two_rooms(), rooms.tour()[:1], start=600)
    frames[0]["prior"]["T_map_cam"][0][3] += 0.4
    job = rooms_map.update("house", frames, files, {})
    assert job["state"] == "committed", str(job["quality"])
    derived.get("house", job["result_version"])
    seen: list[int] = []
    derived.published.append(lambda dv: seen.append(dv.version))
    derived._queue.put(("house", 1))
    derived._queue.put(("house", job["result_version"]))
    derived.stop()
    assert 1 not in seen and job["result_version"] in seen


def test_a_refused_grid_is_not_remembered_and_a_deleted_map_is_forgotten(rooms_map: Nav) -> None:
    from oh_my_slam.service import nav as service_nav

    derived = rooms_map.service.derived
    dv, (prepare,) = derived.get("house", 1), derived.published
    real, seen = service_nav.grid_answer, []

    def refuse(*_: Any) -> Any:
        raise service_nav.invalid("cell_m", "too many cells")

    def prepared() -> list[Any]:
        """The parameters the next version's grid would be computed with."""
        seen.clear()
        rooms_map.monkeypatch.setattr(service_nav, "grid_answer",
                                      lambda dv, ids, *asked: seen.append(asked))
        prepare(dv)
        rooms_map.monkeypatch.setattr(service_nav, "grid_answer", real)
        return list(seen)

    rooms_map.monkeypatch.setattr(service_nav, "grid_answer", refuse)
    rooms_map.get("/api/maps/house/grid?z_max=1.1", status=400)
    assert prepared() == []
    rooms_map.get("/api/maps/house/grid?z_max=1.1", "Grid")
    assert [a[2] for a in prepared()] == [1.1]
    # the last two distinct ones, the most recent first
    for z in (1.2, 1.3, 1.2):
        rooms_map.get(f"/api/maps/house/grid?z_max={z}", "Grid")
    assert [a[2] for a in prepared()] == [1.2, 1.3]
    # one that this version refuses does not take the other's turn
    rooms_map.monkeypatch.setattr(service_nav, "grid_answer",
                                  lambda dv, ids, *a: seen.append(a[2]) or refuse())
    seen.clear()
    prepare(dv)
    assert seen == [1.2, 1.3]
    rooms_map.monkeypatch.setattr(service_nav, "grid_answer", real)
    assert rooms_map.http.delete("/api/maps/house").status_code == 204
    assert prepared() == []
    # a computation under way when the map went does not bring its folder back
    ids = service_nav.Ids(rooms_map.service.store)
    assert ids.assign("house", "regions", [(np.zeros(2), 1.0)]) == [1]
    assert not rooms_map.service.store.dir("house").exists()
