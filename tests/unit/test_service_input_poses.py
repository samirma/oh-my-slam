"""The only camera pose an answer gives is that of an image of its own request (map.md §2): every
read, a dry run, a locate, an analysis, a later job and a revert of a map of two updates are
walked for the poses and the camera centres of the other requests' images; the extents a version
answers (``MapSummary.bounds_m``, the bird's-eye image) come from its cloud and objects alone; the
schema gives a pose to an image's own status only."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from oh_my_slam.service import schema
from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.routes import ENDPOINTS
from oh_my_slam.service.store import Store, cloud_box
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference, multipart, plain
from tests.synth.table import K_TABLE
from tests.unit.test_anchored_objects import EYES
from tests.unit.test_service_analyse import ALL, An
from tests.unit.test_service_objects import CAM, _shot, frames

NEAR_M = 0.001
# positions no cell, voxel or surface of the scene lies on: a match is a camera's
FIRST = [(x + 0.0137, y + 0.0083, z + 0.0129) for x, y, z in EYES[:4]]
SECOND = [(x + 0.0713, y - 0.0633, z + 0.0317) for x, y, z in EYES[1:3]]
THIRD = (EYES[4][0] + 0.0171, EYES[4][1] + 0.0091, EYES[4][2] + 0.0113)


@pytest.fixture
def app(tmp_path: Path) -> Iterator[An]:
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run, derived=derived,
                      analyser=Analyser(store, backend))
    with TestClient(create_app(service)) as http:
        yield An(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


# -- the walk --------------------------------------------------------------------------------------


def _numbers(v: Any) -> np.ndarray | None:
    """A (nested) list of numbers, or a binary array of the API, as an array; else None."""
    if isinstance(v, dict) and {"dtype", "shape"} <= set(v) and isinstance(v.get("data"), str):
        return np.frombuffer(base64.b64decode(v["data"]), np.dtype(v["dtype"]).newbyteorder("<")
                             ).reshape(v["shape"]).astype(np.float64)
    if not isinstance(v, list) or not v:
        return None
    if not any(isinstance(e, list | dict) for e in v):  # beside a name or a null too
        v = [e for e in v if isinstance(e, int | float)]
    try:
        a = np.asarray(v)
    except ValueError:  # rows of unequal lengths
        return None
    return a.astype(np.float64) if a.dtype.kind in "iuf" else None


def _holds(a: np.ndarray, centre: np.ndarray) -> bool:
    """Whether consecutive numbers along any axis of ``a`` are a camera's centre, or a row of two
    its place on the floor plan."""
    if a.ndim == 1 and a.size > 1 and (np.linalg.norm(
            np.lib.stride_tricks.sliding_window_view(a, 2) - centre[:2], axis=-1) < NEAR_M).any():
        return True  # x and y beside anything else, a heading say
    for axis in range(a.ndim):
        rows = np.moveaxis(a, axis, -1)
        if rows.shape[-1] == 2:
            near = np.linalg.norm(rows - centre[:2], axis=-1) < NEAR_M
        elif rows.shape[-1] > 2:
            w = np.lib.stride_tricks.sliding_window_view(rows, 3, axis=-1)
            near = np.linalg.norm(w - centre, axis=-1) < NEAR_M
        else:
            continue
        if near.any():
            return True
    return False


def leaks(doc: Any, others: dict[str, np.ndarray], own: frozenset[str] = frozenset(),
          path: str = "") -> list[str]:
    """Where ``doc`` gives a camera pose that is not one of the request's ``own`` images, or the
    camera centre of an image of ``others`` (by name): its x and y, with z or without. A single
    coordinate and a rounded place are not found: ``bounds_m``, the PNG text and the grid, which
    could hold one, are not this walk's."""
    out = []
    if isinstance(doc, str):
        doc = [float(n) for n in re.findall(r"[-+]?\d+\.\d+", doc)]
    a = _numbers(doc)
    if a is not None:
        if a.shape[-2:] in ((4, 4), (3, 4)) or a.shape == (16,):
            out.append(f"{path}: a pose matrix")
        return out + [f"{path}: the camera of {n}" for n, c in others.items() if _holds(a, c)]
    if isinstance(doc, dict):
        scalars = np.array([float(v) for v in doc.values() if isinstance(v, int | float)])
        lists = [v for v in doc.values() if isinstance(v, list) and len(v) > 1
                 and all(isinstance(e, int | float) for e in v)]
        for n, c in others.items():
            if all((np.abs(scalars - x) < NEAR_M).any() for x in c[:2]) or any(  # in any order
                    len(u) == len(v) and _holds(np.array([u, v]).T, c)  # x[] and y[]
                    for u in lists for v in lists):
                out.append(f"{path}: the camera of {n}")
        parent = path.rsplit("[", 1)[0].rsplit(".", 1)[-1]
        for k, v in doc.items():
            if k == "T_map_cam" and parent in ("inputs", "frames") and doc.get("name") in own:
                continue
            out += leaks(v, others, own, f"{path}.{k}")
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            out += leaks(v, others, own, f"{path}[{i}]")
    return out


def test_the_walk_finds_a_pose_however_it_is_written() -> None:
    c = np.array([1.2137, -0.5083, 1.3129])
    T = np.eye(4)
    T[:3, 3] = c
    others = {"a": c}
    f32 = {"dtype": "float32", "shape": [2, 3],
           "data": base64.b64encode(np.array([[0, 0, 0], c], np.float32).tobytes()).decode()}
    for doc in ({"T_map_cam": T.tolist()}, {"inputs": [{"name": "a", "T_map_cam": T.tolist()}]},
                {"pose": T.tolist()}, {"pose": T[:3].tolist()}, {"pose": T.ravel().tolist()},
                {"at": c.tolist()}, {"at": (c + 0.0004).tolist()}, {"path": [c[:2].tolist()] * 2},
                {"x": c[0], "y": c[1], "z": c[2]}, {"xyz": f32}, [[{"q": [0.0, *c.tolist()]}]],
                {"at": ["a", *c.tolist()]}, {"at": [*c.tolist(), None]}, {"at": f"at {c.tolist()}"},
                {"y": c[1], "n": 3, "x": c[0]}, {"at": [c[0], c[1], 90.0]},
                {"x": [0.0, c[0]], "n": 2, "y": [0.0, c[1]], "z": [0.0, c[2]]}):
        assert leaks(doc, others), doc
    own = {"inputs": [{"name": "b", "T_map_cam": T.tolist()}], "n": [1, 2.5], "s": ["x"],
           "rows": [[1], [1, 2]], "at": (c + 0.01).tolist(), "none": {"T_map_cam": None}}
    assert leaks(own, others, frozenset({"b"})) == []


# -- every answer ----------------------------------------------------------------------------------


def _png_text(c: An, path: str) -> dict[str, Any]:
    r = c.http.get(path)
    assert r.status_code == 200
    out = {}
    for k, v in Image.open(io.BytesIO(r.content)).text.items():  # type: ignore[attr-defined]
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def test_no_answer_gives_a_camera_of_another_request(app: An) -> None:
    fr, files = frames(app, "full", FIRST, "first")
    first = app.update("t", fr, files, labels=["Red Mug"], cameras={"cam": CAM})
    assert first["state"] == "committed", first
    fr2, files2 = frames(app, "full", SECOND, "second")
    # each image's camera, as sent and as the map holds it, by a name of its own
    sent = {f["name"]: np.asarray(f["prior"]["T_map_cam"])[:3, 3] for f in fr + fr2}
    mine = frozenset(f["name"] for f in fr2)

    def cameras(but: frozenset[str] = frozenset()) -> dict[str, np.ndarray]:
        held = {r["name"]: np.asarray(r["T_map_cam"])[:3, 3]
                for r in app.service.store.version("t")["frames"]}
        return {**{f"{n} as sent": c for n, c in sent.items() if n not in but},
                **{f"{n} as held": c for n, c in held.items() if n not in but}}

    # requests with images: their own images' poses alone
    data, ctype = multipart({"frames": fr2}, files2)
    r = app.http.post("/api/maps/t/updates?dry_run=1", content=data,
                      headers={"content-type": ctype})
    assert r.status_code == 200, r.text
    dry = app.check(r, "DryRun")
    assert leaks(dry, cameras(mine), mine) == []
    second = app.update("t", fr2, files2)
    assert second["state"] == "committed" and second["inputs"][0]["T_map_cam"], second
    assert leaks(second, cameras(mine), mine) == []
    assert len(cameras()) == 2 * (len(FIRST) + len(SECOND))  # every image is in the map

    img, dep, T, _ = _shot("full", THIRD)
    data, ctype = multipart({"frames": [{"name": "q", "image": "q", "camera_id": "cam"}]},
                            {"q": img})
    r = app.http.post("/api/maps/t/locate", content=data, headers={"content-type": ctype})
    found = app.check(r, "Locate")
    assert found["frames"][0]["status"] == "located", found
    assert leaks(found, cameras(), frozenset({"q"})) == []
    app.backend.up = (0.0, -1.0, 0.0)
    seen = app.analyse({"image": "i", "depth": "d", "camera_id": "cam", "map": "t",
                        "T_map_cam": T.tolist(), "outputs": ALL}, {"i": img, "d": dep})
    assert seen["frame"] == "map" and leaks(seen, cameras()) == []

    # every read there is: a new one has to be added here
    box = "min=-9,-9,-9&max=9,9,9&voxel_m=0.02"
    reads: dict[str, list[str]] = {
        "/api/health": [""], "/api/openapi.json": [""], "/api/maps": [""],
        "/api/jobs": ["", "?map=t"], "/api/jobs/{id}": [""], "/api/maps/{name}": ["", "?version=1"],
        "/api/maps/{name}/versions": [""], "/api/maps/{name}/objects": ["", "?version=1"],
        "/api/maps/{name}/grid": ["", "?version=1", "?cell_m=0.02&footprint_radius_m=0.2"],
        "/api/maps/{name}/points": [f"?{box}", f"?{box}&version=1"],
        "/api/maps/{name}/birdseye": ["", "?version=1"],
        "/api/maps/{name}/birdseye.png": ["", "?version=1"]}
    gets = {e.path: e for e in ENDPOINTS if e.method == "GET"}
    assert set(reads) == set(gets)
    for path, queries in reads.items():
        for q in queries:
            url = path.format(name="t", id=second["job_id"]) + q
            own = mine if "{id}" in path else frozenset[str]()
            doc = _png_text(app, url) if path.endswith(".png") \
                else app.get(url, gets[path].responses[200])
            assert leaks(doc, cameras(own), own) == [], url
    r = app.http.post("/api/maps/t/revert", json={"to_version": 1})
    assert leaks(app.check(r, "MapSummary"), cameras()) == []


# -- extents ---------------------------------------------------------------------------------------


def _forget(app: An) -> None:
    """The derived versions read again from disk, as after a restart."""
    d = app.service.derived
    assert d is not None
    with d._lock:
        d._cache.clear()
        d._latest.clear()
        d._prepared.clear()


def test_the_bounds_are_the_cloud_s_whatever_the_cameras_and_the_record(app: An) -> None:
    """One view from above of a table: its camera lies outside its cloud. A record an earlier
    release wrote, whose box covers the camera, answers the cloud's box too, and is left as it
    is."""
    fr, files = frames(app, "full", FIRST[:1], "a")
    assert app.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    centre = np.asarray(fr[0]["prior"]["T_map_cam"])[:3, 3]
    d = app.service.derived
    assert d is not None
    xyz = d.get("t", 1).cloud()["xyz"]
    assert xyz[:, 1].min() > centre[1] + 0.05  # the camera stands behind everything it sees
    summary = app.get("/api/maps/t", "MapSummary")
    assert summary["bounds_m"] == cloud_box(xyz)
    meta = app.get("/api/maps/t/birdseye", "Birdseye")
    bottom = np.asarray(meta["pixel_to_map"]) @ [0, meta["height"] - 1, 1]
    assert bottom[1] > centre[1]  # the image ends before the camera's place, margin included
    text = _png_text(app, "/api/maps/t/birdseye.png")
    assert set(text) == {"map", "map_version", "Description", "pixel_to_map", "map_to_pixel",
                         "metres_per_pixel", "legend", "scale_source", "scale_sigma_rel"}

    path = app.service.store.dir("t") / "versions" / "1.json"
    record = json.loads(path.read_text())
    del record["bounds_of"]
    record["bounds_m"] = cloud_box(np.vstack([xyz, centre]))
    assert record["bounds_m"] != summary["bounds_m"]
    path.write_text(json.dumps(record))
    _forget(app)
    assert app.get("/api/maps/t", "MapSummary") == summary
    reverted = app.http.post("/api/maps/t/revert", json={"to_version": 1}).json()
    assert reverted["map_version"] == 2 and reverted["bounds_m"] == summary["bounds_m"]
    assert app.get("/api/maps/t", "MapSummary")["bounds_m"] == summary["bounds_m"]
    assert json.loads(path.read_text()) == record


def test_a_map_without_points_answers_its_origin(app: An) -> None:
    """A first image that shows nothing is kept at its prior and gives no point: the bounds are
    the empty box at the map's origin and the image is drawn around it, wherever it stood."""
    prior = frames(app, "full", FIRST[:1], "a")[0][0]["prior"]
    job = app.update("t", [{"name": "w", "image": "w", "camera_id": "cam", "prior": prior}],
                     {"w": plain(K_TABLE.width, K_TABLE.height)}, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["inputs"][0]["status"] == "kept_at_prior", job
    assert app.service.store.version("t")["points"] == 0
    zero = {"min": [0.0] * 3, "max": [0.0] * 3}
    assert app.get("/api/maps/t", "MapSummary")["bounds_m"] == zero
    meta = app.get("/api/maps/t/birdseye", "Birdseye")
    mid = np.asarray(meta["pixel_to_map"]) @ [meta["width"] // 2, meta["height"] // 2, 1]
    assert meta["width"] == meta["height"] and np.abs(mid).max() <= 0.01
    # the box is one a client may read the points over
    q = "min=0,0,0&max=0,0,0&voxel_m=0.01"
    assert app.get(f"/api/maps/t/points?{q}", "Points")["xyz"]["shape"] == [0, 3]


# -- the schema ------------------------------------------------------------------------------------


def _refs(node: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """(path, name of the definition) of every reference below a schema node."""
    if isinstance(node, dict):
        if isinstance(node.get("$ref"), str):
            yield path, node["$ref"].rsplit("/", 1)[-1]
        for k, v in node.items():
            yield from _refs(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _refs(v, f"{path}/{i}")


def test_an_answer_s_schema_gives_a_pose_to_its_own_images_only() -> None:
    defs = schema.document()["$defs"]
    todo = [n for e in ENDPOINTS for n in e.responses.values() if n]
    reached: set[str] = set()
    poses = set()
    while todo:
        name = todo.pop()
        if name in reached:
            continue
        reached.add(name)
        for path, to in _refs(defs[name]):
            if to == "Mat4":
                poses.add((name, next(p for p in reversed(path.split("/")) if p[:2] == "T_")))
            else:
                todo.append(to)
    assert poses == {
        ("InputStatus", "T_map_cam"), ("LocateResult", "T_map_cam"),  # an image of the request
        ("Analysis", "T_ref_frame_refined"),  # the request's second view, in its first
        ("BodyMount", "T_body_cam")}  # a camera's mount, as the client sent it: no camera's place
