"""``GET /api/maps/{name}/objects`` (O8) through the Starlette app: a ray-cast table scene
(``tests.synth.table``), placed exactly, with exact detections; the records validate against
``Objects``, ids persist, the item taken away is struck and gone the update after, the answer is
kept per state, regions and doors come from the grid."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.mapping import adjust, navgrid
from oh_my_slam.service import nav, objects
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import State, Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference, placed_at_truth, record, state
from tests.synth.room import jpeg
from tests.synth.table import K_TABLE, TOP, Item, TableScene, default_items, look_at
from tests.unit.test_map_objects import EYES, TARGET, detections
from tests.unit.test_service_api import Client

CAM = {"fx": K_TABLE.fx, "fy": K_TABLE.fy, "cx": K_TABLE.cx, "cy": K_TABLE.cy,
       "width": K_TABLE.width, "height": K_TABLE.height}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend(focal=400 / 640)
    placed_at_truth(monkeypatch, backend)
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", backend=backend, dry_run=updater.dry_run, derived=derived)
    with TestClient(create_app(service)) as http:
        yield Client(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


@functools.lru_cache(maxsize=32)
def _shot(scene_key: str, eye: tuple[float, float, float]) -> tuple[bytes, Any, Any, Any]:
    scene = SCENES[scene_key]()
    T = look_at(eye, TARGET)
    rgb, z, idx = scene.render(T)
    dets = [d for d in detections(scene, idx) if d.label != UNDETECTED]
    return jpeg(rgb, 95), z, T, dets


UNDETECTED = "undetected"


def _without_apple() -> TableScene:
    items = default_items()
    items[3].boxes = []
    return TableScene(items=items)


def _without_box() -> TableScene:
    items = default_items()
    items[1].boxes = []
    return TableScene(items=items)


THING = (np.array([0.2, 0.18, TOP]), np.array([0.3, 0.27, TOP + 0.07]))


def _replaced(label: str) -> TableScene:
    """A lower thing in the box's place."""
    items = default_items()
    items[1] = Item(label, [(tuple(THING[0]), tuple(THING[1]))], (240, 220, 60))
    return TableScene(items=items)


def _box_moved() -> TableScene:
    """The box elsewhere on the table, detected as a tin."""
    items = default_items()
    items[1] = Item("tin", [((0.2, 0.5, TOP), (0.4, 0.65, TOP + 0.12))], (200, 40, 40))
    return TableScene(items=items)


SCENES = {"full": TableScene, "box moved": _box_moved, "taken": _without_apple, "no box": _without_box,
          "vase": lambda: _replaced("vase"), "unknown": lambda: _replaced(UNDETECTED)}


def frames(c: Client, scene: str, eyes: list[tuple[float, float, float]], tag: str
           ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    out, files = [], {}
    for i, eye in enumerate(eyes):
        img, dep, T, dets = _shot(scene, eye)
        sha = hashlib.sha256(c.backend.add(img, T)).hexdigest()
        c.backend.detections[sha], c.backend.mono_depth[sha] = dets, dep
        files[f"{tag}{i}"] = img
        out.append({"name": f"{tag}{i}", "image": f"{tag}{i}", "camera_id": "cam"})
    return out, files


def moved(eyes: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """The eyes 6 cm aside: the same view again is a pose duplicate (api.md §4)."""
    return [(x + 0.06, y, z) for x, y, z in eyes]


def labels(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {o["label"]: o for o in doc["objects"]}


def test_objects_of_a_map(client: Client) -> None:
    fr, files = frames(client, "full", EYES[:4], "a")
    job = client.update("t", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job
    assert "objects" in job["timings_s"]
    assert client.get("/api/maps/t", "MapSummary")["objects"] == 4
    doc = client.get("/api/maps/t/objects", "Objects")
    assert doc["updated_at"] == job["updated_at"] and doc["scale_sigma_rel"] == 0.65
    o = labels(doc)
    assert set(o) == {"table", "box", "basket", "apple"}
    hs = sorted(s["height_m"] for s in doc["surfaces"])
    assert hs[0] == pytest.approx(0.0, abs=0.01) and hs[1] == pytest.approx(TOP, abs=0.01)
    # every surface with its height and outline sigmas (map.md §5), never 0; the outline's holds
    # the 65 % that a map does not know of its metres
    for sf in doc["surfaces"]:
        size = np.ptp(np.array(sf["polygon_m"]), axis=0).max()
        assert 0 < sf["sigma_height_m"] < 0.65 and 0.3 * size < sf["sigma_polygon_m"] < 4.0
    assert o["box"]["supported_by"]["kind"] == "surface"
    assert o["box"]["mean_rgb"] == pytest.approx([200, 40, 40], abs=6)
    assert all(x["region"] is not None for x in doc["objects"])
    # one floor estimate per state (map.md §5): the record's, which the grid answers as is
    rec = record(client.service.store, "t")
    grid = client.get("/api/maps/t/grid", "Grid")
    assert rec["floor_z_m"] == pytest.approx(0.0, abs=0.01) and rec["floor_sigma_m"] >= 0
    assert (grid["floor_z_m"], grid["floor_sigma_m"]) == (rec["floor_z_m"], rec["floor_sigma_m"])
    # computed before the commit took effect: the read loads it
    assert (state(client.service.store, "t").derived / objects.CACHE).exists()
    assert client.get("/api/maps/t/objects", "Objects") == doc
    assert client.get("/api/health", "Health")["timings"]["objects_read"]["count"] >= 1
    # the cloud's points carry the objects' ids
    pts = client.get("/api/maps/t/points?min=0.6,0.25,0.7&max=1.0,0.65,1.0", "Points")
    import base64

    ids = np.frombuffer(base64.b64decode(pts["object_id"]["data"]), np.uint32)
    assert {o["basket"]["id"], o["apple"]["id"]} <= set(ids.tolist())

    # the apple taken away: struck in the second update, the others keep their ids
    fr, files = frames(client, "taken", moved(EYES[:3]), "b")
    assert client.update("t", fr, files)["state"] == "committed"
    o2 = labels(client.get("/api/maps/t/objects", "Objects"))
    assert o2["apple"]["state"] == "struck" and o2["apple"]["id"] == o["apple"]["id"]
    assert {k: v["id"] for k, v in o2.items()} == {k: v["id"] for k, v in o.items()}
    # a struck record is the notice of a removal, no object of the map (map.md §5)
    assert client.get("/api/maps/t", "MapSummary")["objects"] == 3
    assert [m["objects"] for m in client.get("/api/maps", "Maps")["maps"]] == [3]
    # and gone the update after
    fr, files = frames(client, "taken", moved(EYES[3:4]), "c")
    assert client.update("t", fr, files)["state"] == "committed"
    assert "apple" not in labels(client.get("/api/maps/t/objects", "Objects"))
    assert client.get("/api/maps/t", "MapSummary")["objects"] == 3


def test_the_region_of_an_object_between_two_by_the_newest_image_that_detected_it(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §5 ``region``, also on a map made before 4.1: its object records then named the
    cameras (``seen_from``), in no order of time, and its answer was kept by older rules."""
    client.update("t", *frames(client, "full", [EYES[0], *EYES[1:4:2]], "a"), cameras={"cam": CAM})
    apple = labels(client.get("/api/maps/t/objects", "Objects"))["apple"]
    x = apple["centre_m"][0]
    now = state(client.service.store, "t")
    stood = [f["T_map_cam"][0][3] < x for f in now.record["frames"]]  # on its left
    assert stood[-2:] == [False, True]

    def region(x0: float, x1: float) -> navgrid.Region:
        return navgrid.Region(np.zeros((1, 1), bool), 1.0, np.zeros(2),
                              [[x0, -9], [x1, -9], [x1, 9], [x0, 9]], 1.0)

    rooms = navgrid.Features([region(-9, x - 0.02), region(x + 0.02, 9)], [], [], np.zeros((1, 1)))
    monkeypatch.setattr(nav, "grid_answer", lambda *_: nav.GridAnswer({}, rooms, [4, 5]))
    path = now.dir / "objects.json"
    old = json.loads(path.read_text())
    for o in old["objects"]:
        o["seen_from"] = [[-1.0, 0.0], [2.0, 0.0]]
    path.write_text(json.dumps(old))
    (now.derived / "objects.json").write_text("{}")

    def read(change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        path = now.mapper / "objects.json"
        kept = json.loads(path.read_text())
        [change(o) for o in kept["objects"] if o["id"] == apple["id"]]
        path.write_text(json.dumps(kept))
        (now.derived / objects.CACHE).unlink(missing_ok=True)
        assert client.service.derived is not None
        client.service.derived.forget(now.id)
        return labels(client.get("/api/maps/t/objects", "Objects"))["apple"]

    # the newest image, however its detections are ordered; not one that shows it masked
    assert read(lambda o: o["sightings"].sort(key=lambda s: s["cam"][0])) == {**apple, "region": 4}
    newest = now.record["frames"][-1]["internal"]
    assert read(lambda o: o["masked"].append(newest))["region"] == 5


def _left_of(client: Client, box: dict[str, Any], kept: Path | None = None) -> tuple[int, int]:
    """What the state holds in the box's place, its foot left out (what it lies on): cloud
    points, and voxels of the grid's volume with hits (derived into ``kept``)."""
    from oh_my_slam.mapping import navgrid

    c, h = np.array(box["centre_m"]), np.array(box["size_m"]) / 2
    lo, hi = c - h * [1, 1, 0.3], c + h
    kept = kept or state(client.service.store, "t").derived
    xyz = np.load(kept / "cloud.npz")["xyz"]
    _, P = navgrid.Volume.from_bytes((kept / "volume.npz").read_bytes()).hits()
    half = np.array([navgrid.VOXEL_M / 2, navgrid.VOXEL_M / 2, 0.0])  # a hit is known by its voxel
    return (int(((xyz >= lo) & (xyz <= hi)).all(axis=1).sum()),
            int(((lo - half <= P) & (hi + half >= P)).all(axis=1).sum()))


def _volume(s: State) -> Any:
    from oh_my_slam.mapping import navgrid

    return navgrid.Volume.from_bytes((s.derived / "volume.npz").read_bytes())


def test_what_is_seen_gone_stays_out_of_the_cloud_and_the_grid(client: Client, tmp_path: Path
                                                                ) -> None:
    """map.md §5: the update that sees the box gone clears its place, one image per update
    too, and a grid built again from the stored images leaves it cleared, but for what a later
    image shows there."""
    import shutil

    fr, files = frames(client, "full", EYES[:4], "a")
    assert client.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    box = labels(client.get("/api/maps/t/objects", "Objects"))["box"]
    points, voxels = _left_of(client, box)
    assert points > 5 and voxels > 0
    for k in range(3):
        fr, files = frames(client, "no box", moved(EYES[k:k + 1]), f"b{k}")
        assert client.update("t", fr, files)["state"] == "committed"
    assert "box" not in labels(client.get("/api/maps/t/objects", "Objects"))
    assert _left_of(client, box) == (0, 0)
    now = state(client.service.store, "t")
    assert len(now.record["cleared"]) == 1

    # the grid's volume built again from all its frames
    shutil.rmtree(now.derived)
    client.service.derived._derive(now, None)
    assert _left_of(client, box) == (0, 0)
    # put back: seen there again, it stays
    fr, files = frames(client, "full", [(x + 0.12, y, z) for x, y, z in EYES[:3]], "c")
    assert client.update("t", fr, files)["state"] == "committed"
    assert labels(client.get("/api/maps/t/objects", "Objects"))["box"]["state"] == "confirmed"
    assert min(_left_of(client, box)) > 0


@pytest.mark.parametrize("thing", ["vase", "unknown"])
def test_what_a_later_image_shows_in_a_cleared_place_stays(
        client: Client, tmp_path: Path, thing: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §3, §5: one image sees the box gone, the next ones show a lower thing in its
    place. It stays in the cloud and in the grid, whatever updates the images come in, and in
    what is built again."""
    import shutil

    # the images stand at the very same places whatever updates they come in, not at some tenths of
    # a millimetre from them: the two maps are compared cell by cell
    monkeypatch.setattr(adjust, "adjust", lambda *a: None)
    place = {"centre_m": (THING[0] + THING[1]) / 2, "size_m": THING[1] - THING[0]}
    held = {}
    for name, parts in {"one": [(0, 1, 2)], "two": [(0,), (1, 2)]}.items():
        fr, files = frames(client, "full", EYES[:4], "a")
        assert client.update(name, fr, files, cameras={"cam": CAM})["state"] == "committed"
        box = labels(client.get(f"/api/maps/{name}/objects", "Objects"))["box"]
        for part in parts:
            sent = [frames(client, thing if k else "no box", moved(EYES[k:k + 1]), f"b{k}")
                    for k in part]
            assert client.update(name, [f for fr, _ in sent for f in fr], {
                k: v for _, files in sent for k, v in files.items()})["state"] == "committed"
        s = state(client.service.store, name)
        assert len(s.record["cleared"]) == 1
        doc = labels(client.get(f"/api/maps/{name}/objects", "Objects"))
        assert ("vase" in doc) == (thing == "vase")
        held[name] = _left_of(client, place, s.derived)
        assert min(held[name]) > 5
    assert held["one"][1] == held["two"][1] and held["one"][0] > 0.8 * held["two"][0]

    # the grid's volume built again from all its frames
    s = state(client.service.store, "one")
    def derive(to: str, cleared: list[dict[str, Any]], base: State | None = None) -> State:
        got = State("one", tmp_path / to, copy.deepcopy(s.record))
        got.record["cleared"] = cleared
        shutil.copytree(s.dir, got.dir, ignore=shutil.ignore_patterns("derived"))
        client.service.derived._derive(got, base)
        return got

    # nor does it go from a volume that holds it already when an earlier image is found, only
    # then, to have seen the box gone; the box does
    before = derive("before", [])
    after = derive("after", s.record["cleared"], before)
    assert _volume(before).cleared == 0 and _volume(after).cleared == 1
    assert (_left_of(client, box, before.derived)[1] > _left_of(client, box, after.derived)[1]
            == _left_of(client, box, s.derived)[1] > 0)
    assert np.array_equal(_volume(after).hit > 0, _volume(s).hit > 0)


def test_detection_failure_fails_the_job(client: Client) -> None:
    client.backend.detect_error = True
    fr, files = frames(client, "full", EYES[:1], "a")
    job = client.update("t", fr, files, cameras={"cam": CAM})
    assert job["state"] == "failed"


def test_a_map_without_objects_lists_none(client: Client) -> None:
    fr, files = frames(client, "full", EYES[:1], "a")
    client.backend.detections.clear()
    job = client.update("e", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed"
    doc = client.get("/api/maps/e/objects", "Objects")
    assert doc["objects"] == [] and len(doc["surfaces"]) >= 1


def test_detections_on_a_coarser_grid_than_the_depth(client: Client) -> None:
    from oh_my_slam.core.types import Intrinsics

    client.backend.focal = 500 / 800
    K = Intrinsics(500.0, 500.0, 400.0, 300.0, 800, 600)
    scene = TableScene()
    frames_, files = [], {}
    for i, eye in enumerate(EYES[:2]):
        T = look_at(eye, TARGET)
        rgb, z, idx = scene.render(T, K)
        img = jpeg(rgb, 95)
        sha = hashlib.sha256(client.backend.add(img, T)).hexdigest()
        client.backend.detections[sha] = detections(scene, idx)
        client.backend.mono_depth[sha] = z
        files[f"k{i}"] = img
        frames_.append({"name": f"k{i}", "image": f"k{i}", "camera_id": "big"})
    cam = {"fx": 500.0, "fy": 500.0, "cx": 400.0, "cy": 300.0, "width": 800, "height": 600}
    job = client.update("b", frames_, files, cameras={"big": cam})
    assert job["state"] == "committed", job
    assert {g for _, g in client.backend.detected} == {(640, 480)}
    assert {"table", "box", "basket"} <= set(labels(client.get("/api/maps/b/objects", "Objects")))


def test_views_from_above_are_looked_at_closer(client: Client) -> None:
    """Keyframes looking down at the table top are looked at closer (the backend's
    ``look_closer`` gets their raised areas); the other labels it gives a detection count as
    evidence for the object's label."""
    from oh_my_slam.segmentation.api import Detection

    def closer(image: Path, regions: list[Any], dets: list[Detection]) -> list[Detection]:
        return [Detection(d.label, d.score, d.source, d.mask, d.box,
                          {"globe": 0.05} if d.label == "box" else {}) for d in dets]

    client.backend.closer = closer
    above = [(0.62, 0.42, TOP + 0.9), (0.58, 0.38, TOP + 0.95)]
    fr, files = frames(client, "full", above, "u")
    job = client.update("u", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job
    assert client.backend.looked and all(boxes for _, boxes in client.backend.looked)
    box = labels(client.get("/api/maps/u/objects", "Objects"))["box"]
    assert box["detected_as"] == ["box"]


def test_birdseye_of_the_current_state(client: Client) -> None:
    """GET birdseye.png draws the map from above; GET birdseye gives the same metadata; its
    pixel_to_map takes each object's footprint centre onto an outline pixel of its colour."""
    import io
    import json

    from PIL import Image

    fr, files = frames(client, "full", EYES[:4], "a")
    assert client.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    meta = client.get("/api/maps/t/birdseye", "Birdseye")
    summary = client.get("/api/maps/t", "MapSummary")  # the map's scale (map.md §8)
    assert (meta["map"], meta["updated_at"]) == ("t", summary["updated_at"])
    assert meta["scale_sigma_rel"] == summary["scale_sigma_rel"]
    r = client.http.get("/api/maps/t/birdseye.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert "server-timing" in r.headers
    img = Image.open(io.BytesIO(r.content))
    assert img.size == (meta["width"], meta["height"])
    text = img.text  # type: ignore[attr-defined]
    assert json.loads(text["pixel_to_map"]) == meta["pixel_to_map"]
    assert text["updated_at"] == meta["updated_at"] and text["map"] == "t"
    assert json.loads(text["scale_sigma_rel"]) == meta["scale_sigma_rel"]  # C2: the PNG's own
    def drawn(meta: dict[str, Any], png: bytes, o: dict[str, Any]) -> bool:
        """Whether the object's colour is drawn around its centre's pixel."""
        A = np.asarray(meta["pixel_to_map"])
        u, v, _ = np.linalg.inv(np.vstack([A, [0, 0, 1]])) @ [*o["centre_m"][:2], 1.0]
        rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
        r_px = max(o["size_m"][:2]) / A[0, 0] / 2 + 3
        ys, xs = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        near = np.hypot(xs - u, ys - v) <= r_px
        return bool((rgb[near] == o["color"]).all(axis=1).any())

    objects = client.get("/api/maps/t/objects", "Objects")["objects"]
    assert all(drawn(meta, r.content, o) for o in objects)
    # kept: a second read loads it. One kept from an earlier drawing is drawn again, once
    assert client.get("/api/maps/t/birdseye", "Birdseye") == meta
    kept = state(client.service.store, "t").derived
    now = json.loads((kept / "birdseye.json").read_text())
    for old in ({k: v for k, v in now.items() if k != "drawing"}, {**now, "drawing": 2}):
        (kept / "birdseye.json").write_text(json.dumps({**old, "width": 9999}))
        (kept / "birdseye.png").write_bytes(b"an earlier drawing")
        assert client.http.get("/api/maps/t/birdseye.png").content == r.content
        assert (kept / "birdseye.png").read_bytes() == r.content
        assert client.get("/api/maps/t/birdseye", "Birdseye") == meta
    fr2, files2 = frames(client, "taken", moved(EYES[1:3]), "b")
    assert client.update("t", fr2, files2)["state"] == "committed"
    meta2 = client.get("/api/maps/t/birdseye", "Birdseye")
    assert meta2["updated_at"] > meta["updated_at"]
    png2 = client.http.get("/api/maps/t/birdseye.png").content
    o2 = labels(client.get("/api/maps/t/objects", "Objects"))
    assert o2["apple"]["state"] == "struck"
    assert not drawn(meta2, png2, o2["apple"])  # seen gone: not drawn
    assert drawn(meta2, png2, o2["table"])
    client.get("/api/maps/none/birdseye.png", status=404)


def _volume_frames(client: Client) -> set[str]:
    from oh_my_slam.mapping import navgrid

    client.get("/api/maps/t/grid", "Grid")  # derived
    p = state(client.service.store, "t").derived / "volume.npz"
    return set(navgrid.Volume.from_bytes(p.read_bytes()).frames)


def _seen_by(client: Client) -> set[str]:
    """The frames whose detections the map's objects hold."""
    from oh_my_slam.mapping.map_objects import ObjectMap

    now = state(client.service.store, "t")
    names = {f["internal"]: f["name"] for f in now.record["frames"]}
    return {names[s.kid] for o in ObjectMap.load(now.mapper).objects for s in o.sightings}


def test_rejected_frames_contribute_nothing(client: Client) -> None:
    """api.md §4: a frame that fails a check, too close or bare, is no part of the map: neither
    its points, its occupancy nor its detections."""
    from tests.fakes.service import plain

    fr, files = frames(client, "full", EYES[:1], "a")
    assert client.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    before = client.get("/api/maps/t/objects", "Objects")["objects"]
    points = record(client.service.store, "t")["points"]
    more, files = frames(client, "full", EYES[1:4], "c")
    files["c0"] = plain(K_TABLE.width, K_TABLE.height)
    sha = hashlib.sha256(files["c1"]).hexdigest()  # nothing else confirms it, and it is near
    client.backend.turned[sha] = 90.0
    client.backend.mono_depth[sha] = np.full((K_TABLE.height, K_TABLE.width), 0.15)
    job = client.update("t", more[:2], {k: v for k, v in files.items() if "2" not in k})
    assert job["state"] == "rejected"
    assert [i["reason"] for i in job["inputs"]] == ["plain", "too_close"]
    # with one that registers
    job = client.update("t", more, files)
    assert job["state"] == "committed"
    assert [i["status"] for i in job["inputs"]] == ["rejected", "rejected", "registered"]
    assert record(client.service.store, "t")["points"] > points
    assert _volume_frames(client) == {"a0", "c2"} and _seen_by(client) <= {"a0", "c2"}
    after = client.get("/api/maps/t/objects", "Objects")["objects"]
    assert {o["id"] for o in before} <= {o["id"] for o in after}
