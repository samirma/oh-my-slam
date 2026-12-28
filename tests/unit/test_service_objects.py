"""``GET /api/maps/{name}/objects`` (O8) through the Starlette app on the prior-first path: a
ray-cast table scene (``tests.synth.table``) with depth images, metric priors and exact
detections; the records validate against ``Objects``, ids persist, the item taken away is
struck and gone the update after, the answer is kept per state, regions and doors come from
the grid."""

from __future__ import annotations

import copy
import functools
import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import State, Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference, record, state
from tests.synth.room import jpeg, png_depth
from tests.synth.table import K_TABLE, TOP, Item, TableScene, default_items, look_at
from tests.unit.test_anchored_objects import EYES, TARGET, detections
from tests.unit.test_service_api import Client

CAM = {"fx": K_TABLE.fx, "fy": K_TABLE.fy, "cx": K_TABLE.cx, "cy": K_TABLE.cy,
       "width": K_TABLE.width, "height": K_TABLE.height}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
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
                      version="test", dry_run=updater.dry_run, derived=derived)
    with TestClient(create_app(service)) as http:
        yield Client(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


@functools.lru_cache(maxsize=32)
def _shot(scene_key: str, eye: tuple[float, float, float]) -> tuple[bytes, bytes, Any, Any]:
    scene = SCENES[scene_key]()
    T = look_at(eye, TARGET)
    rgb, z, idx = scene.render(T)
    dets = [d for d in detections(scene, idx) if d.label != UNDETECTED]
    return jpeg(rgb, 95), png_depth(z), T, dets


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


SCENES = {"full": TableScene, "taken": _without_apple, "no box": _without_box,
          "vase": lambda: _replaced("vase"), "unknown": lambda: _replaced(UNDETECTED)}


def frames(c: Client, scene: str, eyes: list[tuple[float, float, float]], tag: str
           ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    out, files = [], {}
    for i, eye in enumerate(eyes):
        img, dep, T, dets = _shot(scene, eye)
        sha = hashlib.sha256(img).hexdigest()
        c.backend.detections[sha], c.backend.ups[sha] = dets, T[2, :3]
        files[f"{tag}{i}"], files[f"{tag}{i}d"] = img, dep
        out.append({"name": f"{tag}{i}", "image": f"{tag}{i}", "depth": f"{tag}{i}d",
                    "camera_id": "cam", "prior": {"trust": "metric", "T_map_cam": T.tolist(),
                                                  "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}})
    return out, files


def moved(eyes: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """The eyes 6 cm aside: the same view again is a pose duplicate (api.md §4)."""
    return [(x + 0.06, y, z) for x, y, z in eyes]


def labels(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {o["label"]: o for o in doc["objects"]}


def test_objects_of_an_anchored_map(client: Client) -> None:
    fr, files = frames(client, "full", EYES[:4], "a")
    job = client.update("t", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job
    assert "objects" in job["timings_s"]
    assert client.get("/api/maps/t", "MapSummary")["objects"] == 4
    doc = client.get("/api/maps/t/objects", "Objects")
    assert doc["updated_at"] == job["updated_at"] and doc["scale_source"] in ("depth", "priors")
    o = labels(doc)
    assert set(o) == {"table", "box", "basket", "apple"}
    hs = sorted(s["height_m"] for s in doc["surfaces"])
    assert hs[0] == pytest.approx(0.0, abs=0.01) and hs[1] == pytest.approx(TOP, abs=0.01)
    # oms/2.20: every surface with its height and outline sigmas (map.md §5), never 0
    for sf in doc["surfaces"]:
        assert 0 < sf["sigma_height_m"] < 0.2 and 0.02 <= sf["sigma_polygon_m"] < 0.3
    assert o["apple"]["inside_of"]["id"] == o["basket"]["id"]
    assert o["box"]["supported_by"]["kind"] == "surface"
    assert o["box"]["mean_rgb"] == pytest.approx([200, 40, 40], abs=6)
    assert all(x["region"] is not None for x in doc["objects"])
    assert "seen_from" not in doc["objects"][0]
    # one floor estimate per state (map.md §5): the record's, which the grid answers as is
    rec = record(client.service.store, "t")
    grid = client.get("/api/maps/t/grid", "Grid")
    assert rec["floor_z_m"] == pytest.approx(0.0, abs=0.01) and rec["floor_sigma_m"] > 0
    assert (grid["floor_z_m"], grid["floor_sigma_m"]) == (rec["floor_z_m"], rec["floor_sigma_m"])
    # computed before the commit took effect: the read loads it
    assert (state(client.service.store, "t").derived / "objects.json").exists()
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
    too, and what is fused again from the stored images (a re-placement, a rebuilt grid)
    leaves it cleared, but for what a later image shows there."""
    import shutil

    from oh_my_slam.mapping.anchored import AnchoredMap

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

    # the cloud fused again from the stored images, and the grid's volume from all its frames
    m = AnchoredMap.load(now.mapper)
    m._refuse(set())
    shutil.rmtree(now.derived)
    client.service.derived._derive(now, None)
    assert _left_of(client, box) == (0, 0)
    xyz = m.cloud.points()
    place = np.abs(xyz - box["centre_m"]) <= np.array(box["size_m"]) * [0.5, 0.5, 0.15]
    assert not place.all(axis=1).any()
    # without the kept place both would bring it back
    kept_places = now.record["cleared"]
    (raw := now.record).update(cleared=[{**c, "frames": ["gone"]} for c in raw["cleared"]])
    shutil.rmtree(now.derived)
    client.service.derived._derive(now, None)
    assert _left_of(client, box)[1] > 0

    # an old image confirmed since then, and every image re-placed: neither brings it back
    def derive(name: str, change: Any, base: State | None = None) -> State:
        got = State("t", tmp_path / name, copy.deepcopy(raw))
        got.record["cleared"] = kept_places
        shutil.copytree(now.dir, got.dir, ignore=shutil.ignore_patterns("derived"))
        for f in got.record["frames"]:
            change(f)
        client.service.derived._derive(got, base)
        return got

    def unconfirmed(f: dict[str, Any]) -> None:
        if f["name"] == "a0":
            f.update(pose_state="kept_at_prior", content=False)

    before = derive("before", unconfirmed)
    assert "a0" not in _volume(before).frames and _volume(before).cleared == 1
    after = derive("after", lambda f: None, before)
    scratch = derive("scratch", lambda f: None)
    assert "a0" in _volume(after).frames and _left_of(client, box, after.derived)[1] == 0
    assert np.array_equal(_volume(after).hit, _volume(scratch).hit)
    again = derive("again", lambda f: None, scratch)  # nothing to add: extended as it is
    assert np.array_equal(_volume(again).hit, _volume(scratch).hit)

    def moved_on(f: dict[str, Any]) -> None:
        f["T_map_cam"][1][3] += 0.2

    x, y, z = box["centre_m"]
    there = {**box, "centre_m": [x, y + 0.2, z]}
    assert _left_of(client, there, derive("moved", moved_on, scratch).derived)[1] == 0

    # put back: seen there again, it stays
    fr, files = frames(client, "full", [(x + 0.12, y, z) for x, y, z in EYES[:3]], "c")
    assert client.update("t", fr, files)["state"] == "committed"
    assert labels(client.get("/api/maps/t/objects", "Objects"))["box"]["state"] == "confirmed"
    assert min(_left_of(client, box)) > 0


@pytest.mark.parametrize("thing", ["vase", "unknown"])
def test_what_a_later_image_shows_in_a_cleared_place_stays(client: Client, tmp_path: Path,
                                                           thing: str) -> None:
    """map.md §3, §5: one image sees the box gone, the next ones show a lower thing in its
    place. It stays in the cloud and in the grid, whatever updates the images come in, and in
    what is built again."""
    import shutil

    from oh_my_slam.mapping.anchored import AnchoredMap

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

    # built again: the cloud from the stored images, the grid's volume from all its frames
    s = state(client.service.store, "one")
    m = AnchoredMap.load(s.mapper)
    m._refuse(set())
    lo, hi = THING[0] + [0, 0, 0.02], THING[1] + 0.01
    xyz = m.cloud.points()
    assert ((xyz >= lo) & (xyz <= hi)).all(axis=1).sum() > 0.8 * held["one"][0]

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


def test_an_empty_anchored_map_lists_nothing(client: Client) -> None:
    fr, files = frames(client, "full", EYES[:1], "a")
    client.backend.detections.clear()
    job = client.update("e", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed"
    doc = client.get("/api/maps/e/objects", "Objects")
    assert doc["objects"] == [] and len(doc["surfaces"]) >= 1


def test_detections_on_a_coarser_grid_than_the_depth(client: Client) -> None:
    from oh_my_slam.core.types import Intrinsics

    K = Intrinsics(500.0, 500.0, 400.0, 300.0, 800, 600)
    scene = TableScene()
    frames_, files = [], {}
    for i, eye in enumerate(EYES[:2]):
        T = look_at(eye, TARGET)
        rgb, z, idx = scene.render(T, K)
        img = jpeg(rgb, 95)
        client.backend.detections[hashlib.sha256(img).hexdigest()] = detections(scene, idx)
        files[f"k{i}"], files[f"k{i}d"] = img, png_depth(z)
        frames_.append({"name": f"k{i}", "image": f"k{i}", "depth": f"k{i}d", "camera_id": "big",
                        "prior": {"trust": "metric", "T_map_cam": T.tolist(),
                                  "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}})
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
    assert (meta["scale_source"], meta["scale_sigma_rel"]) == (summary["scale_source"],
                                                               summary["scale_sigma_rel"])
    r = client.http.get("/api/maps/t/birdseye.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert "server-timing" in r.headers
    img = Image.open(io.BytesIO(r.content))
    assert img.size == (meta["width"], meta["height"])
    text = img.text  # type: ignore[attr-defined]
    assert json.loads(text["pixel_to_map"]) == meta["pixel_to_map"]
    assert text["updated_at"] == meta["updated_at"] and text["map"] == "t"
    assert text["scale_source"] == meta["scale_source"]  # C2: the PNG's own scale
    assert json.loads(text["scale_sigma_rel"]) == meta["scale_sigma_rel"]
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
    # kept: a second read loads it. An image kept from before oms/2.25 showed the keyframe
    # cameras, one from oms/2.25 (drawing 2) covered them: drawn again, once
    assert client.get("/api/maps/t/birdseye", "Birdseye") == meta
    kept = state(client.service.store, "t").derived
    now = json.loads((kept / "birdseye.json").read_text())
    for old in ({k: v for k, v in now.items() if k != "drawing"}, {**now, "drawing": 2}):
        (kept / "birdseye.json").write_text(json.dumps({**old, "width": 9999}))
        (kept / "birdseye.png").write_bytes(b"with cameras")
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


def _too_close_case(client: Client, monkeypatch: pytest.MonkeyPatch, trust: str
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """A first update from EYES[0], then EYES[1:3] too close (every scene within the limit,
    no inlier count enough) with a ``trust`` prior: the job and the objects after it."""
    from oh_my_slam.mapping import anchored as an
    from oh_my_slam.mapping import checks

    fr, files = frames(client, "full", EYES[:1], "a")
    assert client.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    monkeypatch.setattr(an, "TOO_CLOSE_M", 100.0)
    monkeypatch.setattr(checks, "TOO_CLOSE_M", 100.0)
    monkeypatch.setattr(an, "TOO_CLOSE_INLIERS", 10 ** 6)
    fr, files = frames(client, "full", EYES[1:3], "c")
    for f in fr:
        f["prior"]["trust"] = trust
    job = client.update("t", fr, files)
    assert job["state"] == "committed", job
    assert [(i["status"], i["reason"]) for i in job["inputs"]] == [("kept_at_prior",
                                                                    "too_close")] * 2
    return job, client.get("/api/maps/t/objects", "Objects")


def _volume_frames(client: Client) -> set[str]:
    from oh_my_slam.mapping import navgrid

    client.get("/api/maps/t/grid", "Grid")  # derived
    p = state(client.service.store, "t").derived / "volume.npz"
    return set(navgrid.Volume.from_bytes(p.read_bytes()).frames)


def _seen_by(client: Client) -> set[str]:
    """The frames whose detections the map's objects hold."""
    from oh_my_slam.mapping.anchored_objects import ObjectMap

    now = state(client.service.store, "t")
    names = {f["internal"]: f["name"] for f in now.record["frames"]}
    return {names[s.kid] for o in ObjectMap.load(now.mapper).objects for s in o.sightings}


def test_a_too_close_frame_with_a_metric_prior_contributes(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §4 too-close exception: kept only for too_close with a metric prior, its
    detections update the objects and its depth the occupancy, at its prior pose."""
    _, doc = _too_close_case(client, monkeypatch, "metric")
    assert doc["objects"] and _seen_by(client) & {"c0", "c1"}
    assert {"c0", "c1"} <= _volume_frames(client)
    rows = record(client.service.store, "t")["frames"]
    assert [r.get("content") for r in rows if r["name"].startswith("c")] == [True, True]
    # confirmed later by its images: its detections are not asked again (they are in)
    monkeypatch.undo()
    fr, files = frames(client, "full", EYES[3:4], "d")
    n = len(client.backend.detected)
    job = client.update("t", fr, files)
    assert job["state"] == "committed"
    again = {e["name"] for e in job["quality"]["reregistered"]}
    assert again and again <= {"c0", "c1"} and len(client.backend.detected) == n + 1


def test_a_too_close_frame_with_a_drifting_prior_contributes_nothing(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    _, doc = _too_close_case(client, monkeypatch, "drifting")
    assert doc["objects"] and _seen_by(client) == {"a0"}
    assert not {"c0", "c1"} & _volume_frames(client)


def test_a_bare_wall_kept_frame_contributes_nothing(client: Client) -> None:
    from tests.fakes.service import plain

    fr, files = frames(client, "full", EYES[:1], "a")
    assert client.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    points = record(client.service.store, "t")["points"]
    _, dep, T, _ = _shot("full", EYES[1])
    files = {"w": plain(K_TABLE.width, K_TABLE.height), "wd": dep}
    job = client.update("t", [{"name": "w", "image": "w", "depth": "wd", "camera_id": "cam",
                               "prior": {"trust": "metric", "T_map_cam": T.tolist(),
                                         "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}}], files)
    assert (job["inputs"][0]["status"], job["inputs"][0]["reason"]) == ("kept_at_prior", "plain")
    assert record(client.service.store, "t")["points"] == points
    assert "w" not in _volume_frames(client)
    doc = client.get("/api/maps/t/objects", "Objects")
    assert doc["objects"] and _seen_by(client) == {"a0"}
