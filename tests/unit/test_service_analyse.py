"""``POST /api/frames/analyse`` (O7, api.md §7) through the Starlette app, the models replaced by
``tests.fakes.service.FakeBackend``: the ray-cast table scene (``tests.synth.table``) with exact
depth and exact masks, analysed in the level camera frame. Every body is checked against
api.schema.json."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from oh_my_slam.core import rle
from oh_my_slam.mapping import analysis
from oh_my_slam.mapping.map_objects import View
from oh_my_slam.segmentation.api import Detection, color_for_id
from oh_my_slam.service import analyse, schema
from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.cameras import Camera
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference, multipart, placed_at_truth
from tests.synth.room import png_depth, room_to_map
from tests.synth.table import K_TABLE, TOP
from tests.unit.test_map_objects import EYES
from tests.unit.test_service_api import Client
from tests.unit.test_service_objects import CAM, _shot, frames

ALL = ["objects", "masks", "points", "range_scan", "depth"]
BOX = np.array([0.25, 0.225, TOP + 0.06])  # the box's centre in the scene
BOTTOM = 400  # the wrist camera's ignore mask: the image rows from here down


class An(Client):
    def analyse(self, req: dict[str, Any], files: dict[str, bytes], status: int = 200) -> Any:
        data, ctype = multipart(req, files)
        r = self.http.post("/api/frames/analyse", content=data, headers={"content-type": ctype})
        assert r.status_code == status, r.text
        return self.check(r, "Analysis")


def png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def decode(b: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b["data"]), np.dtype(b["dtype"]).newbyteorder("<")
                         ).reshape(b["shape"])


def metres(depth_png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(depth_png))).astype(np.float32) * 0.001


@pytest.fixture(scope="module")
def an(tmp_path_factory: pytest.TempPathFactory) -> Iterator[An]:
    """A service with the map ``t`` of the table scene (four keyframes, the label
    ``Red Mug``, the cameras ``cam`` and ``wrist``, whose mask ignores the bottom rows)."""
    store = Store(tmp_path_factory.mktemp("analyse") / "data")
    store.create()
    backend = FakeBackend(focal=CAM["fx"] / CAM["width"])
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run, derived=derived,
                      analyser=Analyser(store, backend))
    with pytest.MonkeyPatch.context() as placed, TestClient(create_app(service)) as http:
        placed_at_truth(placed, backend)
        a = An(http, backend, service)
        fr, files = frames(a, "full", EYES[:4], "a")
        mask = np.zeros((K_TABLE.height, K_TABLE.width), np.uint8)
        mask[BOTTOM:] = 255
        files["wm"] = png(mask)
        job = a.update("t", fr, files, labels=["Red Mug"],
                       cameras={"cam": CAM, "wrist": {**CAM, "ignore_mask": "wm"}})
        assert job["state"] == "committed", job
        yield a
    jobs.stop(timeout=10)
    derived.stop()


@pytest.fixture(autouse=True)
def _knobs(an: An) -> Iterator[None]:
    """Each test starts with the backend's analysis knobs as a new one's."""
    b = an.backend
    yield
    b.up, b.image_up, b.other_detections, b.other_depth, b.ready = None, None, [], None, True
    b.mono_depth.clear()


@pytest.fixture(scope="module")
def shot(an: An) -> tuple[bytes, bytes, np.ndarray, list[Detection]]:
    """A view of the table no keyframe has: its JPEG, depth PNG, pose and exact detections."""
    img, z, T, dets = _shot("full", EYES[4])
    an.backend.detections[hashlib.sha256(an.backend.add(img, T)).hexdigest()] = dets
    return img, png_depth(z), T, dets


def on_a_surface(p: np.ndarray, tol: float = 0.06) -> bool:
    """Whether a point (x, y) of the scene lies on a wall of the room or on the table, within
    ``tol`` (half of it at the table's edge): a beam's range is its nearest point's, anywhere
    across its width."""
    wall = min(abs(abs(p[0]) - 3.0), abs(abs(p[1]) - 2.5)) < tol
    table = -tol / 2 <= p[0] <= 1.2 + tol / 2 and -tol / 2 <= p[1] <= 0.8 + tol / 2
    return wall or table


def beam_points(doc: dict[str, Any], T: np.ndarray, kind: str) -> np.ndarray:
    """Where the beams of a kind end in the scene, seen from its camera ``T``: bearings
    counter-clockwise from the camera's heading, ranges from the camera."""
    yaw = math.degrees(math.atan2(T[1, 2], T[0, 2]))
    at = [(math.radians(b["bearing_deg"] + yaw), b["range_m"]) for b in doc["range_scan"]
          if b["kind"] == kind]
    return np.array([T[:2, 3] + r * np.array([math.cos(a), math.sin(a)]) for a, r in at]
                    ).reshape(-1, 2)


def tilted(up: np.ndarray, deg: float) -> np.ndarray:
    """An up direction of the camera turned by ``deg`` about its x axis."""
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ up


# -- the level camera frame ----------------------------------------------------------------------


def test_a_frame_gets_its_answer_in_its_level_camera_frame_and_changes_nothing(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    img, dep, T, dets = shot
    L = room_to_map(T)  # the scene in the level camera frame
    before = (an.get("/api/maps/t", "MapSummary"), len(an.service.jobs.queued()),
              sorted(p.name for p in an.service.store.work.iterdir()))
    calls, infers = getattr(an.backend, "interactive_calls", 0), len(an.backend.infers)
    count = an.get("/api/health", "Health")["timings"]["analyse_per_frame"]["count"]
    doc = an.analyse({"image": "i", "depth": "d", "camera_id": "cam", "map": "t", "outputs": ALL,
                      "labels": [" Apple ", "cup", "apple"]}, {"i": img, "d": dep})
    assert doc["schema"] == schema.SCHEMA_VERSION
    assert (doc["scale_source"], doc["scale_sigma_rel"]) == ("depth", 0.01)
    # the camera at the origin, z up, x its heading
    level = np.array(doc["T_level_cam"])
    assert np.allclose(level, L @ T, atol=0.01) and not level[:3, 3].any()
    # the gravity and the detections, both asked as interactive, with the map's vocabulary and
    # the client's labels, from the default threshold
    assert an.backend.interactive_calls == calls + 1
    assert an.backend.infers[infers:] == [("frame.jpg", True)]
    assert an.backend.detected[-1] == ("frame.jpg", (640, 480))
    assert an.backend.prompted[-1] == ["Red Mug", "Apple", "cup", "apple"]
    assert an.backend.asked[-1] == (0.5, True)
    # ids of the answer alone, in the detections' order; the map lends its labels, not its objects
    got = {o["label"]: o for o in doc["objects"]}
    assert set(got) == {"table", "box", "basket", "Apple"}
    assert [o["id"] for o in doc["objects"]] == [1_000_000, 1_000_001, 1_000_002, 1_000_003]
    assert [o["color"] for o in doc["objects"]] == [list(color_for_id(k)) for k in (1, 2, 3, 4)]
    masks = {d.label: d.mask for d in dets}
    for label, o in got.items():
        assert o["detected_as"] == [label] and o["score"] == 0.9
        assert o["centre_cam_m"] == pytest.approx(np.array(o["centre_m"]) @ level[:3, :3], abs=2e-4)
        assert o["sigma_centre_m"] > 0 and set(o["extent_seen"]) == {"x", "y", "z"}
        m = rle.decode(o["mask"])
        assert m.shape == (480, 640) and m.any() and not (m & ~masks[label.lower()]).any()
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        assert o["bbox_px"] == [cols[0], rows[0], cols[-1] + 1, rows[-1] + 1]
    box, table = got["box"], got["table"]
    assert box["mean_rgb"] == pytest.approx([200, 40, 40], abs=3)
    assert box["centre_m"] == pytest.approx(L[:3, :3] @ BOX + L[:3, 3], abs=0.03)
    assert "state" not in box and "detection_votes" not in box
    # the table stands on the floor the depth shows, the camera's height below it
    assert table["centre_m"][2] - table["size_m"][2] / 2 == pytest.approx(-T[2, 3], abs=0.02)
    # the best object per client label, in request order (equal labels name the same object)
    apple = got["Apple"]["id"]
    assert doc["matches"] == [{"label": "Apple", "object_id": apple, "score": 0.9},
                              {"label": "cup", "object_id": None, "score": None},
                              {"label": "apple", "object_id": apple, "score": 0.9}]
    # the points, one per 2 cm voxel, the objects' carrying their ids
    xyz, ids, rgb = (decode(doc["points"][k]) for k in ("xyz", "object_id", "rgb"))
    assert xyz.dtype == np.float32 and ids.dtype == np.uint32 and rgb.dtype == np.uint8
    assert xyz.shape == (len(ids), 3) == rgb.shape and len(xyz) > 5000
    assert len(np.unique(np.floor(xyz / 0.02).astype(int), axis=0)) > 0.99 * len(xyz)
    assert set(ids.tolist()) <= {0, *(o["id"] for o in got.values())}
    scene = (xyz - L[:3, 3]) @ L[:3, :3]  # back in the scene's frame
    assert scene[:, 2].min() == pytest.approx(0.0, abs=0.02)  # the floor
    assert (np.abs(scene[:, 0]) < 3.03).all() and (np.abs(scene[:, 1]) < 2.53).all()
    assert (ids == box["id"]).sum() > 50
    assert rgb[ids == box["id"]].mean(0) == pytest.approx([200, 40, 40], abs=12)
    # the range scan: bearings from the camera's heading, ranges from the camera
    scan = doc["range_scan"]
    assert [b["bearing_deg"] for b in scan] == [float(k) for k in range(-179, 181)]
    hits = beam_points(doc, T, "obstacle")
    assert len(hits) > 40 and all(on_a_surface(p) for p in hits)
    assert any(abs(p[0] + 3.0) < 0.06 for p in hits) and any(0 < p[0] < 1.2 for p in hits)
    ends = beam_points(doc, T, "floor_end")
    # (a wall's foot within the floor band is floor: at the image's border, where no wall pixel
    # is a supported one, it ends the floor)
    assert len(ends) > 5 and (np.abs(ends[:, 0]) < 3.01).all() \
        and (np.abs(ends[:, 1]) < 2.51).all()
    unseen = [b for b in scan if b["kind"] == "unseen"]
    assert len(unseen) > 200 and all(b["range_m"] is None and b["support"] == 0 for b in unseen)
    assert all(b["support"] >= analysis.MIN_BEAM_SUPPORT for b in scan if b["kind"] != "unseen")
    # nothing behind the camera is seen
    assert all(abs(b["bearing_deg"]) < 60 for b in scan if b["kind"] != "unseen")
    # the depth, as the input depth
    out = decode(doc["depth"])
    assert out.dtype == np.uint16 and out.shape == (480, 640)
    assert np.array_equal(out, np.asarray(Image.open(io.BytesIO(dep))))
    # nothing changed, nothing is left behind
    assert before == (an.get("/api/maps/t", "MapSummary"), len(an.service.jobs.queued()),
                      sorted(p.name for p in an.service.store.work.iterdir()))
    t = an.get("/api/health", "Health")["timings"]["analyse_per_frame"]
    assert t["count"] == count + 1 and t["source"] == "measured"


def test_the_map_gives_the_camera_with_its_mask_and_its_height(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    img, dep, T, _ = shot
    doc = an.analyse({"image": "i", "depth": "d", "camera_id": "wrist", "map": "t",
                      "outputs": ["objects", "masks", "depth"]}, {"i": img, "d": dep})
    assert an.backend.prompted[-1] == ["Red Mug"]  # the map's vocabulary
    assert {"box", "basket"} <= {o["label"] for o in doc["objects"]}
    # the map's mask of the camera: nothing from the ignored rows
    out = decode(doc["depth"])
    assert not out[BOTTOM:].any() and np.array_equal(out[:BOTTOM],
                                                     np.asarray(Image.open(io.BytesIO(dep)))[:BOTTOM])
    for o in doc["objects"]:
        assert not rle.decode(o["mask"])[BOTTOM:].any() and o["bbox_px"][3] <= BOTTOM
    assert "scale_check" not in doc  # this camera has no height
    # an inline camera with a map: the map lends its labels alone
    an.analyse({"image": "i", "depth": "d", "camera": CAM, "map": "t", "outputs": ["objects"]},
               {"i": img, "d": dep})
    assert an.backend.prompted[-1] == ["Red Mug"]


def test_a_camera_of_a_map_brings_its_stored_height(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    img, dep, T, _ = shot
    fr, files = frames(an, "full", EYES[:1], "h")
    job = an.update("tall", fr, files, cameras={"cam": {
        **CAM, "height_above_floor_m": float(EYES[0][2])}})
    assert job["state"] == "committed"
    doc = an.analyse({"image": "i", "depth": "d", "camera_id": "cam", "map": "tall",
                      "outputs": ["depth"]}, {"i": img, "d": dep})
    assert doc["scale_check"]["sent_height_m"] == pytest.approx(EYES[0][2])


def test_the_depth_is_in_millimetres_whatever_the_sent_one_s_scale(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    img, dep, T, _ = shot
    for scale in (0.0005, 0.01):
        buf = io.BytesIO()
        Image.fromarray(np.rint(metres(dep) / scale).astype(np.uint16)).save(buf, format="PNG")
        doc = an.analyse({"image": "i", "depth": "d", "outputs": ["depth"], "camera": CAM,
                          "depth_scale_m": scale},
                         {"i": img, "d": buf.getvalue()})
        assert np.abs(decode(doc["depth"]) * 0.001 - metres(dep)).max() < scale / 2 + 0.001


def test_points_and_beams_as_asked_without_objects(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    img, dep, T, _ = shot
    detected = len(an.backend.detected)
    req = {"image": "i", "depth": "d", "camera": CAM, "outputs": ["points", "range_scan"],
           "voxel_m": 0, "bearing_step_deg": 2.5, "z_band_m": [0.05, 1.0]}
    doc = an.analyse(req, {"i": img, "d": dep})
    assert len(an.backend.detected) == detected  # the detector is asked for objects alone
    assert "objects" not in doc and "matches" not in doc and "depth" not in doc
    # every pixel that is a point, no object
    assert len(decode(doc["points"]["xyz"])) > 250_000
    assert not decode(doc["points"]["object_id"]).any()
    assert [b["bearing_deg"] for b in doc["range_scan"]] == [
        round(2.5 * k, 6) for k in range(-71, 73)]
    hits = beam_points(doc, T, "obstacle")
    assert len(hits) > 15 and all(on_a_surface(p, 0.12) for p in hits)  # beams 2.5 deg wide
    # every analysis needs the gravity model
    an.backend.ready = False
    err = an.analyse(req, {"i": img, "d": dep}, status=503)["error"]
    assert err["code"] == "inference_unavailable" and err["retryable"]


def test_the_scale_of_a_monocular_depth(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    """api.md §7: a sent camera height scales it where its floor plane is measurable, else the
    model's metres are the answer's."""
    img, dep, T, _ = shot
    z, eye, L = metres(dep), T[:3, 3], room_to_map(T)
    an.backend.mono_depth[hashlib.sha256(img).hexdigest()] = z * 0.8  # the model's metres
    truth = L[:3, :3] @ BOX + L[:3, 3]
    req = {"image": "i", "outputs": ["objects", "range_scan", "depth", "depth_sigma"],
           "camera": {**CAM, "height_above_floor_m": float(eye[2])}}
    doc = an.analyse(req, {"i": img})
    assert doc["scale_source"] == "camera_height"
    assert doc["scale_sigma_rel"] == pytest.approx(0.02 / eye[2], abs=1e-5)
    box = {o["label"]: o for o in doc["objects"]}["box"]
    assert box["centre_m"] == pytest.approx(truth, abs=0.03)
    assert box["centre_cam_m"] == pytest.approx((BOX - eye) @ T[:3, :3], abs=0.03)
    assert np.abs(decode(doc["depth"]) * 0.001 - z).max() < 0.03  # at the height's scale
    hits = beam_points(doc, T, "obstacle")
    assert len(hits) > 40 and all(on_a_surface(p) for p in hits)
    # the camera's own height sigma
    doc = an.analyse({**req, "camera": {**req["camera"], "height_sigma_m": 0.05}}, {"i": img})
    assert doc["scale_sigma_rel"] == pytest.approx(0.05 / eye[2], abs=1e-5)
    # without a height (one below the floor is none): the model's metres, the floor its own plane
    for cam in (CAM, {**CAM, "height_above_floor_m": -1.0}):
        doc = an.analyse({**req, "camera": cam}, {"i": img})
        assert (doc["scale_source"], doc["scale_sigma_rel"]) == ("monocular", 0.65)
        assert "scale_check" not in doc
    got = {o["label"]: o for o in doc["objects"]}
    assert got["box"]["centre_m"] == pytest.approx(0.8 * truth, abs=0.03)
    assert got["table"]["centre_m"][2] - got["table"]["size_m"][2] / 2 == pytest.approx(
        -0.8 * eye[2], abs=0.02)
    assert np.abs(decode(doc["depth"]) * 0.001 - 0.8 * z).max() < 0.02
    # each pixel's sigma: the scale's with the depth's own, none where the depth has none
    sigma, depth = decode(doc["depth_sigma"]), decode(doc["depth"])
    assert sigma.dtype == np.uint16 and set(np.unique(sigma[depth > 0])) == {
        round(1000 * math.hypot(0.65, 0.05))}
    holed = metres(dep)
    holed[:100] = 0.0
    doc = an.analyse({"image": "i", "depth": "d", "camera": CAM, "outputs": ["depth_sigma"]},
                     {"i": img, "d": png(np.rint(holed * 1000).astype(np.uint16))})
    sigma = decode(doc["depth_sigma"])
    assert "depth" not in doc and not sigma[:100].any() and set(np.unique(sigma[100:])) == {
        round(1000 * math.hypot(0.01, 0.01))}


def test_a_depth_image_without_a_value_and_a_frame_that_sees_no_floor(an: An) -> None:
    cam = {"fx": 300.0, "fy": 300.0, "cx": 400.0, "cy": 300.0, "width": 800, "height": 600}
    img = png(np.full((600, 800, 3), 90, np.uint8))
    empty = png(np.zeros((600, 800), np.uint16))
    an.backend.other_depth = np.full((480, 640), 2.0, np.float32)  # a grid smaller than the image
    patch = np.zeros((480, 640), bool)
    patch[200:280, 280:360] = True
    an.backend.other_detections = [Detection("book", 0.9, "test", patch, (280.0, 200.0, 360.0, 280.0))]
    doc = an.analyse({"image": "i", "depth": "d", "camera": {**cam, "height_above_floor_m": 0.9},
                      "outputs": ALL, "voxel_m": 0.05}, {"i": img, "d": empty})
    # the depth image holds nothing: the monocular depth; no floor plane in it: no height scale
    assert doc["scale_source"] == "monocular"
    assert doc["scale_check"] == {"sent_height_m": 0.9, "model_height_m": None, "ratio": None,
                                  "floor_inlier_share": 0.0, "depth_source": "monocular",
                                  "floor_tilt_deg": None}
    out = decode(doc["depth"])
    assert out.shape == (600, 800) and (out == 2000).all()
    # a wall 2 m ahead: the camera's height puts the floor under it, so the wall is an obstacle
    kinds = {b["bearing_deg"]: b for b in doc["range_scan"]}
    assert kinds[0.0]["kind"] == "obstacle" and kinds[0.0]["range_m"] == pytest.approx(2.0, abs=0.01)
    assert kinds[180.0]["kind"] == "unseen"
    (book,) = doc["objects"]
    assert book["label"] == "book" and book["centre_cam_m"] == pytest.approx([0.0, 0.0, 2.0], abs=0.02)
    assert book["bbox_px"] == [350.0, 250.0, 450.0, 350.0]  # in the image's pixels
    assert rle.decode(book["mask"]).shape == (600, 800)
    ids = decode(doc["points"]["object_id"])
    assert set(ids.tolist()) == {0, 1_000_000}
    # without a height nothing says where the floor is: every beam is unseen, the objects stay
    doc = an.analyse({"image": "i", "camera": cam, "outputs": ["range_scan", "objects"]},
                     {"i": img})
    assert len(doc["range_scan"]) == 360 and all(
        b == {**b, "kind": "unseen", "range_m": None, "support": 0} for b in doc["range_scan"])
    assert [o["label"] for o in doc["objects"]] == ["book"]


@pytest.mark.parametrize("sensor", [True, False])
def test_the_scale_check_measures_the_sent_height_and_the_images_gravity(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]], sensor: bool) -> None:
    """api.md §7 ``scale_check``: the frame's own floor plane in its raw depth (the sensor's
    metres, or the model's before the sent height rescales them) against the sent height, and
    against the gravity of the image alone; the outputs stand on the floor plane."""
    img, dep, T, _ = shot
    z, eye = metres(dep), float(T[2, 3])
    k = 1.0 if sensor else 0.8
    an.backend.mono_depth[hashlib.sha256(img).hexdigest()] = z * 0.8
    req, files = {"image": "i", "outputs": ["depth"]}, {"i": img}
    if sensor:
        req, files = {**req, "depth": "d"}, {"i": img, "d": dep}

    def check(height: float) -> tuple[dict[str, Any], dict[str, Any]]:
        doc = an.analyse({**req, "camera": {**CAM, "height_above_floor_m": height}}, files)
        return doc, doc["scale_check"]

    doc, sc = check(eye)
    assert sc["depth_source"] == ("sensor" if sensor else "monocular")
    assert sc["sent_height_m"] == pytest.approx(eye, abs=1e-4)
    assert sc["model_height_m"] == pytest.approx(k * eye, abs=0.02)
    assert sc["ratio"] == pytest.approx(1.0 / k, abs=0.04)
    assert 0.1 < sc["floor_inlier_share"] < 0.9 and sc["floor_tilt_deg"] < 0.5
    assert np.abs(decode(doc["depth"]) * 0.001 - z).max() < 0.03
    # the image alone says another up, 4 degrees off
    up = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    an.backend.image_up = tilted(up, 4.0)
    doc, sc = check(eye)
    assert sc["floor_tilt_deg"] == pytest.approx(4.0, abs=0.3)
    assert np.allclose(doc["T_level_cam"], room_to_map(T) @ T, atol=0.01)
    # a wrong sent height: the ratio says by how much; a depth image's metres stay
    if sensor:
        doc, sc = check(2 * eye)
        assert sc["ratio"] == pytest.approx(2.0, abs=0.04)
        assert np.abs(decode(doc["depth"]) * 0.001 - z).max() < 0.02


# -- labels, matches, masks ----------------------------------------------------------------------


def test_labels_prompt_the_detector_and_name_the_best_match(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    img, dep, T, dets = shot
    by = {d.label: d for d in dets}

    def named(label: str, to: str, score: float) -> Detection:
        d = by[label]
        return Detection(to, score, d.source, d.mask, d.box)

    sha = hashlib.sha256(img).hexdigest()
    an.backend.detections[sha] = [named("table", "table", 0.6), named("box", "cup", 0.8),
                                  named("basket", "cup", 0.8), named("apple", "computer mouse", 0.4)]
    try:
        req = {"image": "i", "depth": "d", "camera": CAM,
               "outputs": ["points"], "labels": ["Cup", "mouse", "Red_Mug", "TABLE"]}
        doc = an.analyse(req, {"i": img, "d": dep})
        # labels imply objects and matches; the defaults are prompted with them
        assert an.backend.prompted[-1] == ["Cup", "mouse", "Red_Mug", "TABLE"]
        assert an.backend.asked[-1] == (0.5, True)
        got = [(o["id"], o["label"], o["score"]) for o in doc["objects"]]
        assert got == [(1_000_000, "Cup", 0.8), (1_000_001, "Cup", 0.8), (1_000_002, "TABLE", 0.6)]
        assert doc["matches"] == [  # two cups of one score: the lower id
            {"label": "Cup", "object_id": 1_000_000, "score": 0.8},
            {"label": "mouse", "object_id": None, "score": None},
            {"label": "Red_Mug", "object_id": None, "score": None},
            {"label": "TABLE", "object_id": 1_000_002, "score": 0.6}]
        assert set(decode(doc["points"]["object_id"]).tolist()) == {0, 1_000_000, 1_000_001,
                                                                    1_000_002}
        # a lower threshold: everything the detector scores from its floor, and the object
        # detected as the prompt "mouse" takes the client's wording
        doc = an.analyse({**req, "min_score": 0.3, "labels_only": True}, {"i": img, "d": dep})
        assert an.backend.asked[-1] == (0.05, False)  # the labels alone
        assert [(o["label"], o["score"]) for o in doc["objects"]] == [
            ("Cup", 0.8), ("Cup", 0.8), ("TABLE", 0.6), ("mouse", 0.4)]
        assert doc["matches"][1] == {"label": "mouse", "object_id": doc["objects"][3]["id"],
                                     "score": 0.4}
        # the threshold drops what scores below it, whatever the detector's floor returned
        doc = an.analyse({**req, "min_score": 0.45, "outputs": ["objects"]}, {"i": img, "d": dep})
        assert an.backend.asked[-1] == (0.05, True)
        assert [o["label"] for o in doc["objects"]] == ["Cup", "Cup", "TABLE"]
        # a higher one: the best cup is the best that is returned
        doc = an.analyse({**req, "min_score": 0.7, "labels": ["table"]}, {"i": img, "d": dep})
        assert [o["label"] for o in doc["objects"]] == ["cup", "cup"]
        assert doc["matches"] == [{"label": "table", "object_id": None, "score": None}]
        # the map's vocabulary joins the prompts, but not with labels_only
        both = {**req, "camera_id": "cam", "map": "t"}
        del both["camera"]
        an.analyse(both, {"i": img, "d": dep})
        assert an.backend.prompted[-1] == ["Red Mug", "Cup", "mouse", "Red_Mug", "TABLE"]
        an.analyse({**both, "labels_only": True}, {"i": img, "d": dep})
        assert an.backend.prompted[-1] == ["Cup", "mouse", "Red_Mug", "TABLE"]
        assert an.backend.asked[-1] == (0.5, False)
        # no labels: no matches
        doc = an.analyse({**req, "labels": [], "outputs": ["depth"]}, {"i": img, "d": dep})
        assert doc["matches"] == [] and len(doc["objects"]) == 3
    finally:
        an.backend.detections[sha] = dets


def test_client_form_and_matches() -> None:
    assert analyse.client_form("red mug", [" x ", "Red_Mug", "RED MUG"]) == "Red_Mug"
    assert analyse.client_form("computer mouse", ["Mouse"]) == "Mouse"  # its prompt's wording
    assert analyse.client_form("computer mouse", ["Computer Mouse", "mouse"]) == "Computer Mouse"
    assert analyse.client_form("chair", ["table"]) == "chair"
    objs = [{"id": 7, "label": "Cup", "score": 0.6}, {"id": 3, "label": "cup", "score": 0.9},
            {"id": 2, "label": "CUP", "score": 0.9}, {"id": 1, "label": "bowl", "score": 1.0}]
    assert analyse.matches(["cup", "Bowl", "plate"], objs) == [
        {"label": "cup", "object_id": 2, "score": 0.9},
        {"label": "Bowl", "object_id": 1, "score": 1.0},
        {"label": "plate", "object_id": None, "score": None}]


# -- cameras and ignored pixels ------------------------------------------------------------------


def test_ignored_pixels_give_nothing(an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]
                                     ) -> None:
    img, dep, T, dets = shot
    an.backend.other_detections = dets
    left = np.zeros((480, 640), np.uint8)
    left[:, :240] = 255  # most of the box (its columns 197-259)
    low = np.zeros((480, 640), np.uint8)
    low[BOTTOM:] = 255
    doc = an.analyse({"image": "i", "depth": "d",
                      "camera": {**CAM, "ignore_mask": "cm"}, "ignore_mask": "fm",
                      "outputs": ["masks", "depth", "points"], "voxel_m": 0},
                     {"i": img, "d": dep, "cm": png(left), "fm": png(low)})
    ignored = (left > 0) | (low > 0)
    labels = {o["label"] for o in doc["objects"]}  # masks imply objects
    assert "box" not in labels and {"table", "basket"} <= labels  # mostly ignored: no detection
    for o in doc["objects"]:
        assert not (rle.decode(o["mask"]) & ignored).any()
    out = decode(doc["depth"])
    sent = np.asarray(Image.open(io.BytesIO(dep)))
    assert not out[ignored].any() and np.array_equal(out[~ignored], sent[~ignored])
    assert len(decode(doc["points"]["xyz"])) <= int((~ignored).sum())
    # the camera's mask alone
    doc = an.analyse({"image": "i", "depth": "d",
                      "camera": {**CAM, "ignore_mask": "cm"}, "outputs": ["depth"]},
                     {"i": img, "d": dep, "cm": png(left)})
    out = decode(doc["depth"])
    assert not out[:, :240].any() and np.array_equal(out[:, 240:], sent[:, 240:])
    # a monocular depth has none there either
    an.backend.other_depth = metres(dep)
    doc = an.analyse({"image": "i", "outputs": ["depth"],
                      "camera": {**CAM, "ignore_mask": "cm"}}, {"i": img, "cm": png(left)})
    out = decode(doc["depth"])
    assert doc["scale_source"] == "monocular" and not out[:, :240].any() and out[:, 240:].all()
    assert np.array_equal(an.backend.infer_ignores[-1], left > 0)  # nor floor for its gravity
    # masks that ignore nothing leave the frame as sent
    none = png(np.zeros((480, 640), np.uint8))
    doc = an.analyse({"image": "i", "depth": "d", "ignore_mask": "fm",
                      "camera": {**CAM, "ignore_mask": "cm"}, "outputs": ["depth", "objects"]},
                     {"i": img, "d": dep, "cm": none, "fm": none})
    assert np.array_equal(decode(doc["depth"]), sent) and len(doc["objects"]) == 4


def test_the_models_see_the_image_unaltered_on_its_ignored_pixels(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]) -> None:
    """map.md §2 "Ignored pixels": the depth and detection models get the image as
    sent, never filled on the ignored pixels (a filled robot body reads as a near surface whose
    depth bleeds past the mask and moves the floor fit); the outputs drop those pixels after
    inference. The fake's depth answers only the bytes as sent: a filled image would get its
    flat 2 m, no floor, and no camera-height scale."""
    img, dep, T, _ = shot
    z, eye = metres(dep), T[:3, 3]
    an.backend.mono_depth[hashlib.sha256(img).hexdigest()] = z * 0.8
    body = np.zeros((480, 640), np.uint8)
    body[BOTTOM:] = 255
    body[200:BOTTOM, 260:380] = 255  # an arm across the floor
    req = {"image": "i", "outputs": ["range_scan", "depth", "objects"], "ignore_mask": "fm",
           "camera": {**CAM, "height_above_floor_m": float(eye[2])}}
    an.backend.received.clear()
    doc = an.analyse(req, {"i": img, "fm": png(body)})
    assert len(an.backend.received) == 2 and all(b == img for b in an.backend.received)
    assert doc["scale_source"] == "camera_height"  # the floor fit on the model's own depth
    out = decode(doc["depth"]) * 0.001
    assert not out[body > 0].any() and np.abs(out[body == 0] - z[body == 0]).max() < 0.03
    plain = an.analyse({k: v for k, v in req.items() if k != "ignore_mask"}, {"i": img})
    # the same model depth; the scale only as the floor pixels left differ
    assert np.allclose(decode(plain["depth"])[body == 0], decode(doc["depth"])[body == 0],
                       rtol=0.01)
    # a camera that is not its canonical pinhole: rectified, not filled
    cam = {**CAM, "cx": 300.0}
    an.backend.received.clear()
    an.analyse({"image": "i", "outputs": ["depth"], "ignore_mask": "fm", "camera": cam}, {"i": img, "fm": png(body)})
    got = np.asarray(Image.open(io.BytesIO(an.backend.received[0])), np.float32)
    canon = Camera.from_json(cam)
    want = canon.rectify(np.asarray(Image.open(io.BytesIO(img))))
    ign = canon.rectify(body, nearest=True) > 0
    from oh_my_slam.core.images import filled

    fill = filled(want, ign).astype(np.float32)
    assert np.abs(got - want)[ign].mean() < 4.0 < np.abs(fill - want)[ign].mean()


def test_the_ignored_border_holds_no_beam() -> None:
    """api.md §7 "Beams that are not sure": the ignored region's border is a depth edge (the
    model saw the robot's body there): its first unignored pixel is flagged as a depth edge's
    is, then the ``BEAM_MARGIN_PX`` margin, as around any occlusion; without the mask the same
    pixels hold returns."""
    T = np.eye(4)
    z = np.full((48, 64), 2.0, np.float32)
    rgb = np.zeros((48, 64, 3), np.uint8)
    ignore = np.zeros((48, 64), bool)
    ignore[:, :20] = True
    K = K_TABLE.resized(64, 48)
    held = analysis.frame_points(View("frame", T, 0.0, K, z, rgb, [], ignore, 0.01), [])
    free = analysis.frame_points(View("frame", T, 0.0, K, z, rgb, [], None, 0.01), [])
    def pixels(p: analysis.FramePoints) -> tuple[np.ndarray, np.ndarray]:
        uv = p.xyz[:, :2] / p.xyz[:, 2:] * [K.fx, K.fy] + [K.cx, K.cy]
        return np.rint(uv[:, 1]).astype(int), np.rint(uv[:, 0]).astype(int)

    first = 20 + 1 + analysis.BEAM_MARGIN_PX
    r, c = pixels(held)
    mid = (r >= 5) & (r < 40)  # clear of the image's border band
    assert (c >= 20).all() and not held.supported[c < first].any()
    assert held.supported[mid & (c >= first) & (c < 40)].all()
    r, c = pixels(free)
    assert free.supported[(r >= 5) & (r < 40) & (c >= 20) & (c < first)].all()


def test_a_camera_that_is_not_its_canonical_pinhole(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]],
        monkeypatch: pytest.MonkeyPatch) -> None:
    img, dep, T, _ = shot
    cam = {**CAM, "cx": 300.0}  # the canonical pinhole is the image shifted 20 px to the right
    an.backend.up = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    patch = np.zeros((480, 640), bool)
    patch[260:330, 300:400] = True  # on the table top
    edge = np.zeros((480, 640), bool)
    edge[100:200, 0:18] = True  # where the image does not reach
    an.backend.other_detections = [Detection("book", 0.9, "test", patch, (300.0, 260.0, 400.0, 330.0)),
                                   Detection("vase", 0.8, "test", edge, (0.0, 100.0, 18.0, 200.0))]
    req = {"image": "i", "depth": "d", "camera": cam,
           "outputs": ["masks", "depth", "points"], "voxel_m": 0}
    doc = an.analyse(req, {"i": img, "d": dep})
    (book,) = doc["objects"]  # the vase lies beyond the image: no detection
    m = rle.decode(book["mask"])
    want = np.zeros((480, 640), bool)
    want[260:330, 280:380] = True  # the patch in the image's own pixels
    assert (m & want).sum() / (m | want).sum() > 0.9 and not (m & ~want).any()
    assert book["bbox_px"][0] >= 280 and book["bbox_px"][2] <= 380
    # the image's last 20 columns lie beyond the canonical pinhole: nothing from them
    out, sent = decode(doc["depth"]), np.asarray(Image.open(io.BytesIO(dep)))
    assert np.array_equal(out[:, :620], sent[:, :620]) and not out[:, 620:].any()
    assert len(decode(doc["points"]["xyz"])) > 250_000
    # an object none of whose pixels are in the image as sent is not returned
    monkeypatch.setattr(Camera, "unrectify", lambda self, a: np.zeros_like(a))
    doc = an.analyse({**req, "outputs": ["objects", "points"], "labels": ["book"]},
                     {"i": img, "d": dep})
    assert doc["objects"] == [] and doc["matches"][0]["object_id"] is None
    assert not decode(doc["points"]["object_id"]).any()  # nor do the points name it


def test_unrectify_inverts_rectify() -> None:
    cam = Camera(300.0, 320.0, 170.0, 110.0, 320, 240, (-0.12, 0.03, 0.001, -0.002))
    assert not cam.is_canonical
    v, u = np.mgrid[0:240, 0:320]
    img = ((u // 16 + v // 16) % 7 * 30).astype(np.uint8)
    back = cam.unrectify(cam.rectify(img, nearest=True))
    inner = np.zeros(img.shape, bool)
    inner[20:-20, 20:-20] = True
    assert (back[inner] == img[inner]).mean() > 0.9  # but at the squares' edges
    beyond = cam.ignored(None)
    assert beyond is not None and 0 < beyond.mean() < 0.5
    plain = Camera(300.0, 300.0, 160.0, 120.0, 320, 240)
    assert plain.unrectify(img) is img and plain.ignored(None) is None


# -- requests ------------------------------------------------------------------------------------


def test_requests_are_validated(an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]]
                                ) -> None:
    img, dep, T, _ = shot
    ok = {"image": "i", "camera": CAM, "outputs": ["depth"], "depth": "d"}
    files = {"i": img, "d": dep}

    def field(req: dict[str, Any], parts: dict[str, bytes] = files, status: int = 400) -> str:
        err = an.analyse(req, parts, status)["error"]
        assert err["code"] == ("map_not_found" if status == 404 else "invalid_request")
        return str(err["details"].get("field"))

    small = png(np.zeros((10, 10), np.uint8))
    assert field({**ok, "outputs": []}) == "outputs"
    assert field({k: v for k, v in ok.items() if k != "camera"}) == "camera"
    assert field({**ok, "camera_id": "cam", "map": "t"}) == "body"  # a camera, or a map's
    assert field({**ok, "labels": ["a", "  "]}) == "labels"
    assert field({**ok, "labels": ["x" * 65]}) == "labels"
    assert field({**ok, "labels": [f"l{i}" for i in range(65)]}) == "labels"
    assert field({**ok, "labels": "cup"}) == "labels"
    assert field({**ok, "labels_only": True}) == "labels_only"
    assert field({**ok, "labels_only": True, "labels": []}) == "labels_only"
    assert field({**ok, "labels_only": "yes", "labels": ["cup"]}) == "labels_only"
    assert field({**ok, "image": "nothing"}) == "image"
    assert field(ok, {"i": small, "d": dep}) == "image"
    assert field(ok, {"i": b"not an image", "d": dep}) == "image"
    assert field(ok, {"i": img, "d": png(np.zeros((10, 10), np.uint16))}) == "depth"
    assert field(ok, {"i": img, "d": img}) == "depth"
    assert field({**ok, "ignore_mask": "m"}, {**files, "m": small}) == "ignore_mask"
    assert field({**ok, "ignore_mask": "m"}) == "ignore_mask"
    masked = {**ok, "camera": {**CAM, "ignore_mask": "m"}}
    assert field(masked) == "camera.ignore_mask"
    assert field(masked, {**files, "m": small}) == "camera.ignore_mask"
    # no request says where its camera is
    for gone in ("T_map_cam", "sigma_tilt_deg", "frames", "motion"):
        assert field({**ok, gone: T.tolist()}) == gone
    assert field({**ok, "z_band_m": [1.0, 1.0]}) == "z_band_m"
    assert field({**ok, "bearing_step_deg": 0.01}) == "bearing_step_deg"
    assert field({**ok, "bearing_step_deg": 0}) == "bearing_step_deg"
    assert field({**ok, "min_score": 1.5}) == "min_score"
    by_id = {k: v for k, v in ok.items() if k != "camera"}
    assert field({**by_id, "camera_id": "none", "map": "t"}) == "camera_id"
    assert field({**by_id, "camera_id": "cam", "map": "nowhere"}, status=404) == "None"
    assert field({**ok, "map": "no/such"}) == "name"
    # a part no field names (api.md §1): refused on its name, the first in multipart order
    assert field(ok, {**files, "spare": small, "other": small}) == "spare"
    assert field({k: v for k, v in ok.items() if k != "depth"}) == "d"
    # the body itself
    r = an.http.post("/api/frames/analyse", content=b"{}", headers={"content-type": "text/plain"})
    assert r.status_code == 400 and an.check(r, None)["error"]["details"]["field"] == "body"
    data, ctype = multipart({}, {})
    r = an.http.post("/api/frames/analyse", content=data.replace(b'name="request"', b'name="r"'),
                     headers={"content-type": ctype})
    assert r.status_code == 400 and an.check(r, None)["error"]["details"]["field"] == "request"
    r = an.http.post("/api/frames/analyse", content=data.replace(b"{}", b"{]"),
                     headers={"content-type": ctype})
    assert r.status_code == 400 and "not JSON" in an.check(r, None)["error"]["message"]
    r = an.http.get("/api/frames/analyse")
    assert r.status_code == 405 and an.check(r, None)["error"]["code"] == "invalid_request"


def test_a_service_without_an_analyser_refuses(an: An, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(an.service, "analyser", None)
    err = an.analyse({"image": "i", "camera": CAM, "outputs": ["depth"]}, {}, status=400)["error"]
    assert err["code"] == "invalid_request" and "not served" in err["message"]


def test_the_endpoint_is_documented(an: An) -> None:
    doc = an.get("/api/openapi.json")
    post = doc["paths"]["/api/frames/analyse"]["post"]
    body = post["requestBody"]["content"]["multipart/form-data"]["schema"]
    assert body["properties"]["request"] == {"$ref": "#/components/schemas/AnalyseRequest"}
    assert post["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/Analysis"}
    assert {"400", "404", "413", "500", "503"} <= set(post["responses"])
    assert "O7" in an.get("/api/health", "Health")["capabilities"]


# -- while an update runs (C12) ------------------------------------------------------------------


def test_an_analysis_answers_while_an_update_of_the_map_runs(
        an: An, shot: tuple[bytes, bytes, np.ndarray, list[Detection]],
        monkeypatch: pytest.MonkeyPatch) -> None:
    img, dep, T, _ = shot
    fr, files = frames(an, "full", [(1.0, -0.9, 1.5), (0.2, -0.9, 1.5)], "b")
    first = an.update("busy", fr, files, cameras={"cam": CAM})
    assert first["state"] == "committed"
    entered, release = threading.Event(), threading.Event()
    real = an.backend.detect

    def detect(image: Any, grid: Any, labels: Any = (), *a: Any, **k: Any) -> list[Any]:
        if image.name != "frame.jpg":  # the job's fusion waits; the analysis does not
            entered.set()
            assert release.wait(60)
        return real(image, grid, labels, *a, **k)

    monkeypatch.setattr(an.backend, "detect", detect)
    fr, files = frames(an, "full", [(1.9, 0.0, 1.5)], "c")
    job = an.post_update("busy", {"frames": fr}, files)
    try:
        assert entered.wait(60)
        doc = an.analyse({"image": "i", "depth": "d", "camera_id": "cam", "map": "busy",
                          "outputs": ["objects", "range_scan"]},
                         {"i": img, "d": dep})
        assert an.get(f"/api/jobs/{job['job_id']}", "Job")["state"] in ("registering", "fusing")
        assert len(doc["objects"]) == 4
        assert an.get("/api/maps/busy", "MapSummary")["updated_at"] == first["updated_at"]
    finally:
        release.set()
    done = an.wait(job["job_id"])
    assert done["state"] == "committed" and done["updated_at"] > first["updated_at"]
    assert an.get("/api/maps/busy", "MapSummary")["updated_at"] == done["updated_at"]


# -- mapping.analysis ----------------------------------------------------------------------------


def test_range_scan_beams() -> None:
    M = analysis.MIN_BEAM_SUPPORT

    def ring(bearing: float, r: float, z: float, n: int = M) -> np.ndarray:
        b = math.radians(bearing)
        return np.tile([1.0 + r * math.cos(b), 2.0 + r * math.sin(b), z], (n, 1))

    pts = np.vstack([
        ring(0.0, 3.0, 0.5), ring(0.0, 2.0, 0.5, 2), ring(0.0, 4.0, 0.5),  # two flying pixels
        ring(90.0, 1.0, 0.0), ring(90.0, 2.5, 0.01), ring(90.0, 3.0, 0.0, 2),  # floor alone
        ring(-90.0, 1.0, 2.5), ring(-90.0, 2.0, 0.055),  # above the band; within the floor band
        ring(45.0, 2.0, 0.0), ring(45.0, 1.5, 1.8),  # the floor, then an obstacle nearer
        ring(179.9, 2.0, 0.3), ring(-179.9, 1.0, 0.3),  # either side of ±180
        ring(135.0, 1.0, 0.5, M - 1)])  # too few points
    scan = analysis.range_scan(pts, np.array([1.0, 2.0, 1.3]), 0.0, 0.06, (0.05, 1.8), 45.0)
    got = {b["bearing_deg"]: (b["kind"], b["range_m"]) for b in scan}
    held = {b["bearing_deg"]: b["support"] for b in scan}
    assert list(got) == [-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0]
    assert got[0.0] == ("obstacle", 3.0) and got[90.0] == ("floor_end", 2.5)
    assert got[-90.0] == ("floor_end", 2.0) and got[45.0] == ("obstacle", 1.5)
    assert got[180.0] == ("obstacle", 1.0) and got[135.0] == ("unseen", None)
    assert got[-45.0] == ("unseen", None) and got[-135.0] == ("unseen", None)
    # a return's support: the points within its window; a floor's: all its points
    assert (held[0.0], held[45.0], held[180.0]) == (M, M, M)
    assert (held[90.0], held[-90.0], held[135.0], held[-45.0]) == (2 * M + 2, M, 0, 0)
    # a step that does not divide 360: the end beams share what is left at ±180
    scan = analysis.range_scan(pts, np.array([1.0, 2.0, 1.3]), 0.0, 0.06, (0.05, 1.8), 70.0)
    got = {b["bearing_deg"]: (b["kind"], b["range_m"]) for b in scan}
    assert list(got) == [-140.0, -70.0, 0.0, 70.0, 140.0]
    assert got[140.0] == ("obstacle", 2.0) and got[-140.0] == ("obstacle", 1.0)
    # a floor elsewhere moves the band; no point at all: every beam unseen
    scan = analysis.range_scan(pts, np.array([1.0, 2.0, 1.3]), 2.4, 0.06, (0.05, 1.8), 90.0)
    assert {b["bearing_deg"]: b["kind"] for b in scan} == {
        -90.0: "obstacle", 0.0: "unseen", 90.0: "unseen", 180.0: "unseen"}
    scan = analysis.range_scan(np.zeros((0, 3)), np.zeros(3), 0.0, 0.06, (0.05, 1.8), 360.0)
    assert scan == [{"bearing_deg": 0.0, "range_m": None, "kind": "unseen", "support": 0}]


def test_unsupported_returns_hold_no_beam() -> None:
    """api.md §7 "Beams that are not sure": only supported points hold a return; a beam
    whose returns are all unsupported is unseen, never a short-range obstacle; one return is
    the points within its window, however they spread in it."""
    M = analysis.MIN_BEAM_SUPPORT

    def ring(bearing: float, r: float, z: float, n: int = M) -> np.ndarray:
        b = math.radians(bearing)
        return np.tile([r * math.cos(b), r * math.sin(b), z], (n, 1))

    phantom, wall = ring(0.0, 0.4, 0.3, 50), ring(0.0, 2.0, 0.5, 2 * M)
    floor_only = ring(90.0, 0.5, 0.3, 50)  # unsupported, before a supported floor
    pts = np.vstack([phantom, wall, ring(-90.0, 0.4, 0.3, 50), floor_only,
                     ring(90.0, 1.5, 0.0, M), ring(180.0, 2.0, 0.5, M // 2),
                     ring(180.0, 2.08, 0.5, M - M // 2)])
    ok = np.ones(len(pts), bool)
    ok[:50] = False  # the phantom at 0.4 m: border, edge or low-confidence pixels
    ok[50 + 2 * M:50 + 2 * M + 100] = False  # the beam at -90: all its returns; at 90: the near
    scan = {b["bearing_deg"]: b for b in analysis.range_scan(
        pts, np.zeros(3), 0.0, 0.06, (0.05, 1.8), 90.0, ok)}
    assert (scan[0.0]["kind"], scan[0.0]["range_m"], scan[0.0]["support"]) == (
        "obstacle", 2.0, 2 * M)
    assert (scan[-90.0]["kind"], scan[-90.0]["range_m"], scan[-90.0]["support"]) == (
        "unseen", None, 0)
    assert (scan[90.0]["kind"], scan[90.0]["range_m"]) == ("floor_end", 1.5)
    # 2.0 and 2.08 m: one return (its window 0.10 m), held by both
    assert (scan[180.0]["kind"], scan[180.0]["range_m"], scan[180.0]["support"]) == (
        "obstacle", 2.0, M)
    # every point supported: the phantom is the nearest return
    every = {b["bearing_deg"]: b for b in analysis.range_scan(
        pts, np.zeros(3), 0.0, 0.06, (0.05, 1.8), 90.0)}
    assert (every[0.0]["range_m"], every[0.0]["support"]) == (0.4, 50)


def _floor_and_wall() -> tuple[np.ndarray, np.ndarray]:
    """The depth of a camera 1 m above a floor, pitched 30 degrees down, with a wall 3 m ahead,
    and its pose."""
    from tests.synth.rooms import Scene, camera

    scene = Scene().add((-5.0, -5.0, -0.1), (5.0, 5.0, 0.0)).add((3.0, -5.0, 0.0), (3.1, 5.0, 3.0))
    T = camera(0.0, 0.0, 1.0, 0.0, -30.0)
    K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
    return scene.depth(T, K, 640, 480), T


def test_a_monocular_depth_s_scale() -> None:
    z, T = _floor_and_wall()
    R = T[:3, :3]
    # onto a camera height: the height over the camera's height above its own floor
    assert analysis.height_factor(z * 0.8, K_TABLE, R, 1.0) == pytest.approx(1.25, abs=0.01)
    assert analysis.height_factor(z, K_TABLE, R, None) is None
    assert analysis.height_factor(z, K_TABLE, R, 0.04) is None
    assert analysis.height_factor(z, K_TABLE, R, 0.1) is None  # a tenth of its floor's: no scale
    assert analysis.height_factor(np.full_like(z, 2.0), K_TABLE, np.eye(3), 1.0) is None
    # the floor of the frame: the plane nearest the height, the lowest without one
    assert analysis.own_floor_z(z, K_TABLE, T, 1.0, "sensor") == pytest.approx(0.0, abs=0.01)
    assert analysis.own_floor_z(z, K_TABLE, T, None, "sensor") == pytest.approx(0.0, abs=0.01)
    assert analysis.own_floor_z(np.full_like(z, 2.0), K_TABLE, np.eye(4), None,
                               "mono") is None
    assert np.allclose(analysis.gravity_pose([0.0, -1.0, 0.0])[:3, :3] @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])


def test_the_colours_of_an_answer_are_those_of_its_ranks() -> None:
    assert analyse.color_of(1_000_002) == color_for_id(3)


def test_objects_of_a_view_are_boxed_and_filtered() -> None:
    z, T = _floor_and_wall()
    rgb = np.full((480, 640, 3), 120, np.uint8)

    def det(label: str, score: float, r0: int, r1: int, c0: int, c1: int) -> Detection:
        m = np.zeros((480, 640), bool)
        m[r0:r1, c0:c1] = True
        return Detection(label, score, "test", m, (float(c0), float(r0), float(c1), float(r1)))

    dets = [det("poster", 0.9, 30, 110, 100, 220), det("door", 0.8, 30, 80, 300, 420),
            det("sticker", 0.7, 468, 476, 316, 324), det("clock", 0.3, 30, 110, 480, 600)]
    ignore = np.zeros((480, 640), bool)
    ignore[30:60] = True
    view = View("frame", T, 0.0, K_TABLE, z, rgb, dets, ignore, 0.01)
    seen = analysis.objects(view, None, 0.02, 0.5)
    # the sticker (2 cm) is a fragment, the clock below the threshold; a door is an object
    # whatever its shape
    assert [(s.id, s.label) for s in seen] == [(1_000_000, "poster"), (1_000_001, "door")]
    poster = seen[0]
    assert poster.box.centre[0] == pytest.approx(3.0, abs=0.02) and poster.sigma_centre_m > 0
    assert not (poster.mask & ignore).any() and poster.mask[60:110, 100:220].all()
    assert len(poster.pixels) > 100 and poster.mean_rgb == [120, 120, 120]
    # from 0.3, the clock too
    seen = analysis.objects(View("frame", T, 0.0, K_TABLE, z, rgb, dets), 0.0, 0.02, 0.3)
    assert [(s.id, s.label) for s in seen] == [(1_000_000, "poster"), (1_000_001, "door"),
                                               (1_000_002, "clock")]
    door = seen[1].box  # with a floor, the door stands on it
    assert door.bottom == pytest.approx(0.0, abs=0.01) and door.size[2] > 0.6
    # its points carry the ids; thinning keeps one per voxel
    pts = analysis.frame_points(View("frame", T, 0.0, K_TABLE, z, rgb, dets), seen)
    assert set(pts.object_id.tolist()) == {0, 1_000_000, 1_000_001, 1_000_002}
    assert (pts.xyz[pts.object_id == 1_000_000][:, 0] > 2.9).all()
    masked = analysis.frame_points(view, [])
    assert len(masked.xyz) < len(pts.xyz) and not masked.object_id.any()
    thin = analysis.thinned(pts, 0.1)
    assert len(thin.xyz) < len(pts.xyz) / 10 and len(thin.rgb) == len(thin.object_id) == len(thin.xyz)
    assert analysis.thinned(pts, 0.0) is pts
    assert len(thin.supported) == len(thin.xyz) and pts.supported.any()
    empty = analysis.FramePoints(np.zeros((0, 3)), np.zeros(0, np.uint32), np.zeros((0, 3), np.uint8),
                                 np.zeros(0, bool))
    assert analysis.thinned(empty, 0.1) is empty
    assert analysis.objects(View("frame", T, 0.0, K_TABLE, z, rgb, []), None, 0.02, 0.5) == []
