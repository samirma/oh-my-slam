"""The update path of ``server.sh`` (``service.prior_first``) end to end through the Starlette
app, on frames ray-cast from a textured room (``tests.synth.room``): the service places every
image itself, reports quality and scale, and commits only what passes the gate; a job whose
frames are all rejected costs only the checks."""

from __future__ import annotations

import functools
import hashlib
import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from starlette.testclient import TestClient

from oh_my_slam.mapping.anchored import AnchoredMap
from oh_my_slam.service.app import CAPABILITIES, Service, create_app
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference, named, plain, recommit, state
from tests.synth.room import Room, base_pose, jpeg, png_depth, render
from tests.unit.test_service_api import Client

CAM = {"fx": 160.0, "fy": 160.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}
ROOM = Room()


@functools.lru_cache(maxsize=128)
def _shot(key: tuple[float, ...]) -> tuple[bytes, bytes, bytes]:
    from oh_my_slam.core.types import Intrinsics

    T = np.array(key).reshape(4, 4)
    rgb, z = render(ROOM, T, Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240))
    buf = io.BytesIO()
    np.save(buf, z)
    return jpeg(rgb), png_depth(z), buf.getvalue()


def shot(T: np.ndarray) -> tuple[bytes, bytes, np.ndarray]:
    img, dep, z = _shot(tuple(np.round(T, 9).ravel().tolist()))
    return img, dep, np.load(io.BytesIO(z))


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:
    """A service whose geometric engine registers every frame (``OH_MY_SLAM_NONE_ENGINE``); the
    multi-view one has its own tests (``test_service_register_ma``)."""
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", "geometric")
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    from oh_my_slam.service.derived import Derived

    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run, derived=derived)
    with TestClient(create_app(service)) as http:
        yield Client(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


def frames_for(c: Client, poses: list[np.ndarray], *, tag: str = "f", depth: bool = True,
               **extra: Any) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """The room's images from ``poses`` (room frame), named ``<tag><index>``."""
    frames, files = [], {}
    for i, T in enumerate(poses):
        img, dep, z = shot(T)
        c.backend.mono_depth[hashlib.sha256(c.backend.add(img, T)).hexdigest()] = z
        files[f"{tag}{i}"] = img
        f: dict[str, Any] = {"name": f"{tag}{i}", "image": f"{tag}{i}", "camera_id": "cam",
                             **extra}
        if depth:
            files[f"{tag}{i}d"] = dep
            f["depth"] = f"{tag}{i}d"
        frames.append(f)
    return frames, files


def room_to_map(origin: np.ndarray) -> np.ndarray:
    """The room frame in the frame of a map whose origin is the camera ``origin`` (map.md §1):
    its centre there, z up, x along its horizontal heading."""
    x = origin[:3, 2] * [1.0, 1.0, 0.0]
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3] = np.stack([x, np.cross([0.0, 0.0, 1.0], x), [0.0, 0.0, 1.0]])
    out[:3, 3] = -out[:3, :3] @ origin[:3, 3]
    return out


def test_health_lists_the_capabilities(client: Client) -> None:
    assert CAPABILITIES == ["O1", "O2", "O3-jobs", "O4", "O5", "O6", "O7", "O8", "O9", "O10", "O11",
                            "O12"]
    assert client.get("/api/health", "Health")["capabilities"] == CAPABILITIES


def test_cold_start_then_a_sweep(client: Client) -> None:
    fr, files = frames_for(client, [base_pose(0)], tag="a")
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["updated_at"] == client.updated_at()
    first = job["updated_at"]
    M = room_to_map(base_pose(0))
    assert job["inputs"][0]["status"] == "registered"
    assert np.allclose(job["inputs"][0]["T_map_cam"], M @ base_pose(0), atol=1e-3)
    assert job["quality"]["gauge_shift"] is None and job["quality"]["previous_residuals"] is None
    # a new map asks each frame's gravity, though its depth image needs no monocular depth
    assert job["scale_source"] == "depth" and [g for _, g in client.backend.infers] == [True]
    poses = [base_pose(15.0 + 30.0 * k) for k in range(6)]
    fr, files = frames_for(client, poses, tag="s")
    job = client.update("m", fr, files)
    assert job["state"] == "committed" and job["updated_at"] > first
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 6
    for i, T in zip(job["inputs"], poses, strict=True):
        off = np.linalg.norm(np.array(i["T_map_cam"])[:3, 3] - (M @ T)[:3, 3])
        assert off < 3 * i["sigma_pos_m"] and off < 0.15
        assert i["inliers"] > 50 and i["sigma_pos_m"] >= 0.01
    q = job["quality"]
    # the stored keyframes between states: none moved
    assert q["gauge_shift"] == {"translation_m": 0.0, "rotation_deg": 0.0}
    assert q["previous_residuals"]["count"] == 1 and q["previous_residuals"]["max_m"] == 0.0
    assert q["rejected_share"] == 0.0 and q["accepted"]
    assert set(job["timings_s"]) >= {"checks", "clone", "register", "fusion", "commit", "total"}
    v = client.record("m")
    assert len(v["frames"]) == 7 and {f["pose_state"] for f in v["frames"]} == {"fused"}
    assert v["sim3"]["s"] == 1.0
    summary = client.get("/api/maps/m", "MapSummary")
    assert summary["floor_z_m"] == pytest.approx(-0.5, abs=0.05)  # below the origin camera
    assert len(client.backend.infers) == 1  # depth images: no monocular depth asked


def test_monocular_depth_with_camera_height(client: Client) -> None:
    client.backend.mono_scale = 1.25
    cam = {**CAM, "height_above_floor_m": 0.5, "height_sigma_m": 0.01}
    fr, files = frames_for(client, [base_pose(0)], tag="a", depth=False)
    job = client.update("m", fr, files, cameras={"cam": cam})
    assert job["state"] == "committed" and job["scale_source"] == "camera_height"
    assert [g for _, g in client.backend.infers] == [True]
    fr, files = frames_for(client, [base_pose(15.0 + 30.0 * k) for k in range(4)], tag="s",
                           depth=False, height_above_floor_m=0.5)
    job = client.update("m", fr, files)
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 4
    assert [g for _, g in client.backend.infers][1:] == [False] * 4
    M = room_to_map(base_pose(0))
    M[2, 3] += 0.5  # a sent height puts the map's origin on the floor below the camera
    for i, T in zip(job["inputs"], [base_pose(15.0 + 30.0 * k) for k in range(4)], strict=True):
        assert np.linalg.norm(np.array(i["T_map_cam"])[:3, 3] - (M @ T)[:3, 3]) < 0.1
    assert client.record("m")["scale_source"] == "camera_height"


def test_a_job_whose_frames_are_all_rejected_is_cheap(client: Client) -> None:
    blank = np.full((240, 320, 3), 128, np.uint8)
    blank[:, :2] = 0  # a different image, as bare
    files = {"p0": plain(320, 240), "p1": jpeg(blank)}
    frames = [{"name": f"p{i}", "image": f"p{i}", "camera_id": "cam"} for i in range(2)]
    t = time.perf_counter()
    job = client.update("m", frames, files, cameras={"cam": CAM})
    assert time.perf_counter() - t < 5.0
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == ["hard_limit"]
    assert [i["reason"] for i in job["inputs"]] == ["plain", "plain"]
    assert job["scale_source"] is None and client.backend.infers == []
    client.get("/api/maps/m", status=404)


def test_each_input_names_the_camera_the_request_gave_it_whatever_its_status(
        client: Client) -> None:
    """api.md §4 ``camera_id``: on every status and in every state of the job; the committed
    ones' cameras are in the map summary."""
    fr, files = frames_for(client, [base_pose(0), base_pose(20)], tag="a")
    fr[1]["camera_id"] = "arm"
    job = client.update("m", fr, files, cameras={"cam": CAM, "arm": CAM})
    assert [(i["status"], i["camera_id"]) for i in job["inputs"]] == [
        ("registered", "cam"), ("registered", "arm")]
    fr, files = frames_for(client, [base_pose(180), base_pose(10)], tag="b")
    fr[0]["camera_id"] = "arm"
    files["bad"] = b"not an image"
    fr += [{"name": "a0", "image": "b0", "camera_id": "arm"},  # a name the map holds
           {"name": "broken", "image": "bad", "camera_id": "cam"}]
    want = [("rejected", "no_overlap", "arm"), ("registered", None, "cam"),
            ("rejected", "duplicate", "arm"), ("rejected", "unusable_image", "cam")]
    refused = client.update("m", fr, files, accept_if={"max_rejected_share": 0.2})
    assert refused["state"] == "rejected"
    job = client.update("m", fr, files)
    assert job["state"] == "committed"
    for doc in (refused, job):
        assert [(i["status"], i["reason"], i["camera_id"]) for i in doc["inputs"]] == want
    cameras = client.get("/api/maps/m", "MapSummary")["cameras"]
    assert {i["camera_id"] for i in job["inputs"] if i["T_map_cam"] is not None} <= set(cameras)


def test_rejected_frames_and_the_gate(client: Client) -> None:
    fr, files = frames_for(client, [base_pose(0), base_pose(35)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    fr, files = frames_for(client, [base_pose(180), base_pose(20)], tag="b")
    fr.append({"name": "a0", "image": "b0", "camera_id": "cam"})  # a duplicate name
    job = client.update("m", fr, files)
    assert [(i["status"], i["reason"]) for i in job["inputs"]] == [
        ("rejected", "no_overlap"), ("registered", None), ("rejected", "duplicate")]
    for i in (job["inputs"][0], job["inputs"][2]):  # a rejected frame has no pose
        assert i["T_map_cam"] is None and i["sigma_pos_m"] is None and i["sigma_rot_deg"] is None
    q = job["quality"]
    assert q["rejected_share"] == round(2 / 3, 4) and q["low_confidence_share"] == 0.0
    # only the registered one is in the map
    assert [f["name"] for f in client.record("m")["frames"]] == ["a0", "a1", "b1"]
    summary, kept = client.get("/api/maps/m", "MapSummary"), job["updated_at"]
    assert summary["frames"] == 3
    # a gate that fails commits nothing
    fr, files = frames_for(client, [base_pose(10), base_pose(180)], tag="c")
    job = client.update("m", fr, files, accept_if={"max_rejected_share": 0.2})
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == [
        "max_rejected_share"]
    assert job["updated_at"] is None and client.updated_at() == kept


def test_ignore_mask(client: Client) -> None:
    mask = np.zeros((240, 320), np.uint8)
    mask[200:, :] = 255
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, "PNG")
    fr, files = frames_for(client, [base_pose(0), base_pose(20)], tag="a")
    fr[0]["ignore_mask"] = "m0"
    client.backend.received.clear()
    job = client.update("m", fr, {**files, "m0": buf.getvalue()}, cameras={"cam": CAM})
    assert [i["status"] for i in job["inputs"]] == ["registered", "registered"]
    # its models got the masked frame as sent, never filled (map.md §2 "Ignored pixels"); its
    # keyframe image is stored unaltered too, as later models see it
    sent = files[fr[0]["image"]]
    assert sent in client.backend.received
    am = AnchoredMap.load(state(client.service.store).mapper)
    kf = am.image_path(am.keyframes[0].id)
    assert kf is not None
    raw = np.asarray(Image.open(io.BytesIO(sent)), np.float32)
    stored = np.asarray(Image.open(kf), np.float32)
    assert np.abs(stored - raw)[200:].mean() < 4.0


def test_inference_failure_fails_the_job(client: Client) -> None:
    client.backend.infer_error = True
    fr, files = frames_for(client, [base_pose(0)], tag="a", depth=False)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "failed" and job["error"]["code"] == "inference_unavailable"
    client.get("/api/maps/m", status=404)


def test_an_all_rejected_job_on_an_anchored_map(client: Client) -> None:
    fr, files = frames_for(client, [base_pose(0)], tag="a")
    before = client.update("m", fr, files, cameras={"cam": CAM})["updated_at"]
    job = client.update("m", [{"name": "p", "image": "p", "camera_id": "cam"}],
                        {"p": plain(320, 240)})
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == ["hard_limit"]
    assert job["scale_source"] is None  # rejected before any frame reached the engine
    assert client.updated_at() == before


def dry(c: Client, name: str, frames: list[dict[str, Any]], files: dict[str, bytes],
        **extra: Any) -> dict[str, Any]:
    from tests.fakes.service import multipart

    data, ctype = multipart({"frames": frames, **extra}, files)
    r = c.http.post(f"/api/maps/{name}/updates?dry_run=1", content=data,
                    headers={"content-type": ctype})
    assert r.status_code == 200, r.text
    out: dict[str, Any] = c.check(r, "DryRun")
    return out


def test_a_dry_run_refuses_a_part_no_field_names(client: Client) -> None:
    """api.md §1: a dry run as an update, a spare part refused on its name."""
    from tests.fakes.service import multipart

    fr, files = frames_for(client, [base_pose(0)], tag="a")
    data, ctype = multipart({"frames": fr, "cameras": {"cam": CAM}}, {**files, "spare": b"x"})
    r = client.http.post("/api/maps/m/updates?dry_run=1", content=data,
                         headers={"content-type": ctype})
    assert r.status_code == 400
    assert client.check(r, None)["error"]["details"] == {"field": "spare"}


def test_dry_run_of_a_new_map_writes_nothing(client: Client) -> None:
    mask = np.zeros((240, 320), np.uint8)
    mask[220:, :] = 255
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, "PNG")
    fr, files = frames_for(client, [base_pose(0)], tag="a")
    nf, nfiles = frames_for(client, [base_pose(15), base_pose(180)], tag="n")
    files.update(nfiles)
    files["p"] = plain(320, 240)
    frames = fr + nf + [{"name": "p", "image": "p", "camera_id": "cam"}]
    out = dry(client, "m", frames, {**files, "mk": buf.getvalue()},
              cameras={"cam": {**CAM, "ignore_mask": "mk"}})
    rows = {r["name"]: r for r in out["frames"]}
    assert out["updated_at"] is None and all(r["map_inliers"] is None for r in out["frames"])
    assert rows["a0"]["predicted_status"] == "registered" and rows["a0"]["features"] > 100
    assert rows["n0"]["predicted_status"] == "registered"
    assert rows["n0"]["neighbour_inliers"][0]["inliers"] >= 15
    assert (rows["n1"]["predicted_status"], rows["n1"]["predicted_reason"]) == (
        "rejected", "no_overlap")
    assert rows["p"]["plain"] and rows["p"]["predicted_reason"] == "plain"
    assert out["quality"]["rejected_share"] == 0.5 and out["quality"]["accepted"]
    assert out["predicted_s"]["registration"] > 0
    client.get("/api/maps/m", status=404)
    assert client.service.store.meta("m") is None  # not even the camera
    # and nothing the update sees: it reports what was predicted
    job = client.update("m", frames, {**files, "mk": buf.getvalue()},
                        cameras={"cam": {**CAM, "ignore_mask": "mk"}})
    assert [(i["status"], i["reason"]) for i in job["inputs"]] == [
        (r["predicted_status"], r["predicted_reason"]) for r in out["frames"]]
    assert {k: v for k, v in job["quality"].items() if k != "scale_check"} == {
        k: v for k, v in out["quality"].items() if k != "scale_check"}


def test_dry_run_of_a_new_map_predicts_pose_duplicates(client: Client) -> None:
    """A frame within the duplicate limits of an earlier one of the request, its image agreeing,
    is predicted a pose duplicate on a map's first update too (map.md §2)."""
    fr, files = frames_for(client, [base_pose(0), base_pose(0), base_pose(30)], tag="a")
    out = dry(client, "m", fr, files, cameras={"cam": CAM})
    assert [(r["predicted_status"], r["predicted_reason"], r.get("duplicate_of"))
            for r in out["frames"]] == [("registered", None, None),
                                        ("rejected", "duplicate", "a0"), ("registered", None, None)]
    assert out["quality"]["failed_checks"] == []


def test_dry_run_against_a_map(client: Client) -> None:
    fr, files = frames_for(client, [base_pose(0), base_pose(35)], tag="a")
    before = client.update("m", fr, files, cameras={"cam": CAM})["updated_at"]
    fr, files = frames_for(client, [base_pose(10), base_pose(180)], tag="b")
    fr.append({"name": "a0", "image": "b0", "camera_id": "cam"})
    out = dry(client, "m", fr, files, accept_if={"max_rejected_share": 0.1})
    rows = [(r["predicted_status"], r["predicted_reason"]) for r in out["frames"]]
    assert rows == [("registered", None), ("rejected", "no_overlap"), ("rejected", "duplicate")]
    assert out["frames"][0]["map_inliers"] > 50 and out["updated_at"] == client.updated_at()
    q = out["quality"]
    assert not q["accepted"] and q["failed_checks"] == ["max_rejected_share"]
    assert q["low_confidence_share"] == 0.0 and q["previous_residuals"]["count"] == 2
    assert q["gauge_shift"] == {"translation_m": 0.0, "rotation_deg": 0.0}  # nothing moves
    assert out["scale_source"] == client.record("m")["scale_source"]
    assert client.updated_at() == before  # nothing committed


def test_dry_run_measures_suspicious_frames(client: Client) -> None:
    import cv2

    img = np.full((240, 320, 3), 128, np.uint8)
    cv2.rectangle(img, (40, 40), (280, 200), (30, 30, 30), 3)
    client.backend.mono = 0.2
    req = ([{"name": "s", "image": "s", "camera_id": "cam"}], {"s": jpeg(img)})
    out = dry(client, "m", *req, cameras={"cam": CAM})
    assert out["quality"]["failed_checks"] == ["hard_limit"]
    # the prediction is the job's verdict (map.md §2): a frame the checks reject never
    # reaches the registration, so its distance is not measured there
    job = client.update("m", *req, cameras={"cam": CAM})
    assert (out["frames"][0]["predicted_status"], out["frames"][0]["predicted_reason"]) == (
        job["inputs"][0]["status"], job["inputs"][0]["reason"])


def test_neighbour_links(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    from oh_my_slam.mapping.anchored import features
    from oh_my_slam.service import dry_run as dr

    img, _, _ = shot(base_pose(0))
    rgb = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
    f = features(rgb)
    assert dr.link(f, f) > 100
    assert dr.link(f, features(np.full_like(rgb, 128))) == 0
    monkeypatch.setattr(cv2, "findFundamentalMat", lambda *a, **k: (None, None))
    assert dr.link(f, f) == 0


def test_grid_points_and_locate_read_a_map(client: Client) -> None:
    fr, files = frames_for(client, [base_pose(30.0 * k) for k in range(6)], tag="a")
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed"
    deadline = time.monotonic() + 60
    while True:
        r = client.http.get("/api/maps/m/grid?cell_m=0.1")
        if r.status_code == 200 or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    grid = client.check(r, "Grid")
    assert grid["updated_at"] == client.updated_at() and grid["shape"][0] > 5
    import base64

    lay = grid["layers"]["state"]
    cells = np.frombuffer(base64.b64decode(lay["data"]), np.uint8).reshape(grid["shape"])
    ox, oy = grid["origin_m"]
    M = room_to_map(base_pose(0))
    for T in (M @ base_pose(0), M @ base_pose(90)):  # the cameras' cells are free
        c, rr = int((T[0, 3] - ox) / 0.1), int((T[1, 3] - oy) / 0.1)
        assert cells[rr, c] == 1, (rr, c, cells[max(rr - 1, 0):rr + 2, max(c - 1, 0):c + 2])
    assert grid["floor_z_m"] == pytest.approx(-0.5, abs=0.05)
    pts = client.get("/api/maps/m/points?min=-3,-3,-1&max=3,3,3", "Points")
    assert pts["xyz"]["shape"][0] > 1000
    from oh_my_slam.service.backend import read_anchored

    im = read_anchored(state(client.service.store).mapper)
    f0 = im.frames[0].name
    d = im.depth(f0)
    assert d is not None and d.shape == (240, 320) and im.image(f0) is not None
    c = im.cloud()
    assert c is not None and len(c.xyz) > 1000 and im.objects() == []
    img, _, _ = shot(base_pose(45))
    from tests.fakes.service import multipart

    data, ctype = multipart({"frames": [{"name": "q", "image": "q", "camera_id": "cam"}]}, {"q": img})
    r = client.http.post("/api/maps/m/locate", content=data, headers={"content-type": ctype})
    assert r.status_code == 200, r.text


def test_a_keyframe_without_its_image_is_no_locate_reference(client: Client,
                                                            tmp_path: Path) -> None:
    fr, files = frames_for(client, [base_pose(0), base_pose(30)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    now = state(client.service.store)
    (now.mapper / "kf" / f"{now.record['frames'][1]['internal']}.jpg").unlink()
    recommit(client.service.store, "m", lambda rec: None)
    assert client.service.derived is not None
    dv = client.service.derived.get(state(client.service.store))
    assert dv.meta["keyframes"] == ["a0"]


def test_a_look_in_two_halves_with_a_dry_run_between(client: Client,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The look sends its first half, dry-runs the second while the first fuses, then sends
    the second: the dry run reads the committed state at once (it never waits for the
    running job), and the second job registers against the first's result."""
    import threading

    from oh_my_slam.service import prior_first

    fr, files = frames_for(client, [base_pose(0)], tag="o")
    before = client.update("m", fr, files, cameras={"cam": CAM})["updated_at"]
    fusing, release = threading.Event(), threading.Event()
    real = prior_first.fuse_objects

    def slow(*a: Any, **k: Any) -> Any:
        fusing.set()
        release.wait(20)
        return real(*a, **k)

    monkeypatch.setattr(prior_first, "fuse_objects", slow)
    first = [base_pose(26 * k) for k in range(1, 4)]
    second = [base_pose(26 * k) for k in range(4, 7)]
    f1, files1 = frames_for(client, first, tag="h1")
    j1 = client.post_update("m", {"frames": f1}, files1)
    assert fusing.wait(20)
    f2, files2 = frames_for(client, second, tag="h2")
    t = time.monotonic()
    out = dry(client, "m", f2, files2)
    # O10's test is the C12 latency target (high_level_spec.md §12): per frame of the request,
    # within interactive.latency_under_load's absolute bound while fusion is held
    c12 = json.loads((Path(__file__).resolve().parents[2] / "examples" / "targets.json")
                     .read_text())["metrics"]["interactive.latency_under_load"]["parts"]["abs_s"]["value"]
    assert (time.monotonic() - t) / len(f2) <= c12 and not release.is_set()
    assert out["updated_at"] == before  # the first half is not committed yet
    j2 = client.post_update("m", {"frames": f2}, files2)
    assert client.get(f"/api/jobs/{j2['job_id']}", "Job")["state"] == "queued"
    release.set()
    d1, d2 = client.wait(j1["job_id"]), client.wait(j2["job_id"])
    assert (d1["state"], d2["state"]) == ("committed", "committed")
    assert before < d1["updated_at"] < d2["updated_at"]
    assert [i["status"] for i in d2["inputs"]] == ["registered"] * 3
    again = dry(client, "m", f2, files2)
    assert again["updated_at"] == d2["updated_at"]
    assert [r["predicted_reason"] for r in again["frames"]] == ["duplicate"] * 3


def test_a_closing_sweep_from_one_standpoint_passes_the_gauge_gate(client: Client) -> None:
    """Six depth frames closing a 360 deg sweep from one standpoint (the camera turns in place):
    no stored keyframe moves, so the gauge shift is 0 and ``previous_residuals`` counts the
    earlier keyframes only; the update passes a 0.05 m gauge gate."""
    fr, files = frames_for(client, [base_pose(60.0 * k, offset=0.0) for k in range(6)], tag="a")
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    n = len(client.record("m")["frames"])
    fr, files = frames_for(client, [base_pose(30.0 + 60.0 * k, offset=0.0) for k in range(6)],
                           tag="b")
    gate = {"max_gauge_shift_m": 0.05}
    d = dry(client, "m", fr, files, accept_if=gate)
    job = client.update("m", fr, files, accept_if=gate)
    q = job["quality"]
    assert job["state"] == "committed" and q["accepted"] and d["quality"]["accepted"]
    assert q["gauge_shift"] == {"translation_m": 0.0, "rotation_deg": 0.0}
    assert q["previous_residuals"]["count"] == n and q["previous_residuals"]["max_m"] == 0.0
    assert len(client.record("m")["frames"]) == n + 6


def test_a_stored_keyframe_that_moves_fails_the_gate(client: Client,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """An update whose engine moves a stored keyframe 0.9 m (a bug, or a re-posing engine): the
    poses it would commit put that move in the gauge shift and ``previous_residuals``, and a
    0.05 m gate rejects it; nothing is committed."""
    from oh_my_slam.mapping.anchored import AnchoredMap

    fr, files = frames_for(client, [base_pose(0)], tag="a")
    before = client.update("m", fr, files, cameras={"cam": CAM})["updated_at"]
    real = AnchoredMap.update

    def moving(self: AnchoredMap, *a: Any, **k: Any) -> Any:
        out = real(self, *a, **k)
        self.keyframes[0].T = self.keyframes[0].T.copy()
        self.keyframes[0].T[0, 3] += 0.9
        return out

    monkeypatch.setattr(AnchoredMap, "update", moving)
    fr, files = frames_for(client, [base_pose(20), base_pose(40)], tag="b")
    job = client.update("m", fr, files,
                        accept_if={"max_gauge_shift_m": 0.05, "max_residual_m": 0.05})
    q = job["quality"]
    assert job["state"] == "rejected"
    assert q["gauge_shift"]["translation_m"] == pytest.approx(0.9, abs=1e-6)
    assert q["previous_residuals"]["count"] == 1
    assert q["previous_residuals"]["max_m"] == pytest.approx(0.9, abs=1e-6)
    # (the moved stored keyframe also contradicts the new frames' depth images)
    assert sorted(q["failed_checks"]) == ["depth_inconsistent", "max_gauge_shift_m",
                                          "max_residual_m"]
    assert client.updated_at() == before


def test_displacements_count_only_the_rotation_of_a_frame_turned_in_place() -> None:
    """A frame unconstrained in translation (map.md §1: below 0.3 px against every reference,
    ``Placement.unconstrained``) or rotation-only counts only its rotation; one constrained
    counts both; rejected frames and frames without a residual do not count."""
    from oh_my_slam.mapping.anchored import Placement
    from oh_my_slam.mapping.quality import displacement_quality, displacements

    T = np.eye(4)

    def pl(status: str = "registered", method: str = "pnp",
           res: tuple[float, float] | None = (0.3, 2.0), free: bool = False) -> Placement:
        return Placement("f", status, None, T, 0.01, 0.1, 100, method, map_residual=res,
                         unconstrained=free)

    got = displacements([pl(free=True), pl(), pl(method="rotation"), pl("rejected"),
                         pl(res=None), None])
    # unconstrained in translation: rotation only (None in metres); rejected left out
    assert got == [(None, 2.0), (0.3, 2.0), (None, 2.0)]
    assert displacement_quality(got) == {"max_displacement_m": 0.3, "max_displacement_deg": 2.0}
    assert displacement_quality([(None, 1.0)]) == {"max_displacement_m": None,
                                                   "max_displacement_deg": 1.0}
    assert displacement_quality([]) == {"max_displacement_m": None, "max_displacement_deg": None}


def test_a_too_close_first_frame_is_no_origin(client: Client) -> None:
    """The first frame is too close (its depth image): rejected with its distances (api.md §4),
    and the next one is the map's origin (map.md §1); the dry run predicts the same."""
    fr, files = frames_for(client, [base_pose(0), base_pose(10)], tag="a")
    files["a0d"] = png_depth(np.full((240, 320), 0.15, np.float32))
    row = dry(client, "m", fr, files, cameras={"cam": CAM})["frames"][0]
    assert (row["predicted_status"], row["predicted_reason"], row["too_close"]) == (
        "rejected", "too_close", True)
    assert row["min_distance_m"] == 0.3 and row["scene_distance_m"] == 0.15
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed"
    assert [(i["status"], i["reason"]) for i in job["inputs"]] == [
        ("rejected", "too_close"), ("registered", None)]
    assert job["inputs"][0]["scene_distance_m"] == 0.15
    assert np.allclose(np.asarray(job["inputs"][1]["T_map_cam"])[:3, 3], 0.0, atol=1e-6)


def test_late_frames_too_close(client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame registered by MapAnything is still subject to the distance limit; a suspicious one
    has its scene distance measured first."""
    fr, files = frames_for(client, [base_pose(0), base_pose(30)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    nf, nfiles = frames_for(client, [base_pose(15)], tag="n")
    nfiles["n0d"] = png_depth(np.full((240, 320), 0.15, np.float32))
    import cv2

    img = np.full((240, 320, 3), 128, np.uint8)
    cv2.rectangle(img, (40, 40), (280, 200), (30, 30, 30), 3)
    nfiles["s"] = jpeg(img)
    nf.append({"name": "s", "image": "s", "camera_id": "cam"})
    from oh_my_slam.mapping import anchored, quality

    monkeypatch.setattr(quality, "TOO_CLOSE_INLIERS", 10 ** 9)  # however many points
    # the dry run predicts by the geometric registration (README "Dry run")
    monkeypatch.setattr(anchored, "TOO_CLOSE_INLIERS", 10 ** 9)
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", "mapanything")
    client.backend.mono = 0.2
    # predicted on the stored map: too close as well
    d = dry(client, "m", nf[:1], named(nf[:1], nfiles))
    assert (d["frames"][0]["predicted_status"], d["frames"][0]["predicted_reason"]) == (
        "rejected", "too_close")
    job = client.update("m", nf, nfiles)
    client.backend.mono = 2.0
    assert job["inputs"][0]["reason"] == "too_close", job["inputs"]
    assert job["inputs"][1]["reason"] in ("few_features", "too_close")


def test_pose_duplicates_name_the_frame_they_repeat(client: Client) -> None:
    """api.md §4: a registered pose within 0.02 m and 2 deg of a stored confirmed keyframe of
    the same camera, or of an earlier registered frame of the request, whose image agrees
    with it (90 % of its features re-matched) is a duplicate naming that frame; the dry run
    predicts it. One whose image does not agree (turned 0.5 deg: a third of its features no
    longer re-match) is registered: the later observation wins."""
    fr, files = frames_for(client, [base_pose(0), base_pose(35)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    fr, files = frames_for(client, [base_pose(0), base_pose(60), base_pose(60), base_pose(35.5)],
                           tag="b")
    d = dry(client, "m", fr, files)
    rows = [(r["predicted_reason"], r.get("duplicate_of")) for r in d["frames"]]
    assert rows[0] == ("duplicate", "a0") and rows[2] == ("duplicate", "b1")
    assert rows[3] == (None, None)
    job = client.update("m", fr, files)
    got = [(i["reason"], i.get("duplicate_of")) for i in job["inputs"]]
    assert got == [("duplicate", "a0"), (None, None), ("duplicate", "b1"), (None, None)]


def test_a_too_close_origin_falls_through_to_the_multi_view_engine_s_next_frame(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """A first frame too close (its depth image) cannot be the origin: the next frame in canonical
    order is (map.md §1), though without a depth image the multi-view engine would get it."""
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", "mapanything")
    fr, files = frames_for(client, [base_pose(0), base_pose(20), base_pose(40)], tag="n",
                           depth=False)
    fr[0]["depth"] = "n0d"
    files["n0d"] = png_depth(np.full((240, 320), 0.15, np.float32))
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job["quality"]
    assert [i["status"] for i in job["inputs"]][:2] == ["rejected", "registered"]
    assert job["inputs"][0]["reason"] == "too_close"
    assert np.allclose(np.asarray(job["inputs"][1]["T_map_cam"])[:3, 3], 0.0, atol=1e-6)


def test_a_lone_too_close_frame_leaves_no_map(client: Client,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """With no other frame to hand the origin to, a too-close first frame leaves nothing
    registered: no map."""
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", "mapanything")
    fr, files = frames_for(client, [base_pose(0)], tag="n")
    files["n0d"] = png_depth(np.full((240, 320), 0.15, np.float32))
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == ["hard_limit"]
    assert [i["reason"] for i in job["inputs"]] == ["too_close"]


@pytest.mark.parametrize("engine", ["geometric", "mapanything"])
def test_a_monocular_frame_at_a_stored_pose_is_a_duplicate(
        client: Client, monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    """MapAnything's frames too (api.md §4): a monocular frame registered at a stored
    keyframe's pose is a duplicate naming it."""
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", engine)
    fr, files = frames_for(client, [base_pose(0), base_pose(35)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    fr, files = frames_for(client, [base_pose(35)], tag="z", depth=False)
    for T in (base_pose(0), base_pose(35)):  # MapAnything's poses: the truth
        client.backend.mv_add(shot(T)[0], T)
    job = client.update("m", fr, files)
    assert (job["inputs"][0]["reason"], job["inputs"][0].get("duplicate_of")) == (
        "duplicate", "a1"), job["inputs"]


def test_a_dry_run_predicts_rotation_inconsistent(client: Client,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §4: a dry run predicts the rotation hard limit from its predicted poses, as the job
    measures it."""
    import cv2

    from oh_my_slam.mapping.anchored import AnchoredMap

    poses = [base_pose(0, 0.25 * k - 0.5, 0.0) for k in range(3)]
    fr, files = frames_for(client, poses[:1], tag="a")
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    fr, files = frames_for(client, poses[1:], tag="b")
    assert dry(client, "m", fr, files)["quality"]["failed_checks"] == []
    real = AnchoredMap.place

    def turned(self: AnchoredMap, f: Any, *a: Any, **k: Any) -> Any:
        pl = real(self, f, *a, **k)
        if pl.T is not None:
            pl.T = pl.T.copy()
            pl.T[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, 0.4]))[0] @ pl.T[:3, :3]
        return pl

    monkeypatch.setattr(AnchoredMap, "place", turned)
    q = dry(client, "m", fr, files)["quality"]
    # the turned frames' views also contradict the stored one's depth
    assert q["failed_checks"] == ["rotation_inconsistent", "depth_inconsistent"]
    assert any(r["fails"] for r in q["depth_pairs"])
    # map.md §4: the pairs that drove it, names in canonical order
    assert q["rotation_pairs"] and max(p["difference_deg"] for p in q["rotation_pairs"]) > 10
    assert all(p["a"] <= p["b"] for p in q["rotation_pairs"])
    job = client.update("m", fr, files)
    assert job["quality"]["rotation_pairs"] and job["state"] == "rejected"


def test_a_dry_run_tells_a_failed_frame_that_is_too_close(client: Client) -> None:
    """A frame that fails a quality check and whose depth image is too close is
    predicted ``rejected``, ``too_close``, with its distance (api.md §4)."""
    from tests.fakes.service import plain, png16

    img = plain(CAM["width"], CAM["height"])
    dep = png16(np.full((CAM["height"], CAM["width"]), 100))
    doc = dry(client, "m", [{"name": "p", "image": "p", "depth": "pd", "camera_id": "cam"}],
              {"p": img, "pd": dep}, cameras={"cam": CAM})
    (row,) = doc["frames"]
    assert (row["predicted_status"], row["predicted_reason"]) == ("rejected", "too_close")
    assert row["scene_distance_m"] == pytest.approx(0.1) and row["min_distance_m"] > 0.1
