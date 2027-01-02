"""An update, its dry run and a locate through the HTTP API on rendered images, with the models
played by ``FakeBackend``: the bodies follow the schema, the dry run answers what the update then
does, and the reads show the committed map (api.md §4, §6; map.md §2-§4)."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.mapping import adjust, register
from oh_my_slam.service import schema, update
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference, multipart, plain, state
from tests.synth.room import Room, base_pose, jpeg, render

CAM = {"fx": 270.0, "fy": 270.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}
_SHOTS: dict[tuple[float, ...], tuple[bytes, np.ndarray, np.ndarray]] = {}


class Robot:
    """A service with its models played by ``backend``, and a camera in a rendered room."""

    def __init__(self, tmp: Path) -> None:
        self.store = Store(tmp / "data")
        self.store.create()
        self.backend = FakeBackend(focal=270 / 640)
        timings = Timings()
        up = Updater(self.store, self.backend, timings)
        self.jobs = Jobs(self.store.jobs, up, timings.predict_update)
        self.jobs.start()
        self.derived = Derived(self.store, self.backend.read)
        self.http = TestClient(create_app(Service(
            self.store, self.jobs, FakeInference(), self.backend.require_inference,
            timings=timings, dry_run=up.dry_run, derived=self.derived, backend=self.backend)))
        self.images: dict[str, bytes] = {}

    def shoot(self, name: str, yaw: float, x: float = 0.0, y: float = 0.0) -> str:
        if (yaw, x, y) not in _SHOTS:
            T = base_pose(yaw, x, y, height=0.5)
            rgb, z = render(Room(), T, supersample=1)
            _SHOTS[yaw, x, y] = jpeg(rgb), T, z[::4, ::4].astype(np.float64)
        image, T, z = _SHOTS[yaw, x, y]
        self.images[name] = self.backend.add(image, T)
        self.backend.mono_depth[hashlib.sha256(image).hexdigest()] = z
        return name

    def turn(self, n: int, start: int = 0) -> list[str]:
        return [self.shoot(f"f{i}", 15.0 * i, 0.1 * i) for i in range(start, start + n)]

    def post(self, path: str, names: list[str], body: str, status: int = 200,
             files: dict[str, bytes] | None = None, **req: Any) -> Any:
        data, kind = multipart(
            {"frames": [{"name": n, "image": n, "camera_id": "cam"} for n in names], **req},
            {n: self.images[n] for n in names} | (files or {}))
        r = self.http.post(f"/api/maps/m/{path}", content=data, headers={"content-type": kind})
        doc = r.json()
        assert r.status_code == status, doc
        assert schema.problems(body, doc) == []
        return doc

    def ended(self, job: dict[str, Any]) -> dict[str, Any]:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            doc: dict[str, Any] = self.http.get(f"/api/jobs/{job['job_id']}?wait_s=5").json()
            if doc["state"] not in ("queued", "registering"):
                assert schema.problems("Job", doc) == []
                return doc
        raise AssertionError("the job did not end")

    def update(self, names: list[str], **req: Any) -> dict[str, Any]:
        return self.ended(self.post("updates", names, "Job", 202, **req))

    def get(self, path: str, body: str) -> Any:
        doc = self.http.get(path).json()
        assert schema.problems(body, doc) == []
        return doc


@pytest.fixture
def robot(tmp_path: Path) -> Iterator[Robot]:
    r = Robot(tmp_path)
    yield r
    r.jobs.stop(timeout=10)


def png(mask: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    assert ok
    return bytes(buf.tobytes())


def statuses(rows: list[dict[str, Any]], status: str = "status", reason: str = "reason"
             ) -> list[tuple[str, str | None]]:
    return [(r[status], r[reason]) for r in rows]


def test_update_dry_run_locate_and_reads(robot: Robot) -> None:
    names = robot.turn(5)
    dry = robot.post("updates?dry_run=1", names, "DryRun", cameras={"cam": CAM}, labels=["mug"])
    assert dry["updated_at"] is None and "mug" in dry["labels"]
    assert robot.backend.interactive_calls == 1  # before the fusion of a running update
    assert robot.http.get("/api/maps/m").status_code == 404
    job = robot.update(names, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["timings_s"]["fusion"] > 0
    assert statuses(job["inputs"]) == [("registered", None)] * 5 == statuses(
        dry["frames"], "predicted_status", "predicted_reason")
    assert dry["quality"] == job["quality"] and job["quality"]["gauge_shift"] is None
    assert job["scale_sigma_rel"] == dry["scale_sigma_rel"] == 0.65

    # a later update: one image is lost, one the map has under another name, one by its name
    new = robot.turn(2, 5)
    robot.images["again"] = robot.images["f1"]
    sent = [*new, "again", "f0"]
    dry = robot.post("updates?dry_run=1", sent, "DryRun")
    job = robot.update(sent)
    want = [("registered", None)] * 2 + [("rejected", "duplicate")] * 2
    assert statuses(job["inputs"]) == want
    assert statuses(dry["frames"], "predicted_status", "predicted_reason") == want
    assert [i["duplicate_of"] for i in job["inputs"][2:]] == ["f1", "f0"]
    q = job["quality"]
    assert q["previous_residuals"]["count"] == 5 and q["previous_residuals"]["max_m"] == 0.0
    assert q["rejected_share"] == 0.5 and q["accepted"]

    origin = _SHOTS[0.0, 0.0, 0.0][1]
    for name, i in zip(new, (5, 6), strict=True):
        T = np.array(job["inputs"][i - 5]["T_map_cam"])
        truth = _SHOTS[15.0 * i, 0.1 * i, 0.0][1][:3, 3] - origin[:3, 3]
        assert np.linalg.norm(T[:3, 3] - truth) < 0.03, name

    robot.shoot("q", 20.0, 0.2, 0.1)
    got = robot.post("locate", ["q", "f6"], "Locate")["frames"]
    assert [f["status"] for f in got] == ["located"] * 2

    summary = robot.get("/api/maps/m", "MapSummary")
    assert summary["frames"] == 7 and abs(summary["floor_z_m"] + 0.5) < 0.02
    lo, hi = summary["bounds_m"]["min"], summary["bounds_m"]["max"]
    assert 5.0 < hi[0] - lo[0] < 6.3 and 4.0 < hi[1] - lo[1] < 5.3
    robot.get("/api/maps/m/grid", "Grid")
    robot.get("/api/maps/m/objects", "Objects")


def test_what_ties_to_nothing_or_cannot_be_used(robot: Robot) -> None:
    names = robot.turn(3)
    robot.images["wall"] = plain(640, 480)
    robot.images["broken"] = b"not an image"
    robot.shoot("near", 200.0)
    sha = hashlib.sha256(robot.images["near"]).hexdigest()
    robot.backend.turned[sha] = 5.0  # nothing holds together with it
    robot.shoot("lost", 220.0)
    robot.backend.turned[hashlib.sha256(robot.images["lost"]).hexdigest()] = 9.0
    robot.backend.mono_depth[sha] = robot.backend.mono_depth[sha] * 0.05
    sent = [*names, "wall", "broken", "near", "lost"]
    job = robot.update(sent, cameras={"cam": CAM}, accept_if={"max_rejected_share": 0.6})
    assert [i["reason"] for i in job["inputs"]] \
        == [None] * 3 + ["plain", "unusable_image", "too_close", "no_overlap"]
    assert job["inputs"][5]["scene_distance_m"] < job["inputs"][5]["min_distance_m"] == 0.3
    # the gate: nothing is committed, the poses are those it would have made
    before = robot.get("/api/maps/m", "MapSummary")["updated_at"]
    job = robot.update([*robot.turn(1, 3), "lost"], accept_if={"max_rejected_share": 0.2})
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == ["max_rejected_share"]
    assert job["inputs"][0]["T_map_cam"] is not None and job["updated_at"] is None
    job = robot.update(["lost"])
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == ["hard_limit"]
    assert job["scale_sigma_rel"] == 0.65  # the map's
    assert robot.get("/api/maps/m", "MapSummary")["updated_at"] == before


def test_an_image_sent_again_is_a_duplicate_under_its_masks(robot: Robot) -> None:
    """Masks of the frame and of the camera, which the map keeps on its depth's grid: with one
    only on the stored image too."""
    names = robot.turn(3)
    camera, frame = np.zeros((480, 640), bool), np.zeros((480, 640), bool)
    camera[380:], frame[:, 500:] = True, True
    rows = [{"name": n, "image": n, "camera_id": "cam"} for n in names]
    rows[1]["ignore_mask"] = "frame"
    job = robot.update(names, files={"camera": png(camera), "frame": png(frame)}, frames=rows,
                       cameras={"cam": {**CAM, "ignore_mask": "camera"}})
    assert job["state"] == "committed"
    for n, off in zip(names, (camera, frame, camera), strict=True):  # what moved is ignored
        rgb = cv2.imdecode(np.frombuffer(robot.images[n], np.uint8), cv2.IMREAD_COLOR)
        assert rgb is not None
        rgb[off] = 255 - rgb[off]
        ok, buf = cv2.imencode(".png", rgb)
        T = robot.backend.truth[hashlib.sha256(robot.images[n]).hexdigest()]
        robot.images[n] = robot.backend.add(buf.tobytes(), T)
        assert ok
    got = robot.post("updates?dry_run=1", names, "DryRun",
                     frames=[{"name": f"again-{n}", "image": n, "camera_id": "cam"}
                             for n in names])
    assert [(i["predicted_reason"], i["duplicate_of"]) for i in got["frames"]] \
        == [("duplicate", n) for n in names]


def test_what_is_ignored_near_a_plain_image_does_not_make_it_too_close(robot: Robot) -> None:
    image = plain(640, 480)
    depth, arm = np.full((120, 160), 2.0), np.zeros((480, 640), bool)
    depth[40:], arm[160:] = 0.1, True
    robot.images["wall"] = image  # which the model ties to nothing
    robot.backend.mono_depth[hashlib.sha256(image).hexdigest()] = depth
    names = [*robot.turn(2), "wall"]
    rows = [{"name": n, "image": n, "camera_id": "cam"} for n in names]
    for mask, reason in (({"ignore_mask": "arm"}, "plain"), ({}, "too_close")):
        got = robot.post("updates?dry_run=1", names, "DryRun", files={"arm": png(arm)} if mask else None,
                         frames=[*rows[:2], {**rows[2], **mask}], cameras={"cam": CAM})
        assert statuses(got["frames"], "predicted_status", "predicted_reason")[2] \
            == ("rejected", reason)
        assert [f["plain"] for f in got["frames"]] == [False, False, reason == "plain"]
        assert [f["too_close"] for f in got["frames"]] == [False, False, reason == "too_close"]
        assert ["min_distance_m" in f or "scene_distance_m" in f for f in got["frames"]] \
            == [False, False, reason == "too_close"]


@pytest.mark.parametrize("path", ["updates", "updates?dry_run=1", "locate"])
def test_a_height_is_an_unknown_field(robot: Robot, path: str) -> None:
    names = robot.turn(1)
    robot.update(names, cameras={"cam": CAM})
    sent: dict[str, Any] = {
        "height_above_floor_m": {"cameras": {"new": {**CAM, "height_above_floor_m": 0.5}}},
        "height_sigma_m": {"frames": [{"name": "a", "image": "f0", "camera_id": "cam",
                                       "height_sigma_m": 0.01}]}}
    if path != "locate":  # which has no ``accept_if``
        sent["scale_from_heights"] = {"accept_if": {"scale_from_heights": True}}
    for field, req in sent.items():
        doc = robot.post(path, names, "ErrorBody", 400, **req)
        assert doc["error"]["code"] == "invalid_request" and field in doc["error"]["message"]


def test_a_job_that_places_nothing_on_a_new_map_has_no_scale(robot: Robot) -> None:
    """api.md §4 ``scale_sigma_rel``: null while no input has a pose."""
    robot.images["wall"] = plain(640, 480)
    job = robot.update(["wall"], cameras={"cam": CAM})
    assert job["quality"]["failed_checks"] == ["hard_limit"]
    assert job["scale_sigma_rel"] is None


def test_a_cancel_ends_a_job_while_the_model_works(robot: Robot, monkeypatch: pytest.MonkeyPatch
                                                   ) -> None:
    asked = threading.Event()

    def views(images: list[Path], out_dir: Path, stop: Any) -> list[Any]:
        asked.set()
        while not stop():
            time.sleep(0.01)
        raise ApiError("internal", "cancelled (test)")

    monkeypatch.setattr(robot.backend, "views", views)
    job = robot.post("updates", robot.turn(2), "Job", 202, cameras={"cam": CAM})
    assert asked.wait(20)
    robot.http.delete(f"/api/jobs/{job['job_id']}")
    job = robot.ended(job)
    assert job["state"] == "cancelled" and job["inputs"] is None and job["quality"] is None
    assert job["scale_sigma_rel"] is None
    assert robot.http.get("/api/maps/m").status_code == 404


def test_a_cancel_ends_a_job_while_its_images_are_matched(robot: Robot,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    robot.update(robot.turn(3), cameras={"cam": CAM})
    monkeypatch.setattr(register, "MATCH_THREADS", 1)
    asked, go, real = threading.Event(), threading.Event(), register.verified
    pairs = []

    def verified(*a: Any) -> int:
        pairs.append(a)
        asked.set()
        assert go.wait(20)
        return real(*a)

    monkeypatch.setattr(register, "verified", verified)
    job = robot.post("updates", robot.turn(2, 3), "Job", 202)
    assert asked.wait(20)
    robot.http.delete(f"/api/jobs/{job['job_id']}")
    go.set()
    assert robot.ended(job)["state"] == "cancelled"
    assert len(pairs) == 1  # of six
    assert robot.get("/api/maps/m", "MapSummary")["frames"] == 3


def test_a_cancel_while_the_answer_is_judged_says_nothing_of_the_images(
        robot: Robot, monkeypatch: pytest.MonkeyPatch) -> None:
    asked, go, real = threading.Event(), threading.Event(), register._doubt

    def doubt(*a: Any) -> None:
        asked.set()
        assert go.wait(20)
        real(*a)

    monkeypatch.setattr(register, "_doubt", doubt)
    job = robot.post("updates", robot.turn(3), "Job", 202, cameras={"cam": CAM})
    assert asked.wait(20)
    robot.http.delete(f"/api/jobs/{job['job_id']}")
    go.set()
    job = robot.ended(job)
    assert job["state"] == "cancelled" and job["inputs"] is None and job["quality"] is None


def test_cameras_that_the_model_puts_wrongly_come_to_where_they_were(robot: Robot) -> None:
    """map.md §1, one scale, and §2: with the robot's arm in every picture, which the mask ignores,
    in a first update, the next one and a locate; surer than the model is by itself."""
    arm = np.zeros((480, 640), bool)
    arm[330:, 180:460] = True
    names, truth = [f"f{i}" for i in range(6)], {}
    for i, n in enumerate(names):
        robot.shoot(n, 6.0 * i, 0.15 * i, 0.1 * (i % 2))
        image, T, z = _SHOTS[6.0 * i, 0.15 * i, 0.1 * (i % 2)]
        rgb = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        assert rgb is not None
        rgb[arm] = np.random.default_rng(1).integers(0, 255, (int(arm.sum()), 3), np.uint8)
        truth[n], far = T[:3, 3], T.copy()
        far[:3, 3] = truth["f0"] + (1.1 + 0.1 * (i % 2)) * (T[:3, 3] - truth["f0"])
        robot.images[n] = robot.backend.add(cv2.imencode(".png", rgb)[1].tobytes(), far)
        robot.backend.mono_depth[hashlib.sha256(robot.images[n]).hexdigest()] = z
    cam = {"cam": {**CAM, "ignore_mask": "arm"}}
    rows = robot.update(names[:4], cameras=cam, files={"arm": png(arm)})["inputs"]
    later = robot.update(names[4:5])["inputs"]
    found = robot.post("locate", names[5:], "Locate")["frames"]
    got = np.array([row["T_map_cam"] for row in [*rows, *later, *found]])[:, :3, 3]
    want = np.array([truth[n] - truth["f0"] for n in names])
    size = np.linalg.norm(got[5]) / np.linalg.norm(want[5])
    assert np.linalg.norm(got - size * want, axis=1).max() < 0.01
    for row in [*rows, *later, *found]:
        assert row["sigma_pos_m"] < 0.02 and row["sigma_rot_deg"] < 0.5
    assert robot.get("/api/maps/m", "MapSummary")["frames"] == 5


def test_a_cancel_ends_a_job_while_its_cameras_are_adjusted(robot: Robot,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    robot.update(robot.turn(3), cameras={"cam": CAM})
    monkeypatch.setattr(adjust, "THREADS", 1)
    asked, go, real = threading.Event(), threading.Event(), adjust._flow
    pairs = []

    def flow(*a: Any) -> Any:
        pairs.append(a)
        asked.set()
        assert go.wait(20)
        return real(*a)

    monkeypatch.setattr(adjust, "_flow", flow)
    job = robot.post("updates", robot.turn(2, 3), "Job", 202)
    assert asked.wait(20)
    robot.http.delete(f"/api/jobs/{job['job_id']}")
    go.set()
    job = robot.ended(job)
    assert job["state"] == "cancelled" and job["inputs"] is None and len(pairs) == 1
    assert robot.get("/api/maps/m", "MapSummary")["frames"] == 3


def test_an_image_that_shares_nothing_has_no_place_though_the_model_gives_one(robot: Robot
                                                                              ) -> None:
    """map.md §1: in an update, its dry run and a locate, by itself or beside a good one."""
    robot.update(robot.turn(5), cameras={"cam": CAM})
    robot.shoot("n", 200.0, 0.02)
    image, _, depth = _SHOTS[200.0, 0.02, 0.0]
    robot.images["n"] = robot.backend.add(image, base_pose(110.0, 0.8, 0.5, height=0.5))
    robot.backend.mono_depth[hashlib.sha256(image).hexdigest()] = depth
    good = robot.turn(1, 5)
    for sent in (["n"], ["n", *good]):
        want = [("rejected", "no_overlap")] + [("registered", None)] * (len(sent) - 1)
        dry = robot.post("updates?dry_run=1", sent, "DryRun")["frames"]
        assert statuses(dry, "predicted_status", "predicted_reason") == want
        assert statuses(robot.post("locate", sent, "Locate")["frames"])[0] == want[0]
    assert statuses(robot.update(["n", *good])["inputs"]) == want


def test_a_cancel_ends_a_job_while_it_fuses(robot: Robot, monkeypatch: pytest.MonkeyPatch
                                            ) -> None:
    """api.md §4: within a second, with what the registration found."""
    fusing, go = threading.Event(), threading.Event()

    def fuse_objects(*a: Any, **k: Any) -> None:
        fusing.set()
        assert go.wait(20)

    monkeypatch.setattr(update, "fuse_objects", fuse_objects)
    job = robot.post("updates", robot.turn(3), "Job", 202, cameras={"cam": CAM})
    assert fusing.wait(20)
    robot.http.delete(f"/api/jobs/{job['job_id']}")
    t = time.monotonic()
    job = robot.ended(job)
    assert time.monotonic() - t < 1.0 and job["state"] == "cancelled"
    go.set()
    assert job["quality"]["rejected_share"] == 0.0 and len(job["inputs"]) == 3
    assert job["scale_sigma_rel"] == 0.65
    assert robot.http.get("/api/maps/m").status_code == 404


def test_a_job_shows_its_end_once_it_is_complete(robot: Robot, monkeypatch: pytest.MonkeyPatch
                                                 ) -> None:
    seen = []
    commit = robot.store.commit

    def committed(*a: Any, **k: Any) -> Any:
        out = commit(*a, **k)
        [job] = robot.get("/api/jobs", "Jobs")["jobs"]
        seen.append(job["state"])
        return out

    monkeypatch.setattr(robot.store, "commit", committed)
    assert robot.update(robot.turn(3), cameras={"cam": CAM})["state"] == "committed"
    assert seen == ["registering"]


def test_an_image_with_few_features_is_placed_by_what_it_matches(
        robot: Robot, monkeypatch: pytest.MonkeyPatch) -> None:
    robot.update(robot.turn(3), cameras={"cam": CAM})
    monkeypatch.setattr(register, "FEW_FEATURES", 10 ** 6)
    locate = robot.post("locate", robot.turn(1, 3), "Locate")["frames"][0]
    assert locate["status"] == "located" and locate["reason"] is None
    assert statuses(robot.update(robot.turn(1, 3))["inputs"]) == [("registered", None)]
    monkeypatch.setattr(register, "verified", lambda *a: 0)
    locate = robot.post("locate", robot.turn(1, 4), "Locate")["frames"][0]
    assert locate["status"] == "rejected" and locate["reason"] == "few_features"
    assert statuses(robot.update(robot.turn(1, 4))["inputs"]) == [("rejected", "few_features")]
    # one with too few features to match is not asked about
    monkeypatch.setattr(register, "MIN_MATCHES", 10 ** 6)
    monkeypatch.setattr(robot.backend, "views", None)
    locate = robot.post("locate", robot.turn(1, 5), "Locate")["frames"][0]
    assert locate["status"] == "rejected" and locate["reason"] == "few_features"
    assert statuses(robot.update(robot.turn(1, 5))["inputs"]) == [("rejected", "few_features")]


def test_locate_adds_its_frames(robot: Robot) -> None:
    robot.update(robot.turn(3), cameras={"cam": CAM})
    got = robot.post("locate", robot.turn(1, 3), "Locate", update_map=True)
    assert got["frames"][0]["status"] == "located"
    assert robot.ended(got["job"])["state"] == "committed"
    robot.backend.ready = False
    robot.post("locate", ["f3"], "ErrorBody", 503)


def test_a_job_names_a_camera_whose_focal_length_looks_wrong(robot: Robot) -> None:
    """The images find a lens 5 % longer, then 20 %: only the second is worth a warning, and it
    changes nothing else (api.md §4)."""
    names = robot.turn(8)  # the second call holds four images of the map too
    robot.backend.focal *= 1.05
    assert robot.update(names[:4], cameras={"cam": CAM}).get("focal_warnings", []) == []
    robot.backend.focal *= 1.2 / 1.05
    job = robot.update(names[4:])
    [w] = job["focal_warnings"]
    assert (w["camera_id"], w["stated_fx_px"]) == ("cam", 270.0) and w["views"] >= 8
    assert w["estimated_fx_px"] == pytest.approx(324.0, rel=0.01)
    assert {i["status"] for i in job["inputs"]} == {"registered"}


def test_a_misspelt_parameter_is_refused(robot: Robot) -> None:
    doc = robot.post("updates?dryrun=1", robot.turn(1), "ErrorBody", 400)
    assert doc["error"]["details"]["field"] == "dryrun"


def test_a_camera_id_is_no_path(robot: Robot) -> None:
    ok, buf = cv2.imencode(".png", np.zeros((480, 640), np.uint8))
    assert ok
    robot.images["mask"] = buf.tobytes()
    data, kind = multipart(
        {"frames": [{"name": n, "image": n, "camera_id": "../../cam"} for n in robot.turn(3)],
         "cameras": {"../../cam": {**CAM, "ignore_mask": "mask"}}}, robot.images)
    r = robot.http.post("/api/maps/m/updates", content=data, headers={"content-type": kind})
    assert r.status_code == 202 and robot.ended(r.json())["state"] == "committed"
    assert state(robot.store).mask("../../cam") == robot.images["mask"]
    assert [p.parent.name for p in robot.store.root.rglob("*.png")
            if "masks" in p.parts] == ["masks"]
