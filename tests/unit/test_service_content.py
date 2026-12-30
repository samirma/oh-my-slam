"""What the images of an update bring to a map, through the HTTP API on rendered images: ignored
pixels, sent heights, labels, the job's report and its lines in the service log (map.md §2-§5,
api.md §4, §6)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.core.log import ContextFilter, log_context
from oh_my_slam.mapping import map_objects, navgrid
from oh_my_slam.mapping.fused_map import FusedMap
from oh_my_slam.segmentation.detect import default_vocabulary
from oh_my_slam.service.app import CAPABILITIES
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Job, job_summary
from oh_my_slam.service.nav import observers
from tests.fakes.service import listed_objects, multipart, plain, state
from tests.unit.test_service_update import CAM, Robot, robot, statuses

__all__ = ["robot"]  # the fixture

FEET_ROW = 380  # the rows below it show the robot's own feet, 0.32 m away


def png(a: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", a)
    assert ok
    return bytes(buf.tobytes())


def send(r: Robot, frames: list[dict[str, Any]], path: str = "updates", status: int = 202,
         extra: tuple[str, ...] = (), **req: Any) -> Any:
    """A request whose frames are given whole, with the files they and ``extra`` name."""
    names = {f["image"] for f in frames} | set(extra)
    data, kind = multipart({"frames": frames, **req}, {n: r.images[n] for n in names})
    got = r.http.post(f"/api/maps/m/{path}", content=data, headers={"content-type": kind})
    assert got.status_code == status, got.text
    return got.json()


def frame(name: str, **more: Any) -> dict[str, Any]:
    return {"name": name, "image": name, "camera_id": "cam", **more}


def layer(grid: dict[str, Any], name: str) -> np.ndarray:
    raw = base64.b64decode(grid["layers"][name]["data"])
    return np.frombuffer(raw, np.uint8).reshape(grid["shape"])


def cell(grid: dict[str, Any], T: Any) -> tuple[int, int]:
    x, y = np.asarray(T)[:2, 3]
    return (int((y - grid["origin_m"][1]) / grid["cell_m"]),
            int((x - grid["origin_m"][0]) / grid["cell_m"]))


def near_points(r: Robot) -> int:
    """The points of the map within 0.5 m of the first camera."""
    T = np.asarray(state(r.store).record["frames"][0]["T_map_cam"])
    xyz = FusedMap.load(state(r.store).mapper).cloud.points()
    return int((np.linalg.norm(xyz - T[:3, 3], axis=1) < 0.5).sum())


@pytest.mark.parametrize("masked", [False, True])
def test_a_camera_that_sees_its_own_robot_leaves_no_trace_of_it(robot: Robot, masked: bool
                                                                ) -> None:
    """map.md §2 "Ignored pixels": the robot's feet in a camera's ignore mask give no point, no
    feature and no occupied cell; without the mask they do. The models see the image as sent."""
    names = robot.turn(3)
    for n in names:
        sha = hashlib.sha256(robot.images[n]).hexdigest()
        z = robot.backend.mono_depth[sha].copy()
        z[FEET_ROW // 4:, 50:110] = 0.32
        robot.backend.mono_depth[sha] = z
    mask = np.zeros((480, 640), np.uint8)
    mask[FEET_ROW:] = 255
    robot.images["mask"] = png(mask)
    cam = {**CAM, "ignore_mask": "mask"} if masked else CAM
    job = robot.ended(send(robot, [frame(n) for n in names], cameras={"cam": cam},
                           extra=("mask",) if masked else ()))
    assert job["state"] == "committed"
    assert (near_points(robot) == 0) is masked
    fm = FusedMap.load(state(robot.store).mapper)
    rows = np.concatenate([fm.feats_of(k).at[:, 1] for k in fm.keyframes])
    assert (rows.max() < FEET_ROW) == masked
    grid = robot.get("/api/maps/m/grid", "Grid")
    r, c = cell(grid, fm.keyframes[0].T)
    around = layer(grid, "state")[r - 10:r + 11, c - 10:c + 11]  # 0.5 m
    assert (around == 2).any() != masked
    if masked:
        assert all(i is not None and i[FEET_ROW:].all() for i in robot.backend.infer_ignores)
        assert set(robot.backend.received) <= {robot.images[n] for n in names}


def test_a_frame_s_own_mask_joins_its_camera_s(robot: Robot) -> None:
    names = robot.turn(3)
    top, low = np.zeros((480, 640), np.uint8), np.zeros((480, 640), np.uint8)
    top[:60], low[FEET_ROW:] = 255, 255
    robot.images |= {"top": png(top), "low": png(low)}
    frames = [frame(names[0], ignore_mask="low"), *(frame(n) for n in names[1:])]
    job = robot.ended(send(robot, frames, cameras={"cam": {**CAM, "ignore_mask": "top"}},
                           extra=("top", "low")))
    assert job["state"] == "committed"
    fm = FusedMap.load(state(robot.store).mapper)
    seen = {k.name: fm.depth_of(k) > 0 for k in fm.keyframes}
    assert not any(d[:15].any() for d in seen.values())
    assert not seen["f0"][95:].any() and seen["f1"][95:].any()


def test_a_wrong_height_withholds_the_content_and_not_the_stand(
        robot: Robot, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2 "Content withheld", §6 "Free by rule": an image whose floor is not where its
    height says gives no point, object or floor seen, but its camera stood where it stands."""
    seen: list[str] = []
    real = map_objects.observe
    monkeypatch.setattr(map_objects, "observe",
                        lambda view, *a: (seen.append(view.kid), real(view, *a))[1])
    robot.update(robot.turn(3), cameras={"cam": CAM})
    robot.shoot("far", 0.0, -1.2)
    job = robot.ended(send(robot, [frame("far", height_above_floor_m=1.0, height_sigma_m=0.01)]))
    row = job["inputs"][0]
    assert (row["status"], row["detail"]) == ("registered", "floor_not_judged")
    rec = {f["name"]: f for f in state(robot.store).record["frames"]}
    assert not rec["far"]["contributes"] and rec["f0"]["contributes"]
    assert len(observers(list(rec.values()))) == 3  # nor does it count for a passage's sigmas
    assert seen == [rec[n]["internal"] for n in ("f0", "f1", "f2")]
    grid = robot.get("/api/maps/m/grid", "Grid")
    at = cell(grid, row["T_map_cam"])
    assert layer(grid, "state")[at] == 1 and layer(grid, "floor_observed")[at] == 2


def test_only_cameras_that_give_evidence_keep_their_place(robot: Robot,
                                                          monkeypatch: pytest.MonkeyPatch
                                                          ) -> None:
    """map.md §3: the place where a contributing camera stood outweighs a later surface; that of a
    withheld image does not count."""
    seen: list[int] = []
    real = navgrid.stood_places
    monkeypatch.setattr(navgrid, "stood_places",
                        lambda stands, z: (seen.append(len(stands)), real(stands, z))[1])
    robot.update(robot.turn(3), cameras={"cam": CAM})
    robot.shoot("far", 0.0, -1.2)
    robot.ended(send(robot, [frame("far", height_above_floor_m=1.0, height_sigma_m=0.01)]))
    assert seen == [3, 3] and len(state(robot.store).record["frames"]) == 4


def test_a_locate_is_no_surer_than_its_height(robot: Robot) -> None:
    """api.md §6: a place off the expected camera height has at least that sigma, whether the
    height's own sigma excuses it or not, and ``height_consistent`` says which."""
    robot.update(robot.turn(4), cameras={"cam": CAM})
    robot.shoot("q", 20.0, 0.2, 0.1)

    def at(height: float, sigma: float | None = None) -> dict[str, Any]:
        more = {} if sigma is None else {"height_sigma_m": sigma}
        got = send(robot, [frame("q", height_above_floor_m=height, **more)], "locate", 200)
        out: dict[str, Any] = got["frames"][0]
        assert out["status"] == "located"
        return out

    good, loose, off = at(0.5), at(0.8, 0.2), at(1.5)
    assert good["height_consistent"] and loose["height_consistent"]
    assert off["height_consistent"] is False
    assert good["sigma_pos_m"] < 0.1
    assert loose["sigma_pos_m"] == pytest.approx(0.3, abs=0.03)
    assert off["sigma_pos_m"] == pytest.approx(1.0, abs=0.03)
    # a request's camera brings its sigma as it brings its height
    cam = {**CAM, "height_above_floor_m": 0.8, "height_sigma_m": 0.2}
    got = send(robot, [frame("q", camera_id="new")], "locate", 200, cameras={"new": cam})
    assert got["frames"][0]["height_consistent"] is True


def test_a_locate_without_the_inference_server_is_refused(robot: Robot) -> None:
    """api.md §9: ``inference_unavailable``, since the model places the image."""
    robot.update(robot.turn(3), cameras={"cam": CAM})
    robot.backend.ready = False
    doc = robot.post("locate", ["f1"], "ErrorBody", 503)
    assert doc["error"]["code"] == "inference_unavailable" and doc["error"]["retryable"]


def test_a_rejected_job_reports_the_poses_it_would_commit(robot: Robot) -> None:
    """api.md §4: on a job ``accept_if`` rejects, the frames keep their statuses, and their poses
    and sigmas are those the job would have committed; a rejected frame has none."""
    robot.update(robot.turn(3), cameras={"cam": CAM})
    robot.images["wall"] = plain(640, 480)
    sent = [*robot.turn(2, 3), "wall"]
    gated = robot.update(sent, accept_if={"max_rejected_share": 0.1})
    done = robot.update(sent)
    assert (gated["state"], done["state"]) == ("rejected", "committed")
    assert gated["inputs"] == done["inputs"]
    assert statuses(done["inputs"]) == [("registered", None)] * 2 + [("rejected", "plain")]
    assert done["inputs"][2]["T_map_cam"] is None and done["inputs"][2]["sigma_pos_m"] is None
    rec = {f["name"]: f for f in state(robot.store).record["frames"]}
    assert np.allclose(rec["f3"]["T_map_cam"], done["inputs"][0]["T_map_cam"], atol=1e-5)


def test_each_input_names_the_camera_the_request_gave_it(robot: Robot) -> None:
    """api.md §4 ``camera_id``: whatever the image's status and the job's state."""
    robot.images["wall"] = plain(640, 480)
    robot.images["broken"] = b"not an image"
    names = robot.turn(3)
    frames = [frame(names[0]), frame(names[1], camera_id="arm"), frame(names[2]),
              frame("wall", camera_id="arm"), frame("broken")]
    for accept, end in (({"max_rejected_share": 0.1}, "rejected"), ({}, "committed")):
        job = robot.ended(send(robot, frames, cameras={"cam": CAM, "arm": CAM}, accept_if=accept))
        assert job["state"] == end
        assert [i["camera_id"] for i in job["inputs"]] == ["cam", "arm", "cam", "arm", "cam"]
    assert set(robot.get("/api/maps/m", "MapSummary")["cameras"]) == {"cam", "arm"}


def test_a_lone_image_too_near_the_scene_makes_no_map(robot: Robot) -> None:
    robot.shoot("near", 0.0)
    sha = hashlib.sha256(robot.images["near"]).hexdigest()
    robot.backend.mono_depth[sha] = np.full((120, 160), 0.15)
    job = robot.update(["near"], cameras={"cam": CAM})
    assert job["state"] == "rejected" and job["quality"]["failed_checks"] == ["hard_limit"]
    assert statuses(job["inputs"]) == [("rejected", "too_close")]
    assert robot.http.get("/api/maps/m").status_code == 404


@pytest.mark.parametrize("fault", ["views", "single", "detect"])
def test_a_model_that_fails_fails_the_job_and_commits_nothing(robot: Robot, fault: str) -> None:
    down = ApiError("inference_unavailable", "down (test)")
    if fault == "views":
        robot.backend.views_error = down
    robot.backend.infer_error, robot.backend.detect_error = fault == "single", fault == "detect"
    job = robot.update(robot.turn(3), cameras={"cam": CAM})
    assert job["state"] == "failed" and job["error"]["code"] == "inference_unavailable"
    assert robot.http.get("/api/maps/m").status_code == 404
    assert not list(robot.store.work.iterdir())  # its working folder is gone


def test_a_dry_run_refuses_a_part_no_field_names(robot: Robot) -> None:
    """api.md §1: a dry run as an update, a spare part refused on its name."""
    names = robot.turn(1)
    robot.images["spare"] = b"x"
    doc = send(robot, [frame(names[0])], "updates?dry_run=1", 400, ("spare",),
               cameras={"cam": CAM})
    assert doc["error"]["details"] == {"field": "spare"}


def test_a_cancel_stops_the_fusion_between_two_images(robot: Robot,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §3 "Cancel": the rest of the fusion is skipped, and nothing is committed."""
    added: list[str] = []
    real = FusedMap.add

    def add(self: FusedMap, k: Any) -> None:
        added.append(k.name)
        real(self, k)
        if len(added) == 2:
            (job,) = [j["job_id"] for j in robot.http.get("/api/jobs").json()["jobs"]]
            assert robot.http.delete(f"/api/jobs/{job}").status_code == 200

    monkeypatch.setattr(FusedMap, "add", add)
    job = robot.update(robot.turn(4), cameras={"cam": CAM})
    assert job["state"] == "cancelled" and added == ["f0", "f1"]
    assert robot.http.get("/api/maps/m").status_code == 404


# -- labels --------------------------------------------------------------------------------------


def test_labels_are_validated_as_the_field_labels(robot: Robot) -> None:
    names = robot.turn(1)
    for bad in ([""], ["   "], ["x" * 65], ["ok"] * 65, [3]):
        doc = send(robot, [frame(names[0])], status=400, cameras={"cam": CAM}, labels=bad)
        assert doc["error"]["code"] == "invalid_request"
        assert doc["error"]["details"]["field"] == "labels", bad


def test_the_label_vocabulary_is_the_union_of_the_updates(robot: Robot,
                                                          monkeypatch: pytest.MonkeyPatch
                                                          ) -> None:
    """map.md §5: each update's labels join the map's vocabulary (case-insensitive, trimmed, never
    the defaults); the detector is asked for them, a dry run answers the defaults and them; the
    objects of a map that has some carry ``label_scores``."""
    listed_objects(monkeypatch, robot.backend)
    robot.backend.objects = [{"id": 1, "label": "mug", "center": [1.0, 0.0, 0.1],
                              "size": [0.1, 0.1, 0.1]}]
    assert robot.update(robot.turn(3), cameras={"cam": CAM},
                        labels=[" Red Mug ", "chair"])["state"] == "committed"
    assert robot.backend.prompted[-1] == ["Red Mug", "chair"]
    assert robot.get("/api/maps/m", "MapSummary")["labels"] == ["Red Mug", "chair"]
    new = robot.turn(1, 3)
    dry = robot.post("updates?dry_run=1", new, "DryRun", labels=["red mug", "Lamp Shade"])
    assert dry["labels"] == [*default_vocabulary(), "Red Mug", "Lamp Shade"]
    robot.update(new, labels=["red mug", "Lamp Shade"])
    assert robot.get("/api/maps/m", "MapSummary")["labels"] == ["Red Mug", "chair", "Lamp Shade"]
    (o,) = robot.get("/api/maps/m/objects", "Objects")["objects"]
    assert o["label"] == "mug" and o["label_scores"] == []  # no detection voted for it


# -- the service log -----------------------------------------------------------------------------


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.addFilter(ContextFilter())
        self.setFormatter(logging.Formatter("%(name)s%(context)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


@pytest.fixture
def lines() -> Iterator[list[str]]:
    h, root = Lines(), logging.getLogger("oh_my_slam")
    root.addHandler(h)
    yield h.lines
    root.removeHandler(h)


def test_log_context_tags_lines(lines: list[str]) -> None:
    log = logging.getLogger("oh_my_slam.x")
    log.info("outside")
    with log_context("job j1"):
        log.info("inside")
    assert lines == ["oh_my_slam.x: outside", "oh_my_slam.x [job j1]: inside"]


def test_the_service_log_holds_job_and_locate_summaries(robot: Robot, lines: list[str]) -> None:
    """README "Service log": a job's lines carry its id, and it ends with one summary line; each
    locate answer has one line."""
    job = robot.update(robot.turn(3), cameras={"cam": CAM})
    tag = f"[job {job['job_id']}]"
    (summary,) = [ln for ln in lines if "job summary" in ln]
    doc = json.loads(summary.split("job summary ", 1)[1])
    assert tag in summary and doc["job_id"] == job["job_id"]
    assert [r["sigma_pos_m"] for r in doc["inputs"]] == [i["sigma_pos_m"] for i in job["inputs"]]
    assert any(tag in ln and "summary" not in ln for ln in lines)
    robot.shoot("q", 20.0, 0.2, 0.1)
    got = robot.post("locate", ["q"], "Locate")["frames"][0]
    (line,) = [ln for ln in lines if "locate summary" in ln]
    said = json.loads(line.split("locate summary ", 1)[1])
    assert "[locate m]" in line and said["name"] == "q"
    assert said["sigma_pos_m"] == got["sigma_pos_m"]
    assert job_summary(Job("x", "m", 0.0)) is None  # an ended job without inputs: no line


def test_health_lists_the_capabilities(robot: Robot) -> None:
    assert CAPABILITIES == ["O1", "O2", "O3-jobs", "O4", "O5", "O6", "O7", "O8", "O9", "O10",
                            "O11", "O12"]
    assert robot.get("/api/health", "Health")["capabilities"] == CAPABILITIES
