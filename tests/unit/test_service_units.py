"""``oh_my_slam.service`` module by module: the schema copy, similarity fits, cameras, image
checks, the store, jobs and the update job's scale sources."""

from __future__ import annotations

import asyncio
import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from oh_my_slam.core.images import filled
from oh_my_slam.mapping import anchor, checks
from oh_my_slam.mapping.anchor import Anchor, Sim3
from oh_my_slam.service import schema
from oh_my_slam.service.cameras import (
    Camera,
    decode_png16,
    mapper_depth,
    same_camera,
)
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import JOB_KEEP_S, Job, Jobs
from oh_my_slam.service.store import Store
from tests.fakes.service import CAMERA, commit, pose, state, textured

REPO = Path(__file__).resolve().parents[2]


# -- schema and errors ---------------------------------------------------------------------------


def test_the_schema_is_the_spec_s() -> None:
    assert schema.SCHEMA_FILE.read_bytes() == (REPO / "specs" / "api.schema.json").read_bytes()
    assert schema.document()["description"].startswith("Schema version " + schema.SCHEMA_VERSION)


def test_the_schema_version_is_of_the_schema_s_major() -> None:
    import re

    assert re.fullmatch(schema.defs()["SchemaVersion"]["pattern"], schema.SCHEMA_VERSION)
    assert schema.same_major({"schema": schema.SCHEMA_VERSION})
    assert not any(schema.same_major(d) for d in ({"schema": "oms/3.4"}, {"schema": None}, {}))


def test_validation_names_the_deepest_failing_field() -> None:
    with pytest.raises(KeyError):
        schema.problems("Nope", {})
    with pytest.raises(ApiError) as e:  # a field the schema does not know
        schema.validate("FrameInput", {"name": "a", "image": "a", "camera_id": "c",
                                       "prior": {"trust": "metric"}})
    assert e.value.details["field"] == "prior"
    with pytest.raises(ApiError) as e:  # a oneOf: the deepest of its branches
        schema.validate("InputStatus", {"name": "a", "camera_id": "c", "status": "rejected",
                                        "reason": "bad", "inliers": 0, "T_map_cam": None,
                                        "sigma_pos_m": None, "sigma_rot_deg": None,
                                        "detail": None})
    assert e.value.details["field"] == "reason"
    assert schema.field_path([]) == "body" and schema.field_path(["a", 0, "b"]) == "a[0].b"
    schema.validate("Vec2", [1, 2])


def test_errors_carry_their_status_and_retryability() -> None:
    e = ApiError("map_busy", "busy")
    assert (e.status, e.retryable, e.body()["details"]) == (409, True, {})
    with pytest.raises(ValueError):
        ApiError("nope", "x")


# -- similarity fits -----------------------------------------------------------------------------


def _anchors(S: Sim3, poses: list[np.ndarray]) -> list[Anchor]:
    """Each pose with the one ``S`` brings onto it."""
    out = []
    for T in poses:
        src = np.eye(4)
        src[:3, :3] = S.R.T @ T[:3, :3]
        src[:3, 3] = S.R.T @ (T[:3, 3] - S.t) / S.s
        out.append(Anchor(src, T.copy()))
    return out


ROT = anchor.nearest_rotation(np.array([[0.9, -0.4, 0.1], [0.4, 0.9, 0.05], [-0.1, 0.0, 1.0]]))
TRUE = Sim3(2.5, ROT, np.array([1.0, -2.0, 0.5]))
POSES = [pose(a, math.cos(a / 30), math.sin(a / 40), 1.0 + a / 300) for a in range(0, 180, 20)]


def test_sim3_algebra() -> None:
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(TRUE.point(x), 2.5 * ROT @ x + TRUE.t)
    T = TRUE.pose(POSES[1])
    assert np.allclose(T[:3, 3], TRUE.point(POSES[1][:3, 3]))
    assert np.allclose(T[:3, :3], ROT @ POSES[1][:3, :3])
    back = Sim3.from_dict(TRUE.to_dict())
    assert back.s == TRUE.s and np.allclose(back.R, TRUE.R) and np.allclose(back.t, TRUE.t)
    assert anchor.rotation_deg(ROT @ ROT.T) == pytest.approx(0, abs=1e-3)


def test_fit_recovers_a_pose_despite_an_outlier() -> None:
    a = _anchors(TRUE, POSES)
    a[3].dst[:3, 3] += [0.0, 0.0, 1.0]
    S = anchor.fit(a, 2.5)
    assert S.s == 2.5 and np.allclose(S.t, TRUE.t, atol=1e-6)
    assert anchor.rotation_deg(S.R.T @ ROT) < 1e-4
    # cameras that turn in place too, and one alone
    for poses in ([pose(a, 0.0, 0.0, 1.0) for a in (0, 40, 80)], POSES[:1]):
        S = anchor.fit(_anchors(TRUE, poses), 2.5)
        assert np.allclose(S.t, TRUE.t, atol=1e-6) and anchor.rotation_deg(S.R.T @ ROT) < 1e-4


def test_fit_stops_after_its_refinements(monkeypatch: pytest.MonkeyPatch) -> None:
    """However the inliers still change: with no refinement, the best anchor's own hypothesis."""
    monkeypatch.setattr(anchor, "REFINEMENTS", 0)
    S = anchor.fit(_anchors(TRUE, POSES), 2.5)
    assert np.allclose(S.t, TRUE.t, atol=1e-6) and anchor.rotation_deg(S.R.T @ ROT) < 1e-4


def test_fit_refines_again_when_the_inliers_change() -> None:
    """Noise near the threshold: the refined fit's inliers differ from the hypothesis's."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        a = _anchors(TRUE, POSES)
        for x in a:
            x.dst[:3, 3] += rng.normal(0, 1.2 * anchor.SIGMA_POS_M, 3)
        S = anchor.fit(a, 2.5)
        assert np.linalg.norm(S.t - TRUE.t) < 4 * anchor.SIGMA_POS_M


# -- cameras -------------------------------------------------------------------------------------


def test_canonical_cameras_pass_through_and_others_are_rectified() -> None:
    cam = Camera.from_json(CAMERA)
    rgb = np.asarray(Image.open(io.BytesIO(textured(1))))
    assert cam.is_canonical and cam.rectify(rgb) is rgb
    bent = Camera.from_json({**CAMERA, "fy": 310.0, "distortion": {"model": "opencv",
                                                                   "coefficients": [-0.2, 0, 0, 0]}})
    assert not bent.is_canonical and bent.canonical().fx == pytest.approx(math.sqrt(300 * 310))
    out = bent.rectify(rgb)
    assert out.shape == rgb.shape and not np.array_equal(out, rgb)
    mask = np.zeros((240, 320), bool)
    mask[100:140, 100:140] = True
    # only a feature extractor gets the ignored pixels filled (map.md §2 "Ignored pixels")
    assert filled(rgb, None) is rgb and filled(rgb, np.zeros((240, 320), bool)) is rgb
    fill = filled(rgb, mask)
    assert fill.dtype == np.uint8 and fill[:50].tolist() == rgb[:50].tolist()
    assert not np.array_equal(fill[100:140, 100:140], rgb[100:140, 100:140])
    assert filled(rgb, mask[::2, ::2]).shape == rgb.shape  # a mask on any grid of the image
    d = mapper_depth(np.full((240, 320), 1500, np.uint16), cam, mask)
    assert d[0, 0] == pytest.approx(1.5) and d[120, 120] == 0
    assert mapper_depth(np.full((240, 320), 1500, np.uint16), cam, None)[120, 120] == pytest.approx(1.5)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_every_schema_length_of_distortion_rectifies(n: int) -> None:
    """api.schema.json ``Camera``: 4 to 8 OpenCV coefficients, 6 and 7 included (OpenCV itself
    refuses those lengths): each is zero-padded to the rational model's 8."""
    coeffs = [-0.2, 0.05, 0.001, -0.001, 0.01, 0.002, -0.003, 0.004][:n]
    cam = Camera.from_json({**CAMERA, "distortion": {"model": "opencv", "coefficients": coeffs}})
    padded = Camera.from_json({**CAMERA, "distortion": {
        "model": "opencv", "coefficients": coeffs + [0.0] * (8 - n)}})
    rgb = np.asarray(Image.open(io.BytesIO(textured(1))))
    assert np.array_equal(cam.rectify(rgb), padded.rectify(rgb))
    mask = np.full((240, 320), 255, np.uint8)
    assert np.array_equal(cam.unrectify(mask), padded.unrectify(mask))


def test_same_camera_ignores_defaults_and_null_distortion() -> None:
    assert same_camera(CAMERA, {**CAMERA, "depth_scale_m": 0.001, "distortion": None})
    assert same_camera(CAMERA, {**CAMERA, "distortion": {"model": "opencv",
                                                         "coefficients": [0, 0, 0, 0]}})
    d = {**CAMERA, "distortion": {"model": "opencv", "coefficients": [0.1, 0, 0, 0]}}
    assert same_camera(d, dict(d)) and not same_camera(CAMERA, d)


def test_a_16_bit_png_is_required_for_depth() -> None:
    buf = io.BytesIO()
    Image.new("L", (4, 4)).save(buf, format="PNG")
    with pytest.raises(ApiError):
        decode_png16(buf.getvalue(), "d")


# -- image checks --------------------------------------------------------------------------------


def _rgb(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def test_measures_tell_texture_blur_and_features() -> None:
    sharp = _rgb(textured(5, 1600, 1200))  # scaled down to the working size
    m = checks.measure(sharp)
    assert m.features > 200 and m.texture > 0.1 and m.sharpness > checks.BLUR_SHARPNESS
    assert not m.suspicious and checks.reason(m, None) is None
    blur = checks.measure(cv2.GaussianBlur(sharp, (0, 0), 6))
    assert checks.reason(blur, 2.0) == "blur"
    wall = checks.measure(np.full((240, 320, 3), 180, np.uint8))
    assert checks.reason(wall, None) == "plain" and wall.suspicious and wall.sharpness == 0
    assert checks.reason(m, 0.1) == "too_close"
    few = checks.Measures(5, 0.2, 0.3)
    assert checks.reason(few, None) == "few_features"
    # api.md §4, §6: the check asks the registration minimum, one constant for both
    from oh_my_slam.mapping import anchored, relocalize
    assert checks.FEW_FEATURES == anchored.MIN_INLIERS == relocalize.MIN_INLIERS == 15
    assert checks.reason(checks.Measures(14, 0.2, 0.3), None) == "few_features"
    assert checks.reason(checks.Measures(15, 0.2, 0.3), None) is None


def test_ignored_pixels_take_no_part() -> None:
    rgb = _rgb(textured(5))
    flat = rgb.copy()
    flat[:, 160:] = 128
    ignore = np.zeros((240, 320), bool)
    ignore[:, :160] = True  # only the flat half counts
    assert checks.measure(flat, ignore).texture < checks.PLAIN_TEXTURE
    assert checks.measure(flat, np.ones((240, 320), bool)).texture == 0.0


def test_ignored_pixels_below_the_working_size_take_no_part() -> None:
    """map.md §2, Ignored pixels: an image above ``WORK_SIDE`` is measured downscaled, every
    work pixel averaged from several image pixels; one whose area holds an ignored pixel takes
    no part (ignored stripes one pixel wide, every other column, leave none)."""
    rgb = np.repeat(np.repeat(_rgb(textured(5)), 8, axis=0), 8, axis=1)  # 2560 x 1920
    ignore = np.zeros(rgb.shape[:2], bool)
    ignore[:, 1::2] = True
    got = checks.measure(rgb, ignore)
    assert got.features == 0 and got.strong == 0 and got.sharpness == 0.0
    assert checks.measure(rgb).features > 0


def test_ignored_neighbours_give_no_texture() -> None:
    """map.md §2, Ignored pixels: a kept pixel beside the ignored region measures no gradient
    from it, so a flat kept half beside a textured ignored half has no texture at all."""
    rgb = _rgb(textured(5)).copy()
    rgb[:, 160:] = 128
    ignore = np.zeros((240, 320), bool)
    ignore[:, :160] = True
    assert checks.measure(rgb, ignore).texture == 0.0
    big = np.repeat(np.repeat(rgb, 4, axis=0), 4, axis=1)  # scaled to TEXTURE_SIDE first
    assert checks.measure(big, np.repeat(np.repeat(ignore, 4, axis=0), 4, axis=1)).texture == 0.0


def test_ignored_pixels_take_no_part_in_the_blur_check() -> None:
    """map.md §2, Ignored pixels: the sharpness reads the kept pixels only, so blurring (or
    sharpening) the ignored half changes nothing and cannot decide ``blur``."""
    import cv2
    rgb = _rgb(textured(5))
    ignore = np.zeros((240, 320), bool)
    ignore[:, :160] = True
    blurred = rgb.copy()
    blurred[:, :160] = cv2.GaussianBlur(rgb, (0, 0), 4.0)[:, :160]
    a, b = checks.measure(rgb, ignore).sharpness, checks.measure(blurred, ignore).sharpness
    assert a == pytest.approx(b, rel=1e-6)
    # the other way: a blurred kept half stays blurred whatever the ignored half holds
    soft = cv2.GaussianBlur(rgb, (0, 0), 4.0)
    sharp_ignored = soft.copy()
    sharp_ignored[:, :160] = rgb[:, :160]
    assert checks.measure(sharp_ignored, ignore).sharpness == pytest.approx(
        checks.measure(soft, ignore).sharpness, rel=1e-6)
    assert checks.measure(rgb, np.ones((240, 320), bool)).sharpness == 0.0


def test_median_depth_of_valid_pixels() -> None:
    assert checks.median_depth(np.array([0.0, np.nan, 1.0, 3.0], np.float32)) == 2.0
    assert checks.median_depth(np.zeros(3, np.float32)) is None


# -- store ---------------------------------------------------------------------------------------


def test_store_clones_and_clears(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from oh_my_slam.service import store as st

    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "a" / "f.txt").write_text("x")
    st.clone_tree(src, tmp_path / "c1")
    assert (tmp_path / "c1" / "a" / "f.txt").read_text() == "x"
    real = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: real(["false"]))
    st.clone_tree(src, tmp_path / "c2")
    assert (tmp_path / "c2" / "a" / "f.txt").read_text() == "x"
    s = Store(tmp_path / "data")
    s.create()
    (s.work / "left").mkdir()
    s.clean()
    assert list(s.work.iterdir()) == []
    assert st.utc(0.5) == "1970-01-01T00:00:00.500Z"


def test_a_state_is_derived_before_its_commit_from_its_own_mapper_map(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """high_level_spec.md §8: each state is derived in the commit that makes it, before the map
    names it; a derivation that fails never fails the commit: the state's first read derives it.
    What a state's derivation keeps in memory goes with the state."""
    from oh_my_slam.service.backend import InternalMap
    from oh_my_slam.service.derived import Derived

    s = Store(tmp_path / "data")
    s.create()
    read: list[tuple[str, str | None]] = []

    def read_map(p: Path) -> InternalMap:
        read.append((p.parent.name, (s.meta("m") or {}).get("state")))
        return InternalMap([], None, None, lambda name: None)

    d = Derived(s, read_map)  # no worker: only commits and reads derive
    frame = {"name": "a", "camera_id": "cam", "T_map_cam": np.eye(4).tolist(), "sigma_pos_m": 0.01,
             "sigma_rot_deg": 0.1, "pose_state": "fused"}
    rec = {"job_id": "j", "objects": 0, "frames": [frame], "sim3": Sim3().to_dict(),
           "floor_z_m": 0.0, "floor_sigma_m": 0.02, "labels": [], "scale_source": "depth",
           "scale_sigma_rel": 0.01}
    commit(s, "m", rec, {"cam": CAMERA})
    one = state(s)
    assert read == [(one.id, None)] and (one.derived / "meta.json").exists()
    commit(s, "m", rec)
    two = state(s)
    assert read[1:] == [(two.id, one.id)] and set(d._states) == {two.id}
    d.get(two)
    assert len(read) == 2
    with monkeypatch.context() as m:
        m.setattr(d, "_derive", lambda *a: 1 / 0)
        commit(s, "m", rec, {"cam": CAMERA})
    three = state(s)
    assert len(read) == 2 and not three.derived.exists()
    assert d.get(three).name == "m" and read[2:] == [(three.id, three.id)]
    # a mapper map that cannot be read: derived without one
    monkeypatch.setattr(d, "read_map", lambda p: (_ for _ in ()).throw(OSError("gone")))
    commit(s, "m", rec)
    assert (state(s).derived / "meta.json").exists()
    s.delete("m")
    assert d._states == d._state_locks == {}


# -- jobs ----------------------------------------------------------------------------------------


def _ending(job: Job, changed: Any) -> None:
    job.state = "committed"
    changed()


def test_jobs_persist_and_restart(tmp_path: Path) -> None:
    folder = tmp_path / "jobs"
    folder.mkdir()
    jobs = Jobs(folder, _ending)
    done = Job("old", "m", time.time() - 2 * JOB_KEEP_S, "committed",
               ended=time.time() - 2 * JOB_KEEP_S)
    running = Job("run", "m", time.time(), "registering")
    kept = Job("kept", "m", time.time(), "rejected", ended=time.time())
    for j in (done, running, kept):
        (folder / f"{j.id}.json").write_text(json.dumps(j.record()))
    (folder / "bad.json").write_text("{")
    # one of another major schema version, one that lacks a field, one that is no object
    (folder / "older.json").write_text(json.dumps({**kept.record(), "job_id": "older",
                                                   "schema": "oms/3.4"}))
    (folder / "part.json").write_text(json.dumps({"schema": schema.SCHEMA_VERSION}))
    (folder / "list.json").write_text("[]")
    jobs.load()
    assert jobs.get("run").state == "failed"
    assert jobs.get("run").error["details"]["stage"] == "service_stop"
    assert jobs.get("kept").state == "rejected"
    for gone in ("old", "older"):
        with pytest.raises(ApiError) as e:
            jobs.get(gone)
        assert e.value.code == "job_not_found"
    assert {p.name for p in folder.iterdir()} == {"run.json", "kept.json"}
    # an ended job expires once kept long enough
    jobs.get("kept").ended = time.time() - 2 * JOB_KEEP_S
    jobs.submit("m", None)
    with pytest.raises(ApiError):
        jobs.get("kept")


def test_the_worker_survives_bad_runners(tmp_path: Path) -> None:
    def boom(job: Job, changed: Any) -> None:
        raise RuntimeError("bug")

    def silent(job: Job, changed: Any) -> None:
        pass

    for runner, msg in ((boom, "bug"), (silent, "without a result")):
        jobs = Jobs(tmp_path, runner)
        jobs.start()
        job = jobs.submit("m", None)
        assert asyncio.run(jobs.wait(job.id, 10)).state == "failed"
        deadline = time.monotonic() + 10
        while job.state != "failed" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert msg in job.error["message"]
        jobs.stop(10)


def test_the_worker_skips_jobs_that_are_not_queued(tmp_path: Path) -> None:
    ran = threading.Event()

    def runner(job: Job, changed: Any) -> None:
        ran.set()
        _ending(job, changed)

    jobs = Jobs(tmp_path, runner)
    jobs.stop(0)  # not started: nothing to join
    jobs._queue.get()
    job = jobs.submit("m", None)
    job.state = "failed"
    jobs._queue.put("unknown")
    jobs.start()
    jobs.stop(10)
    assert not ran.is_set()


def test_timings_persist_and_predict(tmp_path: Path) -> None:
    from oh_my_slam.service.timings import DEFAULTS, Timings, fusion_class

    path = tmp_path / "t.json"
    t = Timings(path)
    d = DEFAULTS
    assert t.predict_update(2, 1) == pytest.approx(
        d["job_overhead"] + 2 * d["checks_per_frame"] + d["registration_per_frame"]
        + d["registration_multiview_per_frame"] + 2 * d["fusion_per_frame"]
        + 2 * d["commit_per_keyframe"])
    assert t.predict_phases(0, 0, 0, 0) == (0.0, 0.0)
    # fusion by class, the commit per keyframe of the map
    reg, fus = t.predict_phases(3, 1, 2, 2, {"depth": 1, "mono": 2}, 100)
    assert fus == pytest.approx(2 / 3 * (d["fusion_per_frame_depth"]
                                         + 2 * d["fusion_per_frame_mono"])
                                + 102 * d["commit_per_keyframe"])
    assert t.predict_update(1, 1, {"mono": 1}, 10) > t.predict_update(1, 0, {"depth": 1}, 10)
    assert (fusion_class(True), fusion_class(False)) == ("depth", "mono")
    t.add("locate_per_frame", 1.0, 3)
    t.add("locate_per_frame", 3.0)
    again = Timings(path)
    assert again.body()["locate_per_frame"] == {"median_s": 1.0, "p90_s": 2.4, "count": 4,
                                                "source": "measured"}
    path.write_text(json.dumps({"other": [1], "locate_per_frame": "x"}))
    assert Timings(path).body()["locate_per_frame"]["count"] == 0
    assert Timings(path).median("grid_read") == DEFAULTS["grid_read"]
