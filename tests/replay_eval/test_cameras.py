"""Recordings of several cameras (specs/evaluation.md "Recordings of several cameras"):
``update.error_by_camera`` against the fake service."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import replay_eval
import rpl_cameras as cams
from rpl_api import Api
from rpl_geometry import make_T, rot_z
from rpl_metrics import Samples
from rpl_replay import Options
from rpl_validate import Validator

from . import synth
from . import test_up as up_test
from .fake_server import ALL_CAPS, Config, Fake, MapState, Sim, tilt

CAM = {"fx": 40.0, "fy": 40.0, "cx": 31.5, "cy": 23.5, "width": 64, "height": 48}
SIM = Sim(1.0, 35.0, (0.4, -0.3, 0.2))


def cam_pose(pos: tuple[float, float, float], yaw_deg: float = 0.0) -> np.ndarray:
    return make_T(rot_z(math.radians(yaw_deg)) @ synth.R_BODY_OPT, list(pos))


def two_camera_poses() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Four frames per camera: c0 spans 0.6 m, c1 sits on a square of radius 0.15 m about its
    centroid (so a 10 deg turn moves positions by 0.026 m < 0.03 m, and scaling by 1.3 moves them
    by 0.045 m > 0.03 m)."""
    c0 = {f"a_{k}": cam_pose((0.2 * k, 0.0, 0.5), 10.0 * k) for k in range(4)}
    r = 0.15 / math.sqrt(2.0)
    centre = np.array([0.8, 0.6, 0.5])
    offs = [(-r, -r, 0.0), (r, -r, 0.0), (r, r, 0.0), (-r, r, 0.0)]
    c1 = {f"b_{k}": cam_pose(tuple(centre + np.array(d)), 20.0 * k) for k, d in enumerate(offs)}
    return c0, c1


def turn_group(group: dict[str, np.ndarray], deg: float) -> dict[str, np.ndarray]:
    """Turn ``group`` rigidly by ``deg`` about the z axis through its centroid."""
    c = np.mean([T[:3, 3] for T in group.values()], axis=0)
    R = rot_z(math.radians(deg))
    return {k: make_T(R @ T[:3, :3], c + R @ (T[:3, 3] - c)) for k, T in group.items()}


def scale_group(group: dict[str, np.ndarray], factor: float) -> dict[str, np.ndarray]:
    """Scale ``group``'s positions by ``factor`` about its centroid, keeping orientations."""
    c = np.mean([T[:3, 3] for T in group.values()], axis=0)
    return {k: make_T(T[:3, :3], c + factor * (T[:3, 3] - c)) for k, T in group.items()}


def write_recording(root: Path, name: str,
                    batches: list[tuple[str, dict[str, np.ndarray]]],
                    *, omit_repeat_cameras: bool = True,
                    masked: set[str] | None = None) -> tuple[Path, dict[str, np.ndarray]]:
    """Write a camera recording folder: one UpdateRequest per ``(camera_id, poses)`` batch (with
    legacy height fields that must be stripped before sending)."""
    folder = root / name
    folder.mkdir(parents=True)
    seen_cams: set[str] = set()
    requests: list[dict[str, Any]] = []
    truth: dict[str, np.ndarray] = {}
    for cid, poses in batches:
        for fname, T in poses.items():
            truth[fname] = T
            (folder / f"{fname}.png").write_bytes(synth.png(64, 48))
        req: dict[str, Any] = {
            "frames": [{"name": fname, "image": f"{fname}.png", "camera_id": cid,
                        "height_above_floor_m": float(T[2, 3]), "height_sigma_m": 0.01}
                       for fname, T in poses.items()]}
        if not omit_repeat_cameras or cid not in seen_cams:
            cam = dict(CAM)
            if masked and cid in masked:
                (folder / f"{cid}_mask.png").write_bytes(synth.png(64, 48))
                cam["ignore_mask"] = f"{cid}_mask.png"
            req["cameras"] = {cid: cam}
            seen_cams.add(cid)
        requests.append(req)
    (folder / "requests.json").write_text(json.dumps(requests))
    (folder / "judging_only_true_camera_poses.json").write_text(
        json.dumps({k: T.tolist() for k, T in truth.items()}))
    return folder, truth


def evaluate(cfg: Config, root: Path, *extra: str, rc: int = 0) -> tuple[dict[str, Any], Fake]:
    out = root.parent / "r.json"
    with Fake(cfg) as fake:
        assert replay_eval.main(["--server", fake.url, "--camera-recordings", str(root),
                                 "--out", str(out), "--wait-s", "1", *extra]) == rc
        assert not fake.maps  # every map is deleted again
    return json.loads(out.read_text()), fake


def cfg_for(poses: dict[str, np.ndarray], **kw: Any) -> Config:
    return Config(**{"sim": SIM, "truth": poses, "durations": (0.0, 0.0, 0.0), **kw})


# ---- passing and failing recordings -------------------------------------------------------------
def test_a_good_map_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c0, c1 = two_camera_poses()
    # a third request reuses c0 without repeating its camera definition or ignore mask
    c0_more = {"a_4": cam_pose((0.8, 0.1, 0.5), 40.0)}
    folder, truth = write_recording(tmp_path / "cams", "pair",
                                    [("c0", c0), ("c1", c1), ("c0", c0_more)], masked={"c0"})
    res, fake = evaluate(cfg_for(truth), folder.parent)
    ov = res["overall"]
    assert ov["update.error_by_camera"]["status"] == "pass"
    assert ov["update.error_by_camera"]["value"] == {"pos": pytest.approx(0.0, abs=1e-6),
                                                     "rot": pytest.approx(0.0, abs=1e-6)}
    for mid in ("contract.inputs", "contract.schema_valid", "contract.server_timing",
                "contract.updated_at_increases"):
        assert ov[mid]["value"] == 1.0, mid
    assert "frame.up" not in ov and "locate.recall" not in ov
    rep = res["camera_recordings"]["pair"]
    assert rep["anchor_camera"] == "c0"
    assert rep["cameras"]["c0"]["frames"] == 5 and rep["cameras"]["c1"]["frames"] == 4
    # each request sent only after the job before it ended, and no pose or height sent
    posts = [i for i, (m, p) in enumerate(fake.requests) if m == "POST" and p.endswith("/updates")]
    gets = [i for i, (m, p) in enumerate(fake.requests) if m == "GET" and "/api/jobs/" in p]
    assert len(posts) == 3 and posts[0] < gets[0] < posts[1] < gets[1] < posts[2]
    assert all(set(f) == {"name", "image", "camera_id"} for r in fake.updates for f in r["frames"])
    assert "cameras" not in fake.updates[2]
    out = capsys.readouterr().out
    assert "pair: c0: 5 frames, pos " in out and " (sigma 0.01 m), rot " in out
    assert " (sigma 0.5 deg)" in out and "pair: c1: 4 frames, pos " in out


def test_second_camera_turned_by_ten_degrees_fails_rot_and_sigma_covers_it(tmp_path: Path) -> None:
    c0, c1 = two_camera_poses()
    # a second passing recording with non-zero pos & rot ratios whose sum with `turn` exceeds 1:
    # overall takes the largest across all cameras and recordings, not the sum or mean
    folder, good_truth = write_recording(tmp_path / "cams", "turn", [("c0", c0), ("c1", c1)])
    g0 = {f"g0_{k}": T for k, T in enumerate(c0.values())}
    g1 = {f"g1_{k}": T for k, T in enumerate(c1.values())}
    write_recording(tmp_path / "cams", "good", [("c0", g0), ("c1", g1)])
    good_g1 = scale_group(turn_group(g1, 3.5), 1.14)
    wrong = {**good_truth, **turn_group(c1, 10.0), **g0, **good_g1}
    turn_pos_ratio = 2.0 * 0.15 * math.sin(math.radians(5.0)) / 0.03
    # small sigma: 10 deg / 5 deg = 2.0 -> fails rot, passes pos (0.026 m / 0.03 m < 1)
    res, _ = evaluate(cfg_for(wrong), folder.parent)
    m = res["overall"]["update.error_by_camera"]
    assert m["status"] == "fail" and m["n"] == 8  # 4 cameras across 2 recordings x 2 parts
    assert m["value"]["pos"] == pytest.approx(turn_pos_ratio, abs=1e-4)
    assert m["value"]["rot"] == pytest.approx(2.0, abs=1e-4)
    cam1 = res["camera_recordings"]["turn"]["cameras"]["c1"]
    assert cam1["rot_error_deg"] == pytest.approx(10.0, abs=1e-4)
    # sigma just covering 10 deg: 1.5 * 6.7 = 10.05 > 10.0 -> passes; sum of both recordings > 1
    cover = {k: (0.01, 6.7) for k in c1}
    res, _ = evaluate(cfg_for(wrong, update_sigmas=cover), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    assert res["overall"]["update.error_by_camera"]["value"] == {
        "pos": pytest.approx(turn_pos_ratio, abs=1e-4),
        "rot": pytest.approx(10.0 / (1.5 * 6.7), abs=1e-4),
    }
    # sigma just too small: 1.5 * 6.6 = 9.9 < 10.0 -> fails
    tight = {k: (0.01, 6.6) for k in c1}
    res, _ = evaluate(cfg_for(wrong, update_sigmas=tight), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "fail"
    assert res["overall"]["update.error_by_camera"]["value"] == {
        "pos": pytest.approx(turn_pos_ratio, abs=1e-4),
        "rot": pytest.approx(10.0 / (1.5 * 6.6), abs=1e-4),
    }


def test_second_camera_scaled_fails_pos_and_sigma_covers_it(tmp_path: Path) -> None:
    c0, c1 = two_camera_poses()
    folder, _ = write_recording(tmp_path / "cams", "big", [("c0", c0), ("c1", c1)])
    wrong = {**c0, **scale_group(c1, 1.3)}
    # 0.3 * 0.15 m = 0.045 m; 0.045 / 0.03 = 1.5 -> fails pos, passes rot (0 deg)
    res, _ = evaluate(cfg_for(wrong), folder.parent)
    m = res["overall"]["update.error_by_camera"]
    assert m["status"] == "fail"
    assert m["value"]["pos"] == pytest.approx(1.5, abs=1e-4)
    assert m["value"]["rot"] == pytest.approx(0.0, abs=1e-4)
    # sigma just covering 0.045 m: 1.5 * 0.031 = 0.0465 > 0.045 -> passes
    cover = {k: (0.031, 0.5) for k in c1}
    res, _ = evaluate(cfg_for(wrong, update_sigmas=cover), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    assert res["overall"]["update.error_by_camera"]["value"]["pos"] == pytest.approx(
        0.045 / (1.5 * 0.031), abs=1e-4)
    # sigma just too small: 1.5 * 0.029 = 0.0435 < 0.045 -> fails
    tight = {k: (0.029, 0.5) for k in c1}
    res, _ = evaluate(cfg_for(wrong, update_sigmas=tight), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "fail"
    assert res["overall"]["update.error_by_camera"]["value"]["pos"] == pytest.approx(
        0.045 / (1.5 * 0.029), abs=1e-4)


def test_refused_second_camera_adds_nothing(tmp_path: Path,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    """Both when every frame of c1 is rejected and when c1's job ends rejected with wild poses
    still in its inputs[], c1 adds nothing and the recording passes; one registered frame counts."""
    c0, c1 = two_camera_poses()
    folder, _ = write_recording(tmp_path / "cams", "refused", [("c0", c0), ("c1", c1)])
    wild = {**c0, **scale_group(turn_group(c1, 45.0), 4.0)}
    # 1. every frame of c1 rejected
    res, _ = evaluate(cfg_for(wild, reject={k: "no_overlap" for k in c1}), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    assert res["overall"]["update.error_by_camera"]["n"] == 2  # only c0's pos and rot samples
    assert res["camera_recordings"]["refused"]["cameras"]["c1"] == {"frames": 0}
    assert "refused: c1: 0 frames" in capsys.readouterr().out
    # 2. c1's job ends rejected with poses still in inputs[]
    res, _ = evaluate(cfg_for(wild, reject_jobs={"b_0"}), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    assert res["overall"]["update.error_by_camera"]["n"] == 2
    assert res["camera_recordings"]["refused"]["jobs"][1] == {"state": "rejected", "registered": 0}
    assert res["camera_recordings"]["refused"]["cameras"]["c1"] == {"frames": 0}
    assert res["overall"]["contract.unchanged_without_commit"]["value"] == 1.0
    # 3. one frame of c1 registered, 0.075 m off: it is judged like any other
    off = {**c0, **c1, "b_0": make_T(c1["b_0"][:3, :3], c1["b_0"][:3, 3] + [0.075, 0.0, 0.0])}
    res, _ = evaluate(cfg_for(off, reject={k: "no_overlap" for k in ("b_1", "b_2", "b_3")}),
                      folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "fail"
    assert res["overall"]["update.error_by_camera"]["value"]["pos"] == pytest.approx(2.5, abs=1e-4)
    assert res["camera_recordings"]["refused"]["cameras"]["c1"]["frames"] == 1


def test_rejected_first_job_starts_map_at_second_request(tmp_path: Path) -> None:
    c0, c1 = two_camera_poses()
    bad_first = {f"x_{k}": cam_pose((5.0 + k, 5.0, 0.5)) for k in range(3)}
    folder, truth = write_recording(tmp_path / "cams", "late",
                                    [("bad", bad_first), ("c0", c0), ("c1", c1)])
    # the first job ends rejected with wild poses in its answer; the map begins at the second
    wrong_first = {**truth, **{k: turn_group(bad_first, 90.0)[k] for k in bad_first}}
    res, _ = evaluate(cfg_for(wrong_first, reject_jobs={"x_0"}), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    assert res["overall"]["update.error_by_camera"]["value"] == {
        "pos": pytest.approx(0.0, abs=1e-6), "rot": pytest.approx(0.0, abs=1e-6)}
    rep = res["camera_recordings"]["late"]
    assert rep["anchor_camera"] == "c0"
    assert rep["jobs"][0] == {"state": "rejected", "registered": 0}
    assert rep["cameras"]["bad"] == {"frames": 0}
    assert res["overall"]["contract.unchanged_without_commit"]["value"] == 1.0
    assert res["overall"]["contract.updated_at_increases"]["value"] == 1.0


def test_first_committed_update_fits_only_anchor_camera_in_natural_order(tmp_path: Path) -> None:
    """When the first committed update carries two cameras, only the camera whose frame is first in
    natural name order (f2 before f10) fixes the map frame and fits the similarity, and later
    updates of that camera do not enter the fit."""
    c0, c1 = two_camera_poses()
    folder = tmp_path / "cams" / "mixed"
    folder.mkdir(parents=True)
    # f2 (c0) comes before f10 (c1) in natural order, though "f10" < "f2" alphabetically
    mixed_c0 = {"f2": c0["a_0"], "f3": c0["a_1"], "f4": c0["a_2"]}
    mixed_c1 = {"f10": c1["b_0"], "f11": c1["b_1"], "f12": c1["b_2"]}
    later_c0 = {"f20": c0["a_3"]}
    truth = {**mixed_c0, **mixed_c1, **later_c0}
    for fname in truth:
        (folder / f"{fname}.png").write_bytes(synth.png(64, 48))
    req0 = {"cameras": {"c0": dict(CAM), "c1": dict(CAM)},
            "frames": [{"name": k, "image": f"{k}.png", "camera_id": "c1" if k in mixed_c1 else "c0"}
                       for k in ("f10", "f11", "f12", "f2", "f3", "f4")]}
    req1 = {"frames": [{"name": "f20", "image": "f20.png", "camera_id": "c0"}]}
    (folder / "requests.json").write_text(json.dumps([req0, req1]))
    (folder / "judging_only_true_camera_poses.json").write_text(
        json.dumps({k: T.tolist() for k, T in truth.items()}))
    # later_c0 is turned by 8 deg; it must not pull the similarity off mixed_c0
    wrong = {**mixed_c0, **turn_group(mixed_c1, 10.0), **turn_group(later_c0, 8.0)}
    res, _ = evaluate(cfg_for(wrong), folder.parent)
    rep = res["camera_recordings"]["mixed"]
    assert rep["anchor_camera"] == "c0"
    assert rep["cameras"]["c0"]["rot_error_deg"] == pytest.approx(2.0, abs=1e-4)  # (0+0+0+8)/4
    assert rep["cameras"]["c1"]["rot_error_deg"] == pytest.approx(10.0, abs=1e-4)
    assert res["overall"]["update.error_by_camera"]["status"] == "fail"


def test_fewer_than_two_frames_0_1_m_apart_not_judged(tmp_path: Path,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    # three points whose bbox diagonal (0.114 m) and L1 distance (0.13 m) are >= 0.1 m,
    # yet no two frames are 0.1 m apart in Euclidean 3-D (max pairwise distance is 0.0922 m)
    close = {"a_0": cam_pose((0.0, 0.0, 0.5)), "a_1": cam_pose((0.09, 0.0, 0.5)),
             "a_2": cam_pose((0.06, 0.07, 0.5))}
    _, c1 = two_camera_poses()
    folder, truth = write_recording(tmp_path / "cams", "close", [("c0", close), ("c1", c1)])
    res, _ = evaluate(cfg_for(truth), folder.parent)
    ov = res["overall"]["update.error_by_camera"]
    assert ov["status"] == "no_samples" and ov["value"] == {"pos": None, "rot": None}
    assert "not_judged" in res["camera_recordings"]["close"]
    assert "close: not judged:" in capsys.readouterr().out
    # another camera far away in the SAME first committed update does not supply the anchor's span
    mixed_rec = cams.CameraRecording("mix", [{"frames": [
        {"name": k, "camera_id": "c0" if k in close else "c1"} for k in truth]}], {}, truth)
    mixed_rep = cams.score(mixed_rec, [{"state": "committed", "inputs": [
        {"name": k, "camera_id": "c0" if k in close else "c1", "status": "registered",
         "T_map_cam": T.tolist(), "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}
        for k, T in truth.items()]}], Samples())
    assert "not_judged" in mixed_rep and mixed_rep["anchor_camera"] == "c0"
    # nor does a frame of the anchor camera in a later update
    far = {"a_9": cam_pose((0.5, 0.0, 0.5))}
    f3, t3 = write_recording(tmp_path / "cams3", "later", [("c0", close), ("c1", c1), ("c0", far)])
    res, _ = evaluate(cfg_for(t3), f3.parent)
    assert "not_judged" in res["camera_recordings"]["later"]
    assert res["overall"]["update.error_by_camera"]["status"] == "no_samples"
    # one registered frame only -> not judged
    res, _ = evaluate(cfg_for(truth, reject={"a_1": "blur", "a_2": "blur"}), folder.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "no_samples"
    # no committed job at all -> not judged
    res, _ = evaluate(cfg_for(truth, fails=True), folder.parent)
    assert res["camera_recordings"]["close"]["not_judged"].startswith("no committed")
    assert res["overall"]["update.error_by_camera"]["status"] == "no_samples"
    # exact 0.1 m apart (0.3 - 0.2 in IEEE 754 is 0.09999999999999998) IS judged
    exact = {"a_0": cam_pose((0.2, 0.0, 0.5)), "a_1": cam_pose((0.3, 0.0, 0.5))}
    f2, t2 = write_recording(tmp_path / "cams2", "exact", [("c0", exact), ("c1", c1)])
    res, _ = evaluate(cfg_for(t2), f2.parent)
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    # degenerate map positions (truly coinciding -> no scale -> not judged), vs tiny non-zero map
    # separation with truth span >= 0.1 m (judged, no extra map-unit cutoff)
    rec = cams.load_recording(f2)
    same = np.eye(4).tolist()
    rep = cams.score(rec, [{"state": "committed", "inputs": [
        {"name": "a_0", "camera_id": "c0", "status": "registered", "T_map_cam": same,
         "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5},
        {"name": "a_1", "camera_id": "c0", "status": "registered", "T_map_cam": same,
         "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}]}], Samples())
    assert "coincide" in rep["not_judged"]
    rep = cams.score(rec, [{"state": "committed", "inputs": [
        {"name": "a_0", "camera_id": "c0", "status": "registered",
         "T_map_cam": make_T(synth.R_BODY_OPT, [0.0, 0.0, 0.0]).tolist(),
         "sigma_pos_m": 1e-7, "sigma_rot_deg": 0.5},
        {"name": "a_1", "camera_id": "c0", "status": "registered",
         "T_map_cam": make_T(synth.R_BODY_OPT, [1e-6, 0.0, 0.0]).tolist(),
         "sigma_pos_m": 1e-7, "sigma_rot_deg": 0.5}]}], Samples())
    assert "not_judged" not in rep and rep["scale"] == pytest.approx(1e5, rel=1e-5)
    assert rep["cameras"]["c0"]["pos_error_m"] == pytest.approx(0.0, abs=1e-6)


def test_score_unequal_sigmas_errors_and_vertical_span() -> None:
    """Direct test of score computed independently from specs/evaluation.md:
    - anchor tie-break: f2 (c1) appears before f02 (c0) in inputs, natural order picks f02 (c0);
    - 3-D span along y+z (0.1063 m >= 0.1 m, while xy-only 0.08, xz-only 0.07, L-inf 0.08 < 0.1);
    - 3 frames per camera, noisy rotations & positions on fitted c0 frames at non-unit scale;
    - errors (0.008, 0.025, 0.11 m; 1, 4, 15 deg) and sigmas of c1 so unequal that no other summary
      of them, nor the mean of the per-frame ratios, gives the same result."""
    true_s = 1.6
    true_R = tilt(7.0)[:3, :3] @ rot_z(math.radians(35.0))
    true_t = np.array([0.4, -0.3, 0.2])

    def to_map(T: np.ndarray) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = true_R.T @ T[:3, :3]
        out[:3, 3] = true_R.T @ (T[:3, 3] - true_t) / true_s
        return out

    # c0 (anchor via f02 < f2): 3 frames spanning (0, 0.08, 0.07) -> L2 = 0.1063 m
    c0_names = ("f02", "f03", "f04")
    c1_names = ("f2", "f10", "f11")
    poses = {
        "f02": cam_pose((0.0, 0.00, 0.00), 0.0),
        "f03": cam_pose((0.0, 0.04, 0.03), 15.0),
        "f04": cam_pose((0.0, 0.08, 0.07), -20.0),
        "f2": cam_pose((0.8, 0.2, 0.5), 10.0),
        "f10": cam_pose((1.1, 0.5, 0.4), 35.0),
        "f11": cam_pose((0.9, 0.8, 0.7), -15.0),
    }
    # noisy rotations and positions on c0's fitted frames; unequal 3-D errors (x, y, z) on c1
    c0_rnoise = {"f02": tilt(2.0)[:3, :3] @ rot_z(math.radians(10.0)),
                 "f03": rot_z(math.radians(-2.0)), "f04": rot_z(math.radians(-1.0))}
    c0_pnoise = {"f02": (0.005, 0.0, 0.0), "f03": (-0.004, 0.006, 0.0),
                 "f04": (0.0, -0.002, 0.008)}
    c1_rnoise = {"f2": rot_z(math.radians(1.0)), "f10": rot_z(math.radians(4.0)),
                 "f11": rot_z(math.radians(15.0))}
    c1_pnoise = {"f2": (0.008, 0.0, 0.0), "f10": (0.0, 0.025, 0.0), "f11": (0.0, 0.0, 0.11)}
    map_poses: dict[str, np.ndarray] = {}
    for n in c0_names:
        T = poses[n]
        map_poses[n] = to_map(make_T(c0_rnoise[n] @ T[:3, :3], T[:3, 3] + np.array(c0_pnoise[n])))
    for n in c1_names:
        T = poses[n]
        map_poses[n] = to_map(make_T(c1_rnoise[n] @ T[:3, :3], T[:3, 3] + np.array(c1_pnoise[n])))
    # c0 sigmas below floor (0.03 m, 5 deg); c1 sigmas above floor and unequal
    sigmas = {
        "f02": (0.004 / true_s, 0.5), "f03": (0.008 / true_s, 1.0), "f04": (0.015 / true_s, 2.0),
        "f2": (0.005 / true_s, 1.0), "f10": (0.090 / true_s, 9.0), "f11": (0.010 / true_s, 2.0),
    }
    # list f2 (c1) BEFORE f02 (c0) so dropping the name tie-break picks f2 instead of f02
    order = ("f2", "f02", "f03", "f04", "f10", "f11")
    cam_of = {n: ("c0" if n in c0_names else "c1") for n in order}
    rec = cams.CameraRecording("u", [{"frames": [
        {"name": n, "camera_id": cam_of[n]} for n in order]}], {}, poses)
    jobs = [{"state": "committed", "inputs": [
        {"name": n, "camera_id": cam_of[n], "status": "registered",
         "T_map_cam": map_poses[n].tolist(),
         "sigma_pos_m": sigmas[n][0], "sigma_rot_deg": sigmas[n][1]} for n in order]}]

    # ---- independent expectation from specs/evaluation.md (no tool geometry helpers) ----
    M = sum(poses[n][:3, :3] @ map_poses[n][:3, :3].T for n in c0_names)
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1.0, 1.0, -1.0 if np.linalg.det(U @ Vt) < 0 else 1.0]) @ Vt
    A = np.vstack([np.column_stack([(R @ map_poses[n][:3, 3]).reshape(3, 1), np.eye(3)])
                   for n in c0_names])
    b = np.concatenate([poses[n][:3, 3] for n in c0_names])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    s, t = float(sol[0]), sol[1:]

    want: dict[str, dict[str, float]] = {}
    for cid, names in (("c1", c1_names), ("c0", c0_names)):
        pe = [float(np.linalg.norm(s * (R @ map_poses[n][:3, 3]) + t - poses[n][:3, 3]))
              for n in names]
        re = [math.degrees(math.acos(float(np.clip(
            (np.trace((R @ map_poses[n][:3, :3]).T @ poses[n][:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
              for n in names]
        ps = [s * sigmas[n][0] for n in names]
        rs = [sigmas[n][1] for n in names]
        ep, er = sum(pe) / len(pe), sum(re) / len(re)
        sp, sr = sum(ps) / len(ps), sum(rs) / len(rs)
        rp, rr = ep / max(0.03, 1.5 * sp), er / max(5.0, 1.5 * sr)
        want[cid] = {"frames": len(names), "pos_error_m": ep, "rot_error_deg": er,
                     "sigma_pos_m": sp, "sigma_rot_deg": sr, "pos_ratio": rp, "rot_ratio": rr}

    samples = Samples()
    rep = cams.score(rec, jobs, samples)
    assert rep["anchor_camera"] == "c0"
    assert rep["scale"] == pytest.approx(s, abs=1e-6)
    for cid in ("c1", "c0"):
        assert rep["cameras"][cid] == pytest.approx(want[cid], abs=1e-6)
    assert samples.values["update.error_by_camera#pos"] == pytest.approx(
        [want["c1"]["pos_ratio"], want["c0"]["pos_ratio"]], abs=1e-6)
    assert samples.values["update.error_by_camera#rot"] == pytest.approx(
        [want["c1"]["rot_ratio"], want["c0"]["rot_ratio"]], abs=1e-6)


def test_measure_deletes_preexisting_map_before_sending(tmp_path: Path) -> None:
    """A pre-existing map at the recording's map path is deleted before the first update is sent,
    and again afterwards."""
    c0, c1 = two_camera_poses()
    folder, truth = write_recording(tmp_path / "cams", "pair", [("c0", c0), ("c1", c1)])
    rec = cams.load_recording(folder)
    with Fake(cfg_for(truth)) as fake:
        fake.maps["p-pair"] = MapState(updated_at="2026-11-09T09:00:00.000Z",
                                       frames={"stale": {"name": "stale", "camera_id": "old"}})
        api = Api(fake.url, Validator(), timeout_s=5.0)
        rep, samples = cams.measure(api, set(ALL_CAPS), rec, "p-", Options(wait_s=1.0))
        assert "not_judged" not in rep and not fake.maps
        dels = [i for i, (m, p) in enumerate(fake.requests)
                if m == "DELETE" and p == "/api/maps/p-pair"]
        posts = [i for i, (m, p) in enumerate(fake.requests)
                 if m == "POST" and p == "/api/maps/p-pair/updates"]
        assert len(dels) == 2 and dels[0] < posts[0] and posts[-1] < dels[-1]
        assert [c.status for c in api.log.calls if c.route == "DELETE map"] == [204, 204]
        assert [c.schema for c in api.log.calls if c.route == "POST updates"] == ["Job", "Job"]
        assert ("GET", "/api/maps/p-pair/objects") in fake.requests
        assert samples.values["contract.inputs"] == [1.0, 1.0]


def test_scale_2_1_gives_the_same_numbers(tmp_path: Path) -> None:
    """A map at scale 2.1 (map metres = true / 2.1, and sigma_pos_m in map metres scaled the same)
    gives the exact same errors, sigmas and ratios as scale 1.0, including on a tilted map frame."""
    c0, c1 = two_camera_poses()
    folder, _ = write_recording(tmp_path / "cams", "scaled", [("c0", c0), ("c1", c1)])
    # non-zero pos error (0.045 m) and rot error (4 deg), with true sigma_pos_m 0.04 m (> 0.03/1.5)
    # so sigma scaling by sim.s actually determines the allowed position error
    wrong = {**c0, **scale_group(turn_group(c1, 4.0), 1.3)}
    results = []
    for scale in (1.0, 2.1):
        # map metres are true / scale, so the same physical sigma is sigma_true / scale in map units
        sigmas = {k: (0.04 / scale, 2.0) for k in wrong}
        sim = Sim(scale, 60.0, (1.0, -0.5, 0.3))
        res, _ = evaluate(cfg_for(wrong, sim=sim, update_sigmas=sigmas), folder.parent)
        results.append(res)
    a, b = results
    assert b["camera_recordings"]["scaled"]["scale"] == pytest.approx(2.1, abs=1e-6)
    err_pos = 0.15 * math.hypot(1.3 * math.cos(math.radians(4.0)) - 1.0,
                                1.3 * math.sin(math.radians(4.0)))
    assert a["overall"]["update.error_by_camera"]["value"]["pos"] == pytest.approx(
        err_pos / (1.5 * 0.04), abs=1e-4)
    assert a["overall"]["update.error_by_camera"]["value"]["rot"] == pytest.approx(
        4.0 / 5.0, abs=1e-4)
    assert a["overall"]["update.error_by_camera"]["value"] == pytest.approx(
        b["overall"]["update.error_by_camera"]["value"], abs=1e-6)
    assert a["camera_recordings"]["scaled"]["cameras"]["c1"] == pytest.approx(
        b["camera_recordings"]["scaled"]["cameras"]["c1"], abs=1e-6)
    # rotation is fitted on rotations first, so a tilted 3-D map frame is recovered even when c0's
    # frames are collinear
    collinear = {"a_0": cam_pose((0.0, 0.0, 0.5)), "a_1": cam_pose((0.4, 0.0, 0.5))}
    f_tilt, t_tilt = write_recording(tmp_path / "tilt", "tilted", [("c0", collinear), ("c1", c1)])
    rec = cams.load_recording(f_tilt)
    jobs = [{"state": "committed", "inputs": [
        {"name": k, "camera_id": "c0" if k in collinear else "c1", "status": "registered",
         "T_map_cam": (tilt(4.0) @ T).tolist(), "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5}
        for k, T in t_tilt.items()]}]
    rep = cams.score(rec, jobs, Samples())
    assert rep["cameras"]["c1"]["pos_error_m"] == pytest.approx(0.0, abs=1e-6)
    assert rep["cameras"]["c1"]["rot_error_deg"] == pytest.approx(0.0, abs=1e-6)


def test_options_errors_and_combining_with_up_recordings(tmp_path: Path) -> None:
    # none of the three options names all three
    with pytest.raises(SystemExit) as exc:
        replay_eval.main(["--server", "http://127.0.0.1:1", "--out", str(tmp_path / "r.json")])
    msg = str(exc.value)
    assert "--episodes" in msg and "--up-recordings" in msg and "--camera-recordings" in msg
    # empty --camera-recordings folder
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no recording in"):
        replay_eval.main(["--server", "x", "--out", "y", "--camera-recordings", str(empty)])
    # broken camera recording (missing files, and requests.json not a list) beside a valid one
    c0, c1 = two_camera_poses()
    folder, truth = write_recording(tmp_path / "cams", "good", [("c0", c0), ("c1", c1)])
    (folder.parent / "missing").mkdir()
    bad_list = folder.parent / "not_list"
    bad_list.mkdir()
    (bad_list / "requests.json").write_text("{}")
    # combined with --up-recordings and --keep (recording maps are always deleted)
    up_folder = up_test.write(tmp_path / "ups", "arm")
    up_poses = json.loads((up_folder / "judging_only_true_camera_poses.json").read_text())
    cfg = cfg_for(truth, files={f"{k}.png": np.array(T) for k, T in up_poses.items()})
    res, _ = evaluate(cfg, folder.parent, "--up-recordings", str(up_folder.parent), "--keep")
    assert res["camera_recordings"]["missing"]["error"].startswith("FileNotFoundError")
    assert "must be a list" in res["camera_recordings"]["not_list"]["error"]
    assert res["overall"]["update.error_by_camera"]["status"] == "pass"
    assert res["overall"]["frame.up"]["status"] == "pass"
    assert "missing: error:" in replay_eval.summary_table(res)
    # service timeout during a camera recording is reported and deletes the map
    out = tmp_path / "t.json"
    with Fake(cfg_for(truth, durations=(0.0, 0.0, 30.0))) as fake:
        assert replay_eval.main(["--server", fake.url, "--camera-recordings", str(folder.parent),
                                 "--out", str(out), "--wait-s", "0.05",
                                 "--job-timeout-s", "0.1"]) == 1
        assert not fake.maps
    t_res = json.loads(out.read_text())
    assert "timed out" in t_res["camera_recordings"]["good"]["error"]
    assert "good: error:" in replay_eval.summary_table(t_res)
