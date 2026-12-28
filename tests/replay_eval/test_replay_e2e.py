"""End to end: the evaluator's command line against the fake service on synthetic episodes."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import replay_eval
from rpl_episode import dump_layout
from rpl_layout import LAYOUT

from . import synth
from .fake_server import ALL_CAPS, Config, Fake, Sim

FAST = ["--probe-interval-s", "0.02", "--wait-s", "1", "--range-scans", "3"]


def name(syn: synth.Synth, key: str, k: int) -> str:
    return syn.names[key][k]


def base_config(syn: synth.Synth, **kw: Any) -> Config:
    T1 = syn.start["r1"]
    return Config(truth=syn.truth, sim=Sim(1.0, 0.0, tuple(T1[:3, 3])), **kw)


@pytest.fixture
def base_episode(tmp_path: Path) -> tuple[Path, synth.Synth]:
    root = tmp_path / "episodes"
    syn = synth.build(root)
    (tmp_path / "house.json").write_text(json.dumps(synth.house()))
    return root, syn


def run(fake: Fake, root: Path, out: Path, *extra: str, rc: int = 0) -> dict[str, Any]:
    code = replay_eval.main(["--server", fake.url, "--episodes", str(root), "--out", str(out),
                             *FAST, *extra])
    assert code == rc
    return json.loads(out.read_text())


def test_base_episode_all_capabilities(base_episode: tuple[Path, synth.Synth],
                                       tmp_path: Path) -> None:
    root, syn = base_episode
    cfg = base_config(
        syn,
        reject={name(syn, "r1/wall", 1): "too_close", name(syn, "r1/wall", 2): "plain",
                name(syn, "r2/start", 0): "no_overlap"},
        locate_offset={name(syn, "r1/loc", 2): 0.5}, ambiguous={name(syn, "r1/loc", 2)},
        locate_reject={name(syn, "r1/loc", 3)})
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "out" / "r.json", "--house",
                  str(tmp_path / "house.json"), "--episode", "e041", "--range-scans", "40")
        assert fake.accept_ifs and all(a == {"max_residual_m": 0.10, "max_gauge_shift_m": 0.05,
                                             "max_displacement_m": 0.10,
                                             "max_displacement_deg": 3,
                                             "max_rejected_share": 0.5}
                                       for a in fake.accept_ifs)
        assert fake.heights == [pytest.approx(0.5)] * len(fake.heights)  # every update frame's camera height
        labels = [a["labels"] for a in fake.analysed if "labels" in a]
    ov = res["overall"]
    assert ov["gate.others_accepted"]["value"] == 1.0
    assert ov["diag.locate_first_s"]["status"] == "info"
    # the per-object section: map labels "cup" and "dining table" agree with Mug and DiningTable
    e = res["episodes"]["e041"]
    replay = e["run"]
    objs = replay["info"]["objects"]
    rows = {r["name"]: r for r in objs["truth"]}
    mug = rows["Mug|1|2"]
    assert mug["matched"]["label"] == "cup" and mug["label_agreed"] is True
    assert mug["canonical"] == "cup" and mug["centre_error_m"] == pytest.approx(0, abs=1e-6)
    assert mug["origin"] == "centre" and mug["centre_z_error_m"] == pytest.approx(0, abs=1e-6)
    assert mug["bottom_z_error_m"] is None  # house positions are centres
    assert rows["DiningTable|1|1"]["label_agreed"] is True
    assert [u["label"] for u in objs["unmatched_map"]] == ["Chair"]
    assert res["label_rule"]["examples"]["Apple_1"] == "apple"
    assert ov["objects.label_agreement"]["value"] == 1.0
    # evaluation.md "Camera poses": frame.shift locates images before each update and after its
    # commit, and the result states how many were left out
    pairs = replay["info"]["frame_shift"]
    assert pairs and all(p["updated_at"] and p["images"] >= 1 for p in pairs)
    assert ov["frame.shift"]["value"]["pos_m"] == pytest.approx(0.0, abs=1e-9)
    assert not any(p.endswith(("/frames", "/pose")) for _, p in fake.requests)
    assert e["passed"] is True
    assert res["health"]["start"]["capabilities"] == ALL_CAPS
    assert res["client"]["jsonschema"] is True
    assert e["floor_plan"] is True
    for mid in ("locate.recall", "locate.ambiguity_flagged", "diag.ambiguity_rule",
                "inputs.reason_agreement", "contract.inputs",
                "reads.atomic", "contract.schema_valid", "contract.server_timing",
                "grid.camera_cells_free", "features.region_set", "contract.band_as_asked",
                "passages.door_recall", "passages.geometry", "objects.relations",
                "contract.updated_at_increases",
                "contract.unchanged_without_commit"):
        assert ov[mid]["value"] == 1.0, (mid, ov[mid])
    assert ov["diag.ambiguity_null_on_right"]["value"] == 1.0
    assert ov["diag.locate_pos_error_m"]["status"] == "info"
    assert ov["scale.error_camera_height"]["value"] == pytest.approx(0.0, abs=1e-9)
    assert ov["scale.error_depth"]["status"] == "no_samples"  # no episode with depth images
    assert ov["objects.centre_error"]["value"] == pytest.approx(0.0, abs=1e-9)
    assert ov["analysis.range_scan_error"]["value"] == pytest.approx(0.0, abs=1e-9)
    # keyframes analysed with the truth labels of the objects in view, every match right
    assert labels and all(x == sorted(set(x)) for x in labels)
    assert ov["analysis.label_match"]["value"] == 1.0
    assert ov["grid.floor_plan_agreement"]["value"] > 0.95
    assert ov["grid.floor_height"]["value"] == pytest.approx(0.0, abs=1e-9)
    assert ov["gate.warping_rejected"]["status"] == "no_samples"  # no update slips 0.3 m
    assert ov["gate.others_accepted"]["value"] == 1.0
    assert ov["grid.floor_false_obstacles"]["status"] in ("pass", "fail")
    # latencies of the fake (milliseconds, noisy ratios) are not judged here
    # the keyframes span both rooms: all four directions are measured, and the floor, z = 0 by the
    # first camera's height
    assert replay["metrics"]["scale.error_by_direction"]["status"] == "pass"
    assert len(replay["info"]["scale_by_direction"]) == 5
    fails = {k: m for k, m in ov.items() if m["status"] == "fail" and m["unit"] != "s"
             and k not in ("locate.sigma_containment",
                           # the fake's fixed sigmas are not calibrated against its errors
                           "locate.sigma_tightness_bound", "update.sigma_tightness_bound")}
    # the fake locates some frames wrongly with a 1 cm sigma: never contained
    assert ov["locate.sigma_containment"]["value"] < 1.0
    assert not fails, fails
    assert replay["map"] == "replay-e041"  # each episode is replayed once
    assert replay["info"]["alignment"]["scale"] == pytest.approx(1.0)
    assert replay["info"]["alignment"]["updated_at"] == replay["jobs"][0]["updated_at"]
    assert replay["jobs"][0]["state"] == "committed"
    assert "POST updates" in replay["calls"]


def test_capabilities_missing_and_gate(base_episode: tuple[Path, synth.Synth],
                                       tmp_path: Path) -> None:
    root, syn = base_episode
    (root / "e041").rename(root / "e034")
    cfg = base_config(syn, capabilities=["O1", "O4", "O9"],
                      gate_reject={name(syn, "r1/chain1", 0)}, no_server_timing=True)
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r.json", "--keep", "--no-jsonschema",
                  "--accept-if", "{}", "--passing", "e034")
        assert any(m == "DELETE" for m, _ in fake.requests)
        assert fake.accept_ifs and all(a == {} for a in fake.accept_ifs)
    ov = res["overall"]
    assert ov["gate.warping_rejected"]["status"] == "no_samples"  # no update slips 0.3 m
    assert ov["gate.others_accepted"]["value"] < 1.0  # the update the gate rejected
    assert ov["locate.recall"] == {**ov["locate.recall"],
                                             "status": "not_measurable",
                                             "missing": "capability O5"}
    assert ov["grid.floor_plan_agreement"]["missing"] == "capability O6"
    assert ov["contract.server_timing"]["value"] == 0.0
    assert res["client"]["jsonschema"] is False
    assert any("no --house and no house JSON in the episode" in w
               for w in res["episodes"]["e034"]["warnings"])
    jobs = res["episodes"]["e034"]["run"]["jobs"]
    assert [j["state"] for j in jobs].count("rejected") == 1


def test_humanoid_and_arm(tmp_path: Path) -> None:
    root = tmp_path / "eps"
    hum = synth.build(root, "e017", "ainex", image="png")
    arm_sets = [synth.SetSpec("r1", "pp", [(0, 0, 0), (0.3, 0, 10), (0.6, 0.3, 20)]),
                synth.SetSpec("r1", "loc", [(0.1, 0, 12)])]
    arm = synth.build(root, "e044", "rebot_b601_rs", sets=arm_sets, scene="ithor:1",
                      objects_lines=True)
    truth = {**hum.truth, **arm.truth}
    houses = tmp_path / "houses"
    houses.mkdir()
    (houses / "7.json").write_text(json.dumps(synth.house()))
    cfg = Config(truth=truth, sim=Sim(0.9, -20.0, (1.0, 1.0, 0.0)))
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r.json", "--house", str(houses))
    h, a = res["episodes"]["e017"], res["episodes"]["e044"]
    assert h["floor_plan"] is True and a["floor_plan"] is False
    hm = h["run"]["metrics"]
    assert hm["scale.error_camera_height"]["value"] == pytest.approx(0.1, abs=1e-6)
    am = a["run"]["metrics"]
    assert am["grid.floor_plan_agreement"]["status"] == "not_measurable"
    assert am["grid.floor_plan_agreement"]["missing"].startswith("floor plan")
    assert am["scale.error_camera_height"]["value"] == pytest.approx(0.1, abs=1e-6)


def test_house_json_held_by_the_episode(tmp_path: Path) -> None:
    root = tmp_path / "eps"
    hum = synth.build(root, "e017", "ainex", image="png")
    (hum.root / "house.json").write_text(json.dumps(synth.house()))
    cfg = Config(truth=hum.truth, sim=Sim(0.9, -20.0, (1.0, 1.0, 0.0)))
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r.json")
    h = res["episodes"]["e017"]
    assert h["floor_plan"] is True
    assert not any("house" in w for w in h["warnings"])
    assert dump_layout(hum.root, LAYOUT)["house"] == "house.json"
    (hum.root / "truth.jsonl").unlink()
    assert dump_layout(hum.root, LAYOUT)["house"] == "house.json"


def test_errors_are_reported_per_episode(base_episode: tuple[Path, synth.Synth],
                                         tmp_path: Path) -> None:
    root, syn = base_episode
    bad = root / "e099"
    bad.mkdir()
    (bad / "truth.jsonl").write_text('{"kind": "meta", "robot": "unknown_bot"}\n')
    houses = tmp_path / "houses"
    houses.mkdir()
    cfg = base_config(syn, fail_route="/grid", unready_once=True)
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r.json", "--house", str(houses), "--no-probes",
                  "--no-height", "--machine", "m4max", rc=1)
    assert "unknown_bot" in res["episodes"]["e099"]["error"]
    run_ = res["episodes"]["e041"]["run"]
    assert "internal" in run_["error"]
    assert any("no house JSON" in w for w in res["episodes"]["e041"]["warnings"])
    assert "e099: error" in replay_eval.summary_table(res)
    assert res["machine"] == {"label": "m4max", "serving": False, "device": "mps"}
    assert "m4max (not the serving machine" in replay_eval.summary_table(res)
    assert "e041: error" in replay_eval.summary_table(res)


def test_retry_timeout_and_monocular(base_episode: tuple[Path, synth.Synth],
                                     tmp_path: Path) -> None:
    root, syn = base_episode
    cfg = base_config(syn, scale_source="monocular", unready_once=True, capabilities=["O1", "O2", "O4"], eta=None)
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r.json", "--no-height",
                  "--retry-wait-s", "0", "--targets", str(write(tmp_path / "t.json", {"metrics": {
                      "update.readable_latency": {"op": "<=", "value": 1e-9}}})))
    ov = res["overall"]
    assert ov["diag.scale_error_monocular"]["status"] == "info"
    assert ov["update.readable_latency"]["status"] == "fail"
    assert "error" not in res["episodes"]["e041"]["run"]  # the first answer was retried
    cfg = base_config(syn, durations=(0.0, 0.05, 30.0))
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r2.json", "--job-timeout-s", "0.1",
                  "--wait-s", "0.05", "--episode", "e041")
    jobs = res["episodes"]["e041"]["run"]["jobs"]
    assert jobs[0]["state"] == "cancelled" and "timed out" in jobs[0]["error"]
    # a running job that answers its DELETE still running: the client polls until it ends
    cfg = base_config(syn, durations=(0.0, 0.05, 30.0), cancel_lag=True)
    with Fake(cfg) as fake:
        res = run(fake, root, tmp_path / "r3.json", "--job-timeout-s", "0.1",
                  "--wait-s", "0.05", "--episode", "e041")
        assert any(job.cancelled for job in fake.jobs.values())
    jobs = res["episodes"]["e041"]["run"]["jobs"]
    assert jobs[0]["state"] == "cancelled" and "timed out" in jobs[0]["error"]


def write(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data))
    return path


def test_no_episode_ran_and_cli_checks(base_episode: tuple[Path, synth.Synth], tmp_path: Path,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    root, syn = base_episode
    with pytest.raises(SystemExit, match="required"):
        replay_eval.main(["--episodes", str(root)])
    with pytest.raises(SystemExit, match="no episode folder e777"):
        replay_eval.main(["--episodes", str(root), "--episode", "e777"])
    with pytest.raises(SystemExit, match="no e<NNN>"):
        replay_eval.main(["--episodes", str(tmp_path / "house.json").replace("house.json", "")
                          + "out_none" if False else str(syn.root / "agent_files")])
    empty = tmp_path / "empty"
    (empty / "e001").mkdir(parents=True)
    with Fake(base_config(syn)) as fake:
        rc = replay_eval.main(["--server", fake.url, "--episodes", str(empty), "--out",
                               str(tmp_path / "x.json")])
    assert rc == 1
    assert replay_eval.fmt(None) == "-" and replay_eval.fmt(3) == "3"


def test_dump_layout(base_episode: tuple[Path, synth.Synth],
                     capsys: pytest.CaptureFixture[str]) -> None:
    root, _ = base_episode
    assert replay_eval.main(["--episodes", str(root), "--dump-layout"]) == 0
    dump = json.loads(capsys.readouterr().out)
    d = dump[0]
    assert d["load"]["robot"] == "rosmaster_x3_plus"
    assert d["load"]["odometry_scale"]["r1"] == pytest.approx(1 / synth.ODOM_SCALE)
    assert d["truth"]["robot"]["cams"] == ["camera_color_optical_frame", "usb_cam"]
    assert d["sets"][0]["exif_fx_fy"] == [synth.FX_EXIF, synth.FX_EXIF]
    assert d["requests_log"]["used"] is False


def test_script_entry_point(base_episode: tuple[Path, synth.Synth],
                            monkeypatch: pytest.MonkeyPatch,
                            capsys: pytest.CaptureFixture[str]) -> None:
    root, _ = base_episode
    monkeypatch.setattr(sys, "argv", ["replay_eval.py", "--episodes", str(root),
                                      "--dump-layout"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(Path(replay_eval.__file__)), run_name="__main__")
    assert e.value.code == 0
    assert np.isfinite(len(capsys.readouterr().out))


def test_arm_floor_like_e044(tmp_path: Path) -> None:
    """e044's shape: the hello block at meta.sim.hello, placement "worktop", no camera height. The
    floor is the lowest large plane at most the furniture step below the worktop: the room floor.
    A floor_z_m on the worktop is a 1.1 m error, and the info shows which."""
    root = tmp_path / "eps"
    sets = [synth.SetSpec("r1", "pp", [(0, 0, 0), (0.3, 0, 10), (0.6, 0.3, 20)])]
    arm = synth.build(root, "e044", "rebot_b601_rs", sets=sets, scene="ithor:1",
                      objects_lines=True)
    meta = json.loads((arm.root / "truth.jsonl").read_text().splitlines()[0])
    assert sorted(meta) == ["cameras", "kind", "objects", "placement", "robot", "robot_row",
                            "sim", "t", "t0"]
    worktop = synth.WORKTOP_Z["arm"]
    anchor = Sim(1.0, 0.0, tuple(arm.start["r1"][:3, 3]))
    for floor_world, want in ((worktop, worktop), (0.0, 0.0)):
        cfg = Config(truth=arm.truth, sim=anchor, floor_world_z=floor_world)
        with Fake(cfg) as fake:
            res = run(fake, root, tmp_path / f"r{floor_world}.json")
        r = res["episodes"]["e044"]["run"]
        assert r["metrics"]["grid.floor_height"]["value"] == pytest.approx(want, abs=1e-6)
        assert r["info"]["floor_reference_m"] == 0.0
        assert r["info"]["floor_z_world_m"] == pytest.approx(floor_world, abs=1e-6)
        # the worktop's extent makes the room floor past it a truth drop: measured, with a
        # blind_disc footprint grid read (the fake marks no drop and frees nothing by rule)
        drops = r["metrics"]["grid.drops"]
        assert drops["n"] > 0 and drops["value"] == {"marked": 0.0, "free_by_rule": 0.0}
