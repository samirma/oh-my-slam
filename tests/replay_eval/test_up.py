"""Up recordings (evaluation.md): the conditions of map.md section 1 (Up), the angle, and the whole
measurement against the fake service."""

from __future__ import annotations

import dataclasses
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import replay_eval
import rpl_up as up
from PIL import Image
from rpl_api import ApiError
from rpl_episode import load_episode
from rpl_floorplan import FloorPlan, TruthObject
from rpl_layout import load_layout

from . import synth
from .fake_server import Config, Fake, Sim, tilt

CAM = {"fx": 40.0, "fy": 40.0, "cx": 31.5, "cy": 23.5, "width": 64, "height": 48}
ELEVATIONS = (60, 55, 65, 45, 45, 45, 50, 60, 45)
SIM = Sim(1.0, 60.0, (0.5, 0.2, 0.3))


def pose(k: int, down: float, height: float = 0.4) -> np.ndarray:
    """A camera on a circle around the origin, a step of 25 degrees for each ``k``."""
    a, e = math.radians(25 * k), math.radians(down)
    look = np.array([[math.cos(e), 0, math.sin(e)], [0, 1, 0], [-math.sin(e), 0, math.cos(e)]])
    return synth.make_T(synth.rot_z(a) @ look @ synth.R_BODY_OPT,
                        [-0.25 * math.cos(a), -0.25 * math.sin(a), height + 0.01 * k])


def grey(rows: np.ndarray) -> bytes:
    """An 8-bit PNG of ``rows``."""
    out = io.BytesIO()
    Image.fromarray(rows).save(out, "PNG")
    return out.getvalue()


def write(root: Path, name: str = "arm", elevations: tuple[int, ...] = ELEVATIONS) -> Path:
    """A recording folder, its request with the camera heights that such requests once had."""
    folder = root / name
    folder.mkdir(parents=True)
    poses = {f"v_{k:02d}": pose(k, e) for k, e in enumerate(elevations)}
    for k in poses:
        (folder / f"{k}.png").write_bytes(synth.png(64, 48))
    (folder / "mask.png").write_bytes(grey(np.zeros((48, 64), np.uint8)))
    (folder / "request.json").write_text(json.dumps({
        "cameras": {"c0": {**CAM, "ignore_mask": "mask.png"}},
        "frames": [{"name": k, "image": f"{k}.png", "camera_id": "c0",
                    "height_above_floor_m": T[2, 3], "height_sigma_m": 0.01}
                   for k, T in poses.items()]}))
    (folder / "judging_only_true_camera_poses.json").write_text(
        json.dumps({k: T.tolist() for k, T in poses.items()}))
    return folder


def config(folder: Path, **kw: Any) -> Config:
    poses = json.loads((folder / "judging_only_true_camera_poses.json").read_text())
    return Config(**{"sim": SIM, "files": {f"{k}.png": np.array(T) for k, T in poses.items()},
                     "durations": (0.0, 0.0, 0.0), **kw})


def evaluate(cfg: Config, root: Path, *extra: str, rc: int = 0) -> tuple[dict[str, Any], Fake]:
    out = root.parent / "r.json"
    with Fake(cfg) as fake:
        assert replay_eval.main(["--server", fake.url, "--up-recordings", str(root), "--out",
                                 str(out), "--wait-s", "1", *extra]) == rc
        assert not fake.maps  # every map is deleted again
    return json.loads(out.read_text()), fake


# ---- the whole measurement ----------------------------------------------------------------------
def test_a_recording_is_sent_twice_and_judged(tmp_path: Path, capsys: pytest.CaptureFixture[str]
                                              ) -> None:
    folder = write(tmp_path / "sets")
    res, fake = evaluate(config(folder), folder.parent)
    ov = res["overall"]
    assert ov["frame.up"]["status"] == "pass" and ov["frame.up"]["n"] == 2
    assert ov["frame.up"]["value"] == pytest.approx(0.0, abs=1e-4)
    for mid in ("contract.inputs", "contract.schema_valid", "contract.server_timing",
                "contract.updated_at_increases"):
        assert ov[mid]["value"] == 1.0, mid
    assert "locate.recall" not in ov  # only what a recording measures
    assert res["up_recordings"]["arm"]["maps"] == {
        k: {"state": "committed", "registered": 9, "up_deg": pytest.approx(0.0, abs=1e-4)}
        for k in ("as_recorded", "names_reversed")}
    # the same frames, the second time with their names in the opposite order, and no height
    first, second = fake.updates
    names = [f"v_{k:02d}" for k in range(9)]
    assert [f["name"] for f in first["frames"]] == names
    assert [f["name"] for f in second["frames"]] == names[::-1]
    assert [f["image"] for f in first["frames"]] == [f["image"] for f in second["frames"]]
    assert all(set(f) == {"name", "image", "camera_id"} for r in fake.updates for f in r["frames"])
    assert "arm: as_recorded: up" in capsys.readouterr().out


def test_a_map_whose_up_is_wrong_fails(tmp_path: Path) -> None:
    """The largest angle counts, whichever order gave it: the fake tilts only the map whose frames
    have their own names."""
    folder = write(tmp_path / "sets")
    for deg, status in ((4.9, "pass"), (5.1, "fail")):
        res, _ = evaluate(config(folder, tilt_deg=deg), folder.parent)
        assert res["overall"]["frame.up"]["value"] == pytest.approx(deg, abs=1e-4)
        assert res["overall"]["frame.up"]["status"] == status
    maps = res["up_recordings"]["arm"]["maps"]
    # v_04 keeps its name and its tilt in both orders: the median over the frames is not moved by it
    assert maps["names_reversed"]["up_deg"] == pytest.approx(0.0, abs=1e-4)


def test_a_map_that_does_not_meet_the_conditions_is_named_and_not_judged(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = write(tmp_path / "sets")
    # refused by name, so as recorded the frames v_00 .. v_03, reversed v_05 .. v_08
    lost = {f"v_{k:02d}": "no_overlap" for k in range(4)}
    res, _ = evaluate(config(folder, reject=lost), folder.parent)
    ov, maps = res["overall"], res["up_recordings"]["arm"]["maps"]
    assert maps["as_recorded"] == {"state": "committed", "registered": 5,
                                   "not_judged": "5 frames registered, fewer than 6"}
    assert "up_deg" not in maps["names_reversed"]
    assert ov["frame.up"]["status"] == "no_samples" and ov["frame.up"]["value"] is None  # no pass
    assert "arm: as_recorded: not judged: 5 frames registered" in capsys.readouterr().out
    # a job that fails registers none
    res, _ = evaluate(config(folder, fails=True), folder.parent)
    assert res["up_recordings"]["arm"]["maps"]["as_recorded"]["not_judged"].startswith("0 frames")
    assert res["overall"]["contract.unchanged_without_commit"]["value"] == 1.0


def test_what_a_run_needs_and_what_goes_wrong(tmp_path: Path) -> None:
    with pytest.raises(SystemExit,
                       match="--episodes, --up-recordings or --camera-recordings"):
        replay_eval.main(["--server", "http://127.0.0.1:1", "--out", str(tmp_path / "r.json")])
    empty = tmp_path / "none"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no recording in"):
        replay_eval.main(["--server", "x", "--out", "y", "--up-recordings", str(empty)])
    folder = write(tmp_path / "sets")
    (folder.parent / "broken").mkdir()
    res, _ = evaluate(config(folder), folder.parent)
    assert res["up_recordings"]["broken"]["error"].startswith("FileNotFoundError")
    assert res["overall"]["frame.up"]["status"] == "pass"  # the other recording is measured


def test_an_error_of_the_service_is_reported(tmp_path: Path) -> None:
    folder = write(tmp_path / "sets")
    out = tmp_path / "r.json"
    with Fake(config(folder, durations=(0.0, 0.0, 30.0))) as fake:
        assert replay_eval.main(["--server", fake.url, "--up-recordings", str(folder.parent), "--out",
                                 str(out), "--wait-s", "0.05", "--job-timeout-s", "0.1"]) == 1
    res = json.loads(out.read_text())
    assert "timed out" in res["up_recordings"]["arm"]["error"]
    assert "arm: error: " in replay_eval.summary_table(res)

    class Refusing:
        def call(self, *a: Any, **kw: Any) -> Any:
            raise ApiError(409, "map_busy", "an update runs", False)

    with pytest.raises(ApiError, match="map_busy"):
        up.measure(Refusing(), set(), up.load_recording(folder), "x-", up.Options())  # type: ignore[arg-type]


def test_send_update_checks_inputs_on_rejected_job() -> None:
    from rpl_metrics import Samples

    def fake_api(inputs: Any) -> Any:
        class Rejected:
            def call(self, method: str, *a: Any, **kw: Any) -> tuple[Any, Any]:
                if method == "POST":
                    return {"job_id": "j1", "state": "rejected", "updated_at": None,
                            "inputs": inputs}, {}
                raise ApiError(404, "map_not_found", "none", False)
        return Rejected()

    req = {"frames": [{"name": "a"}, {"name": "b"}]}
    # wrong order on a rejected job fails contract.inputs
    samples = Samples()
    bad_order = [{"name": "b", "status": "rejected", "T_map_cam": None},
                 {"name": "a", "status": "rejected", "T_map_cam": None}]
    up.send_update(fake_api(bad_order), "/api/maps/m", set(), req, [], up.Options(), None, samples)
    assert samples.values["contract.inputs"] == [0.0]
    assert samples.values["contract.unchanged_without_commit"] == [1.0]
    # empty inputs list (not null) also violates one entry per image
    empty_samples = Samples()
    up.send_update(fake_api([]), "/api/maps/m", set(), req, [], up.Options(), None, empty_samples)
    assert empty_samples.values["contract.inputs"] == [0.0]
    # null inputs (registration did not run) adds no contract.inputs sample
    null_samples = Samples()
    up.send_update(fake_api(None), "/api/maps/m", set(), req, [], up.Options(), None, null_samples)
    assert "contract.inputs" not in null_samples.values


# ---- the conditions -----------------------------------------------------------------------------
@pytest.fixture
def rec(tmp_path: Path) -> up.Recording:
    return up.load_recording(write(tmp_path))


def why(rec: up.Recording, but: int = 0, **kw: Any) -> str | None:
    """``unmet`` for ``rec`` with all its frames registered but the first ``but``."""
    r = dataclasses.replace(rec, **kw)
    return up.unmet(r, set(sorted(r.poses)[but:]))


def posed(rec: up.Recording, **down: float) -> dict[str, np.ndarray]:
    return {**rec.poses, **{f"{k}.png": pose(int(k[2:]), e) for k, e in down.items()}}


def test_the_conditions_on_the_registered_frames(rec: up.Recording) -> None:
    assert why(rec) is None
    # three frames at 55 to 65 degrees, both bounds included; one of them past a bound
    two = posed(rec, v_07=45)
    assert why(rec, poses=two) is None  # v_00 at 60, v_01 at 55, v_02 at 65
    steep = "fewer than 3 registered frames look at the surface at 55 to 65 degrees"
    assert why(rec, poses={**two, "v_01.png": pose(1, 54.9)}) == steep
    assert why(rec, poses={**two, "v_02.png": pose(2, 65.1)}) == steep
    assert why(rec, 1, poses=two) == steep  # a frame that is not registered does not count
    # six frames are enough, five are not
    assert why(rec, 3, poses=posed(rec, v_04=60, v_05=60)) is None
    assert why(rec, 4) == "5 frames registered, fewer than 6"
    # a gap between two halves
    away = {k: synth.make_T(synth.rot_z(math.radians(90 if int(k[2:4]) > 4 else 0)) @ T[:3, :3], T[:3, 3])
            for k, T in rec.poses.items()}
    assert why(rec, poses=away) == "steps of at most 30 degrees do not join the registered frames"
    gone = {k: T for k, T in rec.poses.items() if k != "v_03.png"}
    assert why(rec, poses=gone) == "v_03: no true pose"


def test_the_steps_join_at_thirty_degrees(rec: up.Recording) -> None:
    """Frames that look straight along a great circle, a step apart."""
    def turned(step: float) -> dict[str, np.ndarray]:
        out = {}
        for k, p in enumerate(sorted(rec.poses)):
            e = math.radians(60 if k < 3 else 60 - step * (k > 2))
            out[p] = pose(0, math.degrees(e))
        return out
    assert why(rec, poses=turned(30.0)) is None
    assert why(rec, poses=turned(30.1)) == \
        "steps of at most 30 degrees do not join the registered frames"


def test_a_third_of_every_images_pixels_shows_the_surface(rec: up.Recording) -> None:
    small = "v_00: the level surface is on less than a third of its pixels"

    def masked(share: float, own: float = 0.0) -> str | None:
        """``why`` with the first ``share`` of the rows ignored for the camera, and the last ``own`` of
        them for frame v_00."""
        rows = np.zeros((48, 64), np.uint8)
        rows[:round(48 * share)] = 255
        more = np.zeros((48, 64), np.uint8)
        more[48 - round(48 * own):] = 1
        parts = {**rec.parts, "mask.png": ("mask.png", "mask.png", grey(rows), "image/png"),
                 "own.png": ("own.png", "own.png", grey(more), "image/png")}
        frames = [{**f, "ignore_mask": "own.png"} if f["name"] == "v_00" else f
                  for f in rec.request["frames"]]
        return why(rec, parts=parts, request={**rec.request, "frames": frames})

    # with no surface in the truth: every pixel below the horizon that is not ignored
    assert masked(2 / 3) is None and masked(0.75) == small
    assert masked(1 / 3, 1 / 3) is None and masked(1 / 3, 0.42) == small  # either mask
    # a camera that looks above the horizon shows it on fewer
    assert why(rec, poses=posed(rec, v_03=-15)) == small.replace("v_00", "v_03")
    # a rejected frame counts too: every image must show it
    assert why(rec, 4, poses=posed(rec, v_00=-15)) == small


def test_the_surface_of_the_truth(rec: up.Recording) -> None:
    """Where the truth gives the surface, only its pixels count: inside its extent, hidden by no
    object of known size and by no wall, and below the camera."""
    small = "v_00: the level surface is on less than a third of its pixels"
    wide = np.array([[-5.0, -5.0], [5.0, 5.0]])
    assert why(rec, level_z=0.0) is None and why(rec, level_z=0.0, bounds=wide) is None
    assert why(rec, level_z=0.0, bounds=np.array([[-0.1, -0.1], [0.1, 0.1]])) == small
    assert why(rec, level_z=0.45) == small  # above the first cameras
    crate = TruthObject("crate", "crate", np.array([0.0, 0.0, 0.0]), size=np.array([0.6, 0.6, 0.1]),
                        origin="base")
    assert why(rec, level_z=0.0, objects=[crate]) == small
    assert why(rec, level_z=0.0, objects=[dataclasses.replace(crate, size=None)]) is None
    wall = FloorPlan(walls=[(np.array([-0.2, -5.0]), np.array([-0.2, 5.0]))])
    assert why(rec, level_z=0.0, plan=wall) == small


def test_the_angle_is_the_median_over_the_frames(rec: up.Recording) -> None:
    placed = {p: tilt(d) @ SIM.pose_to_map(rec.poses[p])
              for p, d in zip(sorted(rec.poses), (0, 1, 2, 3, 40), strict=False)}
    assert up.up_deg(rec, placed) == pytest.approx(2.0)


# ---- episodes -----------------------------------------------------------------------------------
def test_an_episode_whose_first_update_meets_them_counts(tmp_path: Path) -> None:
    from rpl_replay import Options, Replayer

    def recording(objects: list[TruthObject] | None = None, **kw: Any) -> up.Recording | None:
        r = Replayer(None, dataclasses.replace(ep, **{"worktop_z": None, **kw}), ["O1"], "m",  # type: ignore[arg-type]
                     Options())
        return up.of_episode(r, objects or [], None)

    syn = synth.build(tmp_path / "eps", sets=[synth.SetSpec("r1", "start", [
        (0.1 * k, 0, 0) for k in range(9)])])
    ep = load_episode(syn.root, load_layout(None))
    assert recording() is None  # its cameras look ahead
    sent = ep.frames(ep.events[0])
    for k, f in enumerate(sent):
        f.truth = pose(k, ELEVATIONS[k], 1.0)
    got = recording()
    assert got is not None and got.name == "e041-first-update" and got.level_z == ep.floor_z
    assert len(got.request["frames"]) == len(sent) and up.unmet(got, set(got.poses)) is None
    # the worktop, when that is what the images show; its top then hides the floor
    wide = np.array([[-9.0, -9.0], [9.0, 9.0]])
    got = recording(worktop_z=0.6, worktop_bounds=wide)
    assert got is not None and got.level_z == 0.6 and got.bounds is wide
    tiny = np.array([[-0.05, -0.05], [0.05, 0.05]])
    got = recording(worktop_z=0.6, worktop_bounds=tiny)
    assert got is not None and got.level_z == ep.floor_z
    assert [o.id for o in got.objects] == ["worktop"]
    assert recording(floor_z=None) is None
    assert recording(events=[]) is None
    sent[0].truth = None
    assert recording() is None


def test_an_episode_is_measured_as_a_recording_too(tmp_path: Path) -> None:
    root = tmp_path / "eps"
    syn = synth.build(root, sets=[synth.SetSpec("r1", "start", [(0.1 * k, 0, 0) for k in range(9)])])
    assert syn.root.is_dir()
    seen: list[str] = []

    def found(replayer: Any, objects: Any, plan: Any) -> up.Recording:
        seen.append(replayer.ep.id)
        return up.load_recording(folder)

    folder = write(tmp_path / "sets", "e041-first-update")
    cfg = config(folder, truth=syn.truth)
    with pytest.MonkeyPatch.context() as mp, Fake(cfg) as fake:
        mp.setattr(replay_eval, "of_episode", found)
        assert replay_eval.main(["--server", fake.url, "--episodes", str(root), "--out",
                                 str(tmp_path / "r.json"), "--wait-s", "1", "--no-probes"]) == 0
    res = json.loads((tmp_path / "r.json").read_text())
    assert seen == ["e041"] and res["overall"]["frame.up"]["n"] == 2
    assert list(res["up_recordings"]) == ["e041-first-update"]
