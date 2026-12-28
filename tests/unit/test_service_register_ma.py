"""The MapAnything engine of a job's monocular frames (``mapping.register_ma``,
``OH_MY_SLAM_NONE_ENGINE=mapanything``): end to end through the Starlette app on the ray-cast
room (``tests.synth.room``), MapAnything played by ``FakeBackend.geometry_views`` (true relative
poses at ``mv_scale``), and its edges on ``Registration`` itself."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import register_ma, standpoint
from oh_my_slam.service import prior_first
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Job
from oh_my_slam.service.update import FrameWork, UpdateWork
from tests.fakes.service import FakeBackend, state
from tests.synth.room import base_pose, png_depth
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import CAM, dry, frames_for, room_to_map, shot
from tests.unit.test_service_prior_first import client as _client  # noqa: F401

K = Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240)


@pytest.fixture
def client(_client: Client, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:  # noqa: F811
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    yield _client


def ma_frames(c: Client, poses: list[np.ndarray], **kw: Any
              ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """Frames whose MapAnything poses are their true ones."""
    fr, files = frames_for(c, poses, **kw)
    for f, T in zip(fr, poses, strict=True):
        c.backend.mv_add(files[f["image"]], T)
    return fr, files


def test_engine_switch_and_monocular_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(prior_first.NONE_ENGINE_ENV, raising=False)
    assert prior_first.none_engine() == "mapanything"  # no external engine here (conftest)
    w = UpdateWork("m", [FrameWork(0, "a", "cam", b""),
                         FrameWork(1, "b", "cam", b"", depth=b"png"),
                         FrameWork(2, "c", "cam", b"")])
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "MapAnything")
    assert prior_first.monocular(w) == 2
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "geometric")
    assert prior_first.monocular(w) == 0
    assert prior_first.classes(w) == {"mono": 2, "depth": 1}
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "other")
    with pytest.raises(ValueError, match="expected one of"):
        prior_first.none_engine()


def test_a_map_turning_in_place(client: Client) -> None:
    """The origin by the geometric engine, the turn by unposed MapAnything calls aligned on
    the map's keyframes: its metres are not the map's (``mv_scale``). One standpoint: the frames
    are registered as a pure rotation about the origin's centre (map.md §1), MapAnything's
    centres (moved 4 cm) snapped to it, its rotations kept."""
    client.backend.mv_scale = 3.0
    poses = [base_pose(25.0 * k, offset=0.0) for k in range(6)]
    fr, files = ma_frames(client, poses, depth=False, height_above_floor_m=0.5)
    for T in poses[1:]:  # MapAnything places them off the standpoint
        bad = T.copy()
        bad[:3, 3] += np.array([0.04, 0.0, 0.0])
        client.backend.mv_pose[hashlib.sha256(shot(T)[0]).hexdigest()] = bad
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 6
    assert len(client.backend.mv_calls) == 2  # 5 frames, 4 per call
    assert job["timings_s"]["register"] > 0
    T0 = np.array(job["inputs"][0]["T_map_cam"])
    for i, T in zip(job["inputs"][1:], poses[1:], strict=True):
        rel_true = np.linalg.inv(poses[0]) @ T
        rel = np.linalg.inv(T0) @ np.array(i["T_map_cam"])
        cos = (np.trace(rel_true[:3, :3].T @ rel[:3, :3]) - 1) / 2
        assert np.degrees(np.arccos(min(1.0, cos))) < 0.5
        assert np.linalg.norm(rel[:3, 3] - rel_true[:3, 3]) < 0.02
    v = client.record("m")
    assert {f["method"] for f in v["frames"][1:]} == {"rotation"}
    assert job["quality"]["failed_checks"] == []
    # map.md §1: a rotation-only frame counts its rotation only, here none
    q = job["quality"]
    assert q["max_displacement_m"] is None and q["max_displacement_deg"] == 0.0
    h = client.get("/api/health", "Health")["timings"]
    assert h["registration_multiview_per_frame"]["count"] == 5
    assert h["checks_per_frame"]["source"] == "measured"


def test_monocular_frames_on_a_map_with_depth(client: Client) -> None:
    """Posed calls (the anchors spread) on a map with depth images: the monocular frames
    land at their true poses at the map's scale; one MapAnything misplaces is not confirmed by the map's depth."""
    client.backend.mv_scale = 2.5
    fr, files = ma_frames(client, [base_pose(0, -0.6), base_pose(0, 0.0), base_pose(0, 0.6)],
                          tag="a")
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    poses = [base_pose(0, -0.3), base_pose(0, 0.3)]
    nf, nfiles = ma_frames(client, poses, tag="n", depth=False)
    df, dfiles = ma_frames(client, [base_pose(5, 0.1)], tag="d")
    bad, bfiles = frames_for(client, [base_pose(0, 0.2)], tag="x", depth=False)
    wrong = base_pose(180, 0.2)
    client.backend.mv_pose[hashlib.sha256(bfiles["x0"]).hexdigest()] = wrong
    job = client.update("m", nf + df + bad, {**nfiles, **dfiles, **bfiles})
    assert job["state"] == "committed", job
    st = [(i["status"], i["reason"]) for i in job["inputs"]]
    assert st == [("registered", None)] * 3 + [("rejected", "no_overlap")]
    M = room_to_map(base_pose(0, -0.6))
    for i, T in zip(job["inputs"][:3], [*poses, base_pose(5, 0.1)], strict=True):
        assert np.linalg.norm(np.array(i["T_map_cam"])[:3, 3] - (M @ T)[:3, 3]) < 0.03
    assert job["scale_source"] == "depth"
    # MapAnything frames carry a displacement (0: committed at their image-only pose)
    assert job["quality"]["max_displacement_m"] == 0.0
    assert job["quality"]["max_displacement_deg"] == 0.0
    # their depth meets the cloud at the solve's error against the map, not at the sigma to its
    # origin (map.md §3); a frame registered on its depth, at its own sigma
    from oh_my_slam.mapping.anchored import AnchoredMap

    kfs = {k.name: k for k in AnchoredMap.load(state(client.service.store).mapper).keyframes}
    assert kfs["n0"].multi_view and kfs["n0"].sigma_pos_m >= 0.15
    assert kfs["n0"].solve_m < 0.01
    assert 0 < kfs["a1"].solve_m <= kfs["a1"].sigma_pos_m


def test_a_solve_s_error_is_its_anchors_residual(tmp_path: Path) -> None:
    """How far the call's stored views land from where the map has them; none with one."""
    truth = [base_pose(0, -0.6), base_pose(0, 0.0), base_pose(0, 0.6)]
    stored = _stored(tmp_path, truth)
    off = [T.copy() for T in truth]
    off[1][2, 3] += 0.3
    views = [register_ma.MvView(T, np.ones((4, 4), np.float32), np.eye(3)) for T in off]

    def solve_m(k: int) -> float:
        reg = register_ma.Registration(lambda *_: [], [], stored[:k])
        return reg._align(reg.pool, [], views[:k])[2][2]

    assert solve_m(1) == 0.0
    assert 0.1 < solve_m(3) < 0.3


def test_a_mapanything_pose_unconstrained_in_translation_counts_its_rotation(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1 "New-frame displacement": a frame whose image-only pose its anchors leave unconstrained in translation (below 1 px of two-view parallax against every
    one, ``AnchoredMap.unconstrained_against``) counts only its rotation, outside a standpoint
    too; with no keyframe for a reference, the reference constrains it."""
    from oh_my_slam.mapping.anchored import AnchoredMap

    fr, files = ma_frames(client, [base_pose(0, -0.6), base_pose(0, 0.0), base_pose(0, 0.6)],
                          tag="a")
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    asked: list[list[Any]] = []
    real = AnchoredMap.unconstrained_against

    def free(self: AnchoredMap, f: Any, feats: Any, R: Any, c: Any, used: list[Any]) -> bool:
        asked.append(used)
        assert not real(self, f, feats, R, c, [None])  # no keyframe: it constrains
        return True

    monkeypatch.setattr(AnchoredMap, "unconstrained_against", free)
    nf, nfiles = ma_frames(client, [base_pose(0, -0.3)], tag="n", depth=False)
    job = client.update("m", nf, nfiles)
    assert job["state"] == "committed" and job["inputs"][0]["status"] == "registered"
    assert asked and all(k is not None for k in asked[0])  # its anchors, keyframes
    assert job["quality"]["max_displacement_m"] is None
    assert job["quality"]["max_displacement_deg"] == 0.0


def test_frames_with_depth_record_their_residuals(client: Client) -> None:
    """map.md §2: each keyframe with a depth image records its residual against the map, so the
    map's scale_sigma_rel is no constant."""
    from oh_my_slam.mapping.anchored import AnchoredMap

    fr, files = ma_frames(client, [base_pose(0, 0.0)], tag="a")
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    nf, nfiles = ma_frames(client, [base_pose(0, -0.3), base_pose(0, 0.3)], tag="n")
    job = client.update("m", nf, nfiles)
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 2
    am = AnchoredMap.load(state(client.service.store).mapper)
    assert len(am.scale.depth_residuals.get("sensor", [])) >= 2


def test_too_close_and_a_new_map_without_origin(client: Client, tmp_path: Path) -> None:
    fr, files = ma_frames(client, [base_pose(0, -0.6), base_pose(0, 0.6)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    nf, nfiles = ma_frames(client, [base_pose(0, 0.0)], tag="n", depth=False)
    h = hashlib.sha256(nfiles["n0"]).hexdigest()
    client.backend.mono_depth[h] = np.full_like(client.backend.mono_depth[h], 0.1)
    job = client.update("m", nf, nfiles)
    assert (job["inputs"][0]["status"], job["inputs"][0]["reason"]) == ("rejected", "too_close")
    # nothing confirmed to register against: every frame is no_overlap
    from oh_my_slam.mapping.anchored import AnchoredMap

    am = AnchoredMap(tmp_path / "am")
    am.root.mkdir()
    work = type("W", (), {"name": "f", "camera_id": "cam", "index": 0})()
    run = prior_first._MaRun(
        None, am, [type("F", (), {"work": work})()], tmp_path,  # type: ignore[arg-type]
        standpoint.Pairs(), {}, Job("j", "m", 0.0), lambda: None)
    assert run.first() == [] and run.fuse_s == 0.0
    assert (run.got[0].status, run.got[0].reason) == ("rejected", "no_overlap")


def test_out_of_memory_shrinks_the_calls(client: Client) -> None:
    fr, files = ma_frames(client, [base_pose(0, x) for x in (-0.9, -0.3, 0.3, 0.9)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    client.backend.mv_oom = 4  # 4 anchors + 2, then + 1, then 2 anchors + 1
    nf, nfiles = ma_frames(client, [base_pose(0, -0.6), base_pose(0, 0.6)], tag="n",
                           depth=False)
    job = client.update("m", nf, nfiles)
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 2
    assert [len(c) for c in client.backend.mv_calls] == [6, 5, 3, 3]
    client.backend.mv_oom = 2  # no call fits
    nf, nfiles = ma_frames(client, [base_pose(0, 0.0)], tag="z", depth=False)
    job = client.update("m", nf, nfiles)
    assert job["state"] == "failed" and job["error"]["code"] == "out_of_memory"


def _stored(tmp_path: Path, poses: list[np.ndarray], depth: bool = True
            ) -> list[register_ma.Stored]:
    out = []
    for i, T in enumerate(poses):
        img, _, z = shot(T)
        p = tmp_path / f"s{i}.jpg"
        p.write_bytes(img)
        out.append(register_ma.Stored(f"s{i}", p, K, T, i,
                                      (lambda z=z: z.astype(np.float32)) if depth
                                      else (lambda: None)))
    return out


def test_registration_edges(tmp_path: Path) -> None:
    fb = FakeBackend()
    stored = _stored(tmp_path, [base_pose(0, -0.6), base_pose(0, 0.6)], depth=False)
    new = []
    for i, T in enumerate([base_pose(0, 0.0), base_pose(0, 0.2)]):
        img, _, z = shot(T)
        p = tmp_path / f"n{i}.jpg"
        p.write_bytes(img)
        h = hashlib.sha256(img).hexdigest()
        fb.mv_pose[h], fb.mono_depth[h] = T, z
        new.append(register_ma.New(i, p, K, features=10 if i else 400))
    for s in stored:
        h = hashlib.sha256(s.image.read_bytes()).hexdigest()
        fb.mv_pose[h], fb.mono_depth[h] = s.T, shot(s.T)[2]
    fb.mv_pose[hashlib.sha256(new[1].image.read_bytes()).hexdigest()] = base_pose(120, 0.2)

    def mv(images: list[Path], Ks: list[Intrinsics], poses: list[Any]) -> Any:
        return fb.geometry_views(images, Ks, poses, tmp_path)

    reg = register_ma.Registration(mv, new, stored)
    res = reg.run()
    # no stored depth: MapAnything's metres, its own depths of the call as references
    assert res.notes["calls"][0]["scale_source"] == "mapanything"
    assert res.placements[0].status == "registered"
    # few_features is only the checks' verdict (api.md §4): unplaced, no_overlap
    assert (res.placements[1].status, res.placements[1].reason) == ("rejected", "no_overlap")
    assert res.calls == 1 and res.views == 4
    # tested again from its first output, never inferred again: nothing new confirms it; a view
    # registered since that sees its depth where it put it does
    assert reg.recheck() == [] and set(reg.waiting) == {1}
    _, T, _, depth, Kd, _ = reg.waiting[1]
    reg.pool.append(register_ma._Posed("k", new[1].image, K, T, 9, lambda: (depth, Kd)))
    assert reg.recheck() == [1]
    assert reg.placements[1].status == "registered" and not reg.waiting and reg.calls == 1

    def down(images: list[Path], Ks: list[Intrinsics], poses: list[Any]) -> Any:
        raise ApiError("inference_unavailable", "down (test)")

    with pytest.raises(ApiError):
        register_ma.Registration(down, new[:1], stored).run()
    assert register_ma.median_depth(np.zeros((2, 2), np.float32)) is None
    assert register_ma.depth_ratio(np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32)) \
        is None
    assert register_ma._thumb(tmp_path / "missing.jpg") is None
    import cv2

    flat = tmp_path / "flat.png"
    cv2.imwrite(str(flat), np.full((24, 32), 90, np.uint8))
    assert float(np.abs(register_ma._thumb(flat)).sum()) == 0.0  # type: ignore[arg-type]
    r = register_ma.Registration(mv, [register_ma.New(9, tmp_path / "missing.jpg", K)], stored)
    assert len(r.anchors(r.new)) == 2  # no thumbnail: by recency
    assert register_ma.baseline([np.eye(4)]) == 0.0


def test_rotations_that_disagree_with_the_images_fail_the_hard_limit(
        client: Client) -> None:
    """map.md §4 rotation_inconsistent: an update whose committed relative
    rotations of overlapping neighbours disagree with their two-view rotations (MapAnything
    turns frames that moved, not one standpoint) is rejected by the hard limit."""
    poses = [base_pose(0, 0.25 * k - 0.5, 0.0) for k in range(4)]
    fr, files = ma_frames(client, poses, depth=False, height_above_floor_m=0.5)
    for k, T in enumerate(poses[1:], 1):
        bad = T.copy()
        bad[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, 0.3 * (-1) ** k]))[0] @ T[:3, :3]
        client.backend.mv_pose[hashlib.sha256(shot(T)[0]).hexdigest()] = bad
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "rejected", job
    assert job["quality"]["failed_checks"] == ["rotation_inconsistent"]


def test_a_dry_run_whose_every_image_is_too_close_is_certain(client: Client) -> None:
    """Each image is offered as the new map's origin in turn, never to the multi-view engine: the
    job rejects them all as the dry run says."""
    fr, files = ma_frames(client, [base_pose(0, -0.6), base_pose(0, 0.6)])
    for f in fr:
        files[f["depth"]] = png_depth(np.full((240, 320), 0.15, np.float32))
    rows = dry(client, "m", fr, files, cameras={"cam": CAM})["frames"]
    assert [r["predicted_reason"] for r in rows] == ["too_close"] * 2
    assert not any("prediction_uncertain" in r for r in rows)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "rejected" and [i["reason"] for i in job["inputs"]] == ["too_close"] * 2
    assert not client.backend.mv_calls
