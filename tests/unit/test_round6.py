"""Round 6: the MapAnything path's distance limit and match graph, canonical order, the
duplicate pass of a held job, static content on textured frames, locate's height sigma and the
measurable pairs of the rotation check and standpoint groups."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import register_ma
from oh_my_slam.service import prior_first
from tests.fakes.service import state
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, in_map, new_map, shot
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import CAM, frames_for, room_to_map
from tests.unit.test_service_prior_first import client as _client  # noqa: F401


@pytest.fixture
def ma(_client: Client, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:  # noqa: F811
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    yield _client


def ma_frames(c: Client, poses: list[np.ndarray], **kw: Any
              ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    fr, files = frames_for(c, poses, **kw)
    for f, T in zip(fr, poses, strict=True):
        c.backend.mv_add(files[f["image"]], T)
    return fr, files


def _status(job: dict[str, Any]) -> dict[str, tuple[str, str | None]]:
    return {i["name"]: (i["status"], i["reason"]) for i in job["inputs"]}


def _poses(job: dict[str, Any]) -> dict[str, np.ndarray]:
    return {i["name"]: np.array(i["T_map_cam"]) for i in job["inputs"]
            if i["T_map_cam"] is not None}


# -- the MapAnything path ------------------------------------------------------------------------


def test_depth_agreement_never_overrides_too_close_on_mapanything(
        ma: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §4: MapAnything's agreeing depth points are no image feature inliers: a frame
    whose depth agrees (thousands of points) but whose scene lies within 0.30 m is rejected
    too_close."""
    fr, files = ma_frames(ma, [base_pose(0, 0.0)], tag="a")
    assert ma.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    run = register_ma.Registration.run

    def close(self: register_ma.Registration) -> register_ma.Result:
        res = run(self)
        for p in res.placements.values():
            p.scene_m = 0.2
        return res

    monkeypatch.setattr(register_ma.Registration, "run", close)
    nf, nfiles = ma_frames(ma, [base_pose(20, 0.0)], tag="n", depth=False)
    job = ma.update("m", nf, nfiles)
    assert _status(job) == {"n0": ("rejected", "too_close")}
    assert job["inputs"][0]["scene_distance_m"] == 0.2


def test_one_match_graph_over_both_engines(ma: Client) -> None:
    """map.md §2: a frame that only a MapAnything frame of the same job reaches is placed once
    that frame registers (one fixed point over both engines), whatever the request order."""
    fr, files = ma_frames(ma, [base_pose(0, 0.0)], tag="a")
    nf, nfiles = ma_frames(ma, [base_pose(40, 0.0)], tag="n", depth=False)
    pf, pfiles = ma_frames(ma, [base_pose(90, 0.0)], tag="p")
    out = []
    for name, order in (("m1", nf + pf), ("m2", pf + nf)):
        assert ma.update(name, fr, files, cameras={"cam": CAM})["state"] == "committed"
        job = ma.update(name, order, {**nfiles, **pfiles})
        assert _status(job) == {"n0": ("registered", None), "p0": ("registered", None)}, job
        out.append(_poses(job))
    for n, T in out[0].items():
        dp, dr = an.pose_residual(T, out[1][n])
        assert dp < 0.01 and dr < 0.3
    want = room_to_map(base_pose(0, 0.0)) @ base_pose(90, 0.0)
    assert np.linalg.norm(out[0]["p0"][:3, 3] - want[:3, 3]) < 0.03


def test_mapanything_standpoints_do_not_depend_on_the_request_order(ma: Client) -> None:
    """map.md §1, §2: a turn in place registered by MapAnything, shuffled: the same standpoint
    (centre and statuses), the same poses."""
    out = []
    poses = [base_pose(25.0 * k, offset=0.0) for k in range(5)]
    for name, order in (("s1", [0, 1, 2, 3, 4]), ("s2", [0, 3, 1, 4, 2])):
        fr, files = ma_frames(ma, [poses[k] for k in order], tag=name, depth=False,
                              height_above_floor_m=0.5)
        for f, k in zip(fr, order, strict=True):  # names in capture order whatever the order
            f["name"] = f"t{k}"
        job = ma.update(name, fr, files, cameras={"cam": CAM})
        assert job["state"] == "committed", job
        out.append(job)
    a, b = _poses(out[0]), _poses(out[1])
    assert _status(out[0]) == _status(out[1])
    for n, T in a.items():
        dp, dr = an.pose_residual(T, b[n])
        assert dp < 0.01 and dr < 0.3, n


# -- small pieces --------------------------------------------------------------------------------


def test_an_epipolar_fit_needs_its_minimum_of_matches() -> None:
    a = an.features(shot(base_pose(0))[0])
    b = an.features(shot(base_pose(10))[0])
    ib, ia = an.match(b.desc, a.desc)
    n = an.EPIPOLAR_MIN_MATCHES - 1
    few_a = an.Features(a.kps[ia[:n]], a.desc[ia[:n]])
    few_b = an.Features(b.kps[ib[:n]], b.desc[ib[:n]])
    assert an.epipolar(few_a, K, few_b, K) is None
    e = an.epipolar(a, K, b, K)
    assert e is not None and len(e.ua) >= an.EPIPOLAR_MIN_MATCHES


# -- canonical order -----------------------------------------------------------------------------


def test_a_map_starts_at_its_first_frame_by_name(tmp_path: Path) -> None:
    """map.md §1: the origin is the first frame in canonical name order."""
    m = new_map(tmp_path)
    pls = m.update([frame("f10", base_pose(20, pitch_deg=0.0), depth=False, mono=1.0),
                    frame("f2", base_pose(0, pitch_deg=0.0), depth=False, mono=1.0)])
    assert pls[1].method == "origin" and pls[0].method != "origin"


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_job_duplicate_is_the_later_frame_by_name(tmp_path: Path, order: tuple[int, int]
                                                    ) -> None:
    """api.md §4, map.md §2 step 6: one pose-duplicate pass after the registration fixed
    point, in canonical name order: of a pair the later-named frame is the duplicate, whatever
    the request order or the round it registered in; a stored keyframe always counts. The
    duplicate's keyframe is dropped and gives no content."""
    m = new_map(tmp_path)
    m.update([frame("s", base_pose(60)), frame("s1", base_pose(30))])
    fs = [frame("f10", base_pose(0)), frame("f2", base_pose(0)), frame("a", base_pose(60))]
    pls = m.update([fs[order[0]], fs[order[1]], fs[2]])
    got = {pl.name: (pl.status, pl.reason, pl.duplicate_of) for pl in pls}
    assert got == {"f2": ("registered", None, None), "f10": ("rejected", "duplicate", "f2"),
                   "a": ("rejected", "duplicate", "s")}
    assert sorted(k.name for k in m.keyframes) == ["f2", "s", "s1"]
    assert all(pl.keyframe is None for pl in pls if pl.status == "rejected")


def test_a_held_job_ends_with_one_duplicate_pass_over_both_engines(tmp_path: Path) -> None:
    """The geometric engine holds the job open for the other engine's frames
    (``update(hold=True)``): nothing is fused nor tested for duplicates until ``end_job``,
    which rejects the later-named frame of a pair across engines."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0)), frame("a1", base_pose(30))])
    n = len(m.cloud.keys)
    pls = m.update([frame("z", base_pose(15))], hold=True)
    assert pls[0].status == "registered" and len(m.cloud.keys) == n  # held
    T = in_map(m, base_pose(0), base_pose(15))
    b = frame("b", base_pose(15))  # the other engine's frame, named before z
    m.add(b, an.features(b.rgb), an.Placement("b", "registered", None, T, 0.01, 0.1, 500,
                                              "mapanything"),
          b.depth, K, "sensor", None)  # type: ignore[arg-type]
    dups, _ = m.end_job(pls, False)
    assert (dups["z"].reason, dups["z"].duplicate_of) == ("duplicate", "b")
    assert "z" not in {k.name for k in m.keyframes} and len(m.cloud.keys) > n


# -- static content ------------------------------------------------------------------------------


def test_static_content_on_textured_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1: frames of thousands of keypoints each (more than the old
    all-pairs bound) still lose the keypoints fixed across three frames turned pairwise beyond
    5°; the scene's keep."""
    rng = np.random.default_rng(3)
    fixed = rng.uniform(0, 300, (5, 2)).astype(np.float32)
    d = rng.random((5, 128)) + 0.01
    fd = np.round(np.sqrt(d / d.sum(1, keepdims=True)) * an.ROOTSIFT_QUANT).astype(np.uint8)
    # random descriptors match nothing: the frames' turns as given
    monkeypatch.setattr(an, "_pair_rotation", lambda fa, a, fb, b: 10.0)
    fs, prep = [], []
    for k in range(3):
        f = frame(f"t{k}", base_pose(10 * k))
        kps = np.vstack([rng.uniform(0, [K.width, K.height], (3000, 2)).astype(np.float32),
                         fixed])
        r = rng.random((3000, 128)) + 0.01
        desc = np.vstack([np.round(np.sqrt(r / r.sum(1, keepdims=True))
                                   * an.ROOTSIFT_QUANT).astype(np.uint8), fd])
        fs.append(f)
        prep.append(an._Prep(an.Features(kps, desc), None, False, None))
    an.static_content(fs, prep)
    for p in prep:
        assert len(p.feats.kps) == 3000
        assert not any(np.allclose(q, fixed[0]) for q in p.feats.kps)
    got = an.job_features(fs)  # the whole job's (both engines): set on each frame
    assert all(f.feats is g for f, g in zip(fs, got, strict=True))


def test_near_pairs() -> None:
    a = np.array([[0.0, 0.0], [10.0, 10.0], [2.5, 2.0]])
    b = np.array([[1.0, 1.0], [10.5, 9.0], [50.0, 50.0], [-1.0, 0.0]])
    ia, ib = an.near_pairs(a, b, 2.0)
    assert sorted(zip(ia.tolist(), ib.tolist(), strict=True)) == [(0, 0), (0, 3), (1, 1),
                                                                   (2, 0)]
    assert len(an.near_pairs(a, np.zeros((0, 2)), 2.0)[0]) == 0
    assert len(an.near_pairs(a, np.array([[100.0, 100.0]]), 2.0)[0]) == 0






def test_locate_takes_the_frame_s_own_height_sigma() -> None:
    """api.md §6: height_sigma is the locate frame's own when it carries one, even
    when the height is its camera's registered one."""
    from oh_my_slam.service import nav
    from oh_my_slam.service.cameras import Camera

    cam = Camera(160.0, 160.0, 160.0, 120.0, 320, 240, height_above_floor_m=0.5,
                 height_sigma_m=0.02)
    img = np.asarray(shot(base_pose(0))[0], np.uint8)
    fr = nav.LocateFrame("q", cam, img, None, None, 0.004)
    q, _ = nav._query(fr, 0.1, True)
    assert (q.camera_z, q.camera_z_sigma) == (pytest.approx(0.6), 0.004)
    fr = nav.LocateFrame("q", cam, img, None, None, None)
    q, _ = nav._query(fr, 0.1, True)  # never the camera's; the README default meanwhile
    assert (q.camera_z_sigma, q.camera_z_sigma_given) == (0.02, False)
    fr = nav.LocateFrame("q", Camera(160.0, 160.0, 160.0, 120.0, 320, 240), img, None, None,
                         0.004)
    assert nav._query(fr, 0.1, True)[0].camera_z is None  # no height at all


def test_mapanything_infers_each_frame_once_per_job(ma: Client) -> None:
    """A frame MapAnything places is inferred once per job; one it does not place is tested
    again against what registered since from its output (``Registration.recheck``) and
    inferred again only when the pool of anchors grew since its call (``retry``, round 7: the
    real sweeps lost frames their first call's anchors did not see), once per growth."""
    fr, files = ma_frames(ma, [base_pose(0, -0.6), base_pose(0, 0.0), base_pose(0, 0.6)],
                          tag="a")
    assert ma.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    nf, nfiles = ma_frames(ma, [base_pose(0, -0.3), base_pose(0, 0.3), base_pose(5, 0.1)],
                           tag="n", depth=False)
    bad, bfiles = frames_for(ma, [base_pose(0, 0.2)], tag="x", depth=False)
    import hashlib

    ma.backend.mv_pose[hashlib.sha256(bfiles["x0"]).hexdigest()] = base_pose(180, 0.2)
    ma.backend.mv_calls.clear()
    job = ma.update("m", nf + bad, {**nfiles, **bfiles})
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 3 + ["rejected"]
    stored = {p.name for p in (state(ma.service.store).mapper / an.KF_DIR).glob("*.jpg")}
    new = [n for call in ma.backend.mv_calls for n in call if n not in stored]
    # the first call infers the four; the one more infers x0 alone (its anchors: the frames
    # registered since), and nothing after it (the pool did not grow again)
    assert len(set(new)) == 4 and len(ma.backend.mv_calls) == 2, ma.backend.mv_calls
    assert ma.backend.mv_calls[1][-1] not in ma.backend.mv_calls[1][:-1]
    assert all(n in stored or n in ma.backend.mv_calls[0] for n in ma.backend.mv_calls[1])


@pytest.mark.parametrize("engine", ["mapanything", "geometric"])
def test_a_pure_turn_in_45_degree_steps_passes_the_rotation_check(
        _client: Client, monkeypatch: pytest.MonkeyPatch, engine: str) -> None:  # noqa: F811
    """The replay's real sweeps (about 45° steps, 7-8 frames, the camera ahead of the robot's
    axis, a few frames rejected): at true committed rotations the image-measured relative
    rotations were 1.5-6.2° off (the essential matrix of the best RANSAC sample, the
    rotation-only fit's absorbed translation), enough for rotation_inconsistent on real noise.
    The refined relative pose (``standpoint.refined_rotation``) agrees within 2°.
    Each measured pair is logged (``standpoint.measured``). Its eight adjacent pairs close one
    cycle, so only the weakest has a chain: a pair both of whose frames' pairs have none is
    outside the pair limits (P28b); every measurable pair is checked here (``judged``)."""
    from oh_my_slam.mapping import standpoint as sp
    from tests.fakes.service import plain

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, engine)
    got: list[sp.PairCheck] = []
    real = sp.judged

    def logged(views: Any, pairs: Any) -> list[sp.Judged]:
        out = real(views, pairs)
        if not any(v.stored for v in views):  # the rotation check's (the joins' have stored)
            for g in out:
                v, w = views[g.i], views[g.j]
                got.append(sp.PairCheck(v.name, w.name, an.rot_deg((v.R.T @ w.R).T @ g.tv.R_ab),
                                        g.tv.inliers, g.tv.share, g.tv.parallax))
        return out

    monkeypatch.setattr(sp, "judged", logged)
    poses = [base_pose(45.0 * k, offset=0.1) for k in range(8)]
    fr, files = ma_frames(_client, poses, depth=False, height_above_floor_m=0.5)
    for k in (3, 6):  # rejected frames never enter the check
        files[f"w{k}"] = plain(320, 240)
        fr.append({"name": f"f{k}x", "image": f"w{k}", "camera_id": "cam"})
    job = _client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["quality"]["failed_checks"] == [], job["quality"]
    # the rotation plan (which leaves nothing out here) and the check judge the same pairs
    assert len(got) == 16 and [(c.a, c.b, round(c.deg, 6)) for c in got[:8]] == [
        (c.a, c.b, round(c.deg, 6)) for c in got[8:]]
    del got[8:]
    assert len(got) == 8 and {c.a for c in got} | {c.b for c in got} == {f"f{k}" for k in range(8)}
    # the refined rotations vary a little with the RANSAC samples drawn (OpenCV's global random
    # state, which earlier tests advance): within 3.5 deg of the truth here, far inside the 10 deg
    # pair limit, against 3.9 and 6.2 deg before the refinement (2.3 deg on the geometric engine
    # while the floor check's own depth scale reached registration, oms/2.4; 3.1 deg since it is
    # the content's only and registration lifts at k, P26-2)
    deg = sorted(c.deg for c in got)
    assert deg[-1] < 3.5 and float(np.median(deg)) < 0.8, got
