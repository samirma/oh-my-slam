"""Round 17: the depth-consistency hard limit and ``quality.depth_pairs``; the parallax choice for
rotated hypotheses when the measured parallax is plausible; the two-view parallax of a turn in
place on a repeating texture; a not-judged frame's sent height gives no scale evidence from its
own depth, and its depth lifts no later frame (map.md §1, §2, §4; api.md §4). The scene: an empty
rectilinear room whose walls repeat every 2 m, seen by the client's narrow camera (52 deg) turning
in place in 26.5 deg steps."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import standpoint as sp
from tests.synth.room import Room, base_pose, jpeg, png_depth, render
from tests.unit.test_service_api import client as old  # noqa: F401
from tests.unit.test_service_prior_first import client  # noqa: F401

K = Intrinsics(655.8, 655.8, 320.0, 240.0, 640, 480)  # the client's camera: 52 deg wide
N = 8
CAM = {"fx": K.fx, "fy": K.fy, "cx": K.cx, "cy": K.cy, "width": K.width, "height": K.height}


def _poses(yaw0: float = -53.0) -> list[np.ndarray]:
    return [base_pose(yaw0 + 26.5 * i, -0.3, 0.37, 0.5, -0.0436, 0.0) for i in range(N)]


POSES = _poses()


@functools.cache
def _room(period: float) -> Room:
    return Room(floor="tiles", boxes=[], walls="periodic", wall_period=period)


@functools.cache
def _shot(period: float, i: int) -> tuple[an.Features, np.ndarray, np.ndarray]:
    rgb, z = render(_room(period), POSES[i], K)
    return an.features(rgb), z.astype(np.float32), rgb


def _view(period: float, i: int, depth: bool = True) -> sp.View:
    f, z, _ = _shot(period, i)
    T = POSES[i]
    return sp.View(f"f{i}", K, f, T[:3, :3].copy(), T[:3, 3].copy(), False, i,
                   depth=(lambda: (z, K)) if depth else None)


def _rel(i: int, j: int) -> np.ndarray:
    return np.linalg.inv(POSES[i]) @ POSES[j]


def _frames(c: Any, period: float, idx: list[int]
            ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    frames, files = [], {}
    for i in idx:
        _, z, rgb = _shot(period, i)
        img = jpeg(rgb)
        c.backend.mono_depth[hashlib.sha256(img).hexdigest()] = z
        files[f"f{i}"], files[f"f{i}d"] = img, png_depth(z)
        frames.append({"name": f"f{i}", "image": f"f{i}", "depth": f"f{i}d", "camera_id": "cam",
                       "height_above_floor_m": 0.5})
    return frames, files


def _errors(job: dict[str, Any]) -> list[tuple[str, float, float]]:
    """Each registered frame's rotation (deg) and position (m) error relative to the first."""
    reg = [(k, i) for k, i in enumerate(job["inputs"]) if i["status"] == "registered"]
    k0, i0 = reg[0]
    T0 = np.array(i0["T_map_cam"])
    out = []
    for k, i in reg[1:]:
        rel = np.linalg.inv(T0) @ np.array(i["T_map_cam"])
        tr = np.linalg.inv(POSES[k0]) @ POSES[k]
        out.append((i["name"], an.rot_deg(tr[:3, :3].T @ rel[:3, :3]),
                    float(np.linalg.norm(tr[:3, 3] - rel[:3, 3]))))
    return out


# -- the two-view parallax of a turn in place on a repeating texture ----------------


def test_a_turn_in_place_measures_its_parallax_on_a_repeating_wall() -> None:
    """The adjacent turns f1-f2 and f5-f6 of the 2 m room: their largest epipolar consensus
    takes the walls' period-shifted matches with it (a turn in place satisfies every essential
    matrix), whose median read 365 and 545 px; the rotation-only consensus (over 40 % of the
    inliers, one standpoint) now measures the pair: about 0.5 px, as the true pose predicts."""
    for i in (1, 5):
        tv = sp.two_view(_view(2.0, i, False), _view(2.0, i + 1, False))
        assert tv is not None and tv.parallax < sp.PARALLAX_MAX_PX, (i, tv.parallax)
    # a moving base keeps its parallax: the rotation-only consensus is no standpoint there
    room = Room()
    T = [base_pose(0.0, -0.3 + 0.25 * k, 0.37, 0.5) for k in range(2)]
    shots = [render(room, t, K) for t in T]
    a, b = (sp.View(f"m{k}", K, an.features(s[0]), t[:3, :3], t[:3, 3]) for k, (s, t) in
            enumerate(zip(shots, T, strict=True)))
    tv = sp.two_view(a, b)
    assert tv is not None and tv.parallax > 20.0


def test_turn_parallax_pieces() -> None:
    """``turn_parallax``: the whole median below the standpoint bound, or a rotation-only
    consensus too small (``CHECK_MIN_INLIERS``, ``TURN_MIN_SHARE``) or itself no standpoint,
    keeps the whole median; otherwise the consensus's."""
    assert sp.TURN_MIN_SHARE == an.SUPPORT_MIN == 0.25
    px = np.r_[np.full(300, 0.5), np.full(400, 400.0)]
    rot = np.r_[np.ones(300, bool), np.zeros(400, bool)]
    assert sp.turn_parallax(px, rot) == 0.5
    assert sp.turn_parallax(np.full(10, 0.4), np.ones(10, bool)) == 0.4  # a standpoint already
    small = np.r_[np.ones(90, bool), np.zeros(610, bool)]
    assert sp.turn_parallax(px, small) == 400.0  # below 100
    few = np.r_[np.full(150, 0.5), np.full(650, 400.0)]
    assert sp.turn_parallax(few, np.r_[np.ones(150, bool), np.zeros(650, bool)]) == 400.0
    moving = np.r_[np.full(300, 8.0), np.full(400, 50.0)]
    assert sp.turn_parallax(moving, rot) == 50.0  # its consensus is no standpoint


# -- the parallax separates rotated hypotheses when plausible ---------------------------


def test_the_rotated_pick_pieces() -> None:
    """``parallax_plausible`` (README "Symmetric scenes": the measured parallax at most
    ``PARALLAX_PLAUSIBLE_MARGIN`` = 2 x the largest the hypotheses predict), ``rotated_pick``
    (plausible, then the first matching hypothesis when those matching are one geometry)
    and ``one_geometry``."""
    assert an.PARALLAX_PLAUSIBLE_MARGIN == 2.0
    assert an.parallax_plausible(0.7, [0.5, 130.0]) and an.parallax_plausible(260.0, [None, 130.0])
    assert not an.parallax_plausible(437.0, [0.5, 130.0])
    assert not an.parallax_plausible(1.0, [None, None])
    I3 = np.eye(3)
    R90 = an.exp_so3(np.array([0.0, np.radians(90.0), 0.0]))
    c = [np.zeros(3), np.array([2.0, 0.0, 0.0]), np.zeros(3)]
    assert an.rotated_pick(0.7, [0.5, 130.0, None], [I3, R90, R90], c) == 0
    assert an.rotated_pick(120.0, [0.5, 130.0, None], [I3, R90, R90], c) == 1
    assert an.rotated_pick(437.0, [0.5, 130.0, None], [I3, R90, R90], c) is None  # implausible
    assert an.rotated_pick(0.7, [0.5, 1.2, None], [I3, R90, R90], c) is None  # both match
    assert an.rotated_pick(50.0, [0.5, 130.0, None], [I3, R90, R90], c) is None  # none matches
    assert an.one_geometry([], [I3], [c[0]]) is None
    assert an.one_geometry([0, 2], [I3, R90, I3], c) == 0
    assert an.one_geometry([0, 2], [I3, R90, R90], c) is None  # same place, turned
    assert an.one_geometry([0, 1], [I3, I3, I3], c) is None  # twins


def _rotated(monkeypatch: pytest.MonkeyPatch, poses: list[np.ndarray],
             measured: float | None = None) -> sp.TwoView | None:
    """``two_view`` of the 2 m room's turn f0-f1 whose hypotheses (its largest consensus,
    repeated) the depth images all confirm at the metric relative poses ``poses``."""
    a, b = _view(2.0, 0), _view(2.0, 1)
    e = an.epipolar(a.feats, a.K, b.feats, b.K)
    assert e is not None
    ok = an.DepthCounts(100, 100, 0, 0, 0)
    monkeypatch.setattr(sp, "depth_check", lambda *x, **k: (True, ok, ok))
    monkeypatch.setattr(sp, "epipolar_hypotheses", lambda *x, **k: iter([e] * len(poses)))
    it = iter(poses)
    monkeypatch.setattr(sp, "depth_pose",
                        lambda *x: sp.DepthPose(next(it).copy(), 50, 60, "ransac", 0.0))
    if measured is not None:
        monkeypatch.setattr(sp, "turn_parallax", lambda *x: measured)
    return sp.two_view(a, b)


def test_rotated_hypotheses_are_separated_by_a_plausible_parallax(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1 "Symmetric scenes": two depth-confirmed hypotheses 90 deg apart (the
    turn in place and a lattice pose 2.75 m away): the pair takes the one whose predicted
    parallax matches its measured one, whichever comes first; a measurement far above what the
    hypotheses' baselines and depths allow (implausible), or one both match, leaves the pair
    ambiguous."""
    true = _rel(0, 1)
    lattice = true.copy()
    lattice[:3, :3] = an.exp_so3(np.array([0.0, np.radians(90.0), 0.0])) @ true[:3, :3]
    lattice[:3, 3] += np.array([2.2, 0.0, 1.6])
    for order, want in (([true, lattice], 1), ([lattice, true], 2)):
        tv = _rotated(monkeypatch, order)
        assert tv is not None and tv.measurable and not tv.ambiguous and tv.hyp == want
        assert an.rot_deg(tv.R_ab.T @ true[:3, :3]) < 0.01
    tv = _rotated(monkeypatch, [true, lattice], measured=5000.0)  # implausible
    assert tv is not None and tv.ambiguous and not tv.measurable
    monkeypatch.setattr(sp, "predicted_parallax", lambda *x: 1.0)
    tv = _rotated(monkeypatch, [true, lattice])  # both match
    assert tv is not None and tv.ambiguous


def test_the_real_room_pair_takes_its_true_pose() -> None:
    """The 2 m room's f0-f1 (hyp 1 the turn in place, 0.7 px measured,
    0.5 predicted; hyp 2 a lattice pose 63 deg, 130 px predicted): the pair is measured at its
    true rotation."""
    tv = sp.two_view(_view(2.0, 0), _view(2.0, 1))
    assert tv is not None and tv.measurable and not tv.ambiguous
    assert an.rot_deg(_rel(0, 1)[:3, :3].T @ tv.R_ab) < 0.5


def test_mapanythings_gate_separates_rotated_candidates() -> None:
    """``standpoint.places`` (map.md §2 step 2): a candidate pose 90 deg from the pair's
    confirmed fit is placed only when the parallax picks it (plausibly): never when the fit
    matches, the candidate's prediction is missing, or the measurement is implausible."""
    a, b = _view(2.0, 0), _view(2.0, 1)
    pairs = sp.Pairs()
    tv = pairs.get(a, b)
    assert tv is not None and tv.measurable and tv.t_m is not None and tv.measured_px is not None
    turned = _rel(0, 1).copy()
    turned[:3, :3] = an.exp_so3(np.array([0.0, np.radians(90.0), 0.0])) @ turned[:3, :3]
    turned[:3, 3] += np.array([2.0, 0.0, 1.0])
    assert not sp.places(a, b, turned, pairs)  # the parallax picks the fit
    key = ("f0", "f1")
    pairs.fits[key] = dataclasses.replace(tv, predicted_px=100.0, measured_px=1500.0)
    real = sp.predicted_parallax
    try:
        sp.predicted_parallax = lambda *x: 1500.0  # type: ignore[assignment]
        assert sp.places(a, b, turned, pairs)  # the candidate's prediction matches
        pairs.fits[key] = dataclasses.replace(tv, predicted_px=1.0, measured_px=5000.0)
        sp.predicted_parallax = lambda *x: 1.0  # type: ignore[assignment]
        assert not sp.places(a, b, turned, pairs)  # implausible
    finally:
        sp.predicted_parallax = real  # type: ignore[assignment]


def test_the_geometric_gate_separates_rotated_candidates(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """``AnchoredMap.depth_confirms`` (map.md §2 step 2): a candidate pose that a reference
    confirms with another confirmed one 90 deg away: the parallax decides when plausible; the pose picked is
    placed (its twins then judged as before), one picked over it replaces it once refined on all
    the frame's correspondences when it holds, and nothing separating them places it in
    neither."""
    from tests.unit.test_anchored import frame, new_map

    am = new_map(tmp_path)
    am.update([frame("a", base_pose(0.0)), frame("b", base_pose(20.0))])
    R90 = an.exp_so3(np.array([0.0, np.radians(90.0), 0.0]))
    state: dict[str, Any] = {"m": 0.5, "p": [0.5, 300.0], "twin": False}

    def amb(self: Any, f: Any, T: Any, own: Any, corr: Any, cands: Any, j: int, ref: Any,
            twin: Any, turned: Any) -> float | None:
        turned.append(an.Solve(R90 @ T[:3, :3], T[:3, 3] + np.array([2.0, 0.0, 0.0]),
                               np.eye(6) * 1e-6, np.ones(len(corr.uv), bool)))
        if state["twin"]:
            twin.append(an.Solve(T[:3, :3].copy(), T[:3, 3] + np.array([0.0, 1.0, 0.0]),
                                 np.eye(6) * 1e-6, np.ones(len(corr.uv), bool)))
        return 90.0

    monkeypatch.setattr(an.AnchoredMap, "_ambiguous", amb)
    def parallax(self: Any, *x: Any) -> tuple[float, list[float]]:
        if state["p"] == "by rotation":  # turned candidates 300 px, the rest (twins) 0.5 px
            return state["m"], [0.5 if an.rot_deg(x[4][0].R.T @ p.R) < 10.0 else 300.0
                                for p in x[4]]
        return state["m"], list(state["p"][:len(x[4])])

    monkeypatch.setattr(an.AnchoredMap, "_twin_parallax", parallax)
    assert am.update([frame("c", base_pose(10.0))])[0].status == "registered"
    state["p"] = [0.5, 0.6]  # nothing separates them
    assert am.update([frame("d", base_pose(5.0))])[0].status == "rejected"
    state["m"], state["p"] = 2000.0, [0.5, 300.0]  # implausible
    assert am.update([frame("e", base_pose(15.0))])[0].status == "rejected"
    # the parallax picks its pose over the turned one, then its twins (both 0.5 px): neither
    state["m"], state["p"], state["twin"] = 0.5, "by rotation", True
    assert am.update([frame("i", base_pose(12.0))])[0].status == "rejected"


# -- the depth-consistency hard limit and quality.depth_pairs ------------------------


def _kf(name: str, T: np.ndarray, sigma: float = 0.01, kind: str = "sensor") -> an.Keyframe:
    return an.Keyframe(name, name, "cam", K, T.copy(), sigma, 0.1, kind)


def test_depth_pairs_pieces() -> None:
    """``depth_pairs``: each new view with every later one that can share a view (``close``),
    the names in canonical order, the counts at the committed relative pose with the margin
    ``SENSOR_DEPTH_TOL`` x depth + 3 x the combined committed position sigma, failing under the
    depth confirmation's count and threshold in either direction; a direction with fewer than
    ``MIN_AGREEING`` counted points has a null ratio; ``depth_counts``' margin widens both the
    agreement and the see-through band."""
    z = [_shot(2.0, i)[1] for i in range(4)]
    truth = [(_kf(f"f{i}", POSES[i]), (z[i], K)) for i in range(4)]
    got = sp.depth_pairs(truth, 4)
    assert got and all(not p.fails for p in got)
    rows = [p.row() for p in got]
    assert {(r["a"], r["b"]) for r in rows} >= {("f0", "f1"), ("f1", "f2")}
    assert all(set(r) == {"a", "b", "agree_ratio_ab", "agree_ratio_ba", "fails", "outcome"}
               for r in rows)
    # f3 committed 90 deg off about its own centre: it contradicts the views it now overlaps
    R = an.exp_so3(np.array([0.0, 0.0, np.radians(-90.0)])) @ POSES[3][:3, :3]
    off = [*truth[:3], (_kf("f3", an.pose(R, POSES[3][:3, 3])), (z[3], K))]
    bad = [p for p in sp.depth_pairs(off, 4) if p.fails]
    assert bad and all("f3" in (p.a, p.b) for p in bad)
    # in canonical order whichever comes first; the margin of the committed sigmas
    rev = sp.depth_pairs([truth[1], truth[0]], 2)
    assert [(p.a, p.b) for p in rev] == [("f0", "f1")]
    loose = sp.depth_pairs([(_kf("f0", POSES[0], 0.5), (z[0], K)), truth[1]], 2)
    assert loose[0].margin_m == pytest.approx(3.0 * np.hypot(0.5, 0.01))
    far = an.pose(POSES[1][:3, :3], POSES[1][:3, 3] + np.array([20.0, 0.0, 0.0]))
    assert sp.depth_pairs([truth[0], (_kf("f9", far), (z[1], K))], 2) == []  # not close
    # only the first ``new`` are paired with the later ones: stored ones with each other not
    assert sp.depth_pairs([truth[0], truth[1], truth[2]], 0) == []
    few = an.DepthCounts(100, 10, 5, 0, 85)
    p = sp.DepthPair("a", "b", few, an.DepthCounts(100, 50, 0, 0, 50), 0.0)
    assert p.row()["agree_ratio_ab"] is None and p.row()["agree_ratio_ba"] == 1.0 and not p.fails
    p = sp.DepthPair("a", "b", an.DepthCounts(100, 40, 0, 0, 60),
                     an.DepthCounts(100, 40, 20, 0, 40), 0.0)
    assert p.fails and p.row()["agree_ratio_ba"] == pytest.approx(0.6667, abs=1e-4)
    A = an.DepthRef(np.eye(4), np.full((8, 8), 2.0, np.float32), K.resized(8, 8).K())
    B = an.DepthRef(an.pose(np.eye(3), np.array([0.0, 0.0, 0.3])),
                    np.full((8, 8), 2.0, np.float32), K.resized(8, 8).K())
    assert an.depth_counts(A, B, 0.1).through > 0
    assert an.depth_counts(A, B, 0.1, 0.2).through == 0
    assert an.depth_counts(A, B, 0.1, 0.2).agree == an.depth_counts(A, B, 0.1, 0.2).points - \
        an.depth_counts(A, B, 0.1, 0.2).outside


def test_depth_consistency_pairs_registered_sensor_frames_only(tmp_path: Any) -> None:
    """``depth_consistency``: the update's registered frames (their keyframes) with each other
    and with the stored keyframes, sensor depth only; a rejected or monocular frame is never
    paired, and without such a frame nothing is evaluated."""
    from tests.unit.test_anchored import frame, new_map

    am = new_map(tmp_path)
    pls = am.update([frame("a", base_pose(0.0)), frame("b", base_pose(15.0))])
    bad, rows = sp.depth_consistency(am, pls)
    assert not bad and [(r["a"], r["b"]) for r in rows] == [("a", "b")]
    more = am.update([frame("c", base_pose(30.0)), frame("m", base_pose(20.0), depth=False)])
    bad, rows = sp.depth_consistency(am, more)
    assert not bad and {(r["a"], r["b"]) for r in rows} == {("a", "c"), ("b", "c")}
    # the job's resolution rows are reported with its committed poses' pairs
    assert sp.depth_consistency(am, [])[1] == rows
    am.depth_rows = {}
    assert sp.depth_consistency(am, []) == (False, [])
    rejected = dataclasses.replace(pls[0], status="rejected")
    assert sp.depth_consistency(am, [rejected]) == (False, [])
    # a committed view turned 10-45 deg off the stored ones fails the update; turned 60 deg in
    # this box room it overlaps them little and contradicts 72 points at 0.88, below the support
    # a contradiction needs (README "Contradiction support")
    kf = am.keyframe(more[0].keyframe or "")
    assert kf is not None
    R0 = kf.T[:3, :3].copy()
    for deg, fails in ((10.0, True), (45.0, True), (60.0, False)):
        kf.T = an.pose(an.exp_so3(np.array([0.0, 0.0, np.radians(deg)])) @ R0, kf.centre)
        bad, rows = sp.depth_consistency(am, more)
        assert bad == fails and any(r["fails"] for r in rows) == fails


def _no_rotated_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two confirmed hypotheses (or candidates) 10 deg or more apart are always
    ambiguous (the parallax never separates them): the 2 m room's turn then locks onto the
    walls' lattice, 90 deg off (diag-lattice)."""
    monkeypatch.setattr(an, "rotated_pick", lambda *x: None)
    monkeypatch.setattr(sp, "rotated_pick", lambda *x: None)


def test_a_lattice_locked_turn_is_depth_inconsistent(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """map.md §4 "Depth consistency" ("Whole-update rejection"): the 2 m
    room's turn registered whole through a lattice pose (every measured pair
    agrees with it, the rotation check passes), its frames 90 deg off the first: their committed
    views contradict the first one's depth. f0, f3 and f4 fail their pairs and f1, f2, f5, f6
    rested only on them: 7 of the 7 frames registered in the first registration (f7 registers
    only in a re-run), more than half, so the job is rejected
    ``depth_inconsistent`` and commits nothing (a share of 0.4 likewise); its dry run predicts
    it, and ``quality.depth_pairs`` shows the pairs that contradict, as that round decided them
    (``applied`` false). With a share the rejected frames cannot cross (1.0) the frames are
    rejected and f7 alone commits."""
    from oh_my_slam.service import prior_first
    from tests.unit.test_service_prior_first import dry

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "geometric")
    _no_rotated_choice(monkeypatch)
    frames, files = _frames(client, 2.0, list(range(N)))
    pred = dry(client, "m", frames, files, cameras={"cam": CAM})
    job = client.update("m", frames, files, cameras={"cam": CAM})
    q = job["quality"]
    assert job["state"] == "rejected" and "depth_inconsistent" in q["failed_checks"], q
    assert max(r for _, r, _ in _errors(job)) > 80.0  # the lattice commit it refuses
    bad = [r for r in q["depth_pairs"] if r["fails"]]
    assert bad and {(r["outcome"], r["applied"]) for r in bad} == {("frame_rejected", False)}
    assert any(min(x for x in (r["agree_ratio_ab"], r["agree_ratio_ba"]) if x is not None)
               < an.DEPTH_CONFIRM_AGREEMENT for r in bad)
    assert "depth_inconsistent" in pred["quality"]["failed_checks"]
    assert pred["quality"]["depth_pairs"] == q["depth_pairs"]
    assert job["timings_s"]["depth_consistency"] < 1.0
    assert client.http.get("/api/maps/m").status_code == 404
    monkeypatch.setattr(sp, "DEPTH_REJECT_MAX_SHARE", 0.4)
    job = client.update("m", frames, files, cameras={"cam": CAM})
    assert job["state"] == "rejected" and "depth_inconsistent" in job["quality"]["failed_checks"]
    assert client.http.get("/api/maps/m").status_code == 404
    # a share they do not cross: the lattice frames are rejected, f7 alone commits
    monkeypatch.setattr(sp, "DEPTH_REJECT_MAX_SHARE", 1.0)
    job = client.update("m", frames, files, cameras={"cam": CAM})
    st = {i["name"]: i for i in job["inputs"]}
    assert job["state"] == "committed", job["quality"]
    assert {n for n, i in st.items() if i["reason"] == "depth_inconsistent"} == {
        f"f{i}" for i in range(7)}
    assert set(st["f3"]["depth_inconsistent_with"]) == {"f0"}
    names = [f["name"] for f in client.record("m")["frames"]]
    assert names == ["f7"]


def test_the_room_turn_commits_with_its_true_rotations(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The same turn with the parallax choice and the turn-in-place parallax: the frames
    are registered at their true rotations, no pair contradicts (the pairs listed, none
    failing), and the job commits."""
    from oh_my_slam.service import prior_first

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "geometric")
    frames, files = _frames(client, 2.0, list(range(N)))
    job = client.update("m", frames, files, cameras={"cam": CAM})
    q = job["quality"]
    assert job["state"] == "committed", q
    assert "depth_inconsistent" not in q["failed_checks"]
    assert q["depth_pairs"] and not any(r["fails"] for r in q["depth_pairs"])
    assert all(r <= 1.0 for _, r, _ in _errors(job))
    assert all(r["a"] < r["b"] for r in q["depth_pairs"])
    assert any(r["agree_ratio_ab"] is not None for r in q["depth_pairs"])


# -- a frame the floor check does not judge ----------------------------------------------------------


def test_a_not_judged_frame_gives_no_height_evidence_from_its_own_depth(
        tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2: a monocular frame the floor check would not judge keeps its sent height
    for its own pose only: no camera-height evidence from its own depth."""
    from tests.unit.test_anchored import frame, new_map

    m = new_map(tmp_path)
    m.update([frame("a", base_pose(0.0, pitch_deg=0.0), depth=False, mono=1.3,
                    height=0.5)])
    n = len(m.scale.heights)
    monkeypatch.setattr(an.AnchoredMap, "floor_check",
                        lambda self, *a: an.FloorCheck(judged=False))
    m.update([frame("b", base_pose(30.0, pitch_deg=0.0), depth=False, mono=1.3,
                    height=0.5)])
    assert len(m.scale.heights) == n


def test_an_unjudged_keyframe_lifts_no_later_frame(tmp_path: Any,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2 "A floor_not_judged keyframe as a reference": the half-scale sweep's s5
    and s6 stay references for matching and pose, but their depth gives no later frame scale
    evidence, so the map's k and its evidence match those of the same sweep whose s5 and s6 carry
    no depth at all; before, the frames lifted on their half-scale depth took it as their own
    (monocular residuals at log 0.5, a wider ``scale_sigma_rel``). Their depth
    lifts a later frame's pose (map.md §2): that pose moves slightly, and with it that frame's own
    alignment residual (under 2e-3 in log), never by their scale."""
    from oh_my_slam.mapping.anchored import AnchoredMap
    from tests.unit.test_round14 import frame as f14
    from tests.unit.test_round16 import _half_scale_sweep

    def sweep(root: Any, depthless: set[str]) -> AnchoredMap:
        m = AnchoredMap(root)
        m.update([f14("a0", base_pose(0), depth=None, mono=1.3)])
        pls = m.update([f14(f"s{k}", base_pose(30.0 * k + 15.0), depth=None,
                            mono=None if f"s{k}" in depthless else
                            (0.65 if f"s{k}" in {"s5", "s6"} else 1.3)) for k in range(12)])
        assert all(p.status == "registered" for p in pls)
        return m

    a, half = _half_scale_sweep(tmp_path / "a")
    b = sweep(tmp_path / "b", half)
    # (k follows s7's height evidence, taken at its pose: under 1e-3)
    assert a.scale.k == pytest.approx(b.scale.k, rel=1e-3)
    assert a.scale.depth_residuals.keys() == b.scale.depth_residuals.keys()
    for kind, got in a.scale.depth_residuals.items():
        # (the same evidence: s7's pose rests on s5's and s6's lifted points too, its
        # own residual moving by under 2e-3 in log; a half-scale lift would read log 0.5)
        assert np.allclose(got, b.scale.depth_residuals[kind], rtol=0.0, atol=2e-3)
    unjudged = [k for k in a.keyframes if k.name in half]
    assert unjudged and all(k.floor_unjudged and not k.lifts() and k.reference() for k in unjudged)
    feats = an.features(f14("q", base_pose(170.0), depth=None, mono=1.3).rgb)
    corr = a._correspondences(feats, unjudged)
    # lifted for the pose (map.md §2), none of it alignment or scale evidence
    assert len(corr.uv) and np.isfinite(corr.X).all(axis=1).any()
    assert not len(an._lifted(corr, unjudged)[0])
    monkeypatch.setattr(an.Keyframe, "lifts", lambda self: True)
    c, _ = _half_scale_sweep(tmp_path / "c")
    # the frames lifted on s5's and s6's half-scale depth took it as their own (log 0.5): the
    # skew of the monocular residuals and of scale_sigma_rel
    assert any(r < -0.5 for r in c.scale.depth_residuals["mono"])
    assert not any(r < -0.5 for r in a.scale.depth_residuals["mono"])
    assert c.scale.sigma_rel > a.scale.sigma_rel


def test_locate_takes_no_depth_from_an_unjudged_keyframe() -> None:
    """api.md §6: a keyframe the floor check did not judge gives locate its features
    without its depth (``depth_unused`` row: no keypoint points), so a frame whose only depth
    references are such keyframes is located from the images alone, with the without-depth
    noise floor (0.15 m), never the 12 mm floor of a depth reference."""
    from oh_my_slam.mapping import relocalize, sigmas
    from oh_my_slam.service.store import DEPTH_UNUSED, depth_unused

    assert depth_unused(True) == {DEPTH_UNUSED: True} and depth_unused(False) == {}
    room = Room()
    Kr = Intrinsics(320.0, 320.0, 320.0, 240.0, 640, 480)
    T = base_pose(0.0)
    rgb, z = render(room, T, Kr)
    uv, desc = relocalize.extract(np.asarray(rgb.mean(axis=2), np.uint8))
    none = relocalize.keyframe_points(uv, Kr.K(), None, T)
    assert not np.isfinite(none).any()
    kf = relocalize.Keyframe("u", T, Kr.K(), uv, desc, none, 0.05, 1.0, False)
    q_rgb, _ = render(room, base_pose(8.0), Kr)
    quv, qdesc = relocalize.extract(np.asarray(q_rgb.mean(axis=2), np.uint8))
    q = relocalize.Query(quv, qdesc, Kr.K(), 640, 480)
    out = relocalize.locate(q, relocalize.Index([kf]))
    assert out.T is not None and out.sigma_pos_m >= sigmas.floor_of(False)[0] - 1e-9
    assert sigmas.floor_of(False)[0] == pytest.approx(0.15)
    assert sigmas.floor_of(True)[0] < 0.05
    # with that keyframe's depth (a depth reference), the 12 mm floor applies
    pts = relocalize.keyframe_points(uv, Kr.K(), z, T)
    deep = relocalize.Keyframe("d", T, Kr.K(), uv, desc, pts, 0.01, 0.1, True)
    got = relocalize.locate(q, relocalize.Index([deep]))
    assert got.T is not None and got.sigma_pos_m < 0.1


def test_mapanything_anchors_take_no_depth_from_an_unjudged_keyframe(tmp_path: Any) -> None:
    """MapAnything's anchors (``prior_first._anchor_depth``): a stored keyframe the
    floor check did not judge anchors by its image and pose, without depth."""
    from oh_my_slam.service import prior_first
    from tests.unit.test_anchored import frame, new_map

    m = new_map(tmp_path)
    pl = m.update([frame("a", base_pose(0.0))])[0]
    m.save()
    kf = m.keyframe(pl.keyframe or "")
    assert kf is not None and prior_first._anchor_depth(m, kf)() is not None
    kf.floor_unjudged = True
    assert prior_first._anchor_depth(m, kf)() is None
