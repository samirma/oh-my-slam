"""The first accuracy round: a keyframe's content at its confident measured depth scale (map.md §1
"Keyframe depth scale"), the grid's later observation wins (map.md §3), the depth-consistency
limit's silhouettes and fewest rejected frames (map.md §4), the prior rotation weighed against the
images (map.md §1), the frames whose rotation the images contradict left out of a job without
priors (map.md §4), the odometry epochs of a dry run (map.md §1) and a cancel during fusion
(map.md §3)."""

from __future__ import annotations

import functools
import itertools
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import navgrid as ng
from oh_my_slam.mapping import standpoint as sp
from oh_my_slam.mapping import vertex_cover as vc
from oh_my_slam.mapping.anchored import AnchoredMap, Keyframe, Placement
from oh_my_slam.service.backend import read_anchored
from oh_my_slam.service.prior_first import stereo_scale
from oh_my_slam.service.timings import Timings
from tests.synth import rooms
from tests.synth.room import base_pose
from tests.synth.stereo import Shot
from tests.unit import test_depth_resolution as dr
from tests.unit import test_keyframe_scale as ks
from tests.unit.test_service_api import client as old  # noqa: F401
from tests.unit.test_service_prior_first import (  # noqa: F401
    CAM,
    client,
    dry,
    frames_for,
    png_depth,
)

walk = ks.walk  # the fixture


# -- A: the content's depth scale ------------------------------------------------------------------


def _no_floor(m: AnchoredMap, shots: list[Shot]) -> None:
    """The walk, one job per frame, no camera height sent: no floor check applies."""
    for i, s in enumerate(shots):
        f = ks.frame(f"f{i}", s, trust="metric", sigma=0.01)
        f.height_m = f.height_sigma_m = None
        m.update([f], lambda _: None)


def test_content_takes_the_confident_measured_scale_without_a_floor_check(
        tmp_path: Path, walk: list[Shot]) -> None:
    m = AnchoredMap(tmp_path / "m")
    _no_floor(m, walk[:2])
    a, b = m.confirmed()
    # the first frame had nothing to measure against when it was added, and a later measurement
    # does not change its content
    assert a.stereo_scale is not None and a.content_factor is None and a.depth_scale is None
    assert b.content_factor is not None and b.grid_scale is not None and b.stereo_scale
    assert b.floor_factor is None and b.own_factor == b.content_factor
    assert b.depth_scale == pytest.approx(b.stereo_scale) and not b.stereo_judged
    assert stereo_scale(b)["judged"] is False  # type: ignore[index]
    assert b.content_sigma == b.stereo_sigma
    assert b.content_rel == pytest.approx(math.hypot(an.MONO_DEPTH_REL, b.stereo_sigma or 0.0))
    assert a.content_rel == an.MONO_DEPTH_REL
    # its content only: registration and locate keep k
    assert m._depth_factor(b) == pytest.approx(m.scale.k / b.k_used) and b.lifts()
    assert m._depth_factor(b, content=True) == b.content_factor
    assert m._floor_ratio(b) == 1.0 and b.own_scale_sigma is None
    grid = m.content_grid(b)
    assert grid is not None and b.grid is not None
    assert np.allclose(grid, b.grid * b.content_factor)
    m.save()
    back = AnchoredMap.load(m.root).keyframe(b.id)
    assert back is not None and back.floor_state() == b.floor_state()
    internal = read_anchored(m.root)
    assert internal.depth_rel(b.id) == b.content_rel and internal.depth_rel("none") is None
    # a stored keyframe measured again keeps the applied factor
    kept = b.content_factor
    m.begin_job()
    m._stored_ids = {a.id}  # b as the job's
    b.stereo_judged = False
    b.height_ok = False  # the height gate failed: no fallback
    assert m._measure_scales() == set() and b.content_factor is None
    b.height_ok, b.floor_ok = True, False  # an exclusion of the floor check is not lifted
    assert m._measure_scales() == set()
    b.floor_ok = True
    assert m._measure_scales() == {b.id} and b.content_factor == pytest.approx(kept)
    b.floor_factor = 1.1  # the floor check's own scale goes first
    assert m._measure_scales() == set()
    assert b.own_factor == 1.1 and b.content_rel == an.MONO_DEPTH_REL


# -- B: the grid's later observation wins ----------------------------------------------------------


def _wall_view(d: float, size: int = 64) -> np.ndarray:
    return np.full((size, size), d, np.float64)


KG = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]])
FORWARD = rooms.camera(0.0, 0.0, 1.0, 0.0, 0.0)  # at 1 m, looking along x


def _cell(v: ng.Volume, x: float) -> tuple[int, int, int]:
    flat, inside = v._index(np.array([[x, 0.02, 1.02]]))
    assert inside.all()
    k, j, i = np.unravel_index(flat[0], v.shape)
    return int(k), int(j), int(i)


def test_a_surface_a_later_view_sees_through_is_gone() -> None:
    v = ng.Volume()
    for i in range(5):  # five views of a panel 1 m away, then one that sees 2.5 m past it
        assert v.integrate(f"a{i}", _wall_view(1.0), KG, FORWARD)
    c = _cell(v, 1.02)
    assert v.hit[c] > 0 and v.hit_dz is not None
    n = v.hit[c]
    # within the tolerance (depth noise and pose sigma): no change, the evidence stays
    assert v.integrate("near", _wall_view(1.25), KG, FORWARD, depth_rel=0.05, sigma_pos_m=0.05)
    assert v.hit[c] == n
    old_volume = ng.Volume.from_bytes(v.to_bytes())
    old_volume.hit_dz = None  # one without surface heights: its voxels' centres stand in
    for w in (v, old_volume):
        assert w.integrate("b", _wall_view(2.5), KG, FORWARD, depth_rel=0.05)
        c = _cell(w, 1.02)  # the volume grew
        assert w.hit[c] == 0 and w.flat[c] == 0
        assert w.free[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2, c[2]].any()
        assert w.hit[_cell(w, 2.52)] > 0
    assert v.hit_dz[_cell(v, 1.02)] == 0.0


def test_a_surface_in_what_earlier_views_saw_free_stands() -> None:
    v = ng.Volume()
    for i in range(4 * ng.MAX_WEIGHT + 1):
        assert v.integrate(f"a{i}", _wall_view(3.0), KG, FORWARD)
    c = _cell(v, 1.02)
    assert v.free[c] > 4 * ng.MAX_WEIGHT  # one view's hits alone would stay outvoted
    assert v.integrate("b", _wall_view(1.0), KG, FORWARD)
    assert v.hit[c] > 0 and v.free[c] == 0
    # one that measures the wall again a little nearer agrees with it: nothing is removed
    far = _cell(v, 2.72)
    was = v.free[far]
    assert was > 0
    assert v.integrate("c", _wall_view(2.7), KG, FORWARD, depth_rel=0.05)
    assert v.free[far] >= was


# -- C: silhouettes and the fewest rejected frames -------------------------------------------------


def test_a_contradiction_at_a_silhouette_tells_nothing() -> None:
    K = Intrinsics(64.0, 64.0, 32.0, 32.0, 64, 64)
    near_left = np.full((64, 64), 3.0, np.float32)
    near_left[:, :32] = 1.0  # a panel over the left half, its edge between columns 31 and 32
    q = an.DepthRef(np.eye(4), near_left, K.K())
    shifted = np.full((64, 64), 3.0, np.float32)
    shifted[:, :33] = 1.0  # the same panel seen one pixel wider: its edge points see through q
    p = an.DepthRef(np.eye(4), shifted, K.K())
    plain = an.depth_counts(p, q, 0.05)
    edge = an.depth_counts(p, q, 0.05, silhouettes=True)
    assert plain.through == 64 and edge.through == 0
    assert edge.agree == plain.agree and edge.occluded == plain.occluded + 64
    shifted[:, :36] = 1.0  # four pixels wider: only the first column is next to the edge
    wide = an.depth_counts(p, q, 0.05, silhouettes=True)
    assert wide.through == 3 * 64
    # a neighbour without a valid depth, or one that is not nearer than the tolerance: none
    near_left[:, 31] = 0.0
    assert an.depth_counts(p, q, 0.05, silhouettes=True).through == 4 * 64
    near_left[:, 31] = 2.9
    assert an.depth_counts(p, q, 0.05, silhouettes=True).through == 4 * 64


def test_only_two_new_metric_frames_leave_silhouettes_out(monkeypatch: pytest.MonkeyPatch) -> None:
    K = Intrinsics(64.0, 64.0, 32.0, 32.0, 64, 64)
    asked: list[bool] = []

    def counts(*a: Any) -> an.DepthCounts:
        asked.append(a[4])
        return an.DepthCounts(1, 1, 0, 0, 0)

    monkeypatch.setattr(sp, "depth_counts", counts)

    def view(name: str, trust: str | None) -> tuple[Keyframe, Any]:
        k = Keyframe(name, name, "cam", K, np.eye(4), 0.01, 0.1, "fused",
                     None if trust is None else {"trust": trust}, "sensor")
        return k, (np.ones((64, 64), np.float32), K)

    m = [view("a", "metric"), view("b", "metric"), view("c", "drifting"), view("d", None)]
    got = sp.depth_pairs([*m[:3], view("s", "metric")], 3)
    assert [(p.a, p.b) for p in got] == [("a", "b"), ("a", "c"), ("a", "s"), ("b", "c"),
                                         ("b", "s"), ("c", "s")]
    assert asked[::2] == asked[1::2] == [True, False, False, False, False, False]
    asked.clear()
    sp.depth_pairs([m[0], m[3]], 2)
    assert asked == [False, False]


def _brute(pairs: list[tuple[str, str]]) -> set[str]:
    names = sorted({n for p in pairs for n in p}, key=an.natural_key)
    for k in range(len(names) + 1):
        got = [c for c in itertools.combinations(names, k)
               if all(a in c or b in c for a, b in pairs)]
        if got:
            return {n for c in got for n in c}
    raise AssertionError


def test_every_frame_of_a_minimum_cover_is_rejected() -> None:
    assert vc.minimum_covers([]) == set()
    assert vc.minimum_covers([("f2", "f10")]) == {"f2", "f10"}  # nothing tells which is wrong
    star = [("c", x) for x in "xyz"]
    assert vc.minimum_covers([*star, ("p", "q")]) == {"c", "p", "q"}
    rng = np.random.default_rng(0)
    for n in (4, 6, 8):
        for _ in range(40):
            pairs = [(f"f{i}", f"f{j}") for i in range(n) for j in range(i + 1, n)
                     if rng.random() < 0.35]
            parts = vc.minimum_covers(pairs)
            assert parts == (_brute(pairs) if pairs else set())
            assert vc.minimum_covers(reversed(pairs)) == parts


def test_a_component_beyond_the_search_budget_has_the_same_answer(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The budget changes the algorithm, never the frames rejected."""
    rng = np.random.default_rng(1)
    graphs = [[(f"f{i}", f"f{j}") for i in range(n) for j in range(i + 1, n) if rng.random() < p]
              for n in (5, 8, 10) for p in (0.2, 0.4, 0.8) for _ in range(6)]
    monkeypatch.setattr(vc, "MAX_STEPS", 0)  # the integer programme alone
    for pairs in filter(None, graphs):
        assert vc.minimum_covers(pairs) == _brute(pairs)
    monkeypatch.undo()
    # larger than the search ends: 45 frames of which 27 are in a smallest cover, then 50 and 29
    draw = random.Random(3)
    got = {}
    for n in (45, 50):
        for p in (0.08, 0.12):
            for _ in range(3):
                pairs = [(f"f{i}", f"f{j}") for i, j in itertools.combinations(range(n), 2)
                         if draw.random() < p]
                got[n, len(pairs)] = len(vc.minimum_covers(pairs))
    assert got[45, 113] == 27 and got[50, 90] == 29


def test_new_new_failures_reject_the_fewest_metric_frames() -> None:
    """map.md §4 step 2: among frames with metric priors the one that explains the failures goes;
    a pair with a frame without one loses both, and that covers the pairs it touches."""
    new = dr._new(n1="k_s0", n2="k_s0", n3="k_s0", n4="k_s0", n5="k_s0")
    pairs = [dr.P("n1", "n2", 0.4), dr.P("n2", "n3", 0.4), dr.P("n2", "n4", 0.4)]

    def go(metric: set[str]) -> dict[str, tuple[str, ...]]:
        return sp.depth_resolve(pairs, new, dr.STORED, dr.FIXED, set(), set(),
                                metric=frozenset(metric)).reject

    every = set(new)
    assert go(every) == {"n2": ("n1", "n3", "n4")}
    assert set(go(set())) == {"n1", "n2", "n3", "n4"}
    assert set(go(every - {"n1"})) == {"n1", "n2"}  # n2 goes with n1: the others are covered
    pairs.append(dr.P("n4", "n5", 0.4))
    assert set(go(every - {"n1"})) == {"n1", "n2", "n4", "n5"}  # an isolated pair: both


# -- D: the prior's rotation against the images ----------------------------------------------------


def _placed(sigma: float = 0.6) -> Placement:
    T = np.eye(4)
    pl = Placement("n", "registered", None, T, 0.02, sigma, 100, "pnp", align_T=T.copy())
    pl.image_sigmas, pl.prior_ref = (0.02, 1.0), T.copy()
    return pl


def _turn(deg: float, sigma: float = 1.0, outlier: bool = False) -> an._PairTurn:
    return an._PairTurn(np.radians([0.0, 0.0, deg]), sigma, outlier)


def _turned(pl: Placement) -> float:
    assert pl.T is not None
    return math.degrees(float(an.log_so3(pl.T[:3, :3])[2]))


def test_one_pair_moves_a_precise_prior_only_by_its_weight() -> None:
    """Four pairs agree with the prior, one is 4 degrees off within its own noise: the committed
    rotation moves by the fused share, never the whole way, and its sigma never tightens."""
    pl = _placed()
    axes = np.full(3, 0.5)
    AnchoredMap._corrected(pl, [_turn(0.0)] * 4 + [_turn(4.0)], axes)
    assert 0.0 < _turned(pl) < 0.4
    assert pl.sigma_rot_deg is not None and pl.sigma_rot_deg >= 0.6
    assert pl.prior_residual is not None and pl.prior_residual[1] == pytest.approx(
        _turned(pl), abs=2e-3)
    alone = _placed()
    AnchoredMap._corrected(alone, [_turn(4.0)], axes)
    assert _turned(pl) < _turned(alone) < 1.0


def test_a_prior_most_pairs_contradict_has_no_weight() -> None:
    pl = _placed()
    AnchoredMap._corrected(pl, [_turn(20.0, outlier=True), _turn(20.0, outlier=True),
                                _turn(0.0)], np.full(3, 0.5))
    assert _turned(pl) == pytest.approx(20.0)  # the pairs that contradict it, alone
    # the images' own sigma: two pairs of 1 degree and the frame's own noise of 1 degree
    assert pl.sigma_rot_deg == pytest.approx(math.sqrt(1.5), abs=1e-3)
    half = _placed()  # not most of them: the prior keeps its weight
    AnchoredMap._corrected(half, [_turn(20.0, outlier=True), _turn(0.0)], np.full(3, 0.5))
    assert _turned(half) < 5.0


# -- E: the frames whose rotation the images contradict --------------------------------------------


def _checks(*rows: tuple[str, str, float]) -> list[sp.PairCheck]:
    return [sp.PairCheck(a, b, d, 100, 0.5, 5.0) for a, b, d in rows]


def test_the_frame_most_of_its_pairs_contradict_is_the_wrong_one() -> None:
    got = _checks(("a", "b", 1.0), ("b", "c", 1.0), ("a", "c", 2.0), ("a", "w", 40.0),
                  ("b", "w", 41.0), ("c", "w", 39.0), ("s", "a", 0.5))
    new = {"a", "b", "c", "w"}
    assert sp.contradicted(got, new) == {"w"}
    assert sp.contradicted(got[:3], new) == set()
    assert sp.contradicted(_checks(("s", "a", 30.0)), new) == {"a"}  # the stored one stays
    assert sp.contradicted(_checks(("f2", "f10", 30.0)), {"f2", "f10"}) == {"f10"}  # a tie


def _views(new: str, stored: str = "") -> list[sp.View]:
    K = Intrinsics(64.0, 64.0, 32.0, 32.0, 64, 64)
    none: Any = None
    return [sp.View(n, K, none, np.eye(3), np.zeros(3), n in stored) for n in stored + new]


def test_a_group_no_verified_pair_joins_to_the_rest_is_loose() -> None:
    got = _checks(("a", "b", 1.0), ("b", "c", 1.0), ("d", "e", 1.0), ("c", "d", 40.0))
    assert sp.loose(got, _views("abcde")) == {"d", "e"}
    assert sp.loose(got[:3], _views("bcade")) == {"d", "e"}
    assert sp.loose([got[0], got[2]], _views("edba")) == {"d", "e"}  # a tie: the first name's
    # the map is the body, whatever the sizes: the stored frames hold together
    assert sp.loose([*got, *_checks(("t", "e", 1.0))], _views("abcde", "st")) == {"a", "b", "c"}
    assert sp.loose([], []) == set()


def test_the_rotation_plan_leaves_a_wrong_pose_set_alone(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    am = AnchoredMap(tmp_path / "m")
    pls = [Placement(n, "registered", None, np.eye(4), 0.01, 0.1, 9, "pnp") for n in "abcd"]
    rows: list[sp.PairCheck] = []
    stored = [""]
    monkeypatch.setattr(sp, "measured", lambda views, pairs: rows)
    monkeypatch.setattr(sp, "_rotation_views",
                        lambda a, p: _views("".join(q.name for q in p), stored[0]))
    plan = functools.partial(sp.rotation_plan, am, sp.Pairs())
    assert plan(pls) == (set(), 4)  # nothing measurable: nothing to repair
    rows[:] = _checks(("a", "b", 1.0), ("a", "c", 1.0), ("b", "c", 2.0), ("a", "d", 30.0))
    assert plan(pls) == ({"d"}, 4)
    assert not am.plan_rotation_rerun(pls)  # a job with priors: no such plan
    am.rotation_plan = plan
    assert am.plan_rotation_rerun(pls)
    assert am.excluded()["d"].reason == "rotation_inconsistent" and am.rotation_out == {"d"}
    rows[:] = _checks(("a", "b", 1.0), ("a", "c", 20.0))
    rows[1:1] = _checks(("b", "c", 1.0))
    assert am.plan_rotation_rerun(pls[:3]) and am.rotation_out == {"d", "c"}
    # repaired: a frame no verified pair holds goes too, and the hard limit waits for it
    rows[:] = _checks(("a", "b", 1.0))
    assert plan(pls[:3]) == ({"c"}, 3) and plan(pls[:2]) == (set(), 2)
    assert sp.rotation_check(am, pls[:3], sp.Pairs())[0]
    assert not sp.rotation_check(am, pls[:2], sp.Pairs())[0]
    stored[0] = "s"
    rows[:] = _checks(("a", "b", 11.0), *[("a", "s", 1.0)] * 2)
    assert not am.rotation_whole
    assert not am.plan_rotation_rerun(pls[:2])  # three of four: no consistent part remains
    assert am.rotation_whole and am.rotation_out == {"d", "c"} and "b" not in am.excluded()
    rows[:] = _checks(("a", "b", 1.0), ("a", "s", 1.0))
    assert sp.rotation_check(am, pls[:2], sp.Pairs())[0]  # given up: whatever the final poses
    rows[:] = _checks(("a", "b", 11.0), *[("a", "s", 1.0)] * 2)
    am.rotation_whole = False
    am.rotation_out, am.depth_whole = set(), True  # the depth consistency rejects it whole
    rows[1:1] = _checks(("b", "s", 1.0))
    assert not am.plan_rotation_rerun(pls) and not am.rotation_whole
    am.depth_whole = False
    am.rotation_runs = sp.ROTATION_RUNS
    assert not am.plan_rotation_rerun(pls) and am.rotation_whole
    am.rotation_whole = False
    stored[0] = ""
    rows[:] = _checks(("a", "b", 8.0), ("a", "c", 8.0), ("b", "c", 30.0))
    assert plan(pls) is None  # the median fails too: the whole set is wrong
    assert not am.plan_rotation_rerun(pls) and am.rotation_whole
    rows[:] = _checks(("a", "b", 8.0), ("a", "c", 1.0), ("b", "c", 1.0))
    assert plan(pls) == (set(), 4)  # no pair beyond the limit
    assert not am.plan_rotation_rerun(pls)
    am.begin_job()


def test_a_job_without_priors_commits_without_its_contradicted_frame(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """One of five frames without priors placed 40 degrees off: it is left out
    (``rotation_inconsistent``)
    and the rest commits, in the job as in its dry run."""
    from oh_my_slam.service import prior_first

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "geometric")
    seen = sp.measured

    def wrong(views: Any, pairs: Any) -> list[sp.PairCheck]:
        got = seen(views, pairs)
        for c in got:
            if "a3" in (c.a, c.b):
                c.deg = 40.0  # what a pose 40 degrees off measures
        return got

    monkeypatch.setattr(sp, "measured", wrong)
    fr, files = frames_for(client, [base_pose(12.0 * k) for k in range(5)], tag="a", trust=None)
    pred = dry(client, "m", fr, files, cameras={"cam": CAM})
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job["quality"]
    st = {i["name"]: (i["status"], i["reason"]) for i in job["inputs"]}
    assert st.pop("a3") == ("rejected", "rotation_inconsistent")
    assert set(st.values()) == {("registered", None)}
    assert {f["name"]: f["predicted_status"] for f in pred["frames"]} == {
        i["name"]: i["status"] for i in job["inputs"]}


# -- F: the odometry epochs of a dry run -----------------------------------------------------------


def test_a_dry_run_reads_the_epoch_of_a_rejected_frame_as_the_job(
        client: Any) -> None:  # noqa: F811
    """map.md §1 "Odometry epochs": a frame the input checks reject still names the newer epoch:
    the dry run predicts the restart the job makes (R0368)."""
    fr, files = frames_for(client, [base_pose(12.0 * k) for k in range(3)], tag="a",
                           trust="drifting")
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    fr, files = frames_for(client, [base_pose(6.0), base_pose(18.0)], tag="b", trust="drifting")
    fr[1]["prior"]["odometry_epoch"] = 3
    files[fr[1]["image"]] = b"not an image"
    pred = dry(client, "m", fr, files)
    job = client.update("m", fr, files)
    assert [i["status"] for i in job["inputs"]][1] == "rejected"
    assert pred["quality"]["drift_correction"] == job["quality"]["drift_correction"]
    assert job["quality"]["drift_correction"]["restarted"]


# -- G: a cancel during fusion ---------------------------------------------------------------------


def test_a_cancel_stops_the_fusion_between_two_keyframes(tmp_path: Path) -> None:
    """map.md §3 Cancel (R0317): what is left of the fusion is skipped, keyframe by keyframe."""
    from oh_my_slam.mapping.anchored_objects import fuse_objects
    from tests.unit.test_anchored import frame

    m = AnchoredMap(tmp_path / "m")
    fused: list[str] = []
    real = m._fuse

    def fuse(image: Any, ignore: Any, kf: Keyframe, *a: Any) -> None:
        fused.append(kf.name)
        real(image, ignore, kf, *a)

    m._fuse = fuse  # type: ignore[method-assign]
    m.stop = lambda: len(fused) >= 2
    frames = [frame(f"f{i}", base_pose(10.0 * i)) for i in range(4)]
    pls = m.update(frames)
    assert fused == ["f0", "f1"]
    m._refuse(set())
    assert fused == ["f0", "f1"]
    from concurrent.futures import Future

    done: Future[Any] = Future()
    done.set_result([])
    om, n = fuse_objects(m, [(pls[0], None, None, done)], 1, lambda *a: [])
    assert n == 0 and om.objects == []
    om, n = fuse_objects(m, [], 1, lambda *a: [])
    assert n == 0


# -- the dry run's uncertain predictions (api.md §4 ``prediction_uncertain``, oms/2.22) ------------


def test_a_dry_run_marks_the_frames_mapanything_may_place(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from oh_my_slam.service import prior_first

    def marks(fr: list[dict[str, Any]], files: dict[str, bytes]) -> list[bool]:
        got = dry(client, "m", fr, files, cameras={"cam": CAM})["frames"]  # against the schema
        assert all(f.get("prediction_uncertain", True) is True for f in got)
        return ["prediction_uncertain" in f for f in got]

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    poses = [base_pose(0.0), base_pose(20.0), base_pose(40.0)]
    mono, mono_files = frames_for(client, poses, tag="o", trust=None, depth=False)
    # the origin is the job's own; the others are uncertain, predicted registered or not
    assert marks(mono, mono_files) == [False, True, True]
    deep, files = frames_for(client, poses, tag="d", trust=None)
    assert marks(deep, files) == [False] * 3  # the job registers them as the dry run does
    # with a monocular frame, registered after them in the job: all but the origin may be left
    # to it
    mixed = {k: v for k, v in {**files, **mono_files}.items()
             if k in ("d0", "d0d", "d1", "d1d", "o2")}
    assert marks([*deep[:2], mono[2]], mixed) == [False, True, True]
    assert marks([deep[0]], {k: files[k] for k in ("d0", "d0d")}) == [False]
    assert marks(mono[:1], {"o0": mono_files["o0"]}) == [False]
    known, known_files = frames_for(client, poses, tag="p", depth=False)
    assert marks(known, known_files) == [False] * 3
    real = an.AnchoredMap.depth_confirms
    with monkeypatch.context() as mp:
        mp.setattr(an.AnchoredMap, "depth_confirms",
                   lambda self, f, *a: f.name != "d2" and real(self, f, *a))
        assert marks(deep, files) == [False, False, True]  # left unplaced
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "geometric")
    assert marks(mono, mono_files) == [False] * 3


def test_the_job_never_hands_mapanything_a_certain_prediction(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """api.md §4 ``prediction_uncertain``: an origin too close hands over to the next frame, those
    with depth first, as in the job; neither counts as MapAnything's in ``predicted_s``."""
    from oh_my_slam.service import prior_first

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    counted: list[int] = []
    real = Timings.predict_phases

    def phases(self: Any, sent: int, geometric: int, mapanything: int, *a: Any) -> Any:
        counted.append(mapanything)
        return real(self, sent, geometric, mapanything, *a)

    monkeypatch.setattr(Timings, "predict_phases", phases)
    sent: list[int] = []
    late = prior_first._late

    def spy(up: Any, am: Any, geo: Any, ins: Any, frames: Any, *a: Any) -> Any:
        sent.extend(fr.work.index for fr in frames)
        return late(up, am, geo, ins, frames, *a)

    monkeypatch.setattr(prior_first, "_late", spy)
    poses = [base_pose(0.0), base_pose(20.0), base_pose(40.0), base_pose(60.0)]
    near = png_depth(np.full((240, 320), 0.15, np.float32))
    for tag, with_depth, close, origins in (
            ("a", (0,), (0,), [0, 1]),  # the next monocular one
            ("b", (0, 2), (0,), [0, 2]),  # the next with depth, before the monocular ones
            ("c", (0, 1), (0, 1), [0, 1, 2]),
            ("d", (0, 1, 2, 3), (0, 1, 2, 3), [0, 1, 2, 3])):  # none can be it
        mono, files = frames_for(client, poses, tag=tag, trust=None, depth=False)
        deep, deep_files = frames_for(client, poses, tag=tag, trust=None)
        fr = [deep[i] if i in with_depth else mono[i] for i in range(4)]
        files |= {f"{tag}{i}d": near if i in close else deep_files[f"{tag}{i}d"]
                  for i in with_depth}
        counted.clear()
        sent.clear()
        pred = dry(client, tag, fr, files, cameras={"cam": CAM})["frames"]
        certain = [i for i, f in enumerate(pred) if "prediction_uncertain" not in f]
        assert certain == origins and [pred[i]["predicted_reason"] for i in close] == [
            "too_close"] * len(close)
        assert counted == [4 - len(set(origins) | set(with_depth))]
        client.update(tag, fr, files, cameras={"cam": CAM})
        assert set(sent) == set(range(4)) - set(origins)
