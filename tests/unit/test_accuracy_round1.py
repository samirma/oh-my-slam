"""The first accuracy round: the grid's later observation wins (map.md §3), the frames whose
rotation the images contradict left out of a job (map.md §4), a cancel during fusion (map.md §3)
and the dry run's uncertain predictions (api.md §4)."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import navgrid as ng
from oh_my_slam.mapping import standpoint as sp
from oh_my_slam.mapping.anchored import AnchoredMap, Keyframe, Placement
from oh_my_slam.service.timings import Timings
from tests.synth import rooms
from tests.synth.room import base_pose
from tests.unit.test_service_prior_first import (  # noqa: F401
    CAM,
    client,
    dry,
    frames_for,
    png_depth,
)

# -- the grid's later observation wins ----------------------------------------------------------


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


# -- the frames whose rotation the images contradict --------------------------------------------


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
    assert not am.plan_rotation_rerun(pls)  # no plan set: no repair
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


def test_a_job_commits_without_its_contradicted_frame(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """One of five frames placed 40 degrees off: it is left out (``rotation_inconsistent``) and
    the rest commits, in the job as in its dry run."""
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
    fr, files = frames_for(client, [base_pose(12.0 * k) for k in range(5)], tag="a")
    pred = dry(client, "m", fr, files, cameras={"cam": CAM})
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job["quality"]
    st = {i["name"]: (i["status"], i["reason"]) for i in job["inputs"]}
    assert st.pop("a3") == ("rejected", "rotation_inconsistent")
    assert set(st.values()) == {("registered", None)}
    assert {f["name"]: f["predicted_status"] for f in pred["frames"]} == {
        i["name"]: i["status"] for i in job["inputs"]}


# -- a cancel during fusion ---------------------------------------------------------------------


def test_a_cancel_stops_the_fusion_between_two_keyframes(tmp_path: Path) -> None:
    """map.md §3 Cancel: what is left of the fusion is skipped, keyframe by keyframe."""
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
    from concurrent.futures import Future

    done: Future[Any] = Future()
    done.set_result([])
    om, n = fuse_objects(m, [(pls[0], None, None, done)], lambda *a: [])
    assert n == 0 and om.objects == []
    om, n = fuse_objects(m, [], lambda *a: [])
    assert n == 0


# -- the dry run's uncertain predictions (api.md §4 ``prediction_uncertain``) ------------


def test_a_dry_run_marks_the_frames_mapanything_may_place(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from oh_my_slam.service import prior_first

    def marks(fr: list[dict[str, Any]], files: dict[str, bytes]) -> list[bool]:
        got = dry(client, "m", fr, files, cameras={"cam": CAM})["frames"]  # against the schema
        assert all(f.get("prediction_uncertain", True) is True for f in got)
        return ["prediction_uncertain" in f for f in got]

    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    poses = [base_pose(0.0), base_pose(20.0), base_pose(40.0)]
    mono, mono_files = frames_for(client, poses, tag="o", depth=False)
    # the origin is the job's own; the others are uncertain, predicted registered or not
    assert marks(mono, mono_files) == [False, True, True]
    deep, files = frames_for(client, poses, tag="d")
    assert marks(deep, files) == [False] * 3  # the job registers them as the dry run does
    # with a monocular frame, registered after them in the job: all but the origin may be left
    # to it
    mixed = {k: v for k, v in {**files, **mono_files}.items()
             if k in ("d0", "d0d", "d1", "d1d", "o2")}
    assert marks([*deep[:2], mono[2]], mixed) == [False, True, True]
    assert marks([deep[0]], {k: files[k] for k in ("d0", "d0d")}) == [False]
    assert marks(mono[:1], {"o0": mono_files["o0"]}) == [False]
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
        mono, files = frames_for(client, poses, tag=tag, depth=False)
        deep, deep_files = frames_for(client, poses, tag=tag)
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
