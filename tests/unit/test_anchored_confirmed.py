"""oms/2.2 rules of the prior-first engine (``mapping.anchored``): only image-confirmed frames
are references, cloud and scale evidence; stored kept frames re-registered by a later update;
pose duplicates; the camera-height floor of a camera-only map; the direction spread of the
camera-height scale."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import AnchoredMap, ScaleState
from oh_my_slam.mapping.anchored_objects import Box, Clearing, ObjectMap, Struck
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, err, frame, new_map, prior


def test_duplicate_limits_default_and_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(an.DUPLICATE_POS_ENV, raising=False)
    monkeypatch.delenv(an.DUPLICATE_ROT_ENV, raising=False)
    assert an.duplicate_limits() == (0.02, 2.0)
    monkeypatch.setenv(an.DUPLICATE_POS_ENV, "0.049")
    monkeypatch.setenv(an.DUPLICATE_ROT_ENV, "4.5")
    assert an.duplicate_limits() == (0.049, 4.5)
    monkeypatch.setenv(an.DUPLICATE_POS_ENV, "0.05")  # never reaching the cap
    with pytest.raises(ValueError, match=an.DUPLICATE_POS_ENV):
        an.duplicate_limits()
    monkeypatch.setenv(an.DUPLICATE_POS_ENV, "0.02")
    monkeypatch.setenv(an.DUPLICATE_ROT_ENV, "-1")
    with pytest.raises(ValueError, match=an.DUPLICATE_ROT_ENV):
        an.duplicate_limits()


def test_kept_frames_are_stored_but_never_fused_or_references(tmp_path: Path) -> None:
    """A kept_at_prior frame (map.md §2) adds nothing to the cloud and is no reference for a
    later frame of the update; a frame of another camera at a confirmed pose is no duplicate."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    n = len(m.cloud.keys)
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    pl = m.update([frame("blank", base_pose(10), rgb=blank, depth=False, mono=1.0)])[0]
    assert pl.status == "kept_at_prior" and len(m.cloud.keys) == n
    kept = m.keyframes[-1]
    assert not kept.usable() and m.confirmed() == m.keyframes[:1]
    assert m.prior_span() == 0.0
    assert m._candidates(frame("x", base_pose(10)), base_pose(10), None) == m.keyframes[:1]
    f = frame("other", base_pose(0))
    f.camera_id = "cam2"
    assert m.update([f])[0].status == "registered"
    pl = m.update([frame("again", base_pose(10))])[0]  # the kept frame does not count
    assert pl.status == "registered"


def test_an_origin_failing_a_check_is_kept_then_the_next_prior_registers(tmp_path: Path
                                                                          ) -> None:
    m = new_map(tmp_path)
    bad = frame("a0", base_pose(0))  # canonical order (map.md §2): tried as the origin first
    bad.unconfirmed = "plain"
    pls = m.update([bad, frame("a1", base_pose(30))])
    assert (pls[0].status, pls[0].reason) == ("kept_at_prior", "plain")
    assert np.allclose(pls[0].T, base_pose(0))  # in the priors' frame all the same
    assert (pls[1].status, pls[1].method) == ("registered", "origin")
    assert m.created_with == "metric" and np.allclose(m.origin_c, base_pose(0)[:3, 3])


def test_a_stored_kept_frame_is_re_registered_by_a_later_update(tmp_path: Path) -> None:
    """map.md §2: a later job registering frames that overlap a stored kept frame places it
    again; confirmed, it is fused and reported with its displacement."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    T = base_pose(20)
    off = T.copy()
    off[:3, 3] += [0.06, 0.0, 0.0]
    k = frame("k", T, p=prior(off, sp=0.2, sr=2.0), depth=False, mono=1.0)
    k.unconfirmed = "blur"  # its image failed a check: kept at its prior, 6 cm off
    pl = m.update([k])[0]
    assert pl.status == "kept_at_prior"
    m.save()
    m = AnchoredMap.load(m.root)
    n = len(m.cloud.keys)
    pls = m.update([frame("b", base_pose(25))])
    assert pls[0].status == "registered"
    assert [e["name"] for e in m.reregistered] == ["k"]
    e = m.reregistered[0]
    kf = m.keyframe(e["keyframe"])
    assert kf is not None and kf.usable() and err(kf.T, T)[0] < 0.03
    assert e["displacement_m"] == pytest.approx(err(off, kf.T)[0], abs=1e-3)
    assert len(m.cloud.keys) > n and kf.rgb is not None
    # nothing kept left: the next update re-registers nothing
    m.update([frame("c", base_pose(35))])
    assert m.reregistered == []
    assert m.keyframe("nope") is None


def test_re_registration_edges(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    m.update([frame("blank", base_pose(10), rgb=blank, depth=False, mono=1.0)])
    kept = m.keyframes[-1]
    m.save()
    new = m.keyframes[0]
    # still unconfirmed (no features): stays kept
    assert m.reregister([kept], [new]) == [] and not kept.usable()
    # no overlap with any new frame: not tried
    far = an.Keyframe("z", "z", "cam", K, base_pose(180), 0.01, 0.1, "fused", None, "none")
    assert not m.overlaps(kept, far)
    assert m.reregister([kept], [far]) == []
    # without its image or a prior: nothing to place
    (m.root / an.KF_DIR / f"{kept.id}.jpg").unlink()
    assert m._place_again(kept) is None
    kept.prior = None
    assert m.reregister([kept], [new]) == []
    # a confirmed keyframe is not re-registered
    assert m.reregister([new], [new]) == []


def test_place_again_unreadable_image(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    m.update([frame("blank", base_pose(10), rgb=blank, depth=False, mono=1.0)])
    m.save()
    kept = m.keyframes[-1]
    (m.root / an.KF_DIR / f"{kept.id}.jpg").write_bytes(b"not an image")
    assert m._place_again(kept) is None


def test_camera_only_map_with_a_camera_height_stands_on_its_floor(tmp_path: Path) -> None:
    """map.md §1, §6: without priors but with a camera height, the origin is the floor below
    the first registered frame, which stands at that height; floor_z_m is about 0."""
    m = new_map(tmp_path)
    T0 = base_pose(0, pitch_deg=-20.0)
    m.update([frame("a", T0, p=None, mono=1.0, height=0.5)])
    assert m.origin_height_m == 0.5
    c = m.keyframes[0].centre
    assert abs(c[0]) < 1e-9 and abs(c[1]) < 1e-9 and c[2] == pytest.approx(0.5, abs=0.02)
    floor, sigma = m.floor()
    assert floor is not None and abs(floor) < 0.03 and sigma > 0
    m.save()
    again = AnchoredMap.load(m.root)
    assert again.origin_height_m == 0.5
    # without points the floor is the height's: z 0
    m.cloud = an.Cloud()
    assert m.floor()[0] == 0.0
    # a plane outside the band is not taken: z 0 stays
    g = np.mgrid[-2.0:2.0:0.02, -2.0:2.0:0.02].reshape(2, -1).T
    m.cloud.add(np.column_stack([g, np.full(len(g), -0.4)]), np.zeros((len(g), 3)))
    assert m.floor()[0] == 0.0


def test_cloud_rotated_with_a_translation() -> None:
    c = an.Cloud()
    c.add(np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 3)))
    R = an.exp_so3(np.array([0.0, 0.0, math.pi / 2]))
    got = c.rotated(R, np.array([0.0, 0.0, 1.0])).points()
    assert np.allclose(got, [[0.0, 1.0, 1.0]], atol=1e-6)


def test_camera_height_scale_counts_the_spread_between_directions() -> None:
    s = ScaleState()
    s.heights = [[0.01, 1.0], [0.01, 1.0], [0.01, 1.1], [0.01, 1.1]]
    s.height_yaws = [0.0, 10.0, 90.0, 100.0]
    spread = s.direction_spread()
    assert spread == pytest.approx(abs(math.log(1.1)) / 2, rel=0.05)
    s.estimate(0.0)
    assert s.source == "camera_height" and s.sigma_rel >= spread
    s.height_yaws = [0.0, 1.0, 2.0, 3.0]  # one direction: nothing to compare
    assert s.direction_spread() == 0.0
    s.height_yaws = []  # recorded before oms/2.2
    assert s.direction_spread() == 0.0
    back = ScaleState.from_json({**s.to_json(), "height_yaws": [5.0]})
    assert back.height_yaws == [5.0]
    old = s.to_json()
    del old["height_yaws"]
    assert ScaleState.from_json(old).height_yaws == []


def test_small_edges_of_the_confirmed_only_rules(tmp_path: Path) -> None:
    # an agreement without points or references
    assert an.agreement(np.zeros((0, 3)), np.eye(4), [], 0.1).points == 0
    # a cloud turned without a move
    c = an.Cloud()
    c.add(np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 3)))
    assert np.allclose(c.rotated(np.eye(3)).points(), [[1.0, 0.0, 0.0]])
    # the same keyframe twice among the candidates: its matches are taken once
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    f = frame("b", base_pose(10))
    feats = an.features(f.rgb)
    once = m._correspondences(feats, m.keyframes[:1])
    twice = m._correspondences(feats, m.keyframes[:1] * 2)
    assert len(twice.uv) == len(once.uv) > 0
    # height evidence stored before oms/2.2 (no yaws): no yaw recorded from then on
    m.scale.heights, m.scale.height_yaws = [[0.04, 1.0]], []
    T = base_pose(0)
    h = frame("h", T, height=0.5)
    assert h.depth is not None
    m.add_height_evidence(h, T, h.depth, K)
    assert len(m.scale.heights) == 2 and m.scale.height_yaws == []


def test_a_too_close_camera_only_origin_is_rejected(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    near = frame("near", base_pose(0), p=None, depth=False, mono=0.05)
    near.check_close = True
    p = m.update([near])[0]
    assert (p.status, p.reason) == ("rejected", "too_close") and not m.keyframes


def test_a_re_registered_keyframe_without_depth_is_not_fused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    k = frame("k", base_pose(20), depth=False)  # no depth at all
    k.unconfirmed = "blur"
    m.update([k])
    kept = m.keyframes[-1]
    assert kept.depth_kind == "none"
    m.save()
    n = len(m.cloud.keys)
    pl = an.Placement("k", "registered", None, base_pose(20), 0.01, 0.1, 50, "pnp")
    monkeypatch.setattr(m, "_place_again",
                        lambda kf: (pl, np.zeros((K.height, K.width, 3), np.uint8)))
    got = m.reregister([kept], [m.keyframes[0]])
    assert [e["name"] for e in got] == ["k"] and kept.usable() and len(m.cloud.keys) == n


def test_a_bare_wall_frame_with_depth_is_never_re_registered_by_depth(tmp_path: Path) -> None:
    """api.md §4, map.md §2 (S-7): a frame kept for a failed check, with a depth image that
    agrees with the map, overlapped by a new registered frame, stays kept with its reason:
    only images confirm a re-registration."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    wall = frame("wall", base_pose(20), rgb=blank)  # its depth image is the room's own
    wall.unconfirmed = "plain"
    assert m.update([wall])[0].status == "kept_at_prior"
    kept = m.keyframes[-1]
    assert kept.reason == "plain" and kept.depth_kind == "sensor"
    m.save()
    m = AnchoredMap.load(m.root)
    kept = m.keyframes[-1]
    assert kept.reason == "plain"
    assert m._place_again(kept) is None  # depth alone would have placed it
    pls = m.update([frame("b", base_pose(22))])
    assert pls[0].status == "registered" and m.reregistered == []
    kept = m.keyframe(kept.id)
    assert kept is not None and not kept.usable() and kept.reason == "plain"


def test_depth_never_overrides_too_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                         ) -> None:
    """api.md §4 (S-3): a too-close frame with a prior whose image does not place it but whose
    depth would is kept_at_prior too_close: depth correspondences never count toward the 300
    inliers."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    monkeypatch.setattr(an, "TOO_CLOSE_M", 100.0)
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    near = frame("near", base_pose(10), rgb=blank)
    got = m.place(near, an.features(blank), None)  # no edge: its depth places nothing
    assert (got.status, got.method, got.inliers) == ("kept_at_prior", "prior", 0)
    p = m.update([frame("near", base_pose(10), rgb=blank)])[0]
    assert (p.status, p.reason) == ("kept_at_prior", "too_close")
    # kept only for too_close with a metric prior and a depth image: its depth is content
    assert m.keyframes[-1].contributes() and not m.keyframes[-1].usable()


def test_the_too_close_exception_fuses_in_range_depth_only(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch
                                                            ) -> None:
    """api.md §4: kept only for too_close with a metric prior: its depth inside the valid range
    joins the cloud (never scale evidence); with a drifting prior, or kept for another reason,
    nothing; re-registered later, it is not fused twice."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    monkeypatch.setattr(an, "TOO_CLOSE_M", 100.0)
    monkeypatch.setattr(an, "TOO_CLOSE_INLIERS", 10 ** 6)
    n0 = len(m.cloud.keys)
    residuals = list(m.scale.depth_residuals.get("sensor", []))
    p = m.update([frame("c", base_pose(40))])[0]
    assert (p.status, p.reason) == ("kept_at_prior", "too_close")
    n1 = len(m.cloud.keys)
    assert n1 > n0 and m.scale.depth_residuals.get("sensor", []) == residuals
    d = m.update([frame("d", base_pose(60), p="drifting")])[0]
    assert (d.status, d.reason) == ("kept_at_prior", "too_close")
    assert len(m.cloud.keys) == n1 and not m.keyframes[-1].contributes()
    far = frame("far", base_pose(80))
    assert far.depth is not None
    far.depth = np.full_like(far.depth, an.DEPTH_VALID_RANGE_M[1] + 1.0)  # beyond the range
    m.update([far])
    assert len(m.cloud.keys) == n1
    monkeypatch.undo()
    kept = m.keyframes[1]
    assert kept.contributes()
    m.save()
    m.update([frame("b", base_pose(42))])
    content = {e["name"]: e["content"] for e in m.reregistered}
    assert content["c"] and not content["d"]
    assert m.keyframe(kept.id) is not None and m.keyframe(kept.id).usable()  # type: ignore[union-attr]


def test_valid_depth_range() -> None:
    lo, hi = an.DEPTH_VALID_RANGE_M
    d = np.array([[0.0, lo, hi, hi + 0.1, np.nan]], np.float32)
    assert an.valid_depth(d).tolist() == [[False, True, True, False, False]]


def test_the_final_save_keeps_no_file_of_a_keyframe_the_job_dropped(tmp_path: Path) -> None:
    """map.md §2: the image of a rejected frame is not kept. A keyframe the job wrote (an
    intermediate save: MapAnything's anchors) and then dropped leaves no file at the job's
    final save; the earlier updates' keyframes and the job's kept ones stay; an id the job
    reuses gets no mask left by the dropped keyframe."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    m.save()
    m = AnchoredMap.load(m.root)  # the committed map, as a job clones it
    stored = m.keyframes[0].id
    mask = np.zeros((K.height, K.width), bool)
    mask[:10] = True
    m.update([frame("a1", base_pose(20), ignore=mask), frame("a2", base_pose(30))])
    m.save()  # the job's keyframes on disk mid-job
    kf_dir = m.root / an.KF_DIR
    dropped, kept = m.keyframes[1], m.keyframes[2]
    assert (kf_dir / f"{dropped.id}.jpg").exists() and (kf_dir / f"{dropped.id}.ignore.png").exists()
    # e.g. a pose duplicate; the loaded map's keyframe keeps its files even if the map no
    # longer lists it (the image of the state a read holds)
    m.keyframes = [k for k in m.keyframes if k is not dropped and k.id != stored]
    m.save(final=True)
    names = {p.name.split(".")[0] for p in kf_dir.iterdir()}
    assert names == {stored, kept.id}
    assert m.image_path(dropped.id) is None and m.image_path(kept.id) is not None
    # an id written before without a mask now: the old mask does not stay
    (kf_dir / f"{kept.id}.ignore.png").write_bytes(b"stale")
    kept.ignore = None
    m._added = [kept]
    m.save()
    assert not (kf_dir / f"{kept.id}.ignore.png").exists() and m.ignore_of(kept.id) is None


# -- what an update saw gone stays out (map.md §5 "Movement and removal") --------------------------

THING = 0.6  # of the way to the wall: something in the middle of the view at yaw 0


def _with_thing(f: an.FrameIn) -> an.FrameIn:
    """``f`` with the thing in its depth, its depth image or else its monocular depth."""
    z = f.depth if f.mono is None else f.mono()[0]
    assert z is not None
    h, w = z.shape
    z = z.copy()
    z[h // 2 - 12:h // 2 + 12, w // 2 - 12:w // 2 + 12] *= THING
    if f.depth is not None:
        f.depth = z
    else:
        f.mono = lambda: (z, K, None, np.array([0.0, -1.0, 0.0]))
    return f


def _thing_box() -> Box:
    T, z = base_pose(0), frame("t", base_pose(0)).depth
    assert z is not None
    at = T[:3, 3] + T[:3, 2] * THING * float(z[z.shape[0] // 2, z.shape[1] // 2])
    return Box(at, np.array([0.3, 0.3, 0.3]), 0.0)


def _there(m: AnchoredMap, box: Box) -> int:
    return int(box.contains(m.cloud.points()).sum())


def _seen_gone(m: AnchoredMap, old: str, by: str) -> None:
    """The map keeps the place of the thing that keyframe ``old`` detected as ``by`` cleared it
    (with one that is no longer in the map)."""
    ids = {k.name: k for k in m.keyframes}
    om = ObjectMap(m.root)
    om.cleared = [Clearing(_thing_box(), [ids[by].id, "gone"],
                           {ids[old].id: ids[old].centre.tolist()})]
    om.save()


@pytest.mark.parametrize("kind", ["blur", "too_close"])
def test_a_re_registered_frame_brings_back_nothing_seen_gone_since(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """A stored frame shows a thing that a later one sees gone. Confirmed after that, its depth
    joins the cloud but for the thing, also a monocular frame's under the too-close exception,
    whose detections were in already; what a frame since shows in that place stays."""
    m = new_map(tmp_path)
    m.update([frame("a", base_pose(5))])
    monkeypatch.setattr(AnchoredMap, "overlaps", lambda *a: False)  # not confirmed yet
    old = _with_thing(frame("k", base_pose(0), depth=kind == "blur", mono=1.0))
    old.unconfirmed, old.check_close = "blur" if kind == "blur" else None, True
    with monkeypatch.context() as limits:
        if kind == "too_close":
            limits.setattr(an, "TOO_CLOSE_M", 100.0)
            limits.setattr(an, "TOO_CLOSE_INLIERS", 10 ** 6)
        m.update([old])
    kept = m.keyframes[-1]
    assert kept.reason == kind and not kept.usable() and not kept.contributes()
    assert kept.detects() == (kind == "too_close")
    m.update([frame("c", base_pose(3))])
    m.save()
    box, n = _thing_box(), len(m.cloud.keys)
    assert _there(m, box) == 0

    def confirmed(cleared: bool, *more: an.FrameIn) -> tuple[int, AnchoredMap]:
        got = AnchoredMap.load(m.root)
        if cleared:
            _seen_gone(got, "k", "c")
        else:
            ObjectMap(m.root).save()
        with monkeypatch.context() as later:
            for f in more:
                got.update([f])
            before = _there(got, box)
            later.setattr(AnchoredMap, "overlaps", lambda *a: True)
            got.update([frame("z", base_pose(45))])
        assert [e["name"] for e in got.reregistered] == ["k"]
        return before, got

    before, got = confirmed(False)
    assert before == 0 and _there(got, box) > 5  # without the kept place it comes back
    before, got = confirmed(True)
    assert before == _there(got, box) == 0 and len(got.cloud.keys) > n  # the rest is fused
    before, got = confirmed(True, _with_thing(frame("e", base_pose(-3))))
    assert before > 5 and _there(got, box) >= before


def test_a_place_is_carved_but_for_what_later_keyframes_show_there(tmp_path: Path) -> None:
    """map.md §3, §5: the thing is back in ``e``, after ``c`` saw its place empty, and gone again
    in ``g``: ``c`` clears nothing of it, ``g`` all, whatever update each came in."""
    m = new_map(tmp_path)
    m.update([_with_thing(frame("k", base_pose(0)))])
    m.update([frame("c", base_pose(3))])
    m.update([_with_thing(frame("e", base_pose(-3))), frame("away", base_pose(180))])
    box, xyz = _thing_box(), m.cloud.points()
    ids = {k.name: k.id for k in m.keyframes}
    m.save()

    def carved(m: AnchoredMap, by: str, shown: bool = True) -> int:
        w = m.witness(ids[by])
        assert w is not None
        return int(ObjectMap(m.root).carve([Struck(box, [w])] * 2, xyz,
                                           m.shown_after() if shown else None).sum())

    there = _there(m, box)
    assert there > 5 and carved(m, "c", shown=False) > 0.8 * there
    assert carved(m, "c") == carved(AnchoredMap.load(m.root), "c") == 0
    m.update([frame("g", base_pose(6))])
    ids = {k.name: k.id for k in m.keyframes}
    assert carved(m, "g") > 0.8 * there


@pytest.mark.parametrize("d", [0.0, 0.03, 0.15])
def test_a_cloud_fused_again_after_a_move_leaves_out_what_was_seen_gone(tmp_path: Path, d: float
                                                                        ) -> None:
    """map.md §1 Re-placement, §5: the cleared place moves with the keyframes that saw it."""
    m = new_map(tmp_path)
    m.update([_with_thing(frame("k", base_pose(0)))])
    m.update([frame("c", base_pose(3))])
    m.save()
    box = _thing_box()
    _seen_gone(m, "k", "c")
    move = np.array([0.0, d, 0.0])
    for k in m.keyframes:
        k.T = k.T.copy()
        k.T[:3, 3] += move
        k.sigma_pos_m = 0.5  # fusion's own tolerance clears nothing
    moved = Box(box.centre + move, box.size, box.yaw_deg)
    m._refuse(set())
    assert _there(m, moved) == 0 and len(m.cloud.keys) > 100
    ObjectMap(m.root).save()
    m._refuse(set())
    assert _there(m, moved) > 5
