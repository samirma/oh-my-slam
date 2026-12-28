"""Rules of the engine (``mapping.anchored``): only registered frames give content; pose
duplicates; the floor of a map with a sent camera height; the direction spread of the
camera-height scale; the files of a map's keyframes; what an update saw gone."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import AnchoredMap, ScaleState
from oh_my_slam.mapping.anchored_objects import Box, ObjectMap, Struck
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, new_map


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


def test_a_rejected_frame_leaves_nothing_and_another_camera_is_no_duplicate(tmp_path: Path
                                                                            ) -> None:
    """A rejected frame adds nothing to the map; a frame of another camera at a keyframe's pose
    is no duplicate."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    n = len(m.cloud.keys)
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    pl = m.update([frame("blank", base_pose(10), rgb=blank, depth=False, mono=1.0)])[0]
    assert pl.status == "rejected" and pl.keyframe is None
    assert len(m.cloud.keys) == n and len(m.keyframes) == 1
    f = frame("other", base_pose(0))
    f.camera_id = "cam2"
    assert m.update([f])[0].status == "registered"


def test_a_map_with_a_camera_height_stands_on_its_floor(tmp_path: Path) -> None:
    """map.md §1, §6: with a camera height, the origin is the floor below
    the first registered frame, which stands at that height; floor_z_m is about 0."""
    m = new_map(tmp_path)
    T0 = base_pose(0, pitch_deg=-20.0)
    m.update([frame("a", T0, mono=1.0, height=0.5)])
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
    s.estimate()
    assert s.source == "camera_height" and s.sigma_rel >= spread
    s.height_yaws = [0.0, 1.0, 2.0, 3.0]  # one direction: nothing to compare
    assert s.direction_spread() == 0.0
    assert ScaleState.from_json(s.to_json()) == s


def test_small_edges(tmp_path: Path) -> None:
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


def test_depth_never_overrides_too_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                         ) -> None:
    """api.md §4: a too-close frame whose image does not place it, but whose depth would, is
    rejected too_close: depth correspondences never count toward the 300 inliers."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    monkeypatch.setattr(an, "TOO_CLOSE_M", 100.0)
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    near = frame("near", base_pose(10), rgb=blank)
    got = m.place(near, an.features(blank), m.candidates_for(None))  # no edge: its depth places nothing
    assert (got.status, got.T, got.inliers) == ("rejected", None, 0)
    p = m.update([frame("near", base_pose(10), rgb=blank)])[0]
    assert (p.status, p.reason) == ("rejected", "too_close")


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

    assert m.witness("gone") is None  # no keyframe of the map
    there = _there(m, box)
    assert there > 5 and carved(m, "c", shown=False) > 0.8 * there
    assert carved(m, "c") == carved(AnchoredMap.load(m.root), "c") == 0
    m.update([frame("g", base_pose(6))])
    ids = {k.name: k.id for k in m.keyframes}
    assert carved(m, "g") > 0.8 * there


