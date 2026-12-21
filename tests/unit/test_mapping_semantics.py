"""Mapping semantics (spec §2.3) on rendered rooms with known poses (no SfM, no server):

* where the keyframes of one update agree they are one observation — permuting them changes
  nothing but bookkeeping (keyframe names, and the ids that follow capture order); where they
  contradict each other the later one wins, in input order (a place that changed during the
  update is ``test_mapping_latest_wins.py``);
* a later update wins over an earlier one;
* persistent identity: one id and one colour per object for the map's lifetime, OBBs refined as
  evidence accumulates, merges keep the lower id;
* a sequence mapped in one update or split over several gives the same objects and ids;
* capture timestamps are never read.

Updates run the production integration step (``mapping.api.integrate``: latest wins, objects,
cloud) on keyframes whose poses and depth come from the renderer.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.images import load_rgb, save_jpeg
from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.mapping import api, export, ingest, objects, store, validity
from oh_my_slam.mapping.objects import MapObject, ObjectState, canonical_sources
from oh_my_slam.reconstruction.api import FrameReconstruction
from oh_my_slam.segmentation.api import OBB, Detection, obb_iou_upright
from oh_my_slam.segmentation.colors import color_for_id, color_hex_for_id
from tests.synth.mapping import mapping_room, ring
from tests.synth.scene import Box, Room, look_at, render

K = Intrinsics(300.0, 300.0, 200.0, 150.0, 400, 300)
SRC = Path(__file__).resolve().parents[2] / "src" / "oh_my_slam"


# --- harness --------------------------------------------------------------------------------------


@dataclass
class Shot:
    """A keyframe with its true pose, rendered image and depth, and its detections."""

    pose: Pose
    rgb: np.ndarray
    depth: np.ndarray
    dets: list[tuple[str, np.ndarray, float]] = field(default_factory=list)


def shoot(room: Room, poses: list[Pose], depth_noise: float = 0.0, seed: int = 0,
          detect: Any = None) -> list[Shot]:
    """Render ``poses``; each box seen by > 150 px is detected with its label (score 0.85) unless
    ``detect(k, label, mask)`` returns None (missed) or a replacement mask."""
    rng = np.random.default_rng(seed)
    out = []
    for k, pose in enumerate(poses):
        r = render(room, pose, K)
        scale = 1.0 + (rng.uniform(-depth_noise, depth_noise) if depth_noise else 0.0)
        dets = []
        for b, box in enumerate(room.boxes):
            m = r.ids == b + 2
            if detect is not None:
                m = detect(k, box.label, m)
            if m is not None and m.sum() > 150:
                dets.append((box.label, m, 0.85))
        out.append(Shot(pose, r.rgb, (r.depth * scale).astype(np.float32), dets))
    return out


def _detection(label: str, mask: np.ndarray, score: float) -> Detection:
    ys, xs = np.nonzero(mask)
    return Detection(label, score, "fake", mask,
                     (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)))


@dataclass
class Result:
    objs: ObjectState
    cloud: Any
    records: list[store.FrameRecord]
    names: list[str]  # keyframe name of each shot, in the order given


def known_pose_update(mdir: Path, shots: list[Shot], work: Path) -> Result:
    """One ``mapper.sh update`` of ``shots`` with their true poses (placed, well registered)."""
    work.mkdir(parents=True, exist_ok=True)
    with store.MapTransaction(mdir) as tx:
        meta = store.read_meta_or_default(tx)
        old = store.read_frames(tx)
        uid = int(meta.get("update_count", 0)) + 1
        start = int(meta.get("next_frame_index", 0))
        new = []
        for k, sh in enumerate(shots):
            idx = start + k
            name = store.frame_name(idx)
            img = tx.stage("frames") / f"{name}.jpg"
            save_jpeg(sh.rgb, img, quality=95)
            h, w = sh.depth.shape
            frame = FrameReconstruction(img, load_rgb(img, max_side=max(w, h)), sh.depth,
                                        sh.depth > 0, K, K)
            nf = api.NewFrame(ingest.Keyframe(name, idx, img, f"shot {k}", None), frame,
                              [_detection(*d) for d in sh.dets], (w, h))
            nf.record = store.FrameRecord(
                idx, name, f"frames/{name}.jpg", f"shot {k}", 1, w, h, K, sh.pose, w, h,
                pose_source="sfm-global", update_id=uid,
                stats={"observations": 500.0, "reproj_error": 0.5})
            nf.depth = sh.depth
            new.append(nf)
        ctx = api.UpdateContext(tx, meta, old, new, uid, work)
        records, objs, geo = api.integrate(ctx, lambda m: None)
        meta.update(update_count=uid, next_frame_index=start + len(shots),
                    next_object_id=objs.next_id)
        tx.commit(meta)
    return Result(objs, geo.cloud, records, [store.frame_name(start + k)
                                              for k in range(len(shots))])


def exported(res: Result) -> dict[int, Any]:
    return {o.id: o for o in res.objs.exported()}


def match_ids(a: Result, b: Result) -> dict[int, int]:
    """Bijection between the objects of two maps of the same scene (same label, nearest box)."""
    out: dict[int, int] = {}
    ob = {o.id: o for o in b.objs.objects}
    for o in a.objs.objects:
        cands = [p for p in ob.values() if p.label == o.label and p.id not in out.values()]
        assert cands, (o.id, o.label)
        best = min(cands, key=lambda p: float(np.linalg.norm(p.centroid - o.centroid)))
        out[o.id] = best.id
    assert len(out) == len(ob)
    return out


def truth_obb(box: Box) -> OBB:
    from oh_my_slam.core.geometry import rot_z

    return OBB(np.asarray(box.center, float), rot_z(box.yaw), np.asarray(box.size, float))


# --- one update is one observation ---------------------------------------------------------------


def _noisy_shots() -> tuple[Room, list[Shot]]:
    """Fourteen views of the mapping room (more than one keyframe neighbourhood) with ±3 %
    depth noise, a detector that misses the sofa in two views and one flicker false positive (a
    "box" on the wall in one view)."""
    room = mapping_room()

    def detect(k: int, label: str, m: np.ndarray) -> np.ndarray | None:
        return None if (label == "sofa" and k in (2, 5)) else m

    shots = shoot(room, ring(14), depth_noise=0.03, seed=11, detect=detect)
    wall = render(room, shots[7].pose, K).ids == 1
    flick = np.zeros_like(wall)
    flick[40:70, 180:220] = True  # a patch of wall well inside the image
    assert (flick & wall).sum() > 1000
    shots[7].dets.append(("box", flick & wall, 0.6))
    return room, shots


def test_keyframe_order_within_an_update_does_not_matter(tmp_path: Path) -> None:
    from scipy.spatial import cKDTree

    room, shots = _noisy_shots()
    perm = [6, 2, 13, 9, 0, 11, 4, 7, 1, 12, 8, 5, 10, 3]
    a = known_pose_update(tmp_path / "a", shots, tmp_path / "wa")
    b = known_pose_update(tmp_path / "b", [shots[i] for i in perm], tmp_path / "wb")
    ids = match_ids(a, b)  # ids follow capture order: bookkeeping
    # the same cloud, colours and object membership where the keyframes agree (depth as rendered):
    # the order decides only where a keyframe contradicts an earlier one, and the later one wins
    # (spec §2.3; with ±3 % depth noise, bands along some silhouettes seen from far apart). Even
    # as rendered, two later keyframes may contradict a silhouette cell beyond the margin after
    # one re-observed it: the latest wins there too, an earlier re-observation vetoing nothing
    # (map.md §3, C13; ``validity.contradicted_cells``), so a few such cells follow the order
    clean = shoot(room, ring(14))
    c1 = known_pose_update(tmp_path / "c1", clean, tmp_path / "wc1")
    c2 = known_pose_update(tmp_path / "c2", [clean[i] for i in perm], tmp_path / "wc2")
    cids = match_ids(c1, c2)
    relabel = np.vectorize(lambda x: cids.get(int(x), 0) if x else 0, otypes=[np.int64])
    dist, j = cKDTree(c2.cloud.xyz).query(c1.cloud.xyz)
    same = dist == 0
    assert same.mean() > 0.995 and abs(len(c1.cloud) - len(c2.cloud)) < 0.001 * len(c1.cloud)
    assert np.mean(relabel(c1.cloud.label[same]) == c2.cloud.label[j[same]]) > 0.999
    assert np.mean((c1.cloud.rgb[same] == c2.cloud.rgb[j[same]]).all(axis=1)) > 0.99
    # the same objects: labels, evidence, confirmation, points and boxes
    ob = b.objs.by_id()
    for o in a.objs.objects:
        p = ob[ids[o.id]]
        assert (o.label, o.confirmed, o.observations, o.views_in_frustum, o.label_votes) == (
            p.label, p.confirmed, p.observations, p.views_in_frustum, p.label_votes)
        np.testing.assert_array_equal(o.points, p.points)
        np.testing.assert_allclose(o.obb.center, p.obb.center, atol=1e-12)
        np.testing.assert_allclose(o.obb.size, p.obb.size, atol=1e-12)
        # the keyframes that detected it are the same shots
        name_a = dict(zip(a.names, range(len(shots)), strict=True))
        name_b = {n: perm[k] for k, n in enumerate(b.names)}
        shots_a = {name_a[store.frame_name(f)] for f in o.frames}
        shots_b = {name_b[store.frame_name(f)] for f in p.frames}
        assert shots_a == shots_b
    # the three boxes are confirmed once each; the flicker detection stays unconfirmed
    for res in (a, b):
        labels = sorted(o.label for o in res.objs.exported())
        assert labels == ["box", "cabinet", "sofa"], labels
        flicker = [o for o in res.objs.objects if not o.confirmed]
        assert len(flicker) == 1 and flicker[0].observations == 1
        # new ids follow the earliest keyframe that detected each object: the number of its
        # first detection, counting the detections of the keyframes in capture order
        new = sorted(res.objs.objects, key=lambda o: o.id)
        assert [o.frames[0] for o in new] == sorted(o.frames[0] for o in new)
        assert res.objs.next_id == 1 + sum(len(sh.dets) for sh in shots)
        order = [shots[i] for i in (perm if res is b else range(len(shots)))]
        before = np.cumsum([0] + [len(sh.dets) for sh in order])
        for o in new:
            assert before[o.frames[0]] < o.id <= before[o.frames[0] + 1], (o.id, o.frames)


def _attribution_frames(repaint: set[int], uids: list[int],
                        paint: tuple[int, int, int] = (10, 200, 30)) -> list[Any]:
    """Eight keyframes orbiting the default room (``FrameData``: rendered colour, depth and box
    ids), keyframe k of update ``uids[k]``; those in ``repaint`` see everything painted
    ``paint``."""
    from oh_my_slam.mapping.geometry import FrameData
    from tests.synth.scene import default_room, orbit_poses

    room = default_room()
    Kc = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240)
    frames = []
    for i, pose in enumerate(orbit_poses(8)):
        r = render(room, pose, Kc)
        rec = store.FrameRecord(i, store.frame_name(i), "", "", 1, 320, 240, Kc, pose, 320, 240,
                                update_id=uids[i])
        rgb = np.full_like(r.rgb, paint) if i in repaint else r.rgb
        frames.append(FrameData(rec, r.depth.astype(np.float32), r.depth > 0, rgb,
                                np.where(r.ids >= 2, r.ids - 1, 0).astype(np.int32),
                                uids[i] == max(uids)))
    return frames


def test_attribution_latest_update_wins_and_finest_agreeing_view_within_an_update() -> None:
    """Colour and id of a point come from the latest update that sees it; within that update the
    latest keyframe (input order) decides which views are current — the finest of the views
    whose colour agrees with it gives the colour, whatever the order of the list — and a vote
    gives the id."""
    from oh_my_slam.mapping.geometry import (
        COLOUR_SAME,
        _visible,
        attribute_points,
        fused_cloud_points,
    )

    frames = _attribution_frames({7}, [1] * 7 + [2])  # update 2: repainted
    xyz = fused_cloud_points(frames, voxel=0.01, depth_max=6.0)
    rgb, label, seen_new = attribute_points(xyz, frames)
    assert set(np.unique(label)) <= {0, 1, 2, 3} and (label > 0).mean() > 0.05
    # a later update wins wherever it sees a point, although seven older keyframes see it too
    assert seen_new.any() and not seen_new.all()
    assert (rgb[seen_new] == (10, 200, 30)).all()
    assert not (rgb[~seen_new] == (10, 200, 30)).all(axis=1).any()
    # ...and nowhere else: points it cannot see keep the older update's colours
    assert (rgb[~seen_new] != 128).any(axis=1).mean() > 0.9
    # the order of the list is irrelevant: input order is the keyframes' own (their index)
    rev = frames[:7][::-1] + frames[7:]
    rgb2, label2, seen2 = attribute_points(xyz, rev)
    np.testing.assert_array_equal(rgb, rgb2)
    np.testing.assert_array_equal(label, label2)
    np.testing.assert_array_equal(seen_new, seen2)
    # the finest view (smallest footprint) of those that agree with the latest gives the colour
    # (symmetric views may tie exactly)
    old = frames[:7]
    rgb1, _, _ = attribute_points(xyz, old)
    seen_by = [_visible(fd, xyz) for fd in old]
    latest = np.zeros((len(xyz), 3), np.int64)
    for fd, (idx, vv, uu, _) in zip(old, seen_by, strict=True):  # in input order: later wins
        latest[idx] = fd.tone[vv, uu]
    best = np.full(len(xyz), np.inf)
    best_all = np.full(len(xyz), np.inf)
    agreeing = []
    for fd, (idx, vv, uu, fp) in zip(old, seen_by, strict=True):
        ok = np.abs(fd.tone[vv, uu].astype(np.int64) - latest[idx]).max(axis=1) <= COLOUR_SAME
        agreeing.append(ok)
        best[idx[ok]] = np.minimum(best[idx[ok]], fp[ok])
        best_all[idx] = np.minimum(best_all[idx], fp)
    hit = np.zeros(len(xyz), bool)
    for fd, (idx, vv, uu, fp), ok in zip(old, seen_by, agreeing, strict=True):
        finest = ok & (fp == best[idx])
        i = idx[finest]
        hit[i] |= (fd.rgb[vv[finest], uu[finest]] == rgb1[i]).all(axis=1)
    assert hit[np.isfinite(best)].all()
    # where the views agree (a static, evenly lit room: nearly everywhere), that is the finest
    # view of all, as before
    assert np.mean(best[np.isfinite(best)] == best_all[np.isfinite(best)]) > 0.95


def test_within_an_update_a_later_keyframe_wins_where_it_contradicts_an_earlier_one() -> None:
    """Spec §2.3: within one update a later frame wins over an earlier one, in input order. The
    room is repainted while one update's keyframes are taken: the keyframes taken after the
    repaint colour every point they see, though finer views taken before see it too; with the
    same views in the other input order, the earlier colours are the latest and win wherever a
    keyframe taken after the repaint does not see alone."""
    from oh_my_slam.mapping.geometry import _visible, attribute_points, fused_cloud_points

    paint = (230, 20, 230)
    before = _attribution_frames(set(), [1] * 8)
    xyz = fused_cloud_points(before, voxel=0.01, depth_max=6.0)
    unchanged, _, _ = attribute_points(xyz, before)
    assert not np.all(unchanged == paint, axis=1).any()

    def seen(frames: list[Any]) -> np.ndarray:
        out = np.zeros(len(xyz), bool)
        for fd in frames:
            out[_visible(fd, xyz)[0]] = True
        return out

    later = _attribution_frames({5, 6, 7}, [1] * 8, paint)  # the last three see the repaint
    rgb, _, _ = attribute_points(xyz, later)
    late = seen(later[5:])
    assert 0.2 < late.mean() < 0.95
    np.testing.assert_array_equal(np.all(rgb == paint, axis=1), late)  # wherever they see it
    np.testing.assert_array_equal(rgb[~late], unchanged[~late])  # and only there
    # the same views, input order reversed: the repainted views are now the earliest
    for fd in later:
        fd.rec.index = 7 - fd.rec.index
    rgb2, _, _ = attribute_points(xyz, later)
    alone = late & ~seen(later[:5])  # what only the repainted views see
    assert alone.any() and not alone.all()
    np.testing.assert_array_equal(np.all(rgb2 == paint, axis=1), alone)


def test_object_id_vote_needs_a_third_of_the_views() -> None:
    """A mask that bleeds onto the floor in one of six views does not label the floor."""
    from oh_my_slam.mapping.geometry import FrameData, _attribute_update

    pts = np.array([[0.0, 0.0, 2.0]])
    frames = []
    for k in range(6):
        rec = store.FrameRecord(k, store.frame_name(k), "", "", 1, 5, 5,
                                Intrinsics(5.0, 5.0, 2.0, 2.0, 5, 5), Pose.identity(), 5, 5)
        lab = np.full((5, 5), 7 if k == 0 else 0, np.int32)
        frames.append(FrameData(rec, np.full((5, 5), 2.0, np.float32), np.ones((5, 5), bool),
                                np.full((5, 5, 3), 40 + k, np.uint8), lab, True))
    _, _, label = _attribute_update(pts, frames)
    assert label[0] == 0  # 1 vote of 6
    frames[1].labels[:] = 7
    _, _, label = _attribute_update(pts, frames)
    assert label[0] == 7  # 2 of 6 = a third


# --- latest wins across updates ------------------------------------------------------------------


def test_later_update_wins_over_an_earlier_one(tmp_path: Path) -> None:
    """Update 1 sees a room with a box; update 2, with far fewer keyframes, sees it without the
    box and with repainted walls: the box is removed, and wherever update 2 sees the room its
    colours replace update 1's."""
    box = Box(np.array([0.0, 0.2, 0.4]), np.array([0.7, 0.6, 0.8]), 0.2, (220, 40, 40), "cabinet")
    before = Room(boxes=[box])
    after = Room(boxes=[], wall_color=(40, 60, 200))
    mdir = tmp_path / "m"
    r1 = known_pose_update(mdir, shoot(before, ring(10)), tmp_path / "w1")
    (cab,) = r1.objs.exported()
    r2 = known_pose_update(mdir, shoot(after, ring(3, start=0.4)), tmp_path / "w2")
    assert r2.objs.exported() == [] and cab.id in r2.objs.summary["removed"]
    assert not (mdir / objects.points_file(cab.id)).exists()
    assert (r2.cloud.label == 0).all()
    # a wall point seen by update 2 carries update 2's (blue) colour
    new_ids = {r.index for r in r2.records if r.update_id == 2}
    reader = store.MapReader(mdir)
    assert {f.index for f in reader.frames if f.update_id == 2} == new_ids
    blue = (r2.cloud.rgb[:, 2] > 120) & (r2.cloud.rgb[:, 0] < 90)
    assert blue.mean() > 0.2
    # ids are never reused: the next object gets a fresh id
    r3 = known_pose_update(mdir, shoot(before, ring(4, start=1.0)), tmp_path / "w3")
    (again,) = [o for o in r3.objs.objects if o.label == "cabinet"]
    assert again.id > cab.id


def test_a_published_object_stays_published_until_latest_wins_removes_it(
        tmp_path: Path) -> None:
    """Published objects stay published (user ruling 2026-10-05): one keyframe publishes a
    cabinet (the only keyframe that has it in view); the next update's keyframes see it in place
    without detecting it, which alone would leave it a candidate (one detection of the two that
    confirm an object more keyframes see). It stays exported with its id, label and colour,
    over another such update, until an update sees through its place: then it is removed."""
    box = Box(np.array([0.0, 0.2, 0.4]), np.array([0.7, 0.6, 0.8]), 0.2, (220, 40, 40), "cabinet")
    room = Room(boxes=[box])
    poses = ring(10)
    mdir = tmp_path / "m"
    r1 = known_pose_update(mdir, shoot(room, poses[:1]), tmp_path / "w1")
    (cab,) = r1.objs.exported()
    blind = shoot(room, poses[1:4], detect=lambda k, label, m: None)
    for k, shots in enumerate([blind, shoot(room, poses[5:7], detect=lambda k, label, m: None)]):
        r = known_pose_update(mdir, shots, tmp_path / f"w{k + 2}")
        (o,) = r.objs.objects
        assert len(o.reliable_frames()) < objects.CONFIRM_DETECTIONS < o.views_in_frustum
        (now,) = r.objs.exported()
        assert (now.id, now.label, now.color) == (cab.id, cab.label, cab.color)
        assert r.objs.summary["removed"] == []
        persisted = json.loads((mdir / objects.OBJECTS_JSON).read_text())["objects"]
        assert [(d["id"], d["published"], d["confirmed"]) for d in persisted] == [
            (cab.id, True, True)]
    r4 = known_pose_update(mdir, shoot(Room(boxes=[]), poses[6:9]), tmp_path / "w4")
    assert r4.objs.exported() == [] and r4.objs.summary["removed"] == [cab.id]


def test_removal_needs_the_update_as_a_whole() -> None:
    """Keyframes that see through an object do not remove it when a later keyframe of the update
    sees it in place (the latest wins; monocular depth errors); an update that sees it in place
    clears its strikes, one whose latest keyframes see through it removes it. Absence, like
    presence, needs two keyframes: one keyframe gives a strike, however established the
    object."""
    def obj() -> MapObject:
        return MapObject(4, "box", {"box": 4.0}, [0.9] * 4, np.zeros((10, 3), np.float32),
                         frames=[0, 1, 2, 3], confirmed=True)

    through = [objects.Verdict(i + 10, 0.95, True) for i in range(3)]
    in_place = [objects.Verdict(i + 20, 0.05, True) for i in range(2)]
    o = obj()
    o.strikes = 1
    assert objects._absence([o], {4: through + in_place}) == []
    assert o.strikes == 0  # the latest keyframes saw it in place
    later = [objects.Verdict(v.frame + 20, v.share, True) for v in through]
    assert objects._absence([obj()], {4: in_place + later}) == [4]  # then gone: it went
    assert objects._absence([obj()], {4: through}) == [4]  # >= 3 keyframes, all through
    # two keyframes: an established object (>= 4 detections) goes, a weak one gets a strike
    assert objects._absence([obj()], {4: through[:2]}) == [4]
    weak = obj()
    weak.frames = [0, 1]
    assert objects._absence([weak], {4: through[:2]}) == [] and weak.strikes == 1
    assert objects._absence([weak], {4: through[:2]}) == [4]  # a second strike (a later update)
    one = obj()
    assert objects._absence([one], {4: through[:1]}) == [] and one.strikes == 1
    # from poses few matches support: a strike
    assert objects._absence([obj()], {4: [objects.Verdict(f, 0.95, False) for f in (0, 1)]}) == []


def test_an_earlier_re_observation_vetoes_no_later_contradiction() -> None:
    """map.md §3, C13 (R0400 ruling): the latest observation of a cell wins in request order;
    an earlier keyframe that re-observed it within the margin does not keep it against two later
    keyframes that contradict it beyond the margin (plain votes, not beyond 1.5 times it), while
    one plain vote alone stays noise and a re-observation after the votes ends them."""
    d = np.full((8, 8), 2.0, np.float32)
    old = validity.View(d, d > 0, K, Pose.identity())
    gh, gw = 2, 2
    none = np.zeros((gh, gw), bool)
    cell = none.copy()
    cell[0, 0] = True
    agree, plain = (none, cell, none), (cell, none, none)

    def judged(*verdicts: tuple[np.ndarray, ...]) -> bool:
        return bool(validity.contradicted_cells(
            old, [old] * len(verdicts), lambda f, vs: list(verdicts))[0, 0])

    assert judged(agree, plain, plain)
    assert judged(plain, plain)
    assert not judged(agree, plain)
    assert not judged(plain, plain, agree)
    assert judged(agree, (cell, none, cell))  # one vote beyond 1.5 times the margin


def test_pixels_are_invalidated_when_the_latest_view_contradicts_them() -> None:
    """map.md §3, C13 (R0400): the latest keyframe with a verdict on a cell decides, never a
    majority: five later keyframes that see the box again keep it against two earlier ones that
    saw through it; in the reverse order, the two that see through it last remove it."""
    box = Box(np.array([0.0, 0.0, 0.4]), np.array([0.6, 0.6, 0.8]))
    with_box, without = Room(boxes=[box]), Room(boxes=[])
    old_pose = look_at(np.array([2.2, 0.3, 1.4]), np.array([0.0, 0.0, 0.4]))
    old = validity.View(render(with_box, old_pose, K).depth,
                        render(with_box, old_pose, K).depth > 0, K, old_pose)
    near = [look_at(np.array([2.1, y, 1.5]), np.array([0.0, 0.0, 0.4]))
            for y in (-0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7)]

    def view(room: Room, pose: Pose) -> validity.View:
        d = render(room, pose, K).depth
        return validity.View(d, d > 0, K, pose)

    box_px = render(with_box, old_pose, K).ids == 2
    two_through = [view(without, near[0]), view(without, near[1])]
    cells = validity.contradicted_cells(old, two_through)
    assert validity.cells_to_pixels(cells, old.depth.shape)[box_px].mean() > 0.6
    # the same two keyframes followed by five that still see the box: kept
    mixed = two_through + [view(with_box, p) for p in near[2:]]
    cells = validity.contradicted_cells(old, mixed)
    assert validity.cells_to_pixels(cells, old.depth.shape)[box_px].mean() < 0.02
    # the five first, the two that see through it last: the latest wins, not the majority
    cells = validity.contradicted_cells(old, mixed[::-1])
    assert validity.cells_to_pixels(cells, old.depth.shape)[box_px].mean() > 0.6


# --- persistent identity -------------------------------------------------------------------------


def test_identity_colour_and_obb_refinement_across_updates(tmp_path: Path) -> None:
    """Objects keep their id and colour over three updates; a box seen from one side first gets
    a better OBB once the other side is observed."""
    room = mapping_room()
    mdir = tmp_path / "m"
    first = known_pose_update(mdir, shoot(room, ring(5, start=0.0, span=np.pi / 2)),
                              tmp_path / "w1")
    ids = {o.label: o.id for o in first.objs.exported()}
    assert set(ids) == {"cabinet", "box", "sofa"}
    iou1 = {o.label: obb_iou_upright(o.obb, truth_obb(b))
            for o in first.objs.exported() for b in room.boxes if b.label == o.label}
    later = [known_pose_update(mdir, shoot(room, ring(5, start=s, span=np.pi / 2)),
                               tmp_path / f"w{k}") for k, s in ((2, np.pi), (3, 1.5 * np.pi))]
    final = later[-1]
    for o in final.objs.exported():
        assert o.id == ids[o.label] and o.color_hex == color_hex_for_id(ids[o.label])
    assert sorted(o.id for o in final.objs.exported()) == sorted(ids.values())
    iou3 = {o.label: obb_iou_upright(o.obb, truth_obb(b))
            for o in final.objs.exported() for b in room.boxes if b.label == o.label}
    assert all(iou3[k] >= iou1[k] - 0.02 for k in ids), (iou1, iou3)
    assert np.mean(list(iou3.values())) > np.mean(list(iou1.values())) + 0.05, (iou1, iou3)
    assert min(iou3.values()) > 0.6, iou3
    # each published object's display colour is a pure function of its id
    for o in export.map_objects(store.MapReader(mdir))[1]:
        assert o.color_hex == color_hex_for_id(o.id)


def test_merge_keeps_the_lower_id(tmp_path: Path) -> None:
    """A sofa seen only in halves by update 1 becomes two objects; update 2 sees it whole and
    the two merge into the lower id, which old keyframes' instances now resolve to."""
    sofa = Box(np.array([0.0, 0.0, 0.4]), np.array([2.4, 0.8, 0.8]), 0.0, (50, 70, 210), "sofa")
    room = Room(boxes=[sofa])
    # three views of each half, so that the fused cloud keeps the front the halves' boxes are
    # fitted to (a surface seen by fewer than 3 keyframes does not survive the fusion, and a
    # keyframe's vote for an object counts only inside the object's box)
    left = [look_at(np.array([x, -2.2, 1.2]), np.array([x, 0.0, 0.4]))
            for x in (-1.4, -1.1, -0.8)]
    right = [look_at(np.array([x, -2.2, 1.2]), np.array([x, 0.0, 0.4])) for x in (0.8, 1.1, 1.4)]

    def half(poses: list[Pose], keep_x: Any) -> Any:
        """Detector that only segments the part of the sofa where ``keep_x(x_map)``."""
        def detect(k: int, label: str, m: np.ndarray) -> np.ndarray:
            v, u = np.nonzero(m)
            z = render(room, poses[k], K).depth[v, u]
            cam = np.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], 1)
            keep = keep_x(poses[k].apply(cam)[:, 0])
            out = np.zeros_like(m)
            out[v[keep], u[keep]] = True
            return out
        return detect

    mdir = tmp_path / "m"
    r1 = known_pose_update(mdir, shoot(room, left, detect=half(left, lambda x: x < -0.35))
                           + shoot(room, right, detect=half(right, lambda x: x > 0.35)),
                           tmp_path / "w1")
    halves = sorted(o.id for o in r1.objs.exported())
    assert len(halves) == 2 and len(r1.objs.objects) == 2
    whole = [look_at(np.array([x, -2.3, 1.4]), np.array([x, 0.0, 0.4])) for x in (-0.3, 0.0, 0.3)]
    shots = shoot(room, whole)
    assert all(len(sh.dets) == 1 for sh in shots)
    r2 = known_pose_update(mdir, shots, tmp_path / "w2")
    (merged,) = r2.objs.objects
    assert merged.id == halves[0] and r2.objs.merged_into == {halves[1]: halves[0]}
    assert r2.objs.resolve(halves[1]) == halves[0]
    assert not (mdir / objects.points_file(halves[1])).exists()
    assert merged.obb.size[0] > 2.0 and merged.observations == 9
    # every labelled cloud point, including those attributed from update 1's keyframes whose
    # instances name the merged id, carries the kept id and its colour
    assert set(np.unique(r2.cloud.label)) == {0, halves[0]}
    reader = store.MapReader(mdir)
    _, objs_ = export.map_objects(reader)
    src = export.map_source(export.map_cloud(reader), objs_, reader.frames)
    assert src.labels is not None and set(np.unique(src.labels)) == {0, halves[0]}
    assert [o.id for o in objs_] == [halves[0]] and objs_[0].color == color_for_id(halves[0])
    r1_insts = [i["object_id"] for r in reader.frames if r.update_id == 1
                for i in reader.instances(r)]
    assert sorted(set(r1_insts)) == halves  # old instance files keep the merged id...


# --- one update vs several -----------------------------------------------------------------------


def test_split_updates_give_the_same_objects_and_ids(tmp_path: Path) -> None:
    """The same twelve views mapped in one update and in three give the same objects, labels,
    ids and (nearly) the same boxes; an object detected in two views at the end of one split and
    two at the start of the next is confirmed in both cases."""
    room = mapping_room()

    def detect(k: int, label: str, m: np.ndarray) -> np.ndarray | None:
        # the green box is only detected in views 2-5 (it straddles the first split)
        return m if label != "box" or 2 <= k <= 5 else None

    shots = shoot(room, ring(12, span=1.5 * np.pi), depth_noise=0.02, seed=5, detect=detect)
    one = known_pose_update(tmp_path / "one", shots, tmp_path / "w1")
    split_dir = tmp_path / "split"
    for k, part in enumerate((shots[:4], shots[4:8], shots[8:])):
        three = known_pose_update(split_dir, part, tmp_path / f"w3{k}")
    a, b = exported(one), exported(three)
    assert sorted(a) == sorted(b), (a, b)
    for oid, o in a.items():
        p = b[oid]
        assert o.label == p.label and o.color == p.color and o.observations == p.observations
        assert obb_iou_upright(o.obb, p.obb) > 0.9, (o.label, o.obb, p.obb)
        assert np.linalg.norm(o.obb.center - p.obb.center) < 0.05
    assert {o.label for o in a.values()} == {"cabinet", "box", "sofa"}


def test_split_ids_do_not_depend_on_earlier_updates_bookkeeping(tmp_path: Path) -> None:
    """A sofa seen only in halves by the first split becomes two objects there (merged when the
    second split sees it whole), and the first split's flicker detection stays an unconfirmed
    candidate: neither shifts the ids of later objects — the one-update map and the split map
    give every object the same id."""
    sofa = Box(np.array([0.0, 0.0, 0.4]), np.array([2.4, 0.8, 0.8]), 0.0, (50, 70, 210), "sofa")
    cab = Box(np.array([0.2, 1.6, 0.4]), np.array([0.6, 0.5, 0.8]), 0.0, (220, 40, 40),
              "cabinet")
    room = Room(boxes=[sofa, cab])
    # three views of each half, so that the fused cloud keeps the front the halves' boxes are
    # fitted to (a surface seen by fewer than 3 keyframes does not survive the fusion, and a
    # keyframe's vote for an object counts only inside the object's box)
    left = [look_at(np.array([x, -2.2, 1.2]), np.array([x, 0.0, 0.4]))
            for x in (-1.4, -1.1, -0.8)]
    right = [look_at(np.array([x, -2.2, 1.2]), np.array([x, 0.0, 0.4])) for x in (0.8, 1.1, 1.4)]
    whole = [look_at(np.array([x, -2.3, 1.4]), np.array([x, 0.0, 0.4])) for x in (-0.3, 0.0, 0.3)]
    behind = [look_at(np.array([x, 2.3, 1.4]), np.array([0.2, 1.6, 0.4])) for x in (-0.3, 0.2, 0.7)]

    def half(poses: list[Pose], keep_x: Any) -> Any:
        def detect(k: int, label: str, m: np.ndarray) -> np.ndarray | None:
            if label != "sofa":
                return None
            v, u = np.nonzero(m)
            z = render(room, poses[k], K).depth[v, u]
            cam = np.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], 1)
            keep = keep_x(poses[k].apply(cam)[:, 0])
            out = np.zeros_like(m)
            out[v[keep], u[keep]] = True
            return out
        return detect

    first = (shoot(room, left, detect=half(left, lambda x: x < -0.35))
             + shoot(room, right, detect=half(right, lambda x: x > 0.35)))
    wall = render(room, first[1].pose, K).ids == 1
    flick = np.zeros_like(wall)
    flick[40:70, 180:220] = True
    first[1].dets.append(("box", flick & wall, 0.6))  # a one-off false positive
    second = shoot(room, whole, detect=lambda k, lab, m: m if lab == "sofa" else None)
    third = shoot(room, behind, detect=lambda k, lab, m: m if lab == "cabinet" else None)
    assert all(sh.dets for sh in first + second + third)
    one = known_pose_update(tmp_path / "one", first + second + third, tmp_path / "w1")
    for k, part in enumerate((first, second, third)):
        split = known_pose_update(tmp_path / "split", part, tmp_path / f"w3{k}")
    assert len(split.objs.merged_into) == 1  # the halves merged in the second split
    ids = {o.id: (o.label, o.confirmed) for o in one.objs.objects}
    assert ids == {o.id: (o.label, o.confirmed) for o in split.objs.objects}, ids
    assert sorted(lab for lab, ok in ids.values() if ok) == ["cabinet", "sofa"]
    assert sorted(exported(one)) == sorted(exported(split))
    assert one.objs.next_id == split.objs.next_id


# --- inputs ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["missing", "empty", "hidden-only"])
def test_update_creates_a_map_in_a_missing_or_empty_folder(tmp_path: Path, kind: str) -> None:
    from oh_my_slam.mapping.api import update
    from tests.fakes.client import FakeClient
    from tests.synth.mapping import add_frames

    client = FakeClient()
    (img,) = add_frames(client, mapping_room(), ring(1), tmp_path / "in", "p")
    mdir = tmp_path / "map"
    if kind != "missing":
        mdir.mkdir()
    if kind == "hidden-only":
        (mdir / ".DS_Store").write_bytes(b"x")
    res = update(mdir, [img], client=client, progress=lambda m: None)
    assert store.classify(mdir) == "map" and res.new_frames == ["f000000"]
    assert store.MapReader(mdir).meta["update_count"] == 1


def test_update_refuses_a_non_empty_folder_that_is_not_a_map(tmp_path: Path) -> None:
    from oh_my_slam.core.errors import NotAMapError
    from oh_my_slam.mapping.api import update
    from tests.fakes.client import FakeClient
    from tests.synth.mapping import add_frames

    client = FakeClient()
    (img,) = add_frames(client, mapping_room(), ring(1), tmp_path / "in", "p")
    other = tmp_path / "notes"
    other.mkdir()
    (other / "todo.txt").write_text("keep me")
    with pytest.raises(NotAMapError):
        update(other, [img], client=client, progress=lambda m: None)
    assert [p.name for p in other.iterdir()] == ["todo.txt"]
    assert (other / "todo.txt").read_text() == "keep me"
    assert client.calls["geometry"] == 0  # refused before any inference


def test_capture_timestamps_are_not_used(tmp_path: Path) -> None:
    """Keyframes follow the input order whatever the files' EXIF capture times and mtimes say,
    and the mapping code never reads either."""
    from PIL import Image

    d = tmp_path / "caps"
    d.mkdir()
    for k, name in enumerate(("a.jpg", "b.jpg", "c.jpg")):
        exif = Image.Exif()
        exif[0x0132] = f"2026:01:0{3 - k} 12:00:00"  # DateTime, in reverse order
        exif.get_ifd(0x8769)[0x9003] = f"2026:01:0{3 - k} 12:00:00"  # DateTimeOriginal
        Image.new("RGB", (16, 12), (40 * k, 0, 0)).save(d / name, exif=exif)
        os.utime(d / name, (1_000_000 - k * 1000, 1_000_000 - k * 1000))  # mtimes reversed
    kfs = list(ingest.keyframes(ingest.resolve_inputs(sorted(d.iterdir())),
                                tmp_path / "frames", 0))
    assert [Path(k.source).name for k in kfs] == ["a.jpg", "b.jpg", "c.jpg"]
    assert [k.index for k in kfs] == [0, 1, 2]
    pattern = re.compile(r"DateTime|0x9003|0x0132|getmtime|st_mtime|st_ctime|st_birthtime")
    hits = [p.name for p in (SRC / "mapping").glob("*.py") if pattern.search(p.read_text())]
    assert hits == []


def test_canonical_points_compose() -> None:
    rng = np.random.default_rng(3)
    a = rng.uniform(-1, 1, (40000, 3)).astype(np.float32)
    b = rng.uniform(-1, 1, (30000, 3)).astype(np.float32)
    sa = rng.integers(0, 4, len(a)).astype(np.uint8)
    sb = rng.integers(0, 4, len(b)).astype(np.uint8)
    whole, sources = canonical_sources(np.concatenate([a, b]), np.concatenate([sa, sb]))
    assert len(whole) == objects.POINT_CAP
    ca, csa = canonical_sources(a, sa)
    perm = rng.permutation(len(a) + len(b))
    for p, s in ((np.concatenate([ca, b]), np.concatenate([csa, sb])),
                 (np.concatenate([b, a]), np.concatenate([sb, sa])),
                 (np.concatenate([a, b])[perm], np.concatenate([sa, sb])[perm])):
        got, got_sources = canonical_sources(p, s)
        np.testing.assert_array_equal(got, whole)
        np.testing.assert_array_equal(got_sources, sources)
    keys = np.floor(whole.astype(np.float64) / objects.POINT_VOXEL)
    assert len(np.unique(keys, axis=0)) == len(whole)


def test_a_rebuild_judges_its_keyframes_update_by_update() -> None:
    """A rebuild maps the keyframes of several updates at once (``mapping.api._try_rebuild``):
    their verdicts are judged update by update, as those updates judged them. Two keyframes
    that saw through a weakly established object gave a strike in each of two updates: the
    second strike removes it. Judged as one update, the two keyframes give one strike only."""
    def obj() -> MapObject:
        return MapObject(4, "box", {"box": 4.0}, [0.9] * 4, np.zeros((10, 3), np.float32),
                         frames=[0, 1], confirmed=True)

    two = [objects.Verdict(10, 0.95, True), objects.Verdict(20, 0.95, True)]
    together = obj()
    assert objects._absence([together], {4: two}, uids={10: 2, 20: 2}) == []
    assert together.strikes == 1
    apart = obj()
    assert objects._absence([apart], {4: two}, uids={10: 2, 20: 3}) == [4]


def test_a_partly_occluded_verdict_weighs_by_what_it_sees() -> None:
    """In the majority of ``_judgement`` a keyframe that sees only part of a place (a vase in
    front of it) counts by what it sees: two partial verdicts that see through it, at a fifth of
    a whole one each, do not outweigh one whole verdict that is not sure."""
    o = MapObject(4, "box", {"box": 4.0}, [0.9] * 4, np.zeros((10, 3), np.float32),
                  frames=[0, 1, 2, 3], confirmed=True)
    partial = [objects.Verdict(f, 0.95, True, partial=True, weight=0.2) for f in (10, 11)]
    unsure = objects.Verdict(12, 0.5, True)  # neither in place nor through
    assert objects._judgement(o, [*partial, unsure]) is None
    whole = [objects.Verdict(f, 0.95, True) for f in (10, 11)]
    assert objects._judgement(o, [*whole, unsure]) == "gone"


def test_a_published_id_returns_to_its_founder() -> None:
    """A weak first update published two windows, 9 and 22; a rebuild merged them into one
    object, which keeps 9 while 22 resolves to it provisionally (``rebuild_merged``); a later
    rebuild separates them again: 22 goes back to the window of the detection it was first
    given with, though that window now also owns detections published as 9."""
    from types import SimpleNamespace as Ns

    def ob(*dets: object) -> object:
        return Ns(members=[Ns(detection=d) for d in dets])

    d9, d22, d9_later, new = object(), object(), object(), object()
    prior = {id(d9): 9, id(d22): 22, id(d9_later): 9}
    # the first rebuild: one object (provisional id 100) owns all three
    final, taken, absorbed = objects._published_ids(
        [100, 100, 100], [ob(d9), ob(d22), ob(d9_later)], [1, 5, 30],  # type: ignore[list-item]
        lambda k: k, {100: 1}, prior, floor=26, count=40)
    assert final == {100: 9} and taken == {9} and absorbed == {22: 100}
    state = objects.ObjectState(
        [MapObject(9, "window", {"window": 1.0}, [0.9], np.zeros((0, 3), np.float32))], 40)
    rb = Ns(merged_into={}, created={9: 1, 22: 1})
    assert objects._carry_identity(state, rb, final, absorbed, set()) == []
    assert state.rebuild_merged == {22: 9} and state.resolve(22) == 9
    # the next rebuild: two objects; 9 was first given to d9 (A), 22 to d22 (B)
    final, taken, absorbed = objects._published_ids(
        [100, 101, 101, 100], [ob(d9), ob(d22), ob(d9_later), ob(new)],  # type: ignore[list-item]
        [1, 5, 30, 41], lambda k: k, {100: 1, 101: 5}, prior, floor=26, count=45)
    assert final == {100: 9, 101: 22} and absorbed == {}
    state = objects.ObjectState(
        [MapObject(i, "window", {"window": 1.0}, [0.9], np.zeros((0, 3), np.float32))
         for i in (9, 22)], 45)
    assert objects._carry_identity(state, rb, final, absorbed, set()) == []
    assert state.rebuild_merged == {} and state.resolve(22) == 22


def test_a_published_id_outranks_a_lower_candidate_id() -> None:
    """An object a rebuild finds both a candidate's id (5, never exported) and a published one
    (7) on keeps the published one."""
    from types import SimpleNamespace as Ns

    d5, d7 = object(), object()
    final, _, absorbed = objects._published_ids(
        [100, 100], [Ns(members=[Ns(detection=d5)]), Ns(members=[Ns(detection=d7)])],  # type: ignore[list-item]
        [1, 2], lambda k: k, {100: 1}, {id(d5): 5, id(d7): 7}, floor=10, count=10,
        published={7})
    assert final == {100: 7} and absorbed == {5: 100}


def test_a_rebuilt_object_without_an_id_is_numbered_on_from_the_map_s_count() -> None:
    """A rebuilt object that got no id from its stored detections, and whose first detection's
    number falls among the map's (below the floor), takes the next number from the count."""
    from types import SimpleNamespace as Ns

    d5, d9 = object(), object()
    final, _, _ = objects._published_ids(
        [100, 101], [Ns(members=[Ns(detection=d5)]), Ns(members=[Ns(detection=d9)])],  # type: ignore[list-item]
        [1, 4], lambda k: k, {100: 1, 101: 4}, {id(d5): 5}, floor=10, count=12, published={5})
    assert final == {100: 5, 101: 12}


def test_a_legacy_objects_json_infers_published_from_what_it_exported() -> None:
    """An objects.json written before the ``published`` flag: an object is published when the
    old ``exported()`` rule held (confirmed, a box, enough map-cloud points or not yet
    counted); the flag then round-trips."""
    box = OBB(np.zeros(3), np.eye(3), np.array([0.3, 0.3, 0.3])).to_dict()
    pts = np.zeros((0, 3), np.float32)

    def legacy(confirmed: bool, obb: Any, cloud: Any, least: Any) -> MapObject:
        d = MapObject(1, "cup", {"cup": 1.0}, [0.9], pts).to_dict()
        del d["published"]
        d.update(confirmed=confirmed, obb=obb, cloud_points=cloud, cloud_min_points=least)
        return MapObject.from_dict(d, pts)

    cases = [((True, box, 50, 20), True), ((True, box, None, None), True),
             ((True, box, 5, 20), False), ((True, None, 50, 20), False),
             ((False, box, 50, 20), False),
             ((True, box, objects.EXPORT_MIN_CLOUD_POINTS, None), True),
             ((True, box, objects.EXPORT_MIN_CLOUD_POINTS - 1, None), False)]
    for args, want in cases:
        o = legacy(*args)
        assert o.published is want, args
        assert o.confirmed is args[0], args
        back = MapObject.from_dict(json.loads(json.dumps(o.to_dict())), pts)
        assert (back.published, back.confirmed) == (want, args[0]), args


def test_a_merge_keeps_the_published_id_before_a_lower_candidates(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """When the extension merges a stored candidate (id 5, never exported) with a stored
    published object (id 7), the published id survives and the candidate's resolves to it: the
    lower id is kept only between two published or two unpublished objects."""
    rng = np.random.default_rng(0)

    def stored(oid: int, confirmed: bool) -> MapObject:
        pts = (rng.uniform(-0.2, 0.2, (200, 3)) + [0.0, 0.0, 0.3]).astype(np.float32)
        return MapObject(oid, "box", {"box": 1.0}, [0.9], pts, frames=[0, 1],
                         confirmed=confirmed)

    candidate, published = stored(5, False), stored(7, True)
    state = ObjectState([candidate, published], 10)
    monkeypatch.setattr(objects, "_merge_strength", lambda a, b, *rest: 2.0)
    alias: dict[int, int] = {}
    assert objects._merge(state, {5, 7}, alias) == 1
    assert alias == {5: 7} and [o.id for o in state.objects] == [7]
    # update_objects records a stored id's merge (``merged_into``): 5 resolves to 7
    state.merged_into.update({old: keeper for old, keeper in alias.items() if old < 10})
    assert state.resolve(5) == 7
