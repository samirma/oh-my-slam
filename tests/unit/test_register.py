"""``mapping.register`` on a multi-view model that knows the true poses: which images an update
and a locate place, why the others are not, and the frame and size of a new map (map.md §1, §2,
api.md §4, §6)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import placement as at
from oh_my_slam.mapping import register as reg
from oh_my_slam.mapping.fused_map import FusedMap
from oh_my_slam.mapping.matching import features, verified
from oh_my_slam.reconstruction.multiview import Answer
from tests.synth.room import Room, base_pose, look, render

K = Intrinsics(135.0, 135.0, 160.0, 120.0, 320, 240, "given")
UNIT = 0.4
ROOM = Room()


class Model:
    """Answers from the truth: ``poses`` (by file) and the room's own depth. ``loose``: files whose
    two passes disagree; ``unsure``: by how many degrees they do for a file; ``blind``: files the
    monocular model sees no depth in; ``seen``: another pose the model takes a file to be at;
    ``lens``: the focal length it finds, over the true one."""

    def __init__(self) -> None:
        self.poses: dict[Path, NDArray[np.float64]] = {}
        self.depth: dict[Path, NDArray[np.float32]] = {}
        self.K: dict[Path, Intrinsics] = {}
        self.loose: set[Path] = set()
        self.unsure: dict[Path, float] = {}
        self.blind: set[Path] = set()
        self.seen: dict[Path, NDArray[np.float64]] = {}
        self.calls: list[list[Path]] = []
        self.metres = 1.0  # the monocular model's error
        self.lens = 1.0

    def stop(self) -> bool:
        return False

    def views(self, images: list[Path]) -> list[Answer]:
        self.calls.append(images)
        out = []
        for i, p in enumerate(images):
            T = np.array(self.seen.get(p, self.poses[p]))
            T[:3, 3] /= UNIT
            before = T.copy()
            moved = 0.1 * (i + 1) if p in self.loose else np.radians(self.unsure.get(p, 0.0))
            before[:3, :3] = before[:3, :3] @ cv2.Rodrigues(np.array([0.0, moved, 0.0]))[0]
            out.append(Answer(before, T, self.K[p].fx / 2 * self.lens, self.depth[p] / UNIT))
        return out

    def single(self, photo: reg.Photo, up: bool = False) -> reg.Single:
        metres = 0.0 if photo.path in self.blind else self.metres
        return reg.Single(self.depth[photo.path] * np.float32(metres),
                          photo.K.resized(photo.K.width // 2, photo.K.height // 2),
                          self.poses[photo.path][2, :3] if up else None)


@pytest.fixture
def model() -> Model:
    return Model()


def photo(m: Model, tmp: Path, name: str, T: NDArray[np.float64], scale: float = 1.0,
          ignore: NDArray[np.bool_] | None = None, K: Intrinsics = K) -> reg.Photo:
    rgb, z = render(ROOM, T, K, supersample=1)
    path = tmp / f"{name}.jpg"
    m.poses[path], m.depth[path] = T, z[::2, ::2].astype(np.float32) * scale
    m.K[path] = K
    return reg.Photo(name, "cam", path, rgb, K, features(rgb, ignore), ignore)


def turn(m: Model, tmp: Path, n: int, start: int = 0, prefix: str = "a") -> list[reg.Photo]:
    return [photo(m, tmp, f"{prefix}{i}", base_pose(12.0 * i, 0.1 * i, 0.0, height=0.5))
            for i in range(start, start + n)]


def add(fm: FusedMap, got: reg.Registration) -> None:
    """The commit of an update, without its files."""
    fm.scale_sigma_rel = got.scale_sigma_rel
    for p in got.placed.values():
        if p.keyframe is not None:
            fm.add(p.keyframe)
    fm.floor()


def off(got: reg.Registration, name: str, m: Model, tmp: Path, first: str = "a0") -> float:
    """How far (m) an image is from its true place in the frame of the first image's centre."""
    k = got.placed[name].keyframe
    assert k is not None
    moved = m.poses[tmp / f"{name}.jpg"][:3, 3] - m.poses[tmp / f"{first}.jpg"][:3, 3]
    return float(np.linalg.norm(k.T[:3, 3] - moved))


def test_a_first_update(model: Model, tmp_path: Path) -> None:
    """map.md §1: the first image by name is where the frame begins, at its height too; the size is
    the monocular model's."""
    photos = turn(model, tmp_path, 5)
    lost = photo(model, tmp_path, "a5", base_pose(60, 0.5, 0, height=0.5))
    model.loose.add(lost.path)
    got = reg.register(FusedMap(tmp_path), [lost, *reversed(photos)], model)
    assert got.scale_sigma_rel == 0.65 and got.placed["a5"].reason == "no_overlap"
    first = got.placed["a0"].keyframe
    assert first is not None and np.allclose(first.T[:3, 3], 0.0)
    assert max(off(got, p.name, model, tmp_path) for p in photos) < 0.02
    model.metres = 0.8
    b = reg.register(FusedMap(tmp_path), photos, model).placed["a3"].keyframe
    assert b is not None
    moved = model.poses[tmp_path / "a3.jpg"][:3, 3] - model.poses[tmp_path / "a0.jpg"][:3, 3]
    assert np.linalg.norm(b.T[:3, 3]) == pytest.approx(0.8 * np.linalg.norm(moved), rel=0.02)


def test_the_images_of_every_call_fix_the_size(model: Model, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1, Scale: here only the images of the second call have a monocular depth."""
    monkeypatch.setattr(reg, "MAX_IMAGES", 12)
    model.metres = 0.8
    photos = [photo(model, tmp_path, f"a{i}", base_pose(8.0 * i, 0.05 * i, 0, height=0.5))
              for i in range(20)]
    model.blind = {p.path for p in photos[:13]}
    got = reg.register(FusedMap(tmp_path), photos, model)
    ends = [got.placed[n].keyframe for n in ("a0", "a19")]
    moved = model.poses[photos[19].path][:3, 3] - model.poses[photos[0].path][:3, 3]
    assert ends[0] is not None and ends[1] is not None and np.allclose(ends[0].T[:3, 3], 0)
    assert np.linalg.norm(ends[1].T[:3, 3]) == pytest.approx(0.8 * np.linalg.norm(moved), rel=0.03)
    # the depth and the sigma of the first call come into the same metres
    truth, depth = model.depth[photos[0].path], ends[0].depth
    assert depth is not None and np.median(depth / truth) == pytest.approx(0.8, rel=0.03)
    assert ends[0].sigma_pos_m == pytest.approx(reg.adjust.LEAST * np.median(depth), rel=0.05)


def test_the_depth_of_ignored_pixels_changes_nothing(model: Model, tmp_path: Path) -> None:
    """The robot's arm, near and masked, gives the same poses and sigmas as nothing there."""
    ignore = np.zeros((240, 320), bool)
    ignore[80:] = True
    got = []
    for near in (False, True):
        photos = [photo(model, tmp_path, f"a{i}", base_pose(12.0 * i, 0.1 * i, 0, height=0.5),
                        ignore=ignore) for i in range(6)]
        for p in photos if near else []:
            model.depth[p.path] = np.where(ignore[::2, ::2], np.float32(0.1), model.depth[p.path])
        fm = FusedMap(tmp_path / str(near))
        add(fm, reg.register(fm, photos[:4], model))
        later = reg.register(fm, photos[4:], model)
        new = [later.placed[p.name].keyframe for p in photos[4:]]
        got.append([(k.T, k.sigma_pos_m, k.sigma_rot_deg)
                    for k in [*fm.keyframes, *new] if k is not None])
    assert len(got[0]) == 6
    for (T, *sigmas), (T_near, *near_sigmas) in zip(*got, strict=True):
        assert np.allclose(T, T_near) and sigmas == near_sigmas


def test_the_first_image_by_name_starts_the_map_alone_or_not(model: Model, tmp_path: Path) -> None:
    photos = turn(model, tmp_path, 4)
    model.loose.add(photos[0].path)
    got = reg.register(FusedMap(tmp_path), photos, model)
    assert [got.placed[p.name].reason for p in photos] == [None] + ["no_overlap"] * 3


def test_an_image_whose_monocular_depth_is_wrong_does_not_fix_the_size(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = turn(model, tmp_path, 3)
    single = model.single

    def wrong(p: reg.Photo, up: bool = False) -> reg.Single:
        got = single(p, up)
        return replace(got, depth=got.depth * 3) if p is photos[0] else got

    monkeypatch.setattr(model, "single", wrong)
    got = reg.register(FusedMap(tmp_path), photos, model)
    assert max(off(got, p.name, model, tmp_path) for p in photos) < 0.02


def test_an_image_without_monocular_depth_gives_no_metres(model: Model, tmp_path: Path) -> None:
    model.metres = 0.8
    photos = line(model, tmp_path, 3)
    model.blind = {photos[1].path}
    got = reg.register(FusedMap(tmp_path), photos, model)
    far = got.placed["a2"].keyframe
    assert far is not None
    moved = model.poses[photos[2].path][:3, 3] - model.poses[photos[0].path][:3, 3]
    assert np.linalg.norm(far.T[:3, 3]) == pytest.approx(0.8 * np.linalg.norm(moved), rel=0.02)
    model.blind = {p.path for p in photos}  # none at all: the answer's own unit stays
    got = reg.register(FusedMap(tmp_path), photos, model)
    far = got.placed["a2"].keyframe
    assert far is not None
    assert np.linalg.norm(far.T[:3, 3]) == pytest.approx(np.linalg.norm(moved) / UNIT, rel=0.02)


def test_an_image_too_near_the_scene_gives_way(model: Model, tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    near = photo(model, tmp_path, "a", base_pose(0, 0, 0, height=0.5), scale=0.05)
    model.loose.add(near.path)
    got = reg.register(FusedMap(tmp_path), [near, *turn(model, tmp_path, 3)], model)
    assert got.placed["a"].reason == "too_close" and got.placed["a"].scene_m < 0.3  # type: ignore[operator]
    assert all(got.placed[f"a{i}"].reason is None for i in range(3))
    # alone it makes no map
    none = reg.register(FusedMap(tmp_path), [near], model)
    assert none.placed["a"].reason == "too_close" and none.scale_sigma_rel == 0.65
    # beside a first image that is not, it alone is left out
    model.loose.clear()
    two_of = [*turn(model, tmp_path, 1),
              photo(model, tmp_path, "b", look(0.0, (2.95, 0.0, 1.0)))]  # at the wall
    with monkeypatch.context() as m:
        tie(m, model, two_of, [(0, 1)])
        two = reg.register(FusedMap(tmp_path), two_of, model)
    assert two.placed["a0"].reason is None and two.placed["b"].reason == "too_close"
    # held together with others it is confirmed
    model.loose.clear()
    got = reg.register(FusedMap(tmp_path), [near, *turn(model, tmp_path, 3)], model)
    assert got.placed["a"].reason is None


def test_a_later_update(model: Model, tmp_path: Path) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    stored = [k.T.copy() for k in fm.keyframes]
    new = turn(model, tmp_path, 3, 4)
    lost = photo(model, tmp_path, "b", base_pose(180, 0, 0, height=0.5))
    model.loose.add(lost.path)
    fm.scale_sigma_rel = 0.04  # the map's own, whatever a new map's would be
    model.metres = 2.0  # and its size
    got = reg.register(fm, [*new, lost], model)
    assert got.scale_sigma_rel == 0.04
    assert max(off(got, p.name, model, tmp_path) for p in new) < 0.03
    assert got.placed["b"].reason == "no_overlap"
    assert all(np.array_equal(a, k.T) for a, k in zip(stored, fm.keyframes, strict=True))


def test_how_far_old_images_disagree_is_kept(model: Model, tmp_path: Path) -> None:
    """The fusion allows for it (``Keyframe.solve_m``)."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    aside = model.poses[fm.image_path(fm.keyframes[0])].copy()
    aside[:3, 3] += [0.1, 0.0, 0.0]
    for off, least, most in ((False, 0.0, 0.005), (True, 0.02, 0.1)):
        if off:
            model.seen[fm.image_path(fm.keyframes[0])] = aside
        [new] = turn(model, tmp_path, 1, 4)
        k = reg.register(fm, [new], model).placed["a4"].keyframe
        assert k is not None and least <= k.solve_m <= most


def test_duplicates_show_the_same_from_the_same_place(model: Model, tmp_path: Path) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    here = model.poses[tmp_path / "a1.jpg"]
    again = [photo(model, tmp_path, n, here) for n in ("b2", "b10")]
    changed = photo(model, tmp_path, "c", here)
    changed.rgb = changed.rgb.copy()
    changed.rgb[60:160, 100:220] = 255 - changed.rgb[60:160, 100:220]
    changed.feats = features(changed.rgb, None)
    got = reg.register(fm, [*again, changed], model)
    assert [(got.placed[n].reason, got.placed[n].duplicate_of) for n in ("b2", "b10", "c")] \
        == [("duplicate", "a1"), ("duplicate", "a1"), (None, None)]


def row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each image holds together with the next of the call alone."""
    monkeypatch.setattr(reg.at, "ties", lambda views, *limits: np.eye(len(views), k=1, dtype=bool)
                        | np.eye(len(views), k=-1, dtype=bool))


@pytest.mark.parametrize("reason", ["duplicate", "too_close"])
def test_only_a_registered_image_ties_another(model: Model, tmp_path: Path, reason: str,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1: one that is rejected ties none."""
    row(monkeypatch)
    photos = turn(model, tmp_path, 4)
    assert not any(p.reason for p in reg.register(FusedMap(tmp_path), photos, model
                                                  ).placed.values())
    if reason == "duplicate":
        photos[1] = photo(model, tmp_path, "a1", model.poses[photos[0].path])
    else:
        monkeypatch.setattr(reg, "_too_near", lambda call, i, k: 0.2 if k.name == "a1" else None)
    got = reg.register(FusedMap(tmp_path), photos, model).placed
    assert [got[f"a{i}"].reason for i in range(4)] == [None, reason, "no_overlap", "no_overlap"]


def test_an_image_is_placed_where_another_on_the_map_contradicts_the_place(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §3: the new one is placed as the newest old ones that agree say, else as the newest;
    a locate names the other place."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    new = turn(model, tmp_path, 1, start=4)
    before = reg.register(fm, new, model).placed["a4"].keyframe
    fm.keyframes[3].T[:3, 3] += [0.0, 1.0, 0.0]
    after = reg.register(fm, new, model).placed["a4"].keyframe
    assert before is not None and after is not None
    assert np.allclose(after.T, before.T, atol=0.02)
    there = reg.locate(fm, new[0], model)
    assert there is not None
    assert [(round(m, 1), share) for m, _, share in there.rivals] == [(1.0, 1 / 3)]
    monkeypatch.setattr(reg, "_along", lambda fm, held, new, models: held[:1:-1])
    newest = reg.register(fm, new, model).placed["a4"].keyframe
    assert newest is not None and np.allclose(newest.T[:3, 3] - before.T[:3, 3], [0, 1, 0],
                                              atol=0.02)
    monkeypatch.undo()
    # so is one that the map says is turned otherwise
    fm.keyframes[2].T[:3, :3] = fm.keyframes[2].T[:3, :3] @ cv2.Rodrigues(
        np.array([0.0, 0.4, 0.0]))[0]
    turned = reg.register(fm, new, model)
    assert turned.placed["a4"].reason is None


def test_each_part_of_an_answer_goes_onto_the_map_by_its_own_old_images(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fm = FusedMap(tmp_path)
    old = turn(model, tmp_path, 5)
    add(fm, reg.register(fm, old, model))
    stored = {k.name: fm.image_path(k) for k in fm.keyframes}
    model.poses |= {path: model.poses[tmp_path / f"{n}.jpg"] for n, path in stored.items()}
    new = turn(model, tmp_path, 3, start=5)
    parts = [{"a0", "a1", "a2", "a7"}, {"a3", "a4", "a5", "a6"}]
    name = {**{path: n for n, path in stored.items()}, **{p.path: p.name for p in new}}

    def tied(views: list[Any], *limits: float) -> NDArray[np.bool_]:
        asked = [name[p] for p in model.calls[-1]]
        return np.array([[i != j and any({i, j} <= p for p in parts) for j in asked]
                         for i in asked])

    monkeypatch.setattr(reg.at, "ties", tied)
    monkeypatch.setattr(reg, "_along", lambda fm, held, new, models: held)
    got = reg.register(fm, new, model).placed
    assert [got[p.name].reason for p in new] == [None] * 3


def test_the_newest_old_images_that_agree_give_the_place(model: Model, tmp_path: Path) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 5), model))
    model.poses |= {fm.image_path(k): model.poses[tmp_path / f"{k.name}.jpg"]
                    for k in fm.keyframes}
    for k in fm.keyframes[3:]:
        k.T[0, 3] += 1.0
    new = turn(model, tmp_path, 5, start=5)
    got = reg.register(fm, new, model)
    assert len(model.calls[-1]) == 10  # three older ones say otherwise
    assert [round(off(got, p.name, model, tmp_path), 1) for p in new] == [1.0] * 5
    fm.keyframes[3].T[0, 3] -= 1.0  # the newest is alone now
    got = reg.register(fm, new, model)
    assert max(off(got, p.name, model, tmp_path) for p in new) < 0.05


def test_a_stored_image_with_few_features_holds_only_what_it_matches(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 1), model))
    [new] = turn(model, tmp_path, 1, start=1)
    monkeypatch.setattr(reg, "_few", lambda f: f is not new.feats)
    assert reg.register(fm, [new], model).placed["a1"].reason is None
    monkeypatch.setattr(reg, "verified", lambda *a: 0)
    assert reg.register(fm, [new], model).placed["a1"].reason == "no_overlap"


def test_the_images_that_go_along_show_the_place(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Those the new one matches, then those these match, no other; the last ones without any."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 6), model))
    held = fm.keyframes
    [new] = turn(model, tmp_path, 1, start=6)
    at = {id(new.feats): 6, **{id(fm.feats_of(k)): i for i, k in enumerate(held)}}

    def along(like: set[frozenset[int]]) -> list[str]:
        monkeypatch.setattr(reg, "verified", lambda a, Ka, b, Kb: 20 * (
            frozenset({at[id(a)], at[id(b)]}) in like))
        return [k.name for k in reg._along(fm, held, [new], model)]

    assert along({frozenset({6, 1}), frozenset({1, 3}), frozenset({3, 4})}) == ["a1", "a3"]
    assert along({frozenset({6, i}) for i in range(5)}) == ["a0", "a1", "a2", "a3"]
    assert along(set()) == ["a5", "a4", "a3", "a2"]


def test_images_that_match_hold_together_where_the_passes_nearly_agree(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    [new] = turn(model, tmp_path, 1, start=3)
    model.unsure = {new.path: 2.0}
    assert reg.register(fm, [new], model).placed["a3"].reason is None
    model.unsure = {new.path: 4.0}
    assert reg.register(fm, [new], model).placed["a3"].reason == "no_overlap"
    model.unsure = {new.path: 2.0}
    monkeypatch.setattr(reg, "verified", lambda *a: 0)
    assert reg.register(fm, [new], model).placed["a3"].reason == "no_overlap"


def tie(monkeypatch: pytest.MonkeyPatch, model: Model, photos: list[reg.Photo],
        *calls: list[tuple[int, int]]) -> None:
    """Which images hold together, by their places in ``photos``, call by call (then as in the
    last one)."""
    at_ = {p.path: i for i, p in enumerate(photos)}

    def tied(views: list[Any], *limits: float) -> NDArray[np.bool_]:
        asked = [at_[p] for p in model.calls[-1]]
        ties = calls[min(len(model.calls), len(calls)) - 1]
        return np.array([[(min(i, j), max(i, j)) in ties for j in asked] for i in asked])

    monkeypatch.setattr(reg.at, "ties", tied)


@pytest.mark.parametrize(("ties", "expected"), [
    # a1, a2 and a3 show the same. The first by name stays, though it is reached last ...
    ([(0, 2), (0, 3), (0, 4), (1, 4)], [None, None, "a1", "a1", None]),
    # ... and a duplicate holds nothing ...
    ([(0, 1), (0, 2), (0, 3), (3, 4)], [None, None, "a1", "a1", "no_overlap"]),
    # ... but one that is on the map only by its equal is the duplicate itself
    ([(0, 3), (1, 3), (3, 4)], [None, "a3", "no_overlap", None, None]),
    ([(0, 3), (1, 2), (1, 3), (3, 4)], [None, "a3", "no_overlap", None, None])])
def test_which_of_equal_images_is_the_duplicate(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        ties: list[tuple[int, int]], expected: list[str | None]) -> None:
    photos = turn(model, tmp_path, 5)
    same = model.poses[photos[1].path]
    photos[2], photos[3] = (photo(model, tmp_path, n, same) for n in ("a2", "a3"))
    tie(monkeypatch, model, photos, ties)
    got = reg.register(FusedMap(tmp_path), photos, model).placed
    assert [got[p.name].duplicate_of or got[p.name].reason for p in photos] == expected


def test_the_first_of_three_images_stays_though_two_others_differ(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """a1 shows what a2 does and what a3 does, 3 cm apart."""
    photos = turn(model, tmp_path, 5)
    for i, y in ((1, 0.100), (2, 0.115), (3, 0.085)):
        photos[i] = photo(model, tmp_path, f"a{i}", base_pose(12.0, 0.1, y, height=0.5))
    monkeypatch.setattr(reg, "shows_same", lambda *a: True)
    for ties, expected in (([(0, 2), (0, 3), (0, 4), (1, 4)], [None, None, "a1", "a1", None]),
                           ([(0, 2), (0, 3), (0, 4), (1, 2)], [None, "a2", None, None, None])):
        tie(monkeypatch, model, photos, ties)
        got = reg.register(FusedMap(tmp_path), photos, model).placed
        assert [got[p.name].duplicate_of or got[p.name].reason for p in photos] == expected


def test_an_image_a_later_call_ties_to_one_on_the_map_holds_it(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """a1 and a3 show the same. The first call finds a4 by a3 alone, the last ties a1 to a4."""
    photos = turn(model, tmp_path, 6)
    photos[3] = photo(model, tmp_path, "a3", model.poses[photos[1].path])
    monkeypatch.setattr(reg, "MAX_IMAGES", 5)
    monkeypatch.setattr(reg, "OLD_MAX", 4)
    first = [(0, 2), (2, 3), (3, 4), (4, 5)]
    tie(monkeypatch, model, photos, first, [*first, (1, 2), (1, 4)])
    got = reg.register(FusedMap(tmp_path), photos, model).placed
    assert len(model.calls) == 3
    assert [got[p.name].duplicate_of or got[p.name].reason for p in photos] == [
        None, None, None, "a1", None, None]


@pytest.mark.parametrize("by_itself", [True, False])
def test_equal_images_of_two_calls(model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   by_itself: bool) -> None:
    """a1 and a2 show the same; the first call finds a2 and what a2 alone holds, a4."""
    photos = turn(model, tmp_path, 6)
    photos[2] = photo(model, tmp_path, "a2", model.poses[photos[1].path])
    monkeypatch.setattr(reg, "MAX_IMAGES", 5)
    monkeypatch.setattr(reg, "OLD_MAX", 4)
    first = [(0, 2), (0, 3), (2, 3), (2, 4), (0, 5), (3, 5)]
    tie(monkeypatch, model, photos, first, [*first, (1, 2), *([(1, 3)] if by_itself else [])])
    got = reg.register(FusedMap(tmp_path), photos, model).placed
    assert len(model.calls) == 3
    assert [got[p.name].duplicate_of or got[p.name].reason for p in photos] == (
        [None, None, "a1", None, "no_overlap", None] if by_itself
        else [None, "a2", None, None, None, None])


def test_an_image_like_one_that_is_not_placed_is_no_duplicate(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """a1 is too near the scene, a2 holds together with it alone, a3 shows what a2 does."""
    photos = turn(model, tmp_path, 3)
    photos.append(photo(model, tmp_path, "a3", model.poses[photos[2].path]))
    photos[1] = photo(model, tmp_path, "a1", look(0.0, (2.95, 0.0, 1.0)))  # at the wall
    assert np.median(model.depth[photos[1].path]) < 0.1
    tie(monkeypatch, model, photos, [(0, 1), (1, 2), (2, 3)])
    monkeypatch.setattr(reg, "CONFIRMED_BY", 3)
    got = reg.register(FusedMap(tmp_path), photos, model).placed
    assert [got[f"a{i}"].reason for i in range(4)] == [
        None, "too_close", "no_overlap", "no_overlap"]


def test_images_that_confirm_each_other_are_not_too_close(model: Model, tmp_path: Path) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    model.metres = 0.05  # the monocular model sees everything near
    new = turn(model, tmp_path, 3, start=3)
    for k in fm.keyframes:  # the new ones hold together with each other alone
        model.loose.add(fm.image_path(k))
    got = reg.register(fm, new, model).placed
    assert {p.reason for p in got.values()} == {"no_overlap"}
    assert reg.register(fm, new[:1], model).placed["a3"].reason == "too_close"


def test_an_image_with_few_features_is_held_by_what_it_matches(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def reasons(photos: list[reg.Photo]) -> list[str | None]:
        got = reg.register(FusedMap(tmp_path), photos, model).placed
        return [got[p.name].reason for p in photos]

    photos = turn(model, tmp_path, 3)
    monkeypatch.setattr(reg, "_few", lambda f: f is photos[0].feats or f is photos[1].feats)
    assert reasons(photos) == [None, None, None]
    real, bare = reg.verified, photos[0].feats
    monkeypatch.setattr(reg, "verified", lambda a, Ka, b, Kb: 0 if a is bare or b is bare
                        else real(a, Ka, b, Kb))
    assert reasons(photos) == ["no_overlap", None, None]  # nor does it fix the map's frame
    assert reasons(photos[:1]) == ["no_overlap"]


@pytest.mark.parametrize(("moved_m", "turned_deg", "reason"), [
    (0.01, 1.0, "duplicate"), (0.05, 0.0, None), (0.0, 2.5, None)])
def test_a_duplicate_stands_in_the_same_place(model: Model, tmp_path: Path, moved_m: float,
                                              turned_deg: float, reason: str | None,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §4: the same picture from elsewhere (rooms alike) is none. What the pictures
    themselves say of their places, here that they are one, is not asked."""
    monkeypatch.setattr(reg.adjust, "adjust", lambda *a: None)
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    again = photo(model, tmp_path, "b", model.poses[tmp_path / "a1.jpg"])
    T = model.poses[again.path].copy()
    T[:3, 3] += [0.0, moved_m, 0.0]
    T[:3, :3] = T[:3, :3] @ cv2.Rodrigues(np.array([0.0, np.radians(turned_deg), 0.0]))[0]
    model.poses[again.path] = T
    assert reg.register(fm, [again], model).placed["b"].reason == reason


def test_an_image_that_shows_nothing_of_the_others_has_no_place(model: Model, tmp_path: Path
                                                                ) -> None:
    """map.md §1: though the model's passes agree on it, by itself, beside one that has a place, in
    a first update and in a locate."""
    fm = FusedMap(tmp_path)
    first = turn(model, tmp_path, 3)
    add(fm, reg.register(fm, first, model))
    other = photo(model, tmp_path, "b", base_pose(200.0, 0.3, 0.0, height=0.5))
    model.poses[other.path] = base_pose(110.0, 0.3, 0.0, height=0.5)
    good = turn(model, tmp_path, 1, 3)
    assert reg.register(fm, [other], model).placed["b"].reason == "no_overlap"
    assert reg.locate(fm, other, model) is None
    for on, sent in ((fm, good), (FusedMap(tmp_path / "new"), first)):
        got = reg.register(on, [other, *sent], model).placed
        assert got["b"].reason == "no_overlap" and [got[p.name].reason for p in sent] \
            == [None] * len(sent)
    # nor do its ties say that it is not too near the scene
    model.depth[other.path] = np.full_like(model.depth[other.path], 0.09)
    assert reg.register(fm, [other], model).placed["b"].reason == "too_close"


@pytest.mark.parametrize(("off_deg", "reason"), [(5.0, None), (20.0, "no_overlap")])
def test_images_share_details_where_many_matches_lie_near_the_answer(
        off_deg: float, reason: str | None, model: Model, tmp_path: Path) -> None:
    """A wide lens turns the model's answer by more than ``placement.MEET``, all matches with it;
    matches that lie elsewhere say that the place is wrong."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    (p,) = turn(model, tmp_path, 1, 3)
    a = np.radians(off_deg)
    model.poses[p.path] = model.poses[p.path] @ np.array(
        [[np.cos(a), 0, np.sin(a), 0], [0, 1, 0, 0], [-np.sin(a), 0, np.cos(a), 0], [0, 0, 0, 1]])
    assert reg.register(fm, [p], model).placed["a3"].reason == reason


def test_cameras_that_the_answer_puts_too_near_each_other(model: Model, tmp_path: Path) -> None:
    """The model's camera positions have 0.6 of the size of its depths, in a first update and in
    the next one."""
    photos = [photo(model, tmp_path, f"a{i}", base_pose(0.0, 0.0, 0.55 * i, height=0.5))
              for i in range(5)]
    for p in photos:
        model.seen[p.path] = model.poses[p.path].copy()
        model.seen[p.path][:3, 3] *= 0.6
    fm = FusedMap(tmp_path)
    first = reg.register(fm, photos[:4], model)
    add(fm, first)
    second = reg.register(fm, photos[4:], model)
    for got, p in [*((first, p) for p in photos[:4]), (second, photos[4])]:
        assert off(got, p.name, model, tmp_path) < 0.05


def test_cameras_that_a_later_answer_puts_too_far_apart(model: Model, tmp_path: Path) -> None:
    """map.md §1, one scale: the map's cameras say how far apart the new ones are, in an update and
    in a locate."""
    where = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (0.25, 0.7), (0.7, 0.25)]
    photos = [photo(model, tmp_path, f"a{i}", base_pose(0.0, *xy, height=0.5))
              for i, xy in enumerate(where)]
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, photos[:4], model))
    for p in photos:
        model.seen[p.path] = model.poses[p.path].copy()
        model.seen[p.path][:3, 3] *= 1.4
    model.lens = 0.86
    got = reg.register(fm, photos[4:], model)
    assert max(off(got, p.name, model, tmp_path) for p in photos[4:]) < 0.03
    k, found = got.placed["a4"].keyframe, reg.locate(fm, photos[4], model)
    assert k is not None and found is not None and np.allclose(found.T, k.T, atol=0.02)


def wrong_lens(model: Model, photos: list[reg.Photo]) -> None:
    """The model takes the lens for 0.86 of what it is, and every camera after the first for 1.2
    times as far from it as it is, and turned by 2 degrees."""
    model.lens = 0.86
    first = model.poses[photos[0].path]
    for p in photos[1:]:
        T = model.poses[p.path].copy()
        T[:3, 3] = first[:3, 3] + 1.2 * (T[:3, 3] - first[:3, 3])
        T[:3, :3] = T[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.035, 0.0]))[0]
        model.seen[p.path] = T


def line(model: Model, tmp: Path, n: int) -> list[reg.Photo]:
    return [photo(model, tmp, f"a{i}", base_pose(6.0 * i, 0.15 * i, 0.1 * (i % 2), height=0.5))
            for i in range(n)]


def test_a_wrong_lens_of_the_model_leaves_every_camera_in_one_scale(model: Model, tmp_path: Path
                                                                     ) -> None:
    """map.md §1, Scale: in a first update, in the next one and in a locate, which give one place;
    what the map holds stays as it is."""
    photos = line(model, tmp_path, 6)
    fm = FusedMap(tmp_path)
    wrong_lens(model, photos)
    add(fm, reg.register(fm, photos[:4], model))
    far = [model.poses[p.path][:3, 3] - model.poses[photos[0].path][:3, 3] for p in photos]
    size = np.linalg.norm(fm.keyframes[3].T[:3, 3]) / np.linalg.norm(far[3])
    assert size == pytest.approx(1.0, abs=0.05)
    stored = [(k.T.copy(), fm.depth_of(k).copy()) for k in fm.keyframes]
    got = reg.register(fm, photos[4:], model)
    for p, d in zip(photos[4:], far[4:], strict=True):
        k, there = got.placed[p.name].keyframe, reg.locate(fm, p, model)
        assert k is not None and there is not None
        assert np.linalg.norm(k.T[:3, 3] - size * d) < 0.012
        assert np.allclose(there.T[:3, 3], k.T[:3, 3], atol=0.01)
        assert k.depth is not None
        assert np.median(k.depth / model.depth[p.path]) == pytest.approx(size, rel=0.015)
    for k, (T, z) in zip(fm.keyframes, stored, strict=True):
        assert np.array_equal(k.T, T) and np.array_equal(fm.depth_of(k), z)


def test_what_matches_do_not_bear_out_stays_as_the_model_has_it(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also when no two images match at all, in a first update, the next one and a locate."""
    photos = line(model, tmp_path, 5)
    wrong_lens(model, photos)

    def places() -> list[np.ndarray]:
        fm = FusedMap(tmp_path)
        first = reg.register(fm, photos[:3], model)
        add(fm, first)
        there = reg.locate(fm, photos[4], model)
        assert there is not None
        later = reg.register(fm, photos[3:], model).placed.values()
        new = [p.keyframe for p in later if p.keyframe is not None]
        assert len(fm.keyframes) == 3 and len(new) == 2
        return [there.T, *(x for k in [*fm.keyframes, *new] for x in (k.T, fm.depth_of(k)))]

    with monkeypatch.context() as m:
        m.setattr(reg.adjust, "adjust", lambda *a: None)
        today = places()
    moved = [np.array_equal(a, b) for a, b in zip(places(), today, strict=True)]
    assert not all(moved[1:7]) and not any([moved[0], *moved[7:]])
    for p in photos:  # bare walls
        p.rgb = np.full_like(p.rgb, 128)
    assert all(np.array_equal(a, b) for a, b in zip(places(), today, strict=True))


def test_a_call_is_moved_whole_or_not_at_all(model: Model, tmp_path: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """The two halves of the map disagree, and each places one of the new images."""
    fm = FusedMap(tmp_path)
    photos = line(model, tmp_path, 6)
    add(fm, reg.register(fm, photos[:4], model))
    for k in fm.keyframes[2:]:
        k.T[2, 3] += 1.0
    stored = {fm.image_path(k): i for i, k in enumerate(fm.keyframes)} | {
        p.path: i for i, p in enumerate(photos[4:], 4)}
    half = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    monkeypatch.setattr(reg, "_along", lambda fm, held, new, models: list(held))
    monkeypatch.setattr(reg.at, "ties", lambda views, *limits: np.array(
        [[a != b and half[stored[a]] == half[stored[b]] for b in model.calls[-1]]
         for a in model.calls[-1]]))
    monkeypatch.setattr(reg, "_doubt", lambda *a: None)
    asked: list[int] = []
    model.lens = 0.9

    def adjust(works: int) -> Any:
        def moved(pictures: Any, answer: Any, views: Any, held: int, stop: Any) -> Any:
            asked.append(held)
            for p, found in zip(pictures, answer, strict=True):
                assert p.K.fx == K.fx and np.exp(found.lens_off) == pytest.approx(0.9)
            out = [replace(v, T=v.T.copy()) for v in views]
            for v in out[held:]:
                v.T[0, 3] += 0.5
            return (out, np.ones((len(out), 2))) if len(asked) <= works else None
        return moved

    def centres() -> list[np.ndarray]:
        asked.clear()
        got = reg.register(fm, photos[4:], model).placed
        return [k.T[:3, 3] for p in photos[4:] if (k := got[p.name].keyframe) is not None]

    monkeypatch.setattr(reg.adjust, "adjust", adjust(0))
    today = centres()
    assert len(today) == 2 and abs(today[0][2] - today[1][2]) > 0.8
    monkeypatch.setattr(reg.adjust, "adjust", adjust(1))
    assert np.array_equal(centres(), today) and asked == [2, 2]
    monkeypatch.setattr(reg.adjust, "adjust", adjust(2))
    assert np.allclose(np.subtract(centres(), today), [0.5, 0.0, 0.0])


def move_by(monkeypatch: pytest.MonkeyPatch, moved: np.ndarray, sigma: float = 1.0) -> None:
    """Every adjustment moves the new images by ``moved``, to one sigma of ``sigma``."""
    monkeypatch.setattr(reg.adjust, "adjust", lambda p, answer, views, held, stop: (
        [*views[:held], *(replace(v, T=moved @ v.T) for v in views[held:])],
        np.full((len(views), 2), sigma)))


def test_an_adjusted_image_is_no_surer_than_the_old_ones_that_place_it(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §4: "no surer than it"; than half of them, in an update and in a locate."""
    photos = line(model, tmp_path, 4)
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, photos[:3], model))
    for k, m, deg in zip(fm.keyframes, (0.4, 0.02, 0.2), (0.02, 0.3, 0.4), strict=True):
        k.sigma_pos_m, k.sigma_rot_deg = m, deg
    for sigma, want in ((0.01, (0.2, 0.3)), (0.5, (0.5, 0.5))):
        move_by(monkeypatch, np.eye(4), sigma)
        k, found = (reg.register(fm, photos[3:], model).placed["a3"].keyframe,
                    reg.locate(fm, photos[3], model))
        assert k is not None and (k.sigma_pos_m, k.sigma_rot_deg) == want
        assert found is not None and (found.sigma_pos_m, found.sigma_rot_deg) == want


def test_only_images_that_hold_together_are_prepared(model: Model, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    photos = [*line(model, tmp_path, 3), photo(model, tmp_path, "b", base_pose(180, height=0.5))]
    asked, real = [], reg.adjust.picture
    monkeypatch.setattr(reg.adjust, "picture", lambda *a: (asked.append(1), real(*a))[1])
    got = reg.register(FusedMap(tmp_path), photos, model)
    assert got.placed["b"].keyframe is None and len(asked) == 3


def test_a_place_moved_to_the_stated_lens_is_no_second_one(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The map's images disagree a little, within the limits of one place; that the photo then
    moves by more than these makes no rival of where it was."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    query = photo(model, tmp_path, "q", base_pose(15, 0.1, 0.1, height=0.5))
    about, turned = np.eye(4), np.eye(4)
    about[:3, 3] = model.poses[query.path][:3, 3]
    turned[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(4.0)]))[0]
    for k in fm.keyframes[2:]:
        path = fm.image_path(k)
        model.seen[path] = about @ turned @ np.linalg.inv(about) @ model.poses[path]
    moved = np.eye(4)
    move_by(monkeypatch, moved)
    here = reg.locate(fm, query, model)
    moved[0, 3] = 0.3
    there = reg.locate(fm, query, model)
    assert here is not None and there is not None and here.rivals == there.rivals == []
    assert np.allclose(there.T[:3, 3] - here.T[:3, 3], [0.3, 0.0, 0.0])


def test_the_robot_s_body_does_not_move_the_cameras(model: Model, tmp_path: Path) -> None:
    """map.md §2: ignored pixels, of new images and of the map's, take no part in the matches."""
    ignore = np.zeros((240, 320), bool)
    ignore[170:, 60:260] = True
    r = np.random.default_rng(3)
    got = []
    for dressed in (False, True):
        photos = line(model, tmp_path, 5)
        wrong_lens(model, photos)
        for p in photos:
            p.ignore = ignore
            p.feats = features(p.rgb, ignore)
            if dressed:
                p.rgb = np.where(ignore[..., None], r.integers(0, 255, p.rgb.shape, np.uint8), p.rgb)
        fm = FusedMap(tmp_path)
        add(fm, reg.register(fm, photos[:3], model))
        later = reg.register(fm, photos[3:], model).placed.values()
        got.append([k.T for k in [*fm.keyframes, *(p.keyframe for p in later)] if k is not None])
    assert len(got[0]) == 5 and np.array_equal(*got)


def test_the_sigma_of_an_image_grows_with_what_the_map_does_not_say_of_it(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One camera on the map does not say how far the others are from it, and their places are not
    adjusted."""
    monkeypatch.setattr(reg.adjust, "adjust", lambda *a: None)
    photos = [photo(model, tmp_path, f"a{i}", base_pose(0.0, 0.0, y, height=0.5))
              for i, y in enumerate((0.0, 0.2, 0.7))]
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, photos[:1], model))
    model.lens = 0.86
    got = reg.register(fm, photos[1:], model).placed
    near, far = (got[n].keyframe for n in ("a1", "a2"))
    found = reg.locate(fm, photos[2], model)
    assert near is not None and far is not None and found is not None
    unsure = at.TRAVEL_PER_LENS * np.log(0.86)
    assert far.sigma_pos_m ** 2 - near.sigma_pos_m ** 2 \
        == pytest.approx(unsure ** 2 * (0.7 ** 2 - 0.2 ** 2), rel=0.02)
    assert found.sigma_pos_m == pytest.approx(far.sigma_pos_m, rel=0.02)


def test_two_images_that_lie_wrong_do_not_move_the_right_ones(model: Model, tmp_path: Path) -> None:
    """The answer puts two photos of one place too near the four others, which it puts right."""
    photos = [photo(model, tmp_path, f"a{i}", base_pose(0.0, 0.0, 0.3 * i, height=0.5))
              for i in range(4)]
    far = [photo(model, tmp_path, f"b{i}", base_pose(0.0, 0.1 * i, 2.0, height=0.5))
           for i in range(2)]
    for p in far:
        model.seen[p.path] = model.poses[p.path].copy()
        model.seen[p.path][:3, 3] *= 0.6
    got = reg.register(FusedMap(tmp_path), [*photos, *far], model)
    assert max(off(got, p.name, model, tmp_path) for p in photos) < 0.02


def test_a_repeated_floor_alone_places_no_image(model: Model, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §1: the images look away from the map's and match them by the tiles only."""
    monkeypatch.setattr(sys.modules[__name__], "ROOM", Room(floor="tiles"))
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    r = np.random.default_rng(2)
    for i in range(12):
        p = photo(model, tmp_path, f"b{i}", base_pose(170.0 + 8 * i, 0.1 * (i % 3), 0.0, height=0.5))
        assert any(verified(p.feats, p.K, fm.feats_of(k), k.K) for k in fm.keyframes)
        model.poses[p.path] = base_pose(r.uniform(0, 100), *r.uniform(-1.0, 1.0, 2), height=0.5)
        assert reg.register(fm, [p], model).placed[p.name].reason == "no_overlap"
        assert reg.locate(fm, p, model) is None


def test_new_images_that_share_details_only_with_each_other(model: Model, tmp_path: Path
                                                            ) -> None:
    """Of images that hold together, one shares details with the map, or none has a place; nothing
    is compared once the answer is not wanted any more."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    others = [photo(model, tmp_path, f"b{i}", base_pose(200.0 + 5 * i, 0.3, 0.0, height=0.5))
              for i in range(2)]
    for i, p in enumerate(others):
        model.poses[p.path] = base_pose(10.0 + 5 * i, 0.1, 0.0, height=0.5)
    got = reg.register(fm, others, model).placed
    assert [got[p.name].reason for p in others] == ["no_overlap"] * 2
    good = turn(model, tmp_path, 1, 3)
    assert reg.register(fm, good, model).placed["a3"].reason is None
    model.stop = lambda: True  # type: ignore[method-assign]
    assert reg.register(fm, good, model).placed["a3"].reason == "no_overlap"


def test_another_camera_in_the_same_place_is_no_duplicate(model: Model, tmp_path: Path) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 3), model))
    again = photo(model, tmp_path, "b", model.poses[tmp_path / "a1.jpg"])
    assert reg.register(fm, [again], model).placed["b"].reason == "duplicate"
    again.camera_id = "other"
    assert reg.register(fm, [again], model).placed["b"].reason is None


@pytest.mark.parametrize("K2", [Intrinsics(150.0, 150.0, 160.0, 90.0, 320, 180, "given"),
                                Intrinsics(150.0, 150.0, 90.0, 160.0, 180, 320, "given")],
                         ids=["wide", "upright"])
@pytest.mark.parametrize("first", [0, 1])
def test_cameras_of_two_shapes_share_a_map(model: Model, tmp_path: Path, K2: Intrinsics,
                                           first: int) -> None:
    """An answer's depths have the shapes of their images: whichever camera began the map, the
    other's join it and are located on it in their places."""
    fm = FusedMap(tmp_path)
    lenses = [K, K2][::1 - 2 * first]
    for start, lens in zip((0, 3), lenses, strict=True):
        photos = [photo(model, tmp_path, f"a{i}", base_pose(12.0 * i, 0.1 * i, 0.0, height=0.5),
                        K=lens) for i in range(start, start + 3)]
        got = reg.register(fm, photos, model)
        assert max(off(got, p.name, model, tmp_path) for p in photos) < 0.02
        add(fm, got)
    assert [fm.depth_of(k).shape for k in fm.keyframes] \
        == [(x.height // 2, x.width // 2) for x in lenses for _ in range(3)]
    for i, lens in enumerate(lenses):
        T = base_pose(30.0, 0.25, 0.0, height=0.5)
        found = reg.locate(fm, photo(model, tmp_path, f"b{i}", T, K=lens), model)
        moved = T[:3, 3] - model.poses[tmp_path / "a0.jpg"][:3, 3]
        assert found is not None and np.linalg.norm(found.T[:3, 3] - moved) < 0.02


@pytest.mark.parametrize("split", [False, True])
def test_photos_that_disagree_only_as_the_map_does_are_placed(
        split: bool, model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §3: the map's newer pair is turned 23 degrees; b0 ties to that one, b1 to the older
    pair, both in one call, the others to every image, in the next."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    paths = [fm.image_path(k) for k in fm.keyframes]
    new = [replace(p, name=f"b{i}") for i, p in enumerate(turn(model, tmp_path, 6, 4))]
    about = cv2.Rodrigues(np.array([0.0, 0.0, 0.4]))[0]
    for k in fm.keyframes[2:]:
        k.T[:3, :3] = about @ k.T[:3, :3]
        k.T[:3, 3] = about @ k.T[:3, 3]
    apart = {frozenset({a, b}) for a in (*paths[:2], new[1].path) for b in (*paths[2:], new[0].path)}

    def ties(views: Any, *limits: float) -> np.ndarray:
        seen = model.calls[-1]
        return np.array([[a != b and frozenset({a, b}) not in apart for b in seen] for a in seen])

    monkeypatch.setattr(reg.at, "ties", ties)
    monkeypatch.setattr(reg, "verified", lambda *a: 0)
    monkeypatch.setattr(reg, "_along", lambda fm, held, new, models: list(held))
    if split:
        monkeypatch.setattr(reg, "MAX_IMAGES", reg.OLD_MAX + 2)
    model.calls.clear()
    got = reg.register(fm, new, model)
    assert len(model.calls) == (3 if split else 1)
    assert [got.placed[p.name].reason for p in new] == [None] * 6


@pytest.mark.parametrize("backwards", [False, True])
@pytest.mark.parametrize("apart", [False, True])
def test_of_photos_that_contradict_each_other_the_later_in_the_request_wins(
        backwards: bool, apart: bool, model: Model, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §3: b0 and b1 come onto the map in the first call, each by one old image; these say
    they are a metre apart from each other. b2, in the next call or update, ties to both."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 2), model))
    new = [replace(p, name=f"b{i}") for i, p in enumerate(turn(model, tmp_path, 3, 2))]
    fm.keyframes[1].T[1, 3] += 1.0
    paths = {k.name: fm.image_path(k) for k in fm.keyframes} | {p.name: p.path for p in new}
    pairs = {frozenset(x) for x in (("a0", "b0"), ("a1", "b1"), ("b0", "b2"), ("b1", "b2"))}

    def ties(views: Any, *limits: float) -> np.ndarray:
        paths.update({k.name: fm.image_path(k) for k in fm.keyframes})
        name = {p: n for n, p in paths.items()}
        seen = [name[p] for p in model.calls[-1]]
        return np.array([[frozenset({a, b}) in pairs for b in seen] for a in seen])

    monkeypatch.setattr(reg.at, "ties", ties)
    monkeypatch.setattr(reg, "verified", lambda *a: 0)
    monkeypatch.setattr(reg, "_along", lambda fm, held, new, models: list(held))
    monkeypatch.setattr(reg, "MAX_IMAGES", reg.OLD_MAX + 2)
    order = [new[1], new[0]] if backwards else new[:2]
    if apart:
        first = reg.register(fm, order, model)
        for p in order:  # as an update adds them
            k = first.placed[p.name].keyframe
            assert k is not None
            fm.add(k)
        there = reg.locate(fm, new[2], model)
        assert there is not None and bool(there.T[1, 3] > 0.5) is not backwards
    k = reg.register(fm, [new[2]] if apart else [*order, new[2]], model).placed["b2"].keyframe
    assert k is not None and bool(k.T[1, 3] > 0.5) is not backwards


def test_more_images_than_a_call_takes(model: Model, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reg, "MAX_IMAGES", 12)
    photos = [photo(model, tmp_path, f"a{i}", base_pose(8.0 * i, 0.05 * i, 0, height=0.5))
              for i in range(18)]
    model.loose.add(photos[5].path)
    got = reg.register(FusedMap(tmp_path), photos, model)
    asked = [len(c) for c in model.calls]
    assert asked[0] == 12 and max(asked) <= 12
    assert {n for n, p in got.placed.items() if p.reason} == {"a5"}


def test_an_image_nothing_tied_is_asked_about_again(model: Model, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """After a call that placed others: they may be what it needed."""
    monkeypatch.setattr(reg, "MAX_IMAGES", 12)
    photos = [photo(model, tmp_path, f"a{i}", base_pose(8.0 * i, 0.05 * i, 0, height=0.5))
              for i in range(18)]
    model.loose.add(photos[5].path)
    real = model.views

    def views(images: list[Path]) -> list[Answer]:
        if len(model.calls) == 2:
            model.loose.clear()
        return real(images)

    monkeypatch.setattr(model, "views", views)
    got = reg.register(FusedMap(tmp_path), photos, model)
    assert len(model.calls) == 3 and all(p.reason is None for p in got.placed.values())


def test_the_images_that_show_the_same_go_along(model: Model, tmp_path: Path) -> None:
    """Not the last ones added, when the map holds more than a call takes."""
    fm = FusedMap(tmp_path)
    photos = [photo(model, tmp_path, f"a{i}", base_pose(24.0 * i, 0, 0, height=0.5))
              for i in range(15)]
    add(fm, reg.register(fm, photos, model))
    reg.locate(fm, photo(model, tmp_path, "q", base_pose(5, 0, 0.1, height=0.5)), model)
    old = [k.name for k in fm.keyframes if fm.image_path(k) in model.calls[-1]]
    assert len(old) == reg.OLD_MIN and {"a0", "a1"} <= set(old)


def test_locate(model: Model, tmp_path: Path) -> None:
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 5), model))
    query = photo(model, tmp_path, "q", base_pose(20, 0.2, 0.1, height=0.5))
    got = reg.locate(fm, query, model)
    assert got is not None and got.rivals == []
    moved = model.poses[query.path][:3, 3] - model.poses[tmp_path / "a0.jpg"][:3, 3]
    assert np.linalg.norm(got.T[:3, 3] - moved) < 0.02
    model.loose.add(query.path)
    assert reg.locate(fm, query, model) is None


def test_another_place_that_fits_is_a_rival(model: Model, tmp_path: Path) -> None:
    """Four images of the map, of which the model takes two to stand 2 m higher and farther."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    there = np.eye(4)
    there[:3, 3] = [3.0, 0.0, 1.0]
    for k in fm.keyframes[2:]:
        model.seen[fm.image_path(k)] = there @ model.poses[fm.image_path(k)]
    query = photo(model, tmp_path, "q", base_pose(15, 0.1, 0.1, height=0.5))
    got = reg.locate(fm, query, model)
    assert got is not None and len(got.rivals) == 1
    m, deg, support = got.rivals[0]
    assert m == pytest.approx(np.hypot(3, 1), abs=0.05) and deg < 1.0 and support == 1.0


def test_a_locate_and_an_update_give_one_place(model: Model, tmp_path: Path) -> None:
    """api.md §6: the newest two images of the map win over the three before them."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 5), model))
    for k in fm.keyframes[3:]:
        k.T[0, 3] += 1.0
    query = photo(model, tmp_path, "q", base_pose(15, 0.1, 0.1))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(reg, "_along", lambda fm, held, new, models: list(held))
        got, k = reg.locate(fm, query, model), reg.register(fm, [query], model).placed["q"].keyframe
    assert got is not None and k is not None and np.allclose(got.T, k.T)
    assert [(round(m, 1), share) for m, _, share in got.rivals] == [(1.0, 1.0)]


def test_a_place_of_images_that_tie_to_the_photo_through_others_only_counts(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The photo holds together with the last image alone, which stands a metre off the others."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    query = photo(model, tmp_path, "q", base_pose(15, 0.1, 0.1))
    before = reg.locate(fm, query, model)
    fm.keyframes[3].T[:3, 3] += [0.0, 1.0, 0.0]
    whole = at.ties

    def last_only(*a: Any) -> np.ndarray:
        got = whole(*a)
        got[4, :3] = got[:3, 4] = False
        return got

    monkeypatch.setattr(reg.at, "ties", last_only)
    monkeypatch.setattr(reg, "_along", lambda fm, held, new, models: list(held))
    monkeypatch.setattr(reg, "verified", lambda *a: 0)
    got = reg.locate(fm, query, model)
    assert before is not None and got is not None
    assert np.allclose(got.T[:3, 3], before.T[:3, 3] + [0.0, 1.0, 0.0], atol=0.02)
    assert [(round(m, 1), share) for m, _, share in got.rivals] == [(1.0, 1.0)]


@pytest.fixture
def two_places(model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FusedMap:
    """A map all of whose images go along, the oldest two of which say another place, 1 m higher."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 11), model))
    monkeypatch.setattr(reg, "OLD_MIN", 11)
    monkeypatch.setattr(reg, "OLD_MAX", 11)
    up = np.eye(4)
    up[2, 3] = -1.0
    for k in fm.keyframes[:2]:
        model.seen[fm.image_path(k)] = up @ model.poses[fm.image_path(k)]
    return fm


@pytest.mark.parametrize(("best", "listed"), [(8, True), (9, False)])
def test_a_rival_has_a_quarter_of_the_best_place_s_support(two_places: FusedMap, model: Model,
                                                           tmp_path: Path, best: int, listed: bool
                                                           ) -> None:
    del two_places.keyframes[2:11 - best]
    query = photo(model, tmp_path, "q", base_pose(15, 0.1, 0.1, height=0.5))
    got = reg.locate(two_places, query, model)
    assert got is not None and [r[2] for r in got.rivals] == ([2 / 8] if listed else [])


def test_a_place_within_the_ambiguity_limits_is_no_rival(
        model: Model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two images of the map say the photo is turned 4 degrees otherwise, in the same place; then 8
    degrees: a rival as far from the place that is reported, unless that is where the photo itself
    says it was taken (api.md §6)."""
    fm = FusedMap(tmp_path)
    add(fm, reg.register(fm, turn(model, tmp_path, 4), model))
    query = photo(model, tmp_path, "q", base_pose(15, 0.1, 0.1, height=0.5))
    about, turned = np.eye(4), np.eye(4)
    about[:3, 3] = model.poses[query.path][:3, 3]
    turned[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(4.0)]))[0]
    for k in fm.keyframes[2:]:
        path = fm.image_path(k)
        model.seen[path] = about @ turned @ np.linalg.inv(about) @ model.poses[path]
    got = reg.locate(fm, query, model)
    assert got is not None and got.rivals == []
    turned[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(8.0)]))[0]
    for k in fm.keyframes[2:]:
        path = fm.image_path(k)
        model.seen[path] = about @ turned @ np.linalg.inv(about) @ model.poses[path]
    got = reg.locate(fm, query, model)
    assert got is not None and got.rivals == []
    moved = np.eye(4)
    move_by(monkeypatch, moved)
    for x in (0.0, 0.3):
        moved[0, 3] = x
        got = reg.locate(fm, query, model)
        assert got is not None
        [(m, deg, _)] = got.rivals
        assert m == pytest.approx(x, abs=0.01) and round(deg) == 8
