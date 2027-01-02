"""``mapping.adjust``: images of a made-up room, put down wrongly, moved to what they show."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import adjust as ad
from oh_my_slam.mapping.placement import View, apart
from tests.synth.room import Room, base_pose, look, render

K = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240, "given")
GRID = K.resized(160, 120)
RING = [look(40.0 + a, (1.6 - 1.6 * np.cos(np.radians(40.0 + a)),
                        1.0 - 1.6 * np.sin(np.radians(40.0 + a)), 1.4), -29.0)
        for a in (-20.0, 0.0, 20.0)]  # around a place in the room
DRIVE = [base_pose(5.0 * i, -1.0 + 0.25 * i, 0.1 * (i % 2), height=0.5) for i in range(5)]


def no() -> bool:
    return False


def shots(poses: Sequence[np.ndarray], room: Room | None = None, size: float = 1.0
          ) -> tuple[list[np.ndarray], list[View]]:
    """Images from ``poses`` and where they were taken, in a world ``size`` times as large."""
    got = [render(room or Room(), T, K, supersample=1) for T in poses]
    views = []
    for T, (_, z) in zip(poses, got, strict=True):
        T = T.copy()
        T[:3, 3] *= size
        views.append(View(T, T, z[::2, ::2] * np.float32(size), GRID.K()))
    return [rgb for rgb, _ in got], views


def pictures(images: Sequence[np.ndarray], ignore: np.ndarray | None = None) -> list[ad.Picture]:
    return [ad.picture(rgb, K, ignore) for rgb in images]


def wrong(views: Sequence[View], spread: float = 1.2, turned: float = 1.5, first: int = 1
          ) -> list[View]:
    """The views from ``first`` on as an answer with a wrong lens has them: too far apart, turned,
    their depths tilted."""
    out = list(views[:first])
    tilt = np.linspace(0.94, 1.06, GRID.height, dtype=np.float32)[:, None]
    for i, v in enumerate(views[first:], first):
        T = v.T.copy()
        T[:3, 3] = views[0].T[:3, 3] + spread * (T[:3, 3] - views[0].T[:3, 3])
        T[:3, :3] = T[:3, :3] @ cv2.Rodrigues(np.radians([turned, (-1) ** i * turned, 0.0]))[0]
        out.append(replace(v, T=T, depth=v.depth * tilt))
    return out


def miss(got: Sequence[View], truth: Sequence[View], size: float | None = None
         ) -> tuple[float, float]:
    """By how much cameras are off the true ones beside the first (m, deg), at worst; in the size
    that their depths give, or in ``size``."""
    size = size or float(np.median([np.median(t.depth / g.depth)
                                    for g, t in zip(got, truth, strict=True)]))
    out = []
    for g, t in zip(got, truth, strict=True):
        a, b = (np.linalg.inv(x[0].T) @ y.T for x, y in ((got, g), (truth, t)))
        a[:3, 3] *= size
        out.append(apart(a, b))
    return max(m for m, _ in out), max(deg for _, deg in out)


def depth_off(got: View, truth: View, size: float = 1.0) -> float:
    return float(np.median(np.abs(np.log(size * got.depth / truth.depth))))


def adjusted(p: Sequence[ad.Picture], views: Sequence[View], held: int = 0) -> list[View]:
    got = ad.adjust(p, views, views, held, no)
    assert got is not None
    return got[0]


def test_cameras_and_depths_come_to_what_the_images_show() -> None:
    """map.md §1, one scale: from cameras 1.2 times too far apart, and depths 6 % too near at the
    top of the image and too far at its foot."""
    images, truth = shots(DRIVE)
    start = wrong(truth, first=0)
    assert miss(start, truth)[0] > 0.1 and depth_off(start[2], truth[2]) > 0.02
    was = [(v.T.copy(), v.depth.copy()) for v in start]
    got = adjusted(pictures(images), start)
    off_m, off_deg = miss(got, truth)
    assert off_m < 0.003 and off_deg < 0.1
    size = float(np.median([np.median(t.depth / g.depth) for g, t in zip(got, truth, strict=True)]))
    assert size == pytest.approx(1.0, abs=0.03)  # their depths alone give it
    assert max(depth_off(g, t, size) for g, t in zip(got, truth, strict=True)) < 0.01
    assert all(np.array_equal(v.T, T) and np.array_equal(v.depth, z)
               for v, (T, z) in zip(start, was, strict=True))


def test_held_cameras_stay_to_the_last_bit_and_give_the_size(monkeypatch: pytest.MonkeyPatch
                                                            ) -> None:
    """map.md §1, Fixed once. The new images' depths are of another size than the map's, and are
    bent to it with lens centres that are known well."""
    monkeypatch.setattr(ad, "CENTRE_PX", 0.05)
    images, truth = shots(DRIVE)
    start = [*truth[:2], *(replace(v, depth=v.depth * np.float32(1.08))
                           for v in wrong(truth, first=2)[2:])]
    kept = [(v.T.copy(), v.depth.copy()) for v in start[:2]]
    got = adjusted(pictures(images), start, held=2)
    for g, (T, z) in zip(got, kept, strict=False):
        assert np.array_equal(g.T, T) and np.array_equal(g.depth, z)
    off_m, off_deg = miss(got, truth, size=1.0)
    assert off_m < 0.008 and off_deg < 0.1
    assert max(depth_off(g, t) for g, t in zip(got, truth, strict=True)) < 0.01


def test_a_depth_is_bent_as_far_as_its_spots_are_surer_than_it(monkeypatch: pytest.MonkeyPatch
                                                               ) -> None:
    """Half the way where they say as little of it as it does itself: 3 % (README), and once, not
    again in every round."""
    images, truth = shots(RING)
    start = [*truth[:2], replace(truth[2], depth=truth[2].depth * np.float32(1.08))]
    left = []
    for sure in (1e-3, 0.03, 1.0):
        monkeypatch.setattr(ad, "_unsure_bend", lambda *a, sure=sure: np.full(3, sure))
        left.append(depth_off(adjusted(pictures(images), start, held=2)[2], truth[2]) / np.log(1.08))
    assert np.allclose(left, [0.0, 0.5, 1.0], atol=0.08)


def test_a_lens_centre_that_is_off_hardly_bends_a_right_depth() -> None:
    """A pixel, in an image that stands 4 cm, or a degree seen from the room, beside another: what
    its matches say of its depth is 6 % off by that."""
    images, truth = shots([look(90.0, (0.0, 0.0, 1.0)), look(91.0, (0.0384, 0.0, 1.0))],
                          Room(boxes=[((-0.6, 1.2, 0.0), (0.1, 1.6, 0.9)),
                                      ((0.5, 1.6, 0.0), (1.0, 2.1, 1.3))]))
    p = [ad.picture(images[0], K, None), ad.picture(images[1], replace(K, cx=K.cx + 1.0), None)]
    assert depth_off(adjusted(p, truth, held=1)[1], truth[1]) < 0.025


def test_the_depth_of_an_image_comes_to_that_of_the_one_that_is_held() -> None:
    """How large both are together, which nothing says, does not count against it."""
    images, truth = shots(RING[:2])
    start = [truth[0], replace(truth[1], depth=truth[1].depth * np.float32(1.08))]
    assert depth_off(adjusted(pictures(images), start, held=1)[1], truth[1]) < 0.015


def test_what_every_number_of_a_scene_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Against small changes of each: how far matches are off and, for ``_unsure_bend``, the depth in
    the other image; by each camera's turn, place and lens centre, and by the spots' depths."""
    T, n, r = np.array(DRIVE[:3]), 30, np.random.default_rng(0)
    a, b = np.repeat([0, 0, 1], 10), np.repeat([1, 2, 2], 10)
    ray = np.column_stack([r.uniform(-0.4, 0.4, (n, 2)), np.ones(n)])
    s = ad._Scene(T[:, :3, :3], T[:, :3, 3], a, ray, np.log(r.uniform(2.0, 4.0, n)))
    m = ad._Matches(a, b, np.arange(n), r.uniform(-0.4, 0.4, (n, 2)), r.uniform(100, 500, (n, 2, 2)))
    got = ad._solve(s, m, 1, np.zeros(3))
    got.scene, got.seen = s, ad._look(s, m)
    slopes, real = [], ad._slopes
    monkeypatch.setattr(ad, "_slopes", lambda *x: (slopes.append(real(*x)), real(*x))[1])
    monkeypatch.setattr(ad, "WILD", 1e9)
    ad._normal(s, m, got.seen)
    ad._unsure_bend(got, m, got.seen, 2, np.eye(n))

    def seen(camera: int, number: int, by: float) -> np.ndarray:
        """What is off in each match, and the depth there, when one number is greater."""
        turn, C, rays, there = np.zeros(3), s.C.copy(), ray.copy(), m.there.copy()
        R, depth = s.R.copy(), s.depth + (by if number == 8 else 0.0)
        if number < 3:
            turn[number] = by
            R[camera] = cv2.Rodrigues(turn)[0] @ R[camera]
        elif number < 6:
            C[camera, number - 3] += by
        elif number < 8:  # the centre: what the image shows lies so much to the other side of it
            rays[a == camera, number - 6] -= by
            there[b == camera, number - 6] -= by
        x = ad._look(ad._Scene(R, C, a, rays, depth), replace(m, there=there))
        return np.column_stack([x.off, np.log(x.there[:, 2])])

    J = [np.concatenate([x[k] for x in slopes], 1) for k in (0, 1)]
    for number in range(9):
        for camera in range(3):
            change = (seen(camera, number, 1e-6) - seen(camera, number, -1e-6)) / 2e-6
            if number == 8:
                said = J[1]
            else:
                said = J[0][:, :, number] * (a == camera)[:, None] \
                    + J[0][:, :, 8 + number] * (b == camera)[:, None]
            assert np.allclose(said, change, rtol=1e-4, atol=1e-4), (number, camera)


def test_how_surely_matches_give_an_image_its_depth() -> None:
    """With cameras that are known: as the spot's own depth in the image that it is of, and in the
    other one by as much as it gets farther from that with it."""
    scene, m = seen_rightly()
    got = ad._solve(scene, m, 1, np.zeros(2))
    got.unsure.ways[:] = 0.0
    got.unsure.size[:] = 0.0
    own, by = np.sqrt(got.unsure.own[7]), np.eye(50)[7:8]
    deeper = replace(scene, depth=scene.depth + 1e-5)
    more = np.log(ad._look(deeper, m).there[7, 2] / got.seen.there[7, 2]) / 1e-5
    assert ad._unsure_bend(got, m, got.seen, 0, by) == pytest.approx(own)
    assert ad._unsure_bend(got, m, got.seen, 1, by) == pytest.approx(own * more, rel=1e-3)
    assert abs(more - 1.0) > 0.01


def test_the_sigmas_of_an_adjusted_image() -> None:
    """api.md §4. That the size is not known makes none less sure in a first update, and each the
    less the farther it is from the one that is held where the depths of that one give it."""
    images, truth = shots(RING)
    far = [float(np.median(v.depth)) for v in truth]
    got = ad.adjust(pictures(images), truth, truth, 0, no)
    assert got is not None
    for (m, deg), z in zip(got[1], far, strict=True):
        assert m == pytest.approx(0.005 * z, rel=0.1) and deg == pytest.approx(0.4, rel=0.05)
    images, truth = images[:2], truth[:2]
    got = ad.adjust(pictures(images), truth, truth, 1, no)
    apart_m = float(np.linalg.norm(truth[1].T[:3, 3] - truth[0].T[:3, 3]))
    assert got is not None
    assert got[1][1, 0] == pytest.approx(np.hypot(0.005 * far[1], 0.03 * apart_m), rel=0.1)


def test_one_held_camera_gives_the_size_by_its_depth() -> None:
    images, truth = shots(DRIVE[:2])
    got = adjusted(pictures(images), wrong(truth), held=1)
    assert miss(got, truth, size=1.0)[0] < 0.005


@pytest.mark.parametrize("size", [0.8, 2.1])
def test_the_size_of_the_world_changes_nothing(size: float) -> None:
    out = []
    for s in (1.0, size):
        images, truth = shots(DRIVE[:4], size=s)
        out.append(adjusted(pictures(images), wrong(truth), held=1))
    for a, b in zip(*out, strict=True):
        assert np.allclose(b.T[:3, :3], a.T[:3, :3], atol=1e-5)
        assert np.allclose(b.T[:3, 3] / size, a.T[:3, 3], atol=2e-5)
        assert np.allclose(b.depth / size, a.depth, rtol=1e-4)


def test_the_same_images_give_the_same_bits() -> None:
    images, truth = shots(DRIVE[:4])
    a, b = (adjusted(pictures(images), wrong(truth)) for _ in range(2))
    assert all(np.array_equal(x.T, y.T) and np.array_equal(x.depth, y.depth)
               for x, y in zip(a, b, strict=True))


def test_the_model_s_own_lens_finds_one_image_in_another() -> None:
    """Its places go with its lens: those alone are too far off to find anything."""
    images, truth = shots(DRIVE)
    start = wrong(truth, spread=1.5, turned=6.0)
    assert ad.adjust(pictures(images), start, start, 0, no) is None
    got = ad.adjust(pictures(images), truth, start, 0, no)
    assert got is not None and miss(got[0], truth)[0] < 0.003


def test_ignored_pixels_change_nothing() -> None:
    """map.md §2: the robot's body stands still in every image, whatever it looks like."""
    images, truth = shots(DRIVE[:4])
    body = np.zeros((240, 320), bool)
    body[150:, 60:260] = True
    r = np.random.default_rng(1)
    dressed = [np.where(body[..., None], r.integers(0, 255, (240, 320, 3), np.uint8), rgb)
               for rgb in images]
    got = [adjusted(pictures(x, body), wrong(truth)) for x in (images, dressed)]
    assert miss(got[0], truth)[0] < 0.008
    assert all(np.array_equal(a.T, b.T) and np.array_equal(a.depth, b.depth)
               for a, b in zip(*got, strict=True))
    seen = ad.adjust(pictures(dressed), wrong(truth), wrong(truth), 0, no)
    assert seen is None or not np.array_equal(seen[0][1].T, got[0][1].T)  # not ignored it does


def test_no_match_lies_on_an_ignored_pixel_of_either_image() -> None:
    images, truth = shots(DRIVE[:2])
    for side in (0, 1):
        ignore = [None, None]
        ignore[side] = np.zeros((240, 320), bool)  # type: ignore[call-overload]
        ignore[side][:, 150:200] = True  # type: ignore[index]
        p = [ad.picture(rgb, K, off) for rgb, off in zip(images, ignore, strict=True)]
        spots = ad._spots(p)
        m = ad._match(p, truth, [1.0] * 2, spots, 0, no)
        at = [spots.at[m.spot][:, 0] + 0.5, m.there[:, 0] * K.fx + K.cx]
        assert len(m.a) > 100 and not ((at[side] > 145) & (at[side] < 205)).any()


@pytest.mark.parametrize("edge", [False, True])
def test_no_match_is_carried_onto_an_ignored_pixel_or_over_the_border(edge: bool) -> None:
    """What ``b`` shows lies 14 pixels further left than the places say, where it is ignored, or no
    longer in the image."""
    [rgb], _ = shots(DRIVE[:1])
    a = ad.picture(rgb[:, 20:300], K.resized(280, 240), None)
    off = np.zeros((240, 280), bool)
    off[:, 0 if edge else 120:8 if edge else 150] = True
    b = ad.picture(rgb[:, 34:314], K.resized(280, 240), off)
    to = np.stack(np.meshgrid(np.arange(280.0), np.arange(240.0)), -1).astype(np.float32)
    there, good = ad._flow(a, b, to)
    cols, rows = there[good].round().astype(int).T
    assert good.sum() > 5000 and np.median((to - there)[good][:, 0]) == pytest.approx(14.0, abs=0.3)
    assert cols.min() >= 1 and not b.off[rows, cols].any()


@pytest.mark.parametrize(("back", "found"), [(0.8, True), (1.2, False)])
def test_a_match_is_the_same_from_either_image_to_a_pixel(back: float, found: bool,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    flows = iter((0.0, back))

    class Flow:
        def calc(self, a: np.ndarray, *_: Any) -> np.ndarray:
            return np.full((*a.shape, 2), [next(flows), 0.0], np.float32)

    monkeypatch.setattr(cv2, "DISOpticalFlow_create", lambda *a: Flow())
    [rgb], _ = shots(DRIVE[:1])
    p = ad.picture(rgb, K, None)
    to = np.stack(np.meshgrid(np.arange(320.0), np.arange(240.0)), -1).astype(np.float32)
    assert ad._flow(p, p, to)[1].any() == found


def test_a_match_that_is_found_from_one_image_only_is_none() -> None:
    """From places this far off the flow goes astray, now and then to a spot that looks alike."""
    images, truth = shots([look(0.0, (-0.3, 0.25 * i, 0.6)) for i in range(3)])
    p = pictures(images)
    far = wrong(truth, spread=1.5, turned=5.0)
    assert not len(ad._match(p, far, [1.0] * 3, ad._spots(p), 0, no).a)


def test_an_image_is_carried_into_another_by_the_lenses_it_is_told() -> None:
    """A pixel far from the middle, up and to the right, between two cameras in one place: the one
    turns and tilts away from the other."""
    _, truth = shots([look(0.0, (0.0, 0.0, 0.5)), look(10.0, (0.0, 0.0, 0.5), -8.0)])
    p = [ad.Picture(np.zeros((240, 320), np.uint8), np.zeros((240, 320), bool),
                    np.zeros((240, 320, 3), np.float32), replace(K, cx=160.5, cy=120.5))] * 2
    for a, b in ((1.0, 1.0), (0.8, 0.8), (0.9, 0.7)):
        [to] = ad._carried(p, truth, [a, b], 0, 1, np.array([[220, 70]]), np.array([2.0]))
        ray = truth[1].T[:3, :3].T @ truth[0].T[:3, :3] @ [60 / (a * 260.0), -50 / (a * 260.0), 1.0]
        assert np.allclose(to, [160 + b * 260.0 * ray[0] / ray[2], 120 + b * 260.0 * ray[1] / ray[2]],
                           atol=1e-3)


def test_a_spot_behind_a_camera_is_far_off() -> None:
    """It is none that the camera sees in the mirrored place."""
    zero = np.zeros(1, np.intp)
    for z, off in ((2.0, 0.0), (-2.0, 1e3)):
        T = np.eye(4)[None].repeat(2, 0)
        scene = ad._Scene(T[:, :3, :3], np.array([[0.0, 0, 0], [0.5, 0, 2.0 - z]]), zero,
                          np.array([[0.0, 0.0, 1.0]]), np.log([2.0]))
        m = ad._Matches(zero, zero + 1, zero, np.array([[-0.5 / z, 0.0]]), np.eye(2)[None])
        assert np.linalg.norm(ad._look(scene, m).off) >= 0.4 * off
        assert off or np.allclose(ad._look(scene, m).off, 0.0)


def test_a_camera_that_turns_on_the_spot_is_not_moved_away() -> None:
    """Nothing says how far anything is: no place is made up, and the depths stay."""
    spot = [look(12.0 * i, (0.0, 0.0, 0.5), -10.0) for i in range(4)]
    images, truth = shots(spot)
    start = [replace(v, T=v.T.copy()) for v in truth]
    for i, v in enumerate(start):
        v.T[:3, 3] += [0.04 * i, -0.03 * i, 0.0]
    got = adjusted(pictures(images), start)
    off_m, off_deg = miss(got, truth)
    assert off_m < 0.003 and off_deg < 0.1
    assert max(depth_off(g, t) for g, t in zip(got, truth, strict=True)) < 0.01


def test_cameras_that_do_not_come_to_rest_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    images, truth = shots(DRIVE)
    monkeypatch.setattr(ad, "STEPS", 1)
    assert ad.adjust(pictures(images), truth, wrong(truth), 0, no) is None


def seen_rightly() -> tuple[ad._Scene, ad._Matches]:
    """Fifty spots, which the second camera sees where they are."""
    T = np.array(DRIVE[:2])
    r = np.random.default_rng(0)
    ray = np.column_stack([r.uniform(-0.4, 0.4, (50, 2)), np.ones(50)])
    of = np.zeros(50, np.intp)
    scene = ad._Scene(T[:, :3, :3], T[:, :3, 3], of, ray, np.log(r.uniform(2.0, 4.0, 50)))
    m = ad._Matches(of, of + 1, np.arange(50), np.zeros((50, 2)), 500.0 * np.eye(2)[None].repeat(50, 0))
    there = ad._look(scene, m).there
    return scene, replace(m, there=there[:, :2] / there[:, 2:])


def test_cameras_that_see_every_spot_where_it_is_stay() -> None:
    scene, m = seen_rightly()
    assert ad._solve(scene, m, 1, np.zeros(2)).scene is scene


def test_an_image_of_the_map_that_shows_nothing_of_the_others_changes_nothing() -> None:
    images, truth = shots([base_pose(180), *DRIVE[:3]])
    got = adjusted(pictures(images), [*truth[:2], *wrong(truth[1:])[1:]], held=2)
    assert miss(got, truth, size=1.0)[0] < 0.01


def test_a_tilt_goes_no_further_than_the_spots_that_say_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Right of them, where pixels are ignored, the depth is bent as it is at their edge."""
    monkeypatch.setattr(ad, "CENTRE_PX", 0.05)
    images, truth = shots(RING)
    tilt = np.linspace(0.9, 1.1, GRID.width, dtype=np.float32)
    start = [*truth[:2], replace(truth[2], depth=truth[2].depth * tilt)]
    ignore = np.zeros((240, 320), bool)
    ignore[:, 200:] = True
    got = adjusted(pictures(images, ignore), start, held=2)[2]
    bent = np.median(got.depth / start[2].depth, axis=0)
    assert bent[10] > bent[80] + 0.05 and np.ptp(bent[100:]) < 1e-4


def test_the_lens_that_the_model_found_goes_with_its_own_places_only(
        monkeypatch: pytest.MonkeyPatch) -> None:
    images, truth = shots(DRIVE[:2])
    asked, match = [], ad._match
    monkeypatch.setattr(ad, "_match", lambda p, views, longer, *a: (
        asked.append(longer), match(p, views, [1.0, 1.0], *a))[1])
    found = [replace(v, lens_off=float(np.log(0.8))) for v in truth]
    assert ad.adjust(pictures(images), found, truth, 0, no) is not None
    assert np.allclose(asked, [[0.8, 0.8], [1.0, 1.0]])


def test_an_image_without_depth_is_placed_without() -> None:
    images, truth = shots(RING)
    start = [*truth[:2], replace(wrong(truth)[2], depth=np.zeros_like(truth[2].depth))]
    got = ad.adjust(pictures(images), truth, start, 2, no)
    assert got is not None and not got[0][2].depth.any() and got[1][2, 0] < 0.01
    assert np.linalg.norm(got[0][2].T[:3, 3] - truth[2].T[:3, 3]) < 0.005


def test_the_depths_of_an_image_together_stay_what_they_were() -> None:
    """One camera is held, so they alone give the size, wherever the other one starts from."""
    scene, m = seen_rightly()
    C = scene.C.copy()
    C[1] = C[0] + 1.3 * (C[1] - C[0])
    start = replace(scene, C=C, depth=scene.depth + np.random.default_rng(3).normal(0.05, 0.05, 50))
    got = ad._solve(start, m, 1, np.zeros(2)).scene
    assert abs(float((got.depth - start.depth).mean())) < 1e-6
    assert np.linalg.norm(got.C[1] - C[1]) > 0.03


def test_a_camera_that_its_matches_leave_loose_is_unsure_of_its_place() -> None:
    """Thousands of them, all at one spot near by, which say nothing of most of its turn."""
    T, of, n = np.array(DRIVE[:2]), np.zeros(8000, np.intp), 8000
    scene = ad._Scene(T[:, :3, :3], T[:, :3, 3], of, np.tile([0.2, 0.1, 1.0], (n, 1)),
                      np.log(np.full(n, 0.3)))
    m = ad._Matches(of, of + 1, np.arange(n), np.zeros((n, 2)), 1000.0 * np.eye(2)[None].repeat(n, 0))
    there = ad._look(scene, m).there
    r = np.random.default_rng(0)
    m = replace(m, there=there[:, :2] / there[:, 2:] + r.normal(0.0, 1e-3, (n, 2)))
    assert ad._hold(ad._solve(scene, m, 1, np.zeros(2)), m, 1).sigma_deg > 1.0


def test_a_start_far_off_is_found_from() -> None:
    images, truth = shots(DRIVE)
    start = wrong(truth, spread=1.9, turned=2.0)
    got = ad.adjust(pictures(images), truth, start, 0, no)
    assert got is not None and miss(got[0], truth)[0] < 0.003


def flat(images: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [np.full_like(rgb, 128) for rgb in images]


def patch(images: Sequence[np.ndarray]) -> list[np.ndarray]:
    """One small thing on a bare wall."""
    out = flat(images)
    for x, rgb in zip(out, images, strict=True):
        x[95:140, 140:185] = rgb[95:140, 140:185]
    return out


def waved(images: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Images that no camera at all can see together."""
    y, x = np.mgrid[:240, :320].astype(np.float32)
    return [cv2.remap(rgb, x + 4 * np.sin(y / 30 + i), y + 4 * np.cos(x / 35 + 2 * i),
                      cv2.INTER_LINEAR) for i, rgb in enumerate(images)]


def one_bare(images: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [*images[:-1], *flat(images[-1:])]


@pytest.mark.parametrize("spoilt", [flat, patch, waved, one_bare])
def test_without_enough_to_go_by_nothing_is_moved(spoilt: Callable[..., list[np.ndarray]]) -> None:
    """One image that does not work out is enough: the whole call stays as it is."""
    images, truth = shots([look(90.0, (0.1 * i, 0.5, 1.0)) for i in range(4)], Room(boxes=[]))
    assert ad.adjust(pictures(images), truth, truth, 0, no) is not None
    assert ad.adjust(pictures(spoilt(images)), truth, truth, 0, no) is None


def test_the_first_image_of_a_map_is_asked_as_the_others_are() -> None:
    """It alone is a little warped, which would drag the right ones along."""
    images, truth = shots(DRIVE)
    y, x = np.mgrid[:240, :320].astype(np.float32)
    images[0] = cv2.remap(images[0], x + 1.5 * np.sin(y / 60), y + 1.5 * np.cos(x / 60),
                          cv2.INTER_LINEAR)
    assert ad.adjust(pictures(images), truth, truth, 0, no) is None
    assert ad.adjust(pictures(images), truth, truth, 1, no) is not None  # as on a map it is not


@pytest.mark.parametrize("poses", [DRIVE[:1], [base_pose(0), base_pose(180)],
                                   [*DRIVE[:2], base_pose(180)],
                                   [base_pose(0), base_pose(55)]])  # a tenth
def test_images_that_do_not_overlap_are_not_moved(poses: list[np.ndarray],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    images, truth = shots(poses)
    monkeypatch.setattr(ad, "_flow", lambda *a: pytest.fail("asked for nothing"))
    assert ad.adjust(pictures(images), truth, truth, 0, no) is None


def test_nothing_goes_on_once_it_is_not_wanted(monkeypatch: pytest.MonkeyPatch) -> None:
    images, truth = shots(DRIVE[:3])
    p, asked, flow = pictures(images), [], ad._flow
    monkeypatch.setattr(ad, "THREADS", 1)
    monkeypatch.setattr(ad, "_flow", lambda *a: (asked.append(1), flow(*a))[1])
    monkeypatch.setattr(ad, "_solve", lambda *a: pytest.fail("not wanted any more"))
    assert ad.adjust(p, truth, truth, 0, lambda: len(asked) >= 1) is None
    assert len(asked) == 1  # of three
    asked.clear()
    assert ad.adjust(p[:2], truth[:2], truth[:2], 0, lambda: len(asked) >= 1) is None
    assert len(asked) == 1  # all there is


def test_an_image_is_matched_with_those_that_show_most_of_it(monkeypatch: pytest.MonkeyPatch
                                                             ) -> None:
    images, truth = shots(DRIVE)
    p, asked, flow = pictures(images), [], ad._flow
    number = {id(x): i for i, x in enumerate(p)}
    monkeypatch.setattr(ad, "THREADS", 1)
    monkeypatch.setattr(ad, "ROUNDS", 1)
    monkeypatch.setattr(ad, "_flow", lambda a, b, to: (asked.append((number[id(a)], number[id(b)])),
                                                       flow(a, b, to))[1])
    ad.adjust(p, truth, truth, 0, no)
    assert asked == [(i, j) for i in range(5) for j in range(i + 1, 5)]  # each two once
    asked.clear()
    ad.adjust(p, truth, truth, 3, no)
    assert asked == [(0, 3), (0, 4), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]  # no two held ones
    asked.clear()
    monkeypatch.setattr(ad, "PARTNERS", 1)
    ad.adjust(p, truth, truth, 0, no)
    assert set(asked) <= {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4)} and len(asked) < 6


def test_an_image_is_matched_with_the_eight_that_show_most_of_it(monkeypatch: pytest.MonkeyPatch
                                                                 ) -> None:
    images, truth = shots(DRIVE[:1])
    asked = []
    monkeypatch.setattr(ad, "_flow", lambda a, b, to: (asked.append(1), (to, a.off & False))[1])
    assert ad.adjust(pictures(images * 9), truth * 9, truth * 9, 0, no) is None
    assert len(asked) == 9 * 8 / 2


def test_all_images_together_have_no_more_than_so_many_spots() -> None:
    """Else a call of 32 takes three times as long."""
    p = ad.picture(np.zeros((480, 640, 3), np.uint8), K.resized(640, 480), None)
    for n, each in ((1, 1000), (12, 1000), (32, 375)):
        assert len(ad._spots([p] * n).of) == pytest.approx(n * each, rel=0.05)


GOOD = ad.Hold(0.99, 0.2, 0.005, 0.1)


@pytest.mark.parametrize(("hold", "held"), [
    (GOOD, True), (replace(GOOD, agree=0.96), False), (replace(GOOD, off_px=0.36), False),
    (replace(GOOD, sigma=0.016), False), (replace(GOOD, sigma_deg=0.61), False)])
def test_what_an_image_is_moved_by(hold: ad.Hold, held: bool) -> None:
    assert ad.holds(hold) is held


@pytest.mark.parametrize(("off_px", "agrees"), [(1.5, True), (2.5, False)])
def test_a_match_agrees_when_it_lies_within_two_pixels(off_px: float, agrees: bool) -> None:
    scene, m = seen_rightly()
    got = ad._solve(scene, m, 1, np.zeros(2))
    got.seen.off[:5] = [off_px / 0.5, 0.0]  # of 50
    hold = ad._hold(got, m, 1)
    assert hold.agree == (1.0 if agrees else 0.9)
    assert hold.off_px == pytest.approx(1.5 / np.sqrt(10) if agrees else 0.0, abs=1e-6)
    got.seen.off[:] = 1e3
    assert ad._hold(got, m, 1).agree == 0.0


def test_a_match_is_right_to_half_a_pixel_and_on_little_texture_half_trusted() -> None:
    p = ad.picture(np.zeros((240, 320, 3), np.uint8), K, None)
    at = np.array([[160.0, 120.0]], np.float32)
    for grain, trusted in ((1e6, 1.0), (6.0, np.sqrt(0.5))):
        p.grain[:] = [grain, 0.0, grain]
        assert np.allclose(ad._trust(p, at), np.diag([trusted * K.fx / 0.5] * 2), atol=0.1)


def test_a_match_on_a_straight_grain_counts_across_it_only() -> None:
    rgb = np.repeat(np.uint8(127 + 100 * np.sin(np.arange(320) / 5.0))[None, :, None], 240, 0)
    p = ad.picture(np.repeat(rgb, 3, 2), K, None)
    [trust] = ad._trust(p, np.array([[160.0, 120.0]], np.float32))
    assert trust[0, 0] > 0.9 * K.fx / ad.MATCH_PX
    assert abs(trust[1, 1]) < 1e-3 * trust[0, 0] and abs(trust[0, 1]) < 1e-3 * trust[0, 0]


def test_an_image_is_matched_at_no_more_than_640_pixels() -> None:
    big = ad.picture(np.zeros((960, 1280, 3), np.uint8), K.resized(1280, 960), None)
    small = ad.picture(np.zeros((240, 320, 3), np.uint8), K, None)
    assert big.grey.shape == (480, 640) and big.K.fx == 2 * K.fx and not big.off.any()
    assert small.grey.shape == (240, 320) and small.K.fx == K.fx


def test_a_stated_centre_counts_from_the_middle_of_the_first_pixel() -> None:
    """319.5 is the middle of an image 640 wide, and is so at half its size."""
    L = replace(K, cx=639.5, cy=479.5, width=1280, height=960)
    got = ad.picture(np.zeros((960, 1280, 3), np.uint8), L, None).K
    assert (got.cx, got.cy) == (320.0, 240.0)


def test_no_pixel_beside_an_ignored_one_counts() -> None:
    ignore = np.zeros((960, 1280), bool)
    ignore[480:, 640:] = True
    off = ad.picture(np.zeros((960, 1280, 3), np.uint8), K.resized(1280, 960), ignore).off
    assert off[236:, 316:].all() and off.sum() == (480 - 236) * (640 - 316)


def test_images_of_two_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    """Another lens and another size in pixels."""
    images, truth = shots(DRIVE[:3])
    L = Intrinsics(430.0, 430.0, 320.0, 180.0, 640, 360, "given")
    rgb, z = render(Room(), DRIVE[3], L, supersample=1)
    p = [*pictures(images), ad.picture(rgb, L, None)]
    truth.append(View(DRIVE[3], DRIVE[3], z[::4, ::4], L.resized(160, 90).K()))
    start = [replace(v, T=v.T.copy()) for v in truth]
    for i, v in enumerate(start[1:]):
        v.T[:3, 3] += [0.03, -0.02 * i, 0.01]
    assert miss(adjusted(p, start, held=1), truth, size=1.0)[0] < 0.01


