"""``mapping.placement``: what is taken of a multi-view answer, on answers made of known poses."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from oh_my_slam.mapping import placement as at
from tests.fakes.service import pose

K = np.array([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]])
UNIT = 0.5  # metres
POSES = [pose(10.0 * i, 0.3 * i, 0.1 * i) for i in range(8)]


def view(T: np.ndarray, turned: float = 0.0, shifted: float = 0.0,
         depth_m: float = 2.0) -> at.View:
    """An answer on the camera ``T``, whose pass before was turned (deg) and shifted (m)."""
    now = T.copy()
    now[:3, 3] /= UNIT
    before = now @ np.linalg.inv(pose(0, 0, 0)) @ pose(turned, 0, 0)
    before[:3, 3] = now[:3, 3] * 3.0 + [0, 0, shifted / UNIT * 3.0]  # in a unit of its own
    return at.View(before, now, np.full((48, 64), depth_m / UNIT, np.float32), K)


def olds(n: int, wrong: dict[int, np.ndarray] | None = None) -> list[at.Old]:
    return [at.Old((wrong or {}).get(i, POSES[i]), np.full((48, 64), 2.0, np.float32), 0.05, 1.0)
            for i in range(n)]


def test_natural_order() -> None:
    assert sorted(["f10", "f2", "f02", "a", "f1b"], key=at.natural_key) \
        == ["a", "f1b", "f02", "f2", "f10"]


def test_choose_takes_each_images_best_in_turn() -> None:
    votes = [{"a": 90, "b": 80}, {"a": 50, "c": 20}]
    assert at.choose(votes, 2) == ["a", "b"]
    assert at.choose(votes, 4) == ["a", "b", "c"]
    assert at.choose([{}], 4) == []


def test_images_hold_together_when_the_passes_agree() -> None:
    views = [view(POSES[0]), view(POSES[1]), view(POSES[2], turned=1.0),
             view(POSES[3], shifted=0.2), view(POSES[4])]
    tied = at.ties(views)
    assert tied[0, 1] and tied[1, 4] and not tied.diagonal().any()
    assert not tied[2].any() and not tied[3].any()


def test_joined_goes_through_other_images() -> None:
    tied = np.zeros((4, 4), bool)
    tied[0, 1] = tied[1, 0] = tied[1, 2] = tied[2, 1] = True
    assert at.joined(tied, [0], range(4)) == {0, 1, 2}
    assert at.joined(tied, [0], [2, 3]) == {0}


def test_new_images_take_the_metres_and_the_frame_of_the_old_ones() -> None:
    views = [view(T) for T in POSES[:6]]
    [fit] = at.fits(views, olds(4), at.ties(views))
    assert fit.old == [0, 1, 2, 3] and fit.new == {4, 5}
    assert fit.onto.size == pytest.approx(UNIT, abs=1e-6)
    for i in (4, 5):
        assert np.allclose(fit.onto.pose(views[i].T), POSES[i], atol=1e-6)
    assert fit.sigma_pos_m == pytest.approx([at.SIGMA_SHIFT * 2.0] * 6) and fit.spread_m < 1e-6
    assert fit.sigma_rot_deg == pytest.approx(at.SIGMA_DEG)


def test_the_sigmas_are_at_least_those_of_the_old_images_and_grow_as_they_disagree() -> None:
    views = [view(T) for T in POSES[:6]]
    old = olds(4)
    for o in old:
        o.sigma_pos_m, o.sigma_rot_deg = 0.4, 5.0
    [fit] = at.fits(views, old, at.ties(views))
    assert fit.sigma_pos_m.tolist() == [0.4] * 6 and fit.sigma_rot_deg == 5.0
    apart = {i: POSES[i] + np.array([[0, 0, 0, d]] + [[0] * 4] * 3)
             for i, d in enumerate((0.05, -0.05, 0.05, -0.05))}
    [fit] = at.fits(views, olds(4, apart), at.ties(views))
    assert fit.spread_m == pytest.approx(0.05, abs=1e-3)
    assert fit.sigma_pos_m[4] == pytest.approx(math.hypot(at.SIGMA_SHIFT * 2.0, 0.05), abs=1e-3)


ABOVE = [pose(0.0, *at_) for at_ in ((0.0, 0.0), (0.8, 0.0), (0.0, 0.8), (0.8, 0.8), (0.4, 1.2))]


def spread_views(lens_off: float, by: float = 1.4) -> list[at.View]:
    """The cameras ``ABOVE``, ``by`` times as far apart along the map's x, by a model that takes
    the lens for one with a focal length ``lens_off`` (ln) longer."""
    views = [view(T) for T in ABOVE]
    for v in views:
        v.lens_off = lens_off
        for T in (v.before, v.T):
            T[0, 3] *= by
    return views


def above(n: int) -> list[at.Old]:
    return [at.Old(T, np.full((48, 64), 2.0, np.float32), 0.0, 1.0) for T in ABOVE[:n]]


@pytest.mark.parametrize("by", [1.4, 1 / 1.4])
def test_the_known_cameras_correct_how_far_the_new_ones_travelled(by: float) -> None:
    views = spread_views(-0.15, by)
    [fit] = at.fits(views, above(4), at.ties(views))
    assert fit.old == [0, 1, 2, 3]
    assert np.allclose(fit.onto.pose(views[4].T), ABOVE[4], atol=0.03)
    assert np.allclose(fit.onto.travel, np.diag([1 / by, 1.0, 1.0]), atol=0.04)  # x alone


def test_the_same_answer_with_the_right_lens_contradicts_the_map() -> None:
    views = spread_views(0.0)
    fits = at.fits(views, above(4), at.ties(views))
    assert [f.old for f in fits] == [[0, 2], [1, 3]]
    assert all(np.array_equal(f.onto.travel, np.eye(3)) for f in fits)


def test_a_right_answer_is_not_corrected_though_the_lens_is_off() -> None:
    """Nor where one old camera has a wrong place on the map: it says something else than the
    others would of it."""
    for wrong in ([0.0, 0.0, 0.0], [0.05, 0.05, 0.0], [0.0, -0.05, 0.05]):
        views, old = spread_views(-0.15, 1.0), above(4)
        old[1].T = ABOVE[1].copy()
        old[1].T[:3, 3] += wrong
        [fit] = at.fits(views, old, at.ties(views))
        assert np.array_equal(fit.onto.travel, np.eye(3))
        assert np.allclose(fit.onto.pose(views[4].T), ABOVE[4], atol=0.01)


@pytest.mark.parametrize(("by", "corrected"), [(1.05, False), (1.1, False), (1.15, True)])
def test_an_answer_is_corrected_where_that_mends_a_fifth_of_the_error(by: float,
                                                                      corrected: bool) -> None:
    """One old camera lies 10 cm wrong on the map. Correcting the answer leaves 1.56, 0.94 and
    0.61 of what the squares of the old cameras' errors sum up to."""
    views, old = spread_views(-0.15, by), above(4)
    old[1].T = ABOVE[1].copy()
    old[1].T[0, 3] -= 0.1
    [fit] = at.fits(views, old, at.ties(views))
    assert np.array_equal(fit.onto.travel, np.eye(3)) != corrected


def test_old_cameras_far_apart_may_differ_by_a_share_of_their_distance() -> None:
    """0.12 m over 2 m is right, though it is much for what lies 0.5 m before them."""
    far = [pose(0.0, x, y) for x in (0.0, 2.0) for y in (0.0, 2.0)]
    views = [view(T, depth_m=0.5) for T in far]
    for v in views:
        for T in (v.before, v.T):
            T[:3, 3] *= 1.06
    old = [at.Old(T, np.full((48, 64), 0.5, np.float32), 0.0, 1.0) for T in far]
    [fit] = at.fits(views, old, at.ties(views))
    assert fit.old == [0, 1, 2, 3]


def test_a_wrong_old_camera_contradicts_a_right_answer_as_with_the_right_lens() -> None:
    views, old = spread_views(-0.15, 1.0), above(4)
    old[1].T = ABOVE[1].copy()
    old[1].T[0, 3] += 0.25  # farther along the way to it than AGREE_SHIFT allows
    first, second = at.fits(views, old, at.ties(views))
    assert (first.old, second.old) == ([0, 2, 3], [1]) and first.new == {4}


def test_two_old_cameras_do_not_show_that_the_answer_is_off() -> None:
    views = spread_views(-0.15, 1.08)
    [fit] = at.fits(views, above(2), at.ties(views))
    assert fit.old == [0, 1] and np.array_equal(fit.onto.travel, np.eye(3))


def test_the_sigma_leaves_no_more_open_than_the_old_cameras_do() -> None:
    """The wider they stand, the less a travel that is off could have escaped them."""
    sigma = at.SIGMA_SHIFT * 2.0
    views = spread_views(-0.15, 1.0)
    [fit] = at.fits(views, above(4), at.ties(views))
    known = np.array([T[:3, 3] for T in ABOVE])
    away = known - known[:4].mean(0)
    off = sigma / np.linalg.norm(away[:4])
    x = away[:4]
    left = np.linalg.pinv(np.eye(3) * (sigma / off) ** 2 + x.T @ x)
    assert fit.sigma_pos_m[4] == pytest.approx(sigma * math.sqrt(1 + away[4] @ left @ away[4]))
    assert sigma < fit.sigma_pos_m[4] < 1.3 * sigma


def test_a_place_that_the_known_cameras_do_not_tell_is_said_to_be_unsure() -> None:
    """One old image says nothing of how far the others are from it."""
    sigma = at.SIGMA_SHIFT * 2.0
    for lens_off, off in ((0.0, 0.0), (0.1, 0.3), (-0.1, 0.3)):
        views = spread_views(lens_off)
        [fit] = at.fits(views, above(1), at.ties(views))
        far = [np.linalg.norm(v.T[:3, 3] - views[0].T[:3, 3]) * UNIT for v in views]
        assert fit.sigma_pos_m == pytest.approx([math.hypot(sigma, off * m) for m in far])
        assert np.allclose(fit.onto.pose(views[1].T)[:3, 3] - ABOVE[0][:3, 3],
                           (views[1].T - views[0].T)[:3, 3] * UNIT)


def test_an_old_image_turned_otherwise_is_another_fit() -> None:
    views = [view(T) for T in POSES[:6]]
    off = POSES[3] @ np.linalg.inv(pose(0, 0, 0)) @ pose(30, 0, 0)
    old = olds(4, {3: off})
    fits = at.fits(views, old, at.ties(views))
    assert [f.old for f in fits] == [[0, 1, 2], [3]]


def test_where_no_old_images_agree_the_newest_places_first() -> None:
    views = [view(T) for T in POSES[:4]]
    far = {i: POSES[i] + np.array([[0, 0, 0, 3.0 * i]] + [[0] * 4] * 3) for i in range(3)}
    old = olds(3, far)
    for o, order in zip(old, (4, 9, 7), strict=True):
        o.order = order
    fits = at.fits(views, old, at.ties(views))
    assert [f.old for f in fits] == [[1], [2], [0]]
    assert np.allclose(fits[0].onto.pose(views[3].T)[:3, 3], POSES[3][:3, 3] + [3.0, 0, 0])


def test_an_answer_has_the_metres_of_its_first_fit() -> None:
    """The newest image's: the depth the map has of the other one is a fifth too small."""
    views, old = [view(T) for T in POSES[:4]], olds(2)
    old[1].order, old[0].depth = 1, old[0].depth * np.float32(0.8)
    tied = np.zeros((4, 4), bool)
    for i, j in ((0, 2), (1, 3)):
        tied[i, j] = tied[j, i] = True
    fits = at.fits(views, old, tied)
    assert [(f.old, f.new) for f in fits] == [([1], {3}), ([0], {2})]
    for f, i in zip(fits, (3, 2), strict=True):
        assert np.allclose(f.onto.pose(views[i].T), POSES[i], atol=1e-6)


def test_the_metres_do_not_depend_on_which_of_two_places_is_the_newer() -> None:
    """map.md §1: the two differ in size by less than the tolerance, and nothing contradicts."""
    views, tied, got = [view(T) for T in POSES[:4]], np.zeros((4, 4), bool), []
    for i, j in ((0, 2), (1, 3)):
        tied[i, j] = tied[j, i] = True
    for newest in (0, 1):
        old = olds(2)
        old[newest].order, old[0].depth = 1, old[0].depth * np.float32(0.92)
        got.append({n: f.onto.pose(views[n].T) for f in at.fits(views, old, tied) for n in f.new})
    assert all(np.allclose(got[0][n], got[1][n]) for n in (2, 3))


def test_matches_meet_where_the_answer_puts_them() -> None:
    a = at.View(np.eye(4), np.eye(4), np.full((10, 20), 2.0, np.float32),
                np.array([[20.0, 0, 10], [0, 20.0, 5], [0, 0, 1]]))
    T = np.eye(4)
    T[0, 3] = 0.2
    b = at.View(T, T, a.depth, a.K)
    seen = np.array([[0.0, 0.0], [0.2, 0.1], [0.2, 0.1], [-0.2, 0.1], [9.0, 9.0]])
    there = seen - [0.1, 0.0]
    assert at.meeting(a, b, seen, there) == 4  # two are one
    there[0, 1] += 0.06
    assert at.meeting(a, b, seen, there) == 3
    blind = at.View(T, T, np.zeros_like(a.depth), a.K)
    behind = at.View(T, np.diag([-1.0, 1, -1, 1]), a.depth, a.K)
    assert at.meeting(a, blind, seen, there) == at.meeting(a, behind, seen, there) == 0


def test_matches_bear_the_answer_out_when_their_own_pose_is_near_it() -> None:
    r = np.random.default_rng(0)
    depth = r.uniform(1.0, 3.0, (48, 64)).astype(np.float32)
    a = at.View(np.eye(4), np.eye(4), depth, view(np.eye(4)).K)
    pixels = np.column_stack([r.permutation(64)[:40], r.permutation(48)[:40]])
    seen = (pixels + 0.5 - a.K[:2, 2]) / a.K[[0, 1], [0, 1]]
    points = np.column_stack([seen, np.ones(40)]) * depth[pixels[:, 1], pixels[:, 0]][:, None]
    there = (points - [0.3, 0.0, 0.0])[:, :2] / points[:, 2:]  # b stands 0.3 to the right

    def answer(turn: float, shift: float) -> at.View:
        T = pose(0, 0, 0, z=0)
        T[:3, :3] = cv2.Rodrigues(np.array([0.0, np.radians(turn), 0.0]))[0]
        T[:3, 3] = [0.3, shift, 0.0]
        return at.View(T, T, depth, a.K)

    assert at.bearing_out(a, answer(5.0, 0.4), seen, there) == 40
    assert at.bearing_out(a, answer(8.0, 0.0), seen, there) == 0
    assert at.bearing_out(a, answer(0.0, 1.0), seen, there) == 0
    there[:25] = r.uniform(-0.5, 0.5, (25, 2))  # most lie anywhere
    assert at.bearing_out(a, answer(0.0, 0.0), seen, there) == 0
    assert at.bearing_out(a, answer(0.0, 0.0), seen[:5], there[:5]) == 0


def test_pairs_say_how_much_farther_apart_the_cameras_are() -> None:
    """The matches lie where a camera 1 m to the right sees them; the answer puts it at 0.6 m."""
    r = np.random.default_rng(0)
    a = at.View(np.eye(4), np.eye(4), r.uniform(1.0, 2.0, (48, 64)).astype(np.float32),
                view(np.eye(4)).K)
    b = at.View(np.eye(4), np.eye(4), np.zeros((48, 64), np.float32), a.K)
    b.T = np.eye(4)
    b.T[0, 3] = 0.6
    points = np.column_stack([r.uniform(-0.1, 0.4, 60), r.uniform(-0.3, 0.3, 60), np.ones(60)])
    cols, rows = (points[:, :2] * a.K[[0, 1], [0, 1]] + a.K[:2, 2]).astype(int).T
    seen = (np.column_stack([cols, rows]) + 0.5 - a.K[:2, 2]) / a.K[[0, 1], [0, 1]]
    points = np.column_stack([seen, np.ones(60)]) * a.depth[rows, cols][:, None]
    moved = points - [1.0, 0.0, 0.0]
    there = moved[:, :2] / moved[:, 2:]
    cols, rows = (there * a.K[[0, 1], [0, 1]] + a.K[:2, 2]).astype(int).T
    ok = (cols >= 0) & (cols < 64) & (rows >= 0) & (rows < 48)
    b.depth[rows[ok], cols[ok]] = moved[ok, 2]
    assert at.travel(a, b, seen[ok], there[ok], 15) == pytest.approx((math.log(1 / 0.6), 0.6),
                                                                     abs=0.05)
    assert at.travel(a, b, seen[ok], there[ok], 1000) is None  # too few say so
    b.T[0, 3] = -0.6  # the other way, as on a repeated pattern
    assert at.travel(a, b, seen[ok], there[ok], 15) is None


def test_an_answer_is_stretched_only_when_every_pair_says_so() -> None:
    pairs = [(0, 1), (1, 2), (2, 3), (0, 3)]

    def by(*said: float, last: float = 1.0) -> float:
        far = [1.0] * (len(said) - 1) + [last]
        return at.stretch(dict(zip(pairs, zip(said, far, strict=True), strict=False)))

    assert by(0.5, 0.4, 0.8, 0.5) == pytest.approx(math.exp(0.5))
    assert by(-0.5, -0.4, -0.8) == 1.0  # nearer: a repeated pattern
    assert by(0.5, 0.5) == by(0.5, 0.5, 0.5, last=0.2) == 1.0  # too few far apart
    assert by(0.5, 0.5, 0.5, 0.1) == 1.0  # one bears the answer out
    assert by(0.5, 0.5, 0.5, 0.1, last=0.2) == 1.0  # ... also one of cameras near each other
    assert at.stretch({(0, i): (0.5, 1.0) for i in (1, 2, 3)}) == 1.0  # image 0 alone may lie wrong


def test_two_places_that_fit_are_two_fits() -> None:
    there = {i: POSES[i] + np.array([[0, 0, 0, 5.0]] + [[0] * 4] * 3) for i in (3, 4)}
    views = [view(T) for T in POSES[:6]]
    fits = at.fits(views, olds(5, there), at.ties(views))
    assert [f.old for f in fits] == [[0, 1, 2], [3, 4]]


def floor_view(T: np.ndarray) -> at.View:
    """A camera above an empty floor at z 0, which ends 6 m away."""
    v, u = np.mgrid[0:48, 0:64] + 0.5
    ray = np.stack([(u - 32) / 60.0, (v - 24) / 60.0, np.ones_like(u)], -1) @ T[:3, :3].T
    t = np.where(ray[..., 2] < -1e-3, -T[2, 3] / np.minimum(ray[..., 2], -1e-3), 6.0)
    got = view(T)
    got.depth = (np.minimum(t, 6.0) / UNIT).astype(np.float32)
    return got


def test_without_a_level_surface_up_is_what_the_images_show() -> None:
    T = [pose(20.0 * i, 0.2 * i, 0, z=0.5, tilt_deg=25) for i in range(4)]
    views, ups = [floor_view(t) for t in T], [t[2, :3] for t in T]
    assert at.level(views, ups) @ [0, 0, 1] > 0.9999
    for v in views:  # the floor is all ignored
        v.depth[:] = 0.0
    assert np.allclose(at.level(views, ups), [0, 0, 1])


def test_the_level_surfaces_refine_the_up_direction() -> None:
    T = [pose(20.0 * i, 0.2 * i, 0, z=0.5, tilt_deg=25) for i in range(4)]
    lean = np.array([math.sin(math.radians(4)), 0.0, math.cos(math.radians(4))])
    up = at.level([floor_view(t) for t in T], [t[:3, :3].T @ lean for t in T])
    assert up @ [0, 0, 1] > math.cos(math.radians(0.2))


def test_the_up_directions_bear_out_a_surface_though_they_are_far_apart() -> None:
    """The up of each image is 25 deg off, to a side of its own: the floor is between them."""
    T = [pose(0.0, 0.1 * i, 0, z=0.5, tilt_deg=25) for i in range(4)]
    ups = []
    for i, t in enumerate(T):
        a, off = math.radians(90 * i), math.radians(25)
        lean = [math.sin(off) * math.cos(a), math.sin(off) * math.sin(a), math.cos(off)]
        ups.append(t[:3, :3].T @ lean)
    up = at.level([floor_view(t) for t in T], ups)
    assert up @ [0, 0, 1] > math.cos(math.radians(0.2))


def test_a_slope_is_not_taken_for_level() -> None:
    """The only surface seen is tilted by 15 deg against the up directions of the images."""
    T = [pose(0.0, 0.1 * i, 0, z=0.5, tilt_deg=25) for i in range(3)]
    views = [floor_view(t) for t in T]
    lean = np.array([math.sin(math.radians(15)), 0.0, math.cos(math.radians(15))])
    up = at.level(views, [t[:3, :3].T @ lean for t in T])
    assert np.allclose(up, lean, atol=1e-6)


@pytest.mark.parametrize("down", [4, 12])
def test_images_that_look_straight_down_do_not_turn_the_map(down: int) -> None:
    """map.md §1, Up: of these images, which see nothing but a table
    top, the up direction is that of the image's top edge, 85 deg off, and it is the same for all
    of them; of the three others it is 20 deg off. In whatever order they come."""
    tilts = [85.0] * down + [60.0] * 3
    T = [pose(0.0, 0.03 * i, 0.02 * (i % 3), z=0.4, tilt_deg=t) for i, t in enumerate(tilts)]
    ups = [np.array([0.0, -1.0, 0.0]) if t == 85.0 else
           cv2.Rodrigues(np.radians([0.0, 0.0, 20.0]))[0] @ x[2, :3]
           for x, t in zip(T, tilts, strict=True)]
    for order in (range(len(T)), range(len(T))[::-1]):
        for frame in (np.eye(4), T[0], T[-1]):  # an answer's frame is that of its first image
            views = [floor_view(T[i]) for i in order]
            for v in views:
                inv = np.linalg.inv(frame)
                v.T[:3, 3] = inv[:3, :3] @ v.T[:3, 3]
                v.T[:3, :3] = inv[:3, :3] @ v.T[:3, :3]
            up = at.level(views, [ups[i] for i in order])
            assert up @ frame[:3, :3].T @ [0, 0, 1] > math.cos(math.radians(1.0))


def test_a_wall_is_not_level_though_it_fills_the_images() -> None:
    """Seven of eight images show most of a wall, and one image takes the wall for level: the others do not bear it out."""
    T = [pose(5.0 * i, 0, 0, z=0.5, tilt_deg=10) for i in range(8)]
    views = []
    for i, t in enumerate(T):
        v, wall = floor_view(t), i < 7
        if wall:  # at x 1, above the floor of the last image alone
            rows, cols = np.mgrid[0:48, 0:64] + 0.5
            ray = np.stack([(cols - 32) / 60.0, (rows - 24) / 60.0, np.ones_like(rows)], -1) \
                @ t[:3, :3].T
            v.depth = np.minimum(v.depth, 1.0 / ray[..., 0] / UNIT).astype(np.float32)
        views.append(v)
    ups = [t[2, :3] for t in T]
    ups[0] = T[0][:3, :3].T @ [-1.0, 0.0, 0.0]
    assert at.level(views, ups) @ [0, 0, 1] > 0.999


def test_an_old_image_without_depth_ties_nothing() -> None:
    views = [view(T) for T in POSES[:4]]
    old = olds(3)
    old[0].depth = np.zeros_like(old[0].depth)
    [fit] = at.fits(views, old, at.ties(views))
    assert fit.old == [1, 2] and fit.new == {3}


def test_the_first_camera_heads_along_x() -> None:
    T = at.first_pose(pose(70, 0, 0, tilt_deg=20)[2, :3])
    assert np.allclose(T, pose(0, 0, 0, z=0.0, tilt_deg=20), atol=1e-9)
    assert np.allclose(at.first_pose(1.001 * T[2, :3]), T, atol=1e-9)  # a model's is about 1 long
    down = at.first_pose(np.array([0.0, 0.0, -1.0]))  # straight down: the top edge
    assert np.allclose(down[:3, :3] @ [0, -1, 0], [1, 0, 0]) and np.isclose(np.linalg.det(down), 1)
    assert not T[:3, 3].any() and not down[:3, 3].any()  # map.md §1: z = 0 at its centre
