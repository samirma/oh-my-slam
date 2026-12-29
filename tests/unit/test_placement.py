"""``mapping.placement``: what is taken of a multi-view answer, on answers made of known poses."""

from __future__ import annotations

import math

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


def test_choose_takes_each_images_best_in_turn_then_the_last_placed() -> None:
    votes = [{"a": 90, "b": 80}, {"a": 50, "c": 20}]
    placed = ["a", "b", "c", "d", "e"]
    assert set(at.choose(votes, placed, 2)) == {"a", "b"}
    assert set(at.choose(votes, placed, 4)) == {"a", "b", "c", "e"}
    assert at.choose([{}], [], 4) == []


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
    assert fit.old == [0, 1, 2, 3] and fit.new == {4, 5} and not fit.contradicted
    assert fit.onto.size == pytest.approx(UNIT, abs=1e-6)
    for i in (4, 5):
        assert np.allclose(fit.onto.pose(views[i].T), POSES[i], atol=1e-6)
    assert fit.sigma_pos_m == pytest.approx(at.SIGMA_SHIFT * 2.0) and fit.spread_m < 1e-6
    assert fit.sigma_rot_deg == pytest.approx(at.SIGMA_DEG)


def test_the_sigmas_are_at_least_those_of_the_old_images_and_grow_as_they_disagree() -> None:
    views = [view(T) for T in POSES[:6]]
    old = olds(4)
    for o in old:
        o.sigma_pos_m, o.sigma_rot_deg = 0.4, 5.0
    [fit] = at.fits(views, old, at.ties(views))
    assert (fit.sigma_pos_m, fit.sigma_rot_deg) == (0.4, 5.0)
    apart = {i: POSES[i] + np.array([[0, 0, 0, d]] + [[0] * 4] * 3)
             for i, d in enumerate((0.05, -0.05, 0.05, -0.05))}
    [fit] = at.fits(views, olds(4, apart), at.ties(views))
    assert fit.spread_m == pytest.approx(0.05, abs=1e-3)
    assert fit.sigma_pos_m == pytest.approx(math.hypot(at.SIGMA_SHIFT * 2.0, 0.05), abs=1e-3)


def test_an_old_image_that_disagrees_places_nothing_and_is_a_contradiction() -> None:
    views = [view(T) for T in POSES[:6]]
    off = POSES[3] @ np.linalg.inv(pose(0, 0, 0)) @ pose(30, 0, 0)
    fits = at.fits(views, olds(4, {3: off}), at.ties(views))
    assert [f.old for f in fits] == [[0, 1, 2]] and fits[0].contradicted == {4, 5}


@pytest.mark.parametrize(("moved_m", "contested"), [(0.1, False), (0.6, True)])
def test_an_old_image_that_lies_elsewhere_contests_the_place(moved_m: float, contested: bool
                                                             ) -> None:
    views = [view(T) for T in POSES[:6]]
    off = POSES[3].copy()
    off[1, 3] += moved_m
    turned = at.fits(views, olds(4, {3: off @ pose(30, 0, 0)}), at.ties(views))[0]
    assert turned.contradicted and not turned.contested_m  # it is no witness of the place
    fits = at.fits(views, olds(4, {3: off}), at.ties(views))
    assert not fits[0].contradicted and bool(fits[0].contested_m) is contested
    tied = at.ties(views)
    tied[3] = tied[:, 3] = False  # it holds together with none
    assert not at.fits(views, olds(4, {3: off}), tied)[0].contested_m


def test_an_old_image_far_from_the_others_may_lie_farther_off() -> None:
    far = POSES[3].copy()
    far[1, 3] += 20.0
    views = [view(T) for T in [*POSES[:3], far]]
    tied = np.ones((4, 4), bool) & ~np.eye(4, dtype=bool)
    for moved_m, contested in ((0.9, False), (3.0, True)):
        off = far.copy()
        off[1, 3] += moved_m
        old = olds(4, {3: off})
        old[3].depth = old[3].depth * 1.3  # its size disagrees in any case
        fit = at.fits(views, old, tied)[0]
        assert fit.old == [0, 1, 2] and bool(fit.contested_m) is contested, moved_m


def test_one_agreeing_old_image_is_not_enough_unless_the_map_has_one() -> None:
    views = [view(T) for T in POSES[:4]]
    far = POSES[1].copy()
    far[0, 3] += 3.0
    assert at.fits(views, olds(2, {1: far}), at.ties(views)) == []
    alone = [view(T) for T in POSES[:2]]
    assert len(at.fits(alone, olds(1), at.ties(alone))) == 1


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


def test_heights_give_the_level_and_the_metres() -> None:
    T = [pose(20.0 * i, 0.2 * i, 0, z=0.5, tilt_deg=25) for i in range(4)]
    views = [floor_view(t) for t in T]
    ups = [t[2, :3] for t in T]
    got = at.level(views, ups, [0.5] * 4, UNIT)
    assert got.size == pytest.approx(UNIT, rel=0.01) and got.shown == (0, 1, 2, 3)
    assert got.floor == pytest.approx(0.0, abs=0.02) and got.up @ [0, 0, 1] > 0.9999
    # one wrong height does not count
    got = at.level(views, ups, [0.5] * 3 + [0.7], UNIT)
    assert got.size == pytest.approx(UNIT, rel=0.01) and 3 not in got.shown
    # no height, and a floor that is all ignored
    assert at.level(views, ups, [None] * 4, UNIT).size is None
    for v in views:
        v.depth[:] = 0.0
    assert at.level(views, ups, [0.5] * 4, UNIT).size is None


def test_heights_that_no_floor_fits_give_no_metres() -> None:
    """map.md §1: the metres are then the images' own."""
    T = [pose(20.0 * i, 0.2 * i, 0, z=0.5, tilt_deg=25) for i in range(2)]
    views, ups = [floor_view(t) for t in T], [t[2, :3] for t in T]
    assert at.level(views, ups, [0.5, 5.0], UNIT).size is None  # they contradict each other
    # the one camera with a height shows no floor
    wall = view(pose(0, 0, 0, z=0.5))
    assert at.level([wall, views[1]], [T[1][2, :3] * 0 + [0, -1, 0], ups[1]], [0.5, None],
                    UNIT).size is None


@pytest.mark.parametrize("sent", [0.65, 1.0])
def test_a_wrong_height_does_not_count_though_its_image_shows_the_floor(sent: float) -> None:
    """map.md §1 "Scale": all the heights say which one is wrong, those of images that show no
    floor too."""
    level, down = pose(0, 0, 0, z=0.5), pose(0, 0, 0, z=0.5, tilt_deg=25)
    walls, floor = [view(level)] * 3, floor_view(down)
    ups = [level[2, :3]] * 3 + [down[2, :3]] * 2
    got = at.level([*walls, floor, floor], ups, [0.5] * 4 + [sent], UNIT)
    assert got.size == pytest.approx(UNIT, rel=0.01) and got.shown == (3,)
    # nor does it alone give the metres
    assert at.level([*walls, floor], ups[:4], [0.5] * 3 + [sent], UNIT).size is None


def test_the_level_surfaces_refine_the_up_direction() -> None:
    T = [pose(20.0 * i, 0.2 * i, 0, z=0.5, tilt_deg=25) for i in range(4)]
    lean = np.array([math.sin(math.radians(4)), 0.0, math.cos(math.radians(4))])
    got = at.level([floor_view(t) for t in T], [t[:3, :3].T @ lean for t in T], [None] * 4, UNIT)
    assert got.up @ [0, 0, 1] > math.cos(math.radians(0.2))


def test_a_slope_is_not_taken_for_level() -> None:
    """The only surface seen is tilted by 15 deg against the up directions of the images."""
    T = [pose(0.0, 0.1 * i, 0, z=0.5, tilt_deg=25) for i in range(3)]
    views = [floor_view(t) for t in T]
    lean = np.array([math.sin(math.radians(15)), 0.0, math.cos(math.radians(15))])
    got = at.level(views, [t[:3, :3].T @ lean for t in T], [None] * 3, UNIT)
    assert np.allclose(got.up, lean, atol=1e-6)


def test_a_floor_lies_below_every_camera() -> None:
    """A table top is most of what the high camera shows, and its height fits it as well as the
    floor: only the other camera, which stands lower than the top, tells the two apart."""
    high = pose(0, 0, 0, z=1.5, tilt_deg=25)
    top = floor_view(pose(0, 0, 0, z=0.5, tilt_deg=25))  # the top 0.5 m below: z 1.0
    top.T = view(high).T
    low = pose(0, 0.3, 0, z=0.5, tilt_deg=25)
    got = at.level([top, top, top, floor_view(high), floor_view(low)],
                   [high[2, :3]] * 4 + [low[2, :3]], [1.5, 1.5, 1.5, 1.5, None],
                   UNIT)
    assert got.floor == pytest.approx(0.0, abs=0.02) and got.size == pytest.approx(UNIT, rel=0.02)


@pytest.mark.parametrize(("own", "floor"), [(UNIT, 0.0), (3 * UNIT, 1.0)])
def test_the_monocular_metres_tell_two_levels_apart_under_one_height(own: float, floor: float
                                                                     ) -> None:
    """api.md §3: the floor is what the robot stands on, the room's floor or a table top on it.
    Cameras 1.5 m above the one and 0.5 m above the other, all of one height, fit both."""
    high = pose(0, 0, 0, z=1.5, tilt_deg=25)
    top = floor_view(pose(0, 0, 0, z=0.5, tilt_deg=25))
    top.T = view(high).T
    got = at.level([top, top, floor_view(high)], [high[2, :3]] * 3, [1.5] * 3, own)
    assert got.floor == pytest.approx(floor / UNIT, abs=0.04)
    assert got.size == pytest.approx(own, rel=0.02)


def test_an_old_image_without_depth_ties_nothing() -> None:
    views = [view(T) for T in POSES[:4]]
    old = olds(3)
    old[0].depth = np.zeros_like(old[0].depth)
    [fit] = at.fits(views, old, at.ties(views))
    assert fit.old == [1, 2] and fit.new == {3}


def test_the_first_camera_heads_along_x() -> None:
    T = at.first_pose(pose(70, 0, 0, tilt_deg=20)[2, :3], 0.4)
    assert np.allclose(T, pose(0, 0, 0, z=0.4, tilt_deg=20), atol=1e-9)
    down = at.first_pose(np.array([0.0, 0.0, -1.0]), 0.0)  # straight down: the top edge
    assert np.allclose(down[:3, :3] @ [0, -1, 0], [1, 0, 0]) and np.isclose(np.linalg.det(down), 1)
    assert math.isclose(down[2, 3], 0.0)
