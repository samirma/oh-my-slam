"""The floor named as an object (``segmentation.api.on_the_floor``): a robot's camera above a floor,
and what a detection shows there."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import ndimage

from oh_my_slam.core.constants import FLOOR_BAND_MIN_M, floor_band_m
from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.segmentation.api import lift_on_grid, on_the_floor
from oh_my_slam.segmentation.detect import Detection
from tests.synth.table import Bx, Item, TableScene, container, look_at

K = Intrinsics(300.0, 300.0, 160.0, 120.0, 320, 240)
FLOOR_Z = -0.7
POSE = Pose.from_matrix(look_at((0.0, 0.0, FLOOR_Z + 0.5), (0.6, 0.0, FLOOR_Z)))
V, U = np.mgrid[0:240, 0:320]
BOX = (V > 90) & (V < 150) & (U > 120) & (U < 200)
RIM = BOX & ~((V > 96) & (V < 144) & (U > 126) & (U < 194))


def test_the_floor_band() -> None:
    assert floor_band_m(0.0) == FLOOR_BAND_MIN_M and floor_band_m(0.03) == pytest.approx(0.09)


def seen(rise: Any, noise: Any = 0.0, slope: float = 0.0, seed: int = 0) -> np.ndarray:
    """The depth of a floor with what stands ``rise`` (m, by pixel) above it, off by ``noise`` (a
    share of the depth) and sloping by ``slope`` along x."""
    ray = np.stack([(U - K.cx) / K.fx, (V - K.cy) / K.fy, np.ones_like(U)], -1) @ POSE.R.T
    away = (rise - 0.5) / (ray[..., 2] - slope * ray[..., 0])
    d = np.where((away > 0) & (away < 4.0), away, 0.0)
    return np.asarray(d * (1.0 + noise * np.random.default_rng(seed).normal(size=d.shape)), np.float32)


def floor(depth: np.ndarray, mask: np.ndarray = BOX, label: str = "mug", at: float = FLOOR_Z,
          valid: np.ndarray | None = None) -> bool:
    ok = depth > 0 if valid is None else valid
    det = Detection(label, 0.8, "yoloe", mask, (120, 90, 200, 150))
    [inst] = lift_on_grid([det], depth, K, POSE, ok)
    return on_the_floor(inst, depth, K, ok, POSE, at, FLOOR_BAND_MIN_M)


@pytest.mark.parametrize("label", ["bed", "dog", "mug", "rug"])
def test_the_depth_tells_a_body_from_the_floor_and_the_label_does_not(label: str) -> None:
    assert floor(seen(0.0), label=label)
    assert not floor(seen(0.03 * BOX), label=label)


def test_what_is_as_flat_as_the_floor_cannot_be_told_from_it() -> None:
    assert floor(seen(0.006 * BOX)) and not floor(seen(0.012 * BOX))


def test_a_thing_on_another_level_is_not_the_floor() -> None:
    assert not floor(seen(0.0), at=FLOOR_Z - 0.1)
    # a part of its mask on a lower level: the floor up to a quarter of the mask, no further
    assert floor(seen(-0.07 * (BOX & (U < 134))))
    assert not floor(seen(-0.07 * (BOX & (U < 150))))


def test_a_tray_whose_bottom_is_at_the_floor_s_level_is_a_body() -> None:
    """Of its points, lifting keeps only the bottom's: the rim is depth edges."""
    assert not floor(seen(0.05 * RIM))


def block(side: int) -> np.ndarray:
    return BOX & (abs(2 * V - 200 - side) < side) & (abs(2 * U - 260 - side) < side)


def test_bare_floor_with_a_small_thing_on_it_is_the_floor() -> None:
    assert floor(seen(0.05 * block(15)))  # 6 % of the mask
    assert not floor(seen(0.05 * block(20)))  # 10 %
    # of what the depth shows: the lower half of the mask has none
    half = seen(0.05 * block(15))
    assert not floor(half, valid=(half > 0) & ~(BOX & (V >= 120)))


def test_single_pixels_do_not_rise() -> None:
    assert floor(seen(0.05 * (BOX & (V % 3 == 0) & (U % 3 == 0))))


def test_a_body_that_fills_most_of_the_view_is_no_floor() -> None:
    wide = (V > 30) & (U > 20) & (U < 300)
    assert not floor(seen(0.03 * wide), mask=wide)


def test_a_floor_that_slopes_in_the_depth_is_the_floor() -> None:
    assert floor(seen(0.0, slope=0.05)) and floor(seen(0.0, slope=-0.05))  # 3 cm at the mask
    assert not floor(seen(0.03 * BOX, slope=-0.05))


def test_a_rise_counts_against_the_noise_of_the_depth_around_it() -> None:
    low = 0.01 * BOX
    assert not floor(seen(low))
    assert floor(seen(low, noise=0.02))
    assert not floor(seen(0.014 * BOX, noise=0.02))
    # noise far from it, though of most of the floor, says nothing of it
    far = (V < 55) | (V > 185) | (U < 85) | (U > 235)
    assert not floor(seen(low, noise=0.02 * far))


@pytest.mark.parametrize("seed", [0, 1, 3, 4])
def test_a_floor_that_waves_in_the_depth_is_the_floor(seed: int) -> None:
    """Smooth waves of 12 mm, which no mean over 3 pixels evens out."""
    waves = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=U.shape), 6.0)
    assert floor(seen(0.012 * waves / waves.std()))


@pytest.mark.parametrize("seed", range(10))
def test_a_low_body_on_open_floor_rises_from_noisy_depth(seed: int) -> None:
    assert not floor(seen(0.01 * BOX, noise=0.015, seed=seed))


def test_the_same_depth_gets_the_same_answer() -> None:
    borderline = seen(0.0125 * BOX, noise=0.02)
    assert len({floor(borderline) for _ in range(8)}) == 1


def test_what_stands_beside_the_bare_floor_does_not_raise_it() -> None:
    tall = seen(0.3 * ((V >= 70) & (V < 100) & (U >= 100) & (U < 220)))
    for wide in (8, 12, 20):  # px of the floor in front of it
        assert floor(tall, mask=(V >= 100) & (100 + wide > V) & (U >= 100) & (U < 220))


def test_ignored_pixels_beside_a_body_do_not_lower_it() -> None:
    ruler = (V >= 100) & (V < 103) & (U >= 120) & (U < 200)
    depth, ignored = seen(0.01 * ruler), (V >= 102) & (V < 110)
    assert not floor(depth, mask=ruler)
    assert not floor(depth, mask=ruler & ~ignored, valid=(depth > 0) & ~ignored)


@pytest.mark.parametrize("edge", [100, 140])
def test_a_step_beside_it_does_not_tilt_the_floor(edge: int) -> None:
    mask, step = (V > 90) & (V < 150) & (U > 150) & (U < 230), 0.05 * (edge > U)
    assert floor(seen(step), mask=mask)
    assert not floor(seen(step + 0.03 * mask), mask=mask)


def test_a_body_whose_edge_is_smeared_over_the_floor_beside_it_rises() -> None:
    smeared = (V > 85) & (V < 155) & (U > 115) & (U < 205)
    assert not floor(seen(0.006 * (smeared | BOX) + 0.006 * BOX))


def test_a_mask_with_no_floor_around_it_is_the_floor() -> None:
    assert floor(seen(0.03 * BOX), valid=BOX)


@pytest.mark.parametrize("u", [110, 170, 190])
def test_a_few_pixels_of_floor_around_bare_floor_do_not_make_it_rise(u: int) -> None:
    """The plane through 9 pixels slopes as the noise has it."""
    few = (V >= 70) & (V < 73) & (abs(U - u - 1) < 2)
    assert floor(seen(0.0, noise=0.002), valid=BOX | few)


def test_a_single_row_of_floor_beside_a_mask_makes_no_plane() -> None:
    assert floor(seen(0.03 * BOX), valid=BOX | (V == 70))


@pytest.mark.parametrize(("bare", "found"), [(37, True), (42, False)])
def test_the_floor_around_a_mask_is_within_40_px_of_it(bare: int, found: bool) -> None:
    """A body with pixels of no use up to ``bare`` px around it."""
    around = np.maximum(abs(V - 120), abs(U - 160) - 10) < 30 + bare
    assert floor(seen(0.03 * BOX), valid=BOX | ~around) != found


WALL = 0.003  # of a container standing on the floor
NEAR = ((-0.25, 0.0, 0.3), (-0.3, 0.0, 0.45))  # cameras that look down at what stands there


def solid(x: float, side: float, height: float, z: float = 0.0) -> Bx:
    return (x - side / 2, -side / 2, z), (x + side / 2, side / 2, z + height)


def scene(parts: dict[str, list[Bx]], eye: tuple[float, float, float], noise: float = 0.0
          ) -> tuple[Pose, np.ndarray, np.ndarray]:
    """A camera at ``eye`` above the floor (z = 0) on which ``parts`` stand, its depth off by
    ``noise``, and the index of the part that each pixel sees (-1: none)."""
    T = look_at(eye, (0.0, 0.0, 0.0))
    _, depth, part = TableScene([Item(name, boxes) for name, boxes in parts.items()]).render(T, K)
    off = 1.0 + noise * np.random.default_rng(0).normal(size=depth.shape)
    return Pose.from_matrix(T), (depth * off).astype(np.float32), part


def named_floor(view: tuple[Pose, np.ndarray, np.ndarray], mask: np.ndarray) -> bool:
    pose, depth, _ = view
    [inst] = lift_on_grid([Detection("mug", 0.8, "yoloe", mask, (0, 0, 1, 1))], depth, K, pose,
                          depth > 0)
    return on_the_floor(inst, depth, K, depth > 0, pose, 0.0, FLOOR_BAND_MIN_M)


@pytest.mark.parametrize("noise", [0.0, 0.005, 0.01])
@pytest.mark.parametrize("eye", NEAR)
@pytest.mark.parametrize("x", [0.0, -0.03])  # in the middle; near the wall on the camera's side
def test_a_thing_3_cm_high_in_a_box_is_no_floor(x: float, eye: tuple[float, float, float],
                                                noise: float) -> None:
    """The box's walls are within the band too, and most of what is around the thing."""
    view = scene({"thing": [solid(x, 0.04, 0.03, WALL)],
                  "box": container(-0.07, -0.07, 0.0, 0.14, 0.06, WALL)}, eye, noise)
    assert not named_floor(view, view[2] == 0)


@pytest.mark.parametrize("height", [0.01, 0.015])
def test_a_lower_thing_in_a_narrow_box_is_no_floor(height: float) -> None:
    view = scene({"thing": [solid(0.0, 0.04, height, WALL)],
                  "box": container(-0.06, -0.06, 0.0, 0.12, 0.06, WALL)}, NEAR[0], 0.005)
    assert not named_floor(view, view[2] == 0)


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_an_empty_box_is_no_floor_but_its_bottom_and_the_floor_beside_it_are(noise: float) -> None:
    view = scene({"box": container(-0.07, -0.07, 0.0, 0.14, 0.06, WALL)}, NEAR[1], noise)
    assert not named_floor(view, view[2] == 0)
    for u in (160, 240):
        assert named_floor(view, (abs(V - 120) < 12) & (abs(U - u) < 12))


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_a_thing_1_cm_high_between_two_others_is_no_floor(noise: float) -> None:
    """The others' level tops are within the band, and nearly half of what is around the thing."""
    beside: list[Bx] = [((-0.15, 0.05, 0.0), (0.15, 0.23, 0.04)),
                        ((-0.15, -0.3, 0.0), (0.15, -0.05, 0.04))]
    view = scene({"thing": [solid(0.0, 0.06, 0.01)], "others": beside}, NEAR[1], noise)
    assert not named_floor(view, view[2] == 0)


@pytest.mark.parametrize("height", [0.02, 0.03])
def test_a_thing_in_a_tall_narrow_box_is_no_floor(height: float) -> None:
    """More of the walls than of the bottom lies within 8 mm of one plane, but not within 4 mm."""
    view = scene({"thing": [solid(0.0, 0.04, height, WALL)],
                  "box": container(-0.055, -0.055, 0.0, 0.11, 0.1, WALL)}, NEAR[1])
    assert not named_floor(view, view[2] == 0)


def test_a_thing_between_two_tall_ones_is_no_floor() -> None:
    """The others' level tops, above the band, are most of what is around the thing."""
    beside: list[Bx] = [((-0.15, 0.035, 0.0), (0.15, 0.3, 0.12)),
                        ((-0.15, -0.3, 0.0), (0.15, -0.035, 0.12))]
    view = scene({"thing": [solid(0.0, 0.05, 0.03)], "others": beside}, NEAR[1])
    assert not named_floor(view, view[2] == 0)


def at_a_slope(tilt: float, out: float, noise: float = 0.0, seed: int = 0) -> bool:
    """Whether a mask is the floor that stands out by ``out`` (m) towards a level camera from a
    plane 1 m before it, ``tilt`` degrees off level (90: a wall)."""
    level = Pose.from_matrix(look_at((0.0, 0.0, FLOOR_Z), (1.0, 0.0, FLOOR_Z)))
    mask = (abs(V - 120) < 8) & BOX
    up = np.radians(tilt)
    d = np.sin(up) / (np.sin(up) + np.cos(up) * (V - 120) / K.fy) - out * mask
    depth = (d * (1.0 + noise * np.random.default_rng(seed).normal(size=d.shape))).astype(
        np.float32)
    [inst] = lift_on_grid([Detection("mug", 0.8, "yoloe", mask, (120, 90, 200, 150))], depth, K,
                          level, depth > 0)
    return on_the_floor(inst, depth, K, depth > 0, level, FLOOR_Z, FLOOR_BAND_MIN_M)


def test_a_plane_steeper_than_45_degrees_is_no_floor_to_rise_from() -> None:
    assert not at_a_slope(43.0, 0.02) and at_a_slope(48.0, 0.02)


@pytest.mark.parametrize("seed", range(5))
def test_noise_does_not_make_a_steep_plane_a_floor(seed: int) -> None:
    assert at_a_slope(46.0, 0.02, 0.005, seed)


@pytest.mark.parametrize("tilt", [85.0, 90.0, 95.0])
def test_a_bare_strip_of_a_wall_is_no_body_either(tilt: float) -> None:
    assert at_a_slope(tilt, 0.0, noise=0.005)


@pytest.mark.parametrize("tilt", [87.0, 93.0])
def test_the_foot_of_a_wall_is_no_floor_to_rise_from(tilt: float) -> None:
    """A camera that looks level at a wall: all that is within the band is a strip of the wall."""
    assert at_a_slope(tilt, 0.1)
