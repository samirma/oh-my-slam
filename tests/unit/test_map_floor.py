"""The floor among horizontal planes (``mapping.floor``; map.md §6 "Floor"): the surface a map's
cameras stand on, its spread and how it holds across updates, and the floor one image shows."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import analysis
from oh_my_slam.mapping import floor as fl
from oh_my_slam.mapping.fused_map import Cloud, FusedMap, Keyframe
from oh_my_slam.reconstruction.pointcloud import pixel_points
from tests.synth.room import Room, look, render

K = Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240)

Points = np.ndarray
CAMERAS = [(0.0, 0.0, 0.0), (1.0, 0.5, 0.05), (2.0, -0.5, -0.05)]  # the lowest at z -0.05


def _plane(z: float, x: tuple[float, float], y: tuple[float, float], n: int, seed: int = 0,
           noise: float = 0.004, tilt_deg: float = 0.0) -> Points:
    """Points of a plane at ``z``, tilted along x about its own middle."""
    rng = np.random.default_rng(seed)
    p = np.column_stack([rng.uniform(*x, n), rng.uniform(*y, n), rng.normal(z, noise, n)])
    p[:, 2] += np.tan(np.radians(tilt_deg)) * (p[:, 0] - np.mean(x))
    return p


def _walls(x: tuple[float, float], y: tuple[float, float], z: tuple[float, float], n: int,
           seed: int = 0, noise: float = 0.02) -> Points:
    """Points of the four walls of the box ``x``, ``y`` between the heights ``z``."""
    rng = np.random.default_rng(seed)
    side = rng.integers(0, 4, n)
    along, off = rng.uniform(0.0, 1.0, n), rng.normal(0.0, noise, n)
    px = np.where(side < 2, x[0] + along * (x[1] - x[0]), np.asarray(x)[side % 2] + off)
    py = np.where(side < 2, np.asarray(y)[side % 2] + off, y[0] + along * (y[1] - y[0]))
    return np.column_stack([px, py, rng.uniform(*z, n)])


SQUARE = _plane(-1.1, (-3.0, 4.0), (-3.0, 3.0), 20_000, 1)
RIVER = _plane(-10.9, (8.0, 40.0), (-20.0, 20.0), 60_000, 2, 0.05)
FACADE = np.random.default_rng(3).uniform((-3.0, 3.0, -1.1), (4.0, 3.02, 6.0), (20_000, 3))
TABLE = _plane(-0.45, (0.3, 1.7), (0.6, 1.4), 20_000, 4)
ROOM = _plane(-1.2, (-2.0, 3.0), (-2.0, 3.0), 8_000, 5)


def _map(root: Path, floor_was: float | None = None) -> FusedMap:
    m = FusedMap(root)
    for i, at in enumerate(CAMERAS):
        T = np.eye(4)
        T[:3, 3] = at
        m.keyframes.append(Keyframe(f"k{i:06d}", f"f{i}", "cam", K, T, 0.05, 1.0, K, 0.0))
    m.floor_was = floor_was
    return m


def _floors(root: Path, *updates: Points) -> list[float]:
    """The floor after each update of a map whose updates add these points in turn."""
    m, floors = _map(root), []
    for i, p in enumerate(updates):
        m.cloud.add(p, np.zeros((len(p), 3)))
        z, _ = m.floor()
        assert z is not None
        floors.append(z)
        m.save()
        m = FusedMap.load(root)
        assert m.floor_was == z and len(m.keyframes) == len(CAMERAS), i
    return floors


def test_a_river_below_a_square_is_not_the_floor(tmp_path: Path) -> None:
    """Seen in the first update or in a later one, and when only the river was seen first: from
    the update that shows the square, the square is the floor."""
    land = np.vstack([SQUARE, FACADE])
    assert _floors(tmp_path / "first", np.vstack([land, RIVER])) == [
        pytest.approx(-1.1, abs=0.01)]
    assert _floors(tmp_path / "later", land, RIVER) == [pytest.approx(-1.1, abs=0.01)] * 2
    assert _floors(tmp_path / "before", RIVER, land) == [
        pytest.approx(-10.9, abs=0.05), pytest.approx(-1.1, abs=0.01)]


def test_a_far_surface_never_hides_a_nearer_one_by_its_points(tmp_path: Path) -> None:
    """The square holds under 2 % of all the points once many images show the river, so it is no
    candidate among them all; it is among those above the river."""
    many = np.vstack([_plane(-10.9, (8.0, 60.0), (-60.0, 60.0), 300_000, s, 0.05)
                      for s in range(5)])
    assert len(SQUARE) < fl.FLOOR_MIN_SHARE * (len(SQUARE) + len(many))
    m = _map(tmp_path / "all")
    m.cloud.add(np.vstack([SQUARE, many]), np.zeros((len(SQUARE) + len(many), 3)))
    pts = m.cloud.points()
    assert [round(p[1]) for p in fl.large_planes(pts + [0.0, 0.0, 0.05], fl.MAP_FLOOR_SHARE)] \
        == [11]
    assert m._floor_estimate()[0] == pytest.approx(-1.1, abs=0.01)
    assert _floors(tmp_path / "later", SQUARE, many) == [pytest.approx(-1.1, abs=0.01)] * 2


def test_the_room_floor_under_a_table_is_the_floor(tmp_path: Path) -> None:
    """Cameras that look at a table have it nearest and best seen: the room floor below it is
    the floor when it is seen, at once or later, and the table while nothing else is."""
    assert _floors(tmp_path / "both", np.vstack([TABLE, ROOM])) == [
        pytest.approx(-1.2, abs=0.01)]
    assert _floors(tmp_path / "later", TABLE, ROOM) == [
        pytest.approx(-0.45, abs=0.01), pytest.approx(-1.2, abs=0.01)]


def test_a_table_and_a_room_floor_above_a_street(tmp_path: Path) -> None:
    """A table in a room whose window shows the street: the room floor, neither of the two
    others."""
    street = _plane(-4.4, (6.0, 30.0), (-10.0, 10.0), 60_000, 6, 0.02)
    assert _floors(tmp_path / "m", np.vstack([TABLE, ROOM, street])) == [
        pytest.approx(-1.2, abs=0.01)]


@pytest.mark.parametrize("wrong", [-10.9, -0.45, 0.4])
def test_a_wrong_floor_is_corrected(tmp_path: Path, wrong: float) -> None:
    """The floor an earlier update left, too low or too high, does not hold: the next
    update takes the surface under the cameras (map.md §6, Floor)."""
    m = _map(tmp_path, floor_was=wrong)
    p = np.vstack([TABLE, ROOM, RIVER])
    m.cloud.add(p, np.zeros((len(p), 3)))
    assert m.floor()[0] == pytest.approx(-1.2, abs=0.01)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("x, tilt", [((8.0, 40.0), 4.0), ((8.0, 40.0), 5.0),
                                     ((20.0, 90.0), 2.0), ((20.0, 90.0), 3.0)])
def test_a_tilted_far_plane_ends_the_search(tmp_path: Path, x: tuple[float, float],
                                            tilt: float) -> None:
    """A far plane off to one side that tilts: its distance to the cameras exceeds the depth of
    its points by more than the furniture step. The search goes by level, so each pass takes
    points away and it ends; the square hidden by such a river is found."""
    river = _plane(-10.9, x, (-20.0, 20.0), 200_000, 2, 0.05, tilt)
    q = river + [0.0, 0.0, 0.05]
    (_, distance, *_), = fl.large_planes(q, fl.MAP_FLOOR_SHARE)
    assert distance > float(np.percentile(-q[:, 2], 50)) + 1.0
    alone = fl.standing_floor(q)
    assert alone is not None and alone > 9.0
    square = _plane(-1.1, (-3.0, 4.0), (-3.0, 3.0), 3_500, 1)
    assert _floors(tmp_path / "m", np.vstack([square, river])) == [
        pytest.approx(-1.1, abs=0.01)]


@pytest.mark.parametrize("height", [1.4, 2.3, 3.0])
@pytest.mark.parametrize("size, top, noise, floor_points", [
    ((6.0, 5.0), 0.5, 0.004, 60_000), ((6.0, 5.0), 1.0, 0.004, 60_000),
    ((3.0, 2.5), 0.5, 0.02, 30_000), ((9.0, 8.0), 2.0, 0.02, 15_000),
    ((5.0, 4.0), -0.2, 0.01, 60_000)])
def test_the_walls_of_a_room_are_no_floor(size: tuple[float, float], top: float, noise: float,
                                          floor_points: int, height: float) -> None:
    """A room whose floor lies more than the furniture step below the cameras (a scale read too
    long) and whose walls are seen to ``top`` m above them: a slice of the walls is level and
    large, but its neighbours are as dense. Alone or with a cupboard 0.9 m high."""
    x, y = (-0.4 * size[0], 0.6 * size[0]), (-0.5 * size[1], 0.5 * size[1])
    room = np.vstack([_plane(-height, x, y, floor_points, 1, noise),
                      _walls(x, y, (-height, top), 120_000, 2)])
    assert fl.standing_floor(room) == pytest.approx(height, abs=0.05)
    a, b, up = (0.5, 1.5), (0.4, 1.0), 0.9 - height
    cupboard = np.vstack([_plane(up, a, b, 8_000, 3, noise),
                          _walls(a, b, (-height, up), 8_000, 4, noise)])
    assert fl.standing_floor(np.vstack([room, cupboard])) == pytest.approx(height, abs=0.05)


def _voxelled(*parts: Points) -> Points:
    """The points as a map's cloud holds them (one mean a voxel)."""
    c, p = Cloud(), np.vstack(parts)
    c.add(p, np.zeros((len(p), 3)))
    return c.points()


@pytest.mark.parametrize("top", [0.0, 0.15, 0.3])
@pytest.mark.parametrize("height", [1.7, 2.0, 2.4, 3.0])
def test_a_voxel_layer_of_the_walls_is_no_floor(height: float, top: float) -> None:
    """An empty room whose walls are seen to just above the cameras, through the map's cloud:
    close under the camera a layer in proportion to its depth is thinner than a voxel, and one
    voxel layer of a wall is denser than the gaps beside it."""
    x, y = (-2.0, 3.0), (-2.0, 2.0)
    for phase in (0.0, 0.005, 0.013):
        h = height + phase
        q = _voxelled(_plane(-h, x, y, 160_000, 1),
                      _walls(x, y, (-h, top), int(144_000 * (h + top)), 2, 0.004))
        assert fl.standing_floor(q) == pytest.approx(h, abs=0.05)


@pytest.mark.parametrize("scale, top", [(1.4, 0.3), (1.5, 0.3), (1.5, 0.8)])
def test_a_dresser_and_a_table_hide_no_floor(scale: float, top: float) -> None:
    """A room seen from 1.45 m with a table 0.74 m, a worktop 0.9 m and a dresser 1.2 m high,
    its scale read too long: the dresser stands more than the furniture step above the floor,
    but the search looks only more than that step above the nearest plane found, the
    worktop."""
    def box(x: float, y: float, w: float, d: float, h: float, seed: int) -> list[Points]:
        area = 2500 * w * d
        return [_plane(h - 1.45, (x, x + w), (y, y + d), int(area), seed),
                _walls((x, x + w), (y, y + d), (-1.45, h - 1.45), int(5000 * (w + d) * h),
                       seed + 1, 0.004)]

    x, y = (-2.0, 3.0), (-2.0, 2.0)
    q = _voxelled(*(scale * p for p in (
        _plane(-1.45, x, y, 50_000, 1), _walls(x, y, (-1.45, top), int(45_000 * (1.45 + top)), 2),
        *box(-1.0, -1.0, 1.4, 0.8, 0.74, 3), *box(1.0, 1.0, 1.8, 0.6, 0.9, 5),
        *box(-2.0, 1.5, 1.2, 0.5, 1.2, 7))))
    assert fl.standing_floor(q) == pytest.approx(1.45 * scale, abs=0.05)


def test_a_square_above_a_quay_above_a_river() -> None:
    """A known limit (README "What it cannot decide"): the square holds 1.4 % of the points and
    is no large plane among them; the quay is the nearest one found, and the square lies within
    the furniture step above it, where the search does not look. The river, within that step
    below the quay, is the floor."""
    q = np.vstack([_plane(-1.1, (-3.0, 4.0), (-3.0, 3.0), 20_000, 1),
                   _plane(-2.5, (4.0, 14.0), (-10.0, 10.0), 500_000, 2),
                   _plane(-3.9, (14.0, 60.0), (-30.0, 30.0), 900_000, 3, 0.02)])
    assert fl.standing_floor(q) == pytest.approx(3.9, abs=0.02)


def test_the_previous_floor_holds_within_its_band(tmp_path: Path) -> None:
    """The estimate reads the content alone; the floor of a state also depends on the one
    before (map.md §6, Floor): kept within the band, else the estimate."""
    floors = []
    for prev in (None, -1.13, -10.9):
        m = _map(tmp_path / str(prev), prev)
        m.cloud.add(SQUARE, np.zeros((len(SQUARE), 3)))
        assert m._floor_estimate()[0] == pytest.approx(-1.1, abs=0.01)
        floors.append(m.floor()[0])
    assert floors == [pytest.approx(-1.1, abs=0.01), -1.13, floors[0]]


def test_the_furniture_step_bounds_what_lies_under_the_nearest_plane() -> None:
    """The step is measured from the nearest plane, not from plane to plane: a chain of small
    steps down (terraces) does not lead to the bottom one. No plane: no floor."""
    levels = [0.8, 1.9, 3.0]
    q = np.vstack([_plane(-h, (-2.0, 2.0), (-2.0, 2.0), 10_000, i, 0.002)
                   for i, h in enumerate(levels)])
    assert levels[1] - levels[0] < fl.FURNITURE_STEP_M < levels[2] - levels[0]
    assert fl.standing_floor(q) == pytest.approx(1.9, abs=0.01)
    assert fl.standing_floor(q[:10]) is None


# -- its level and spread ------------------------------------------------------------------------

AT = (-4.0, 0.35)  # where the camera of these maps stands


def _tilted_floor(n: int = 6000, tilt_deg: float = 1.8, z0: float = 0.0) -> np.ndarray:
    """Floor points seen around a camera at ``AT``: a plane through ``z0`` under the camera,
    tilted by ``tilt_deg`` about the map's y axis, falling toward the map's origin."""
    rng = np.random.default_rng(3)
    xy = np.asarray(AT) + rng.uniform(-1.5, 1.5, (n, 2))
    z = z0 - math.tan(math.radians(tilt_deg)) * (xy[:, 0] - AT[0]) + rng.normal(0, 0.003, n)
    return np.column_stack([xy, z])


def _level_floor(n: int, rng: np.random.Generator, half: float = 1.5) -> np.ndarray:
    """A level floor at z 0 around the camera at ``AT``, 3 mm noise."""
    xy = np.asarray(AT) + rng.uniform(-half, half, (n, 2))
    return np.column_stack([xy, rng.normal(0.0, 0.003, n)])


def _map_with(tmp_path: Path, cloud: np.ndarray) -> FusedMap:
    """A map without a camera height: one camera 0.37 m up at ``AT`` and its cloud."""
    m = FusedMap(tmp_path / "m")
    T = np.eye(4)
    T[:3, 3] = (*AT, 0.37)
    m.keyframes = [Keyframe("k000000", "a", "cam", K, T, 0.05, 1.0, K, 0.0)]
    m.cloud.add(cloud, np.zeros((len(cloud), 3)))
    return m


def test_a_plane_s_level_is_the_height_of_its_points() -> None:
    """``horizontal_plane``: the distance to the origin (a camera's height above its own floor)
    and the level (how far the plane's points lie below z 0, by which ``standing_floor`` compares
    planes), which differ as soon as the plane tilts and the origin is not among its points."""
    floor = _tilted_floor()
    q = floor - np.array([0.0, 0.0, 0.37])  # below a camera 0.37 m up, the origin 4 m away
    got = fl.horizontal_plane(q, 0.37)
    assert got is not None
    normal, dist, n, level, _ = got
    assert n > 1000 and math.degrees(math.acos(normal[2])) == pytest.approx(1.8, abs=0.3)
    assert level == pytest.approx(0.37, abs=0.04)  # where it was seen: within its own heights
    assert dist == pytest.approx(0.37 + 4.0 * math.tan(math.radians(1.8)), abs=0.02)  # at 0, 0
    # a camera's own points: the two agree (the camera is above its floor)
    own = floor - np.array([*AT, 0.37])
    d, _, lv, _ = fl.horizontal_plane(own, 0.37)[1:]  # type: ignore[index]
    assert d == pytest.approx(0.37, abs=0.005) and lv == pytest.approx(0.37, abs=0.04)


def test_the_floor_sigma_is_taken_under_the_robot(tmp_path: Path) -> None:
    """map.md §6, Floor: the floor's spread is that of the points under the robot at the
    floor's level (within ``FLOOR_SPREAD_M``); walls and counters within 0.12 m of z 0 but
    farther than ``FLOOR_NEAR_M`` from every camera do not widen it."""
    rng = np.random.default_rng(5)
    floor = _level_floor(6000, rng, fl.FLOOR_NEAR_M * 0.9)
    far = np.column_stack([AT[0] + rng.uniform(2.5, 3.0, 6000), AT[1] + rng.uniform(-1, 1, 6000),
                           rng.uniform(-0.12, 0.12, 6000)])
    assert (np.hypot(far[:, 0] - AT[0], far[:, 1] - AT[1]) > fl.FLOOR_NEAR_M).all()
    cloud = np.vstack([floor, far])
    m = _map_with(tmp_path, cloud)
    z, sigma = m._floor_estimate()
    assert z == pytest.approx(0.0, abs=0.01)
    assert sigma == pytest.approx(0.003, abs=0.001)  # the floor's noise only
    every = fl.floor_spread(m.cloud.points()[:, 2], z)
    assert every > 2.5 * sigma  # the far points would widen it


def test_a_map_without_points_has_no_floor(tmp_path: Path) -> None:
    """map.md §6 floor_z_m: no plane, no dense layer and no camera height: none."""
    m = _map_with(tmp_path, np.zeros((0, 3)))
    assert m._floor_estimate() == (None, FLOOR_SIGMA_DEFAULT_M)


def test_a_map_takes_no_sliver_below_its_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                               ) -> None:
    """map.md §2, §6: one minimum share (``FLOOR_MIN_SHARE`` of all the points) makes a plane
    large at map level too. A map whose cloud holds a 0.4 m patch 1 m below its
    floor (1.5 % of the points, but half the floor's sampled inliers) keeps the floor at z 0."""
    rng = np.random.default_rng(6)
    floor = _level_floor(200_000, rng)
    patch = np.column_stack([AT[0] + rng.uniform(-0.2, 0.2, 3000),
                             AT[1] + rng.uniform(-0.2, 0.2, 3000),
                             rng.normal(-1.0, 0.003, 3000)])
    cloud = np.vstack([floor, patch])
    assert len(patch) < fl.FLOOR_MIN_SHARE * len(cloud)
    m = _map_with(tmp_path, cloud)
    q = cloud - np.array([0.0, 0.0, 0.37])
    assert [round(p[1], 1) for p in fl.large_planes(q, fl.MAP_FLOOR_SHARE)] == [0.4]
    z, _ = m._floor_estimate()
    assert z == pytest.approx(0.0, abs=0.01)
    # it is the minimum share that leaves the patch out, not the share of the floor's sample
    monkeypatch.setattr(fl, "FLOOR_MIN_SHARE", 0.0)
    assert {round(p[1], 1) for p in fl.large_planes(q, fl.MAP_FLOOR_SHARE)} == {0.4, 1.4}


# -- the floor of one image ----------------------------------------------------------------------

K640 = Intrinsics(270.0, 270.0, 320.0, 240.0, 640, 480)  # the client's camera
LOW = Room(half=(20.0, 20.0), boxes=[((0.8, -0.3, 0.0), (0.95, -0.15, 0.53))])
TOP = Room(half=(20.0, 20.0), boxes=[((0.45, -0.3, 0.0), (1.0, 0.3, 1.1)),
                                     ((1.0, -6.0, 0.0), (8.0, 6.0, 0.9)),
                                     ((-1.0, 0.3, 0.0), (1.0, 6.0, 0.9)),
                                     ((-1.0, -6.0, 0.0), (1.0, -0.3, 0.9))])
LEDGES = Room(half=(1.2, 20.0), height=3.0, boxes=[((0.9, -0.5, 0.0), (1.2, -0.25, 0.5)),
                                                   ((0.9, 0.2, 0.0), (1.2, 0.45, 0.62))])


def _view(room: Room, height: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    T = look(0.0, (0.0, 0.0, height), pitch)
    return render(room, T, K640, supersample=1)[1], T


def _check(z: np.ndarray, K: Intrinsics, R: np.ndarray, height: float, source: str,
           sigma: float | None = None) -> dict[str, Any]:
    """The scale check of a frame's raw depth on its own floor plane, as frame analysis takes it."""
    band = fl.floor_band("sensor" if source == "sensor" else "mono", height, sigma)
    return analysis.checked(fl.own_floor_plane(z, K, R, height, band), z, K, R, height, source)


def test_a_plane_s_support_is_all_its_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """``horizontal_plane`` counts every point on the plane: the floor of the low view holds
    three quarters of the frame, not the 5000-point sample's ~2000 inliers."""
    z, T = _view(LOW, 0.9, -30.0)
    p = pixel_points(z, K640, fl.edge_free(z))[0] @ T[:3, :3].T
    q = p[p[:, 2] < -fl.MIN_CAMERA_HEIGHT]
    floor = fl.horizontal_plane(q, 0.9)
    box = fl.horizontal_plane(q, 0.37)
    assert floor is not None and box is not None
    assert floor[2] > 0.7 * len(p) > 40 * fl.FLOOR_SAMPLE
    assert 400 < box[2] < 0.01 * len(p)
    assert floor[4] <= fl.FLOOR_SAMPLE  # the fit's sample: the map floor's count
    # the planes of a frame, the best supported first: those with a share of all its points
    assert [round(g[1], 2) for g in fl.large_planes(p, 0.0)] == [0.9]
    monkeypatch.setattr(fl, "FLOOR_MIN_SHARE", 0.0)
    every = [round(g[1], 2) for g in fl.large_planes(p, 0.0)]
    assert every[0] == 0.9 and 0.37 in every
    monkeypatch.setattr(fl, "FLOOR_MIN_SHARE", 0.9)
    assert fl.large_planes(p, 0.0) == []


def test_a_sliver_at_the_sent_height_is_not_the_floor() -> None:
    """The client's low camera: sent 0.37 m, the model's floor 0.9 m below it. The floor is the
    wide plane, the scale 0.41, and ``scale_check`` says so."""
    z, T = _view(LOW, 0.9, -30.0)
    R = T[:3, :3]
    assert fl.own_floor(z, K640, R, 0.37, fl.floor_band("mono", 0.37, 0.03)) == pytest.approx(
        0.9, abs=0.01)
    assert analysis.height_factor(z, K640, R, 0.37, 0.03) == pytest.approx(0.37 / 0.9, rel=0.01)
    check = _check(z, K640, R, 0.37, "monocular", 0.03)
    assert check["model_height_m"] == pytest.approx(0.9, abs=0.01)
    assert check["ratio"] == pytest.approx(0.411, abs=0.01) and check["floor_inlier_share"] > 0.7
    assert _check(z, K640, R, 0.9, "sensor")["ratio"] == pytest.approx(1.0, abs=0.01)


def test_the_worktop_under_the_robot_is_its_floor_among_wider_counters() -> None:
    """A camera 0.5 m above a worktop that holds 7 % of the frame, counters 0.2 m lower that
    hold 59 %: the plane near the sent height is the floor (never simply the widest), for a
    depth image and for a monocular depth 20 % off; without a height, the lowest."""
    z, T = _view(TOP, 1.6, -30.0)
    R = T[:3, :3]
    p = pixel_points(z, K640, fl.edge_free(z))[0] @ R.T
    share = {h: float((np.abs(-p[:, 2] - h) < 0.02 * h).mean()) for h in (0.5, 0.7)}
    assert 0.05 < share[0.5] < 0.1 and share[0.7] > 0.5
    assert fl.own_floor(z, K640, R, 0.5, fl.floor_band("sensor", 0.5, 0.01)) == pytest.approx(
        0.5, abs=0.005)
    assert analysis.height_factor(z * 1.2, K640, R, 0.5, 0.01) == pytest.approx(1 / 1.2, rel=0.02)
    assert fl.own_floor(z, K640, R, None, 0.0) == pytest.approx(0.7, abs=0.005)
    assert analysis.own_floor_z(z, K640, T, None, "sensor") == pytest.approx(0.9, abs=0.005)
    assert analysis.own_floor_z(z, K640, T, 0.5, "sensor", 0.01) == pytest.approx(1.1, abs=0.005)
    # no plane near the height: the widest plausible one, and none when none is plausible
    assert fl.own_floor(z, K640, R, 0.6, 0.03) == pytest.approx(0.7, abs=0.005)
    assert fl.own_floor(z, K640, R, 0.05, 0.01) is None
    # the band a plane is near its height in: the floor check's bound, a monocular depth's bound
    assert fl.floor_band("sensor", 0.5, 0.01) == pytest.approx(3 * np.hypot(0.01, 0.005))
    assert fl.floor_band("sensor", 0.5, None) == pytest.approx(3 * np.hypot(0.02, 0.005))
    assert fl.floor_band("mono", 0.5, 0.01) == pytest.approx(fl.FLOOR_JUDGED_REL * 0.5)
    assert fl.floor_band("mono", 0.1, 0.03) == pytest.approx(3 * np.hypot(0.03, 0.001))


def test_the_widest_plausible_plane_when_the_widest_is_implausible() -> None:
    """map.md §2: with no plane near the expected height, the widest plane whose implied scale
    lies within ``SCALE_RANGE`` (0.2-5); a widest one beyond it gives way to the next widest.
    The worktop view: counters 0.7 m below (the widest), the worktop 0.5 m; a height of 0.12 m
    implies 0.17 on the counters (implausible) and 0.24 on the worktop."""
    z, T = _view(TOP, 1.6, -30.0)
    R = T[:3, :3]
    assert fl.SCALE_RANGE == (0.2, 5.0)
    assert 0.12 / 0.7 < fl.SCALE_RANGE[0] <= 0.12 / 0.5
    assert fl.own_floor(z, K640, R, 0.6, 0.03) == pytest.approx(0.7, abs=0.005)  # the widest
    assert fl.own_floor(z, K640, R, 0.12, 0.01) == pytest.approx(0.5, abs=0.005)  # the next


def test_the_frame_s_floor_and_its_scale_check_take_one_plane() -> None:
    """Frame analysis (api.md §7): its own floor (``own_floor_z``) takes the plane in the same
    band (``floor_band`` of the depth's kind and the height's sigma) as its ``scale_check``. A depth
    image of the worktop view sent 0.57 m up: with a 0.01 m sigma no plane is that near and both
    take the widest (the counters, 0.7 m); with 0.1 m both take the nearest (the worktop, 0.5
    m)."""
    z, T = _view(TOP, 1.6, -30.0)
    for sigma, h in ((0.01, 0.7), (0.1, 0.5)):
        check = _check(z, K640, T[:3, :3], 0.57, "sensor", sigma)
        assert check["model_height_m"] == pytest.approx(h, abs=0.005)
        floor = analysis.own_floor_z(z, K640, T, 0.57, "sensor", sigma)
        assert floor == pytest.approx(float(T[2, 3]) - check["model_height_m"], abs=1e-4)


def test_a_frame_with_slivers_only_has_no_floor() -> None:
    """A wall and two ledges of 1-2 % of the frame: no measurable floor plane, so no scale from
    the camera's height and an empty ``scale_check``."""
    z, T = _view(LEDGES, 0.9, 12.0)
    R = T[:3, :3]
    assert fl.own_floor(z, K640, R, 0.37, 0.06) is None
    assert fl.own_floor(z, K640, R, None, 0.0) is None
    assert analysis.height_factor(z, K640, R, 0.37) is None
    check = _check(z, K640, R, 0.37, "monocular")
    assert check["ratio"] is None and check["floor_inlier_share"] == 0.0


def _floor_points(h: float, n: int = 64) -> tuple[np.ndarray, Intrinsics, np.ndarray]:
    """A depth grid of a level floor ``h`` below a camera pitched 30 deg down."""
    T = look(0.0, (0.0, 0.0, h), -30.0)
    room = Room(half=(20.0, 20.0), boxes=[])
    Kg = K.resized(n, n * 3 // 4)
    _, z = render(room, T, Kg, supersample=1)
    return z, Kg, T


def _wall(Hc: float, noise: float, yaw_deg: float = 20.0) -> tuple[np.ndarray, Intrinsics,
                                                                    np.ndarray]:
    """A depth image holding only a vertical wall 0.95 m ahead (turned by ``yaw_deg``), with
    relative noise ``noise``: no floor in view."""
    Kw = Intrinsics(320.0, 320.0, 319.5, 239.5, 640, 480)
    rng = np.random.default_rng(0)
    T = look(0.0, (0.0, 0.0, Hc), 0.0)
    v, u = np.mgrid[0:Kw.height, 0:Kw.width]
    r = np.stack([(u - Kw.cx) / Kw.fx, (v - Kw.cy) / Kw.fy, np.ones_like(u, float)], -1)
    a = math.radians(yaw_deg)
    t = 0.95 / (r.reshape(-1, 3) @ np.array([math.sin(a), 0.0, math.cos(a)]))
    z = (t * r.reshape(-1, 3)[:, 2]).reshape(Kw.height, Kw.width)
    z = (z * (1 + noise * rng.standard_normal(z.shape))).astype(np.float32)
    return z, Kw, T


def test_an_own_floor_plane_and_its_inlier_share() -> None:
    z, Kg, T = _floor_points(0.5)
    R = T[:3, :3]
    got = fl.own_floor_plane(z, Kg, R, 0.5, 0.06)
    assert got is not None and got[0] == pytest.approx(0.5, abs=0.01)
    assert got[1] == pytest.approx([0.0, 0.0, 1.0], abs=0.05)
    share = fl.floor_share(z, Kg, R, got[0], got[1])
    assert 0.0 < share < 1.0
    assert fl.floor_share(np.zeros_like(z), Kg, R, 0.5, got[1]) == 0.0
    assert fl.own_floor_plane(np.zeros_like(z), Kg, R, 0.5, 0.06) is None
    checked = analysis.checked(got, z, Kg, R, 0.5, "sensor")
    assert checked["ratio"] == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("Hc", [0.34, 0.5, 0.8])
def test_a_wall_slice_is_no_floor(Hc: float) -> None:
    """A noisy depth of a wall alone holds no measurable floor plane: a horizontal slice of it
    spreads along one axis only."""
    z, Kw, T = _wall(Hc, 0.004)
    assert fl.own_floor(z, Kw, T[:3, :3], Hc, 0.06) is None
    # a real floor still measures within 1 cm, and a tilted plane's own normal is no floor
    zf, Kg, Tf = _floor_points(Hc)
    assert fl.own_floor(zf, Kg, Tf[:3, :3], Hc, 0.06) == pytest.approx(Hc, abs=0.01)
    q = np.random.default_rng(1).uniform(-1.0, 1.0, (4000, 3))
    q[:, 2] = -Hc + 0.03 * q[:, 0]  # 1.7 deg: a floor
    assert fl.horizontal_plane(q, Hc) is not None
    q[:, 1] *= 0.01  # a thin ribbon: no extent across
    assert fl.horizontal_plane(q, Hc) is None


def test_floor_sigma_is_a_robust_standard_deviation() -> None:
    """map.md §6, Floor: 1.4826 MAD of the floor points' heights, not a half-width: a
    sheet of a few bad frames 0.15 m up does not move it, nor shrink it."""
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 0.01, 4000)
    assert fl.floor_spread(z, 0.0) == pytest.approx(0.01, rel=0.1)
    sheet = np.concatenate([z, rng.normal(0.11, 0.005, 400)])  # 10 %: outside the MAD's reach
    assert fl.floor_spread(sheet, 0.0) < 0.013
    wide = np.concatenate([rng.normal(0.0, 0.01, 2000), rng.normal(0.0, 0.04, 2000)])
    assert fl.floor_spread(wide, 0.0) > 0.015  # a thick floor is reported thick
