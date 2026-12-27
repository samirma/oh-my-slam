"""The floor of a map with neither priors nor a camera height (map.md §6 ``floor_z_m``): the
surface the cameras' carrier stands on, the lowest large horizontal plane at most the furniture
step below the nearest one. Before, it was the lowest large plane: images looking down at a river
moved the floor of a square 10 m down."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import AnchoredMap
from tests.unit.test_round14 import K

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


def _map(root: Path, floor_prev: float | None = None) -> AnchoredMap:
    m = AnchoredMap(root)
    m.created_with = "none"
    for i, at in enumerate(CAMERAS):
        T = np.eye(4)
        T[:3, 3] = at
        m.keyframes.append(an.Keyframe(f"k{i:06d}", f"f{i}", "cam", K, T, 0.05, 1.0, "fused",
                                       None, "mono"))
    m.floor_prev = floor_prev
    return m


def _versions(root: Path, *updates: Points) -> list[float]:
    """The floor of each version of a map whose updates add these points in turn."""
    m, floors = _map(root), []
    for i, p in enumerate(updates):
        m.cloud.add(p, np.zeros((len(p), 3)))
        z, _ = m.floor()
        assert z is not None
        floors.append(z)
        m.save()
        m = AnchoredMap.load(root)
        assert m.floor_prev == z and len(m.keyframes) == len(CAMERAS), i
    return floors


def test_a_river_below_a_square_is_not_the_floor(tmp_path: Path) -> None:
    """Seen in the first update or in a later one, and when only the river was seen first: from
    the version that shows the square, the square is the floor."""
    land = np.vstack([SQUARE, FACADE])
    assert _versions(tmp_path / "first", np.vstack([land, RIVER])) == [
        pytest.approx(-1.1, abs=0.01)]
    assert _versions(tmp_path / "later", land, RIVER) == [pytest.approx(-1.1, abs=0.01)] * 2
    assert _versions(tmp_path / "before", RIVER, land) == [
        pytest.approx(-10.9, abs=0.05), pytest.approx(-1.1, abs=0.01)]


def test_a_far_surface_never_hides_a_nearer_one_by_its_points(tmp_path: Path) -> None:
    """The square holds under 2 % of all the points once many images show the river, so it is no
    candidate among them all; it is among those above the river."""
    many = np.vstack([_plane(-10.9, (8.0, 60.0), (-60.0, 60.0), 300_000, s, 0.05)
                      for s in range(5)])
    assert len(SQUARE) < an.FLOOR_MIN_SHARE * (len(SQUARE) + len(many))
    m = _map(tmp_path / "all")
    m.cloud.add(np.vstack([SQUARE, many]), np.zeros((len(SQUARE) + len(many), 3)))
    pts = m.cloud.points()
    assert [round(h) for h in an.floor_candidates(
        pts + [0.0, 0.0, 0.05], an.MAP_FLOOR_SHARE, min_share=an.FLOOR_MIN_SHARE,
        sampled=True)] == [11]
    assert m._floor_estimate()[0] == pytest.approx(-1.1, abs=0.01)
    assert _versions(tmp_path / "later", SQUARE, many) == [pytest.approx(-1.1, abs=0.01)] * 2


def test_the_room_floor_under_a_table_is_the_floor(tmp_path: Path) -> None:
    """Cameras that look at a table have it nearest and best seen: the room floor below it is
    the floor when it is seen, at once or later, and the table while nothing else is."""
    assert _versions(tmp_path / "both", np.vstack([TABLE, ROOM])) == [
        pytest.approx(-1.2, abs=0.01)]
    assert _versions(tmp_path / "later", TABLE, ROOM) == [
        pytest.approx(-0.45, abs=0.01), pytest.approx(-1.2, abs=0.01)]


def test_a_table_and_a_room_floor_above_a_street(tmp_path: Path) -> None:
    """A table in a room whose window shows the street: the room floor, neither of the two
    others."""
    street = _plane(-4.4, (6.0, 30.0), (-10.0, 10.0), 60_000, 6, 0.02)
    assert _versions(tmp_path / "m", np.vstack([TABLE, ROOM, street])) == [
        pytest.approx(-1.2, abs=0.01)]


@pytest.mark.parametrize("wrong", [-10.9, -0.45, 0.4])
def test_a_wrong_floor_is_corrected(tmp_path: Path, wrong: float) -> None:
    """The floor an earlier version recorded, too low or too high, does not hold: the next
    version takes the surface under the cameras (map.md §6 "Floor across versions")."""
    m = _map(tmp_path, floor_prev=wrong)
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
    (distance, _), = an.floor_planes(q, an.MAP_FLOOR_SHARE, min_share=an.FLOOR_MIN_SHARE,
                                     sampled=True)
    assert distance > float(np.percentile(-q[:, 2], 50)) + 1.0
    alone = an.standing_floor(q)
    assert alone is not None and alone > 9.0
    square = _plane(-1.1, (-3.0, 4.0), (-3.0, 3.0), 3_500, 1)
    assert _versions(tmp_path / "m", np.vstack([square, river])) == [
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
    assert an.standing_floor(room) == pytest.approx(height, abs=0.05)
    a, b, up = (0.5, 1.5), (0.4, 1.0), 0.9 - height
    cupboard = np.vstack([_plane(up, a, b, 8_000, 3, noise),
                          _walls(a, b, (-height, up), 8_000, 4, noise)])
    assert an.standing_floor(np.vstack([room, cupboard])) == pytest.approx(height, abs=0.05)


def _voxelled(*parts: Points) -> Points:
    """The points as a map's cloud holds them (one mean a voxel)."""
    c, p = an.Cloud(), np.vstack(parts)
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
        assert an.standing_floor(q) == pytest.approx(h, abs=0.05)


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
    assert an.standing_floor(q) == pytest.approx(1.45 * scale, abs=0.05)


def test_a_square_above_a_quay_above_a_river() -> None:
    """A known limit (README "What it cannot decide"): the square holds 1.4 % of the points and
    is no large plane among them; the quay is the nearest one found, and the square lies within
    the furniture step above it, where the search does not look. The river, within that step
    below the quay, is the floor."""
    q = np.vstack([_plane(-1.1, (-3.0, 4.0), (-3.0, 3.0), 20_000, 1),
                   _plane(-2.5, (4.0, 14.0), (-10.0, 10.0), 500_000, 2),
                   _plane(-3.9, (14.0, 60.0), (-30.0, 30.0), 900_000, 3, 0.02)])
    assert an.standing_floor(q) == pytest.approx(3.9, abs=0.02)


def test_the_previous_floor_holds_within_its_band(tmp_path: Path) -> None:
    """The estimate reads the content alone; the floor of a version also depends on the one
    before (map.md §6 "Floor across versions"): kept within the band, else the estimate."""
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
    assert levels[1] - levels[0] < an.FURNITURE_STEP_M < levels[2] - levels[0]
    assert an.standing_floor(q) == pytest.approx(1.9, abs=0.01)
    assert an.standing_floor(q[:10]) is None
