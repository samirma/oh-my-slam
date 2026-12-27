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
           noise: float = 0.004) -> Points:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(*x, n), rng.uniform(*y, n), rng.normal(z, noise, n)])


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


def test_the_furniture_step_bounds_what_lies_under_the_nearest_plane() -> None:
    """The step is measured from the nearest plane, not from plane to plane: a chain of small
    steps down (terraces) does not lead to the bottom one. No plane: no floor."""
    levels = [0.8, 1.9, 3.0]
    q = np.vstack([_plane(-h, (-2.0, 2.0), (-2.0, 2.0), 10_000, i, 0.002)
                   for i, h in enumerate(levels)])
    assert levels[1] - levels[0] < an.FURNITURE_STEP_M < levels[2] - levels[0]
    assert an.standing_floor(q) == pytest.approx(1.9, abs=0.01)
    assert an.standing_floor(q[:10]) is None
