"""The navigation grid's pieces (``mapping.navgrid``) on hand-made volumes and grids: the volume's
growth and limits, the band rules, camera stands, chords, leaves, regions and frontiers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import navgrid as ng
from tests.synth import rooms
from tests.synth.room import Room, look, render


def test_ray_stride() -> None:
    assert ng.ray_stride(270.0, 640, 480) == 3 and ng.ray_stride(100.0, 4000, 3000) >= 18


def test_volume_growth_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    v = ng.Volume()
    assert v.empty and v.estimate_floor() is None
    assert v.ensure(np.zeros(3), np.ones(3))
    shape = v.shape
    assert v.ensure(np.zeros(3), np.ones(3)) and v.shape == shape  # nothing to grow
    assert v.ensure(np.array([-2.0, 0, 0]), np.ones(3)) and v.shape[2] > shape[2]
    assert v.estimate_floor() is None  # no flat hits
    monkeypatch.setattr(ng, "MAX_CELLS_XY", 10)
    assert not v.ensure(np.zeros(3), np.array([50.0, 50.0, 1.0]))
    assert not ng.Volume().ensure(np.zeros(3), np.array([50.0, 50.0, 1.0]))


def test_integrate_skips_frames_with_nothing_to_add(monkeypatch: pytest.MonkeyPatch) -> None:
    T = rooms.camera(1, 1, 1, 0)
    v = ng.Volume()
    assert not v.integrate("a", np.zeros((24, 32)), rooms.K640 / 10 * [[1], [1], [10]], T)
    d = rooms.two_rooms().depth(T)
    assert not v.integrate("b", d, rooms.K640, T, np.zeros(d.shape, bool))
    assert v.integrate("c", d, rooms.K640, T) and "c" in v.frames
    assert not v.integrate("c2", d, rooms.K640, T, np.zeros(d.shape, bool))
    monkeypatch.setattr(ng, "MAX_CELLS_XY", 10)
    far = rooms.camera(100, 100, 1, 0)
    assert not v.integrate("d", d, rooms.K640, far)
    blob = v.to_bytes()
    w = ng.Volume.from_bytes(blob)
    assert w.shape == v.shape and w.frames == v.frames and (w.hit == v.hit).all()
    assert w.estimate_floor() == pytest.approx(0.0, abs=0.01)  # the floor box top: z 0


def _door(x: float, y: float, oid: int = 1, yaw: float = 0.0, width: float = 0.8,
          thick: float = 0.04) -> dict[str, object]:
    """An object labelled door, as the derived meta lists it."""
    return {"id": oid, "centre_m": [x, y, 1.0], "size_m": [width, thick, 2.0], "yaw_deg": yaw}


def _grid(state: np.ndarray, cell: float = 0.1) -> ng.Layers:
    R, C = state.shape
    return ng.Layers(np.zeros(2), cell, state.astype(np.uint8), np.ones((R, C), np.uint16),
                     np.full((R, C), np.nan, np.float32), np.ones((R, C), np.uint8))


def test_resample_finer_and_coarser() -> None:
    st = np.zeros((4, 6), np.uint8)
    st[0, 0] = 2
    st[1, 1] = 1
    lay = _grid(st)
    lay.height[0, 0] = 0.5
    assert ng.resample(lay, 0.1) is lay
    fine = ng.resample(lay, 0.05)
    assert fine.shape == (8, 12) and fine.state[0, 0] == 2 and fine.state[1, 1] == 2
    coarse = ng.resample(lay, 0.2)
    assert coarse.shape == (2, 3) and coarse.state[0, 0] == 2 and coarse.state[0, 1] == 0
    assert coarse.height[0, 0] == 0.5 and math.isnan(coarse.height[1, 2])


def test_blind_radius_and_stands_outside_the_grid() -> None:
    K = rooms.K640
    level = ng.Stand(rooms.camera(0.5, 0.5, 0.5, 0, 0.0), K, 320, 240)
    up = ng.Stand(rooms.camera(0.5, 0.5, 1.0, 0, 60.0), K, 320, 240)
    assert ng.blind_radius(level, 0.0) == pytest.approx(0.5 / (120 / 320), rel=1e-6)
    high = ng.Stand(rooms.camera(0.5, 0.5, 5.0, 0, 0.0), K, 320, 240)
    assert ng.blind_radius(high, 0.0) == ng.BLIND_RING_MAX_M
    assert ng.blind_radius(up, 0.0) == 0.0
    assert ng.blind_radius(level, 2.0) == 0.0  # below the floor
    lay = _grid(np.zeros((10, 10), np.uint8))
    ng.mark_stands(lay, [up], 0.0, None)
    assert (lay.state == 1).sum() == 1  # only its own cell
    out = ng.Stand(rooms.camera(-5.0, -5.0, 1.0, 0, 0.0), K, 320, 240)
    edge = ng.Stand(rooms.camera(-0.05, 0.5, 1.0, 0, -30.0), K, 320, 240)
    ng.mark_stands(lay, [out, edge], 0.0, None)
    assert (lay.state == 1).sum() == 1  # neither stands inside the grid
    lay2 = _grid(np.zeros((40, 40), np.uint8))
    lay2.state[:, 8] = 2  # a wall 0.85 m from the camera
    ng.mark_stands(lay2, [ng.Stand(rooms.camera(0.5, 2.0, 1.0, 0, -20.0), K, 320, 240)], 0.0, 0.2)
    assert lay2.state[20, 5] == 1 and lay2.state[20, 9] == 0 and lay2.state[20, 8] == 2


def test_march_at_the_grid_edge() -> None:
    free = np.ones((5, 5), bool)
    t, cell = ng._march(free, np.array([2.5, 2.5]), np.array([1.0, 0.0]), 1.0)
    assert t == 1.0 and cell is None
    t, cell = ng._march(free, np.array([2.5, 2.5]), np.array([1.0, 0.0]), 10.0)
    assert t == pytest.approx(2.5) and cell is None
    free[2, 4] = False
    t, cell = ng._march(free, np.array([2.5, 2.5]), np.array([1.0, 0.0]), 10.0)
    assert t == pytest.approx(1.5) and cell == (2, 4)


def test_polygon_of_a_one_cell_region() -> None:
    lay = _grid(np.ones((3, 3), np.uint8), cell=1.0)
    m = np.zeros((3, 3), bool)
    m[1, 1] = True
    poly = ng._polygon(m, lay)
    assert len(poly) >= 3
    xs = [p[0] for p in poly]
    assert min(xs) >= 1.0 and max(xs) <= 2.0


def test_leaf_needs_cells_off_the_jamb_line() -> None:
    st = np.zeros((40, 40), np.uint8)
    lay = _grid(st)
    j1, j2 = np.array([2.0, 1.5]), np.array([2.0, 2.4])
    assert ng._leaves(st, lay, j1, j2) == []  # nothing occupied
    st[15, 25] = 2
    assert ng._leaves(st, lay, j1, j2) == []  # one cell
    apart = st.copy()
    apart[18, 27] = 2
    assert ng._leaves(apart, lay, j1, j2) == []  # two cells, apart: two pieces of one cell
    short = np.zeros((40, 40), np.uint8)
    short[15, 22:24] = 2
    assert ng._leaves(short, lay, j1, j2) == []  # too short
    st[16:20, 22] = 2  # a leaf swung half into the gap
    st[15, 21:29] = 2
    (leaf,) = ng._leaves(st, lay, j1, j2)
    assert leaf["intrudes"] and len(leaf["polygon_m"]) == 4
    st[24, 21:29] = 2  # a second leaf, at the other jamb: a double door
    two = ng._leaves(st, lay, j1, j2)
    assert len(two) == 2 and two[0] == leaf and not two[1]["intrudes"]


def test_features_kinds_frontiers_and_small_parts() -> None:
    # two 3 x 3 m rooms of free cells (10 cm) joined by a 0.8 m gap in a 0.2 m thick wall
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 36:68] = 1
    st[5:35, 34:36] = 2
    st[16:24, 34:36] = 1  # the gap
    st[1:3, 1:4] = 1  # a tiny free blob: no region
    lay = _grid(st)
    f = ng.features(lay)
    assert len(f.regions) == 2 and len(f.passages) == 1
    (p,) = f.passages
    # no door object: an opening, whatever its width; narrow unknown without a footprint
    assert p.kind == "opening" and p.width == pytest.approx(0.9, abs=0.11)
    assert p.leaves == [] and p.leaf is None and p.narrow is None and p.frontier is None
    assert p.regions[1] is not None
    assert {fr.region for fr in f.frontiers} <= {0, 1, None}
    # a door object, swung into the gap, and one along the wall: a door with
    # both leaves (no open leaf in this grid: their boxes' footprints), the larger first
    f4 = ng.features(lay, doors=[_door(3.95, 2.0, 7, width=0.4), _door(3.95, 1.62, 8),
                                 _door(9.0, 9.0, 9)])
    (q,) = f4.passages
    assert q.kind == "door" and [lf["object_id"] for lf in q.leaves] == [8, 7]
    assert q.leaf == q.leaves[0] and not q.leaves[0]["intrudes"] and q.leaves[1]["intrudes"]
    assert len(q.leaves[0]["polygon_m"]) == 4
    st[13:27, 34:36] = 1  # a wider gap: an opening
    wide = ng.features(_grid(st))
    assert [q.kind for q in wide.passages] in ([], ["opening"])
    f3 = ng.features(lay, footprint_radius=0.5)  # 0.9 m < 2 x 0.5 m
    assert f3.passages[0].kind == "opening" and f3.passages[0].narrow is True
    assert ng.features(lay, footprint_radius=0.3).passages[0].narrow is False
    # narrow follows width_m as answered (4 decimals): a width equal to 2 x the radius is not
    w = round(p.width, 4)
    assert ng.features(lay, footprint_radius=w / 2).passages[0].narrow is False
    assert ng.features(lay, footprint_radius=w / 2 + 1e-4).passages[0].narrow is True
    # the blob's frontier is too short and touches no region
    assert all(fr.length > ng.MIN_FRONTIER_M for fr in f.frontiers)
    # a run exactly the minimum long is no frontier (longer than it, map.md §6)
    st2 = np.full((20, 20), 2, np.uint8)
    st2[4, 5:9] = 0  # unknown above a free strip
    st2[5:8, 5:9] = 1  # four cells (0.4 m) next to the unknown ones: a frontier
    assert [fr.length for fr in ng.features(_grid(st2)).frontiers] == [0.4]
    st2[5:8, 8] = 2  # three (0.3 m, the minimum): none
    assert ng.features(_grid(st2)).frontiers == []


def test_passage_sigmas_respect_the_jambs_covariance() -> None:
    """map.md §6: a common shift of both jambs (the observers' pose) moves the centre
    and the jambs but cancels in the width; the scale's sigma widens the width by its share of
    it; the cell's discretisation is a floor; an unobserved jamb is looser."""
    jambs = (np.array([4.0, 1.5]), np.array([4.0, 2.4]))
    p = ng.Passage(np.array([4.0, 1.95]), 0.9, 0.0, jambs, (0, 1), "opening", None)
    st = np.zeros((40, 70), np.uint8)
    st[14:16, 39:41] = ng.OCCUPIED  # beside the first jamb only
    st[24:26, 39:41] = ng.OCCUPIED
    lay = _grid(st)
    lay.observations[:] = 0
    lay.observations[14:16, 39:41] = 4
    floor = 0.1 / math.sqrt(12)
    c0, w0, j0 = ng.passage_sigmas(p, lay, 0.05, [], 0.0)  # nothing but the cells
    lay.observations[24:26, 39:41] = 4
    c1, w1, j1 = ng.passage_sigmas(p, lay, 0.05, [], 0.0)
    assert j1 == pytest.approx(math.sqrt(2) * floor) and j0 > j1  # unobserved: a cell more
    assert w1 == pytest.approx(math.sqrt(2) * floor) and c1 == pytest.approx(floor)
    near = ng.Observer(np.array([2.0, 2.0]), 0.3)
    far = ng.Observer(np.array([40.0, 2.0]), 3.0)
    c2, w2, j2 = ng.passage_sigmas(p, lay, 0.05, [near, far], 0.0)  # the far one sees nothing
    assert j2 > math.sqrt(2) * 0.3 / math.sqrt(3) and c2 > w2 / 2  # the common part stays
    assert w2 < 0.3 / math.sqrt(3) / 2  # ... and cancels in the width
    c3, w3, _ = ng.passage_sigmas(p, lay, 0.05, [far], 0.0)  # none near: every one counts
    assert c3 > c2
    _, w4, _ = ng.passage_sigmas(p, lay, 0.05, [near], 0.02)
    assert w4 == pytest.approx(math.hypot(w2, 0.02 * 0.9))
    # degenerate jambs: the width along x
    q = ng.Passage(np.array([4.0, 1.5]), 0.0, 0.0, (jambs[0], jambs[0]), (0, 1), "opening", None)
    assert ng.passage_sigmas(q, lay, 0.05, [], 0.0)[1] == pytest.approx(math.sqrt(2) * floor)
    # a jamb outside the grid: no observed cell beside it
    out = ng.Passage(np.array([-5.0, -5.0]), 0.9, 0.0, (np.array([-5.0, -5.0]),
                     np.array([-5.0, -4.1])), (0, 1), "opening", None)
    assert ng.passage_sigmas(out, lay, 0.05, [], 0.0)[2] == pytest.approx(j0)


def test_features_without_passages_or_regions() -> None:
    assert ng.features(_grid(np.zeros((10, 10), np.uint8))).regions == []
    st = np.zeros((30, 30), np.uint8)
    st[2:28, 2:28] = 1
    f = ng.features(_grid(st))
    assert len(f.regions) == 1 and f.passages == [] and f.frontiers
    assert f.frontiers[0].region == 0


def test_a_chord_that_does_not_split_is_no_passage() -> None:
    # two rooms joined by two walled gaps: both cut, two regions; a gap in a free-standing wall
    # inside one room (free all around it) does not split anything
    st = np.zeros((60, 70), np.uint8)
    st[4:56, 2:68] = 1
    st[4:56, 34:36] = 2  # the wall between the rooms
    st[10:18, 34:36] = 1  # door 1
    st[42:50, 34:36] = 1  # door 2
    st[26:32, 6:24] = 2  # a free-standing block, far from the doors
    st[26:32, 13:17] = 1  # a gap through it, free around it
    f = ng.features(_grid(st))
    assert len(f.regions) == 2 and len(f.passages) == 2
    for p in f.passages:
        # 0.8 m of free cells; the jambs' faces half a cell into the cells the chord ends on
        assert p.width == pytest.approx(0.9, abs=0.01) and p.kind == "opening"


def test_walled_checks_both_ends() -> None:
    st = np.zeros((20, 20), np.uint8)
    st[10, :] = 2
    st[10, 8:12] = 1
    e1, e2 = np.array([8.0, 10.5]), np.array([12.0, 10.5])
    assert ng._walled(st, e1, e2, 0.1)
    assert not ng._walled(st, e1, e1, 0.1)  # no length
    st[10, 14] = 1
    assert not ng._walled(st, e1, e2, 0.1)  # free beyond an end
    st[10, 14] = 0
    st[10, 13:16] = 0
    assert not ng._walled(st, e1, e2, 0.1)  # unseen beyond an end
    assert not ng._walled(st, np.array([0.5, 10.5]), np.array([4.0, 10.5]), 0.1)  # the edge
    ok = ng._walled_many(st, np.array([e1, e1]), np.array([e2, e1]), 0.1)
    assert ok.tolist() == [False, False]


def room(*outline: tuple[float, float]) -> ng.Region:
    return ng.Region(np.zeros((1, 1), bool), 1.0, np.zeros(2), [list(p) for p in outline], 1.0)


def rect(x0: float, y0: float, x1: float, y1: float) -> ng.Region:
    return room((x0, y0), (x1, y0), (x1, y1), (x0, y1))


LEFT, RIGHT = rect(0, 0, 2, 2), rect(2.2, 0, 4, 2)  # a wall of 0.2 m between them
IN_LEFT, IN_RIGHT = [1.0, 1.0], [3.0, 1.0]


def region_of(centre: list[float], size: list[float], yaw: float = 0.0,
              stands: Any = (), regions: Any = (LEFT, RIGHT), ids: Any = (7, 3)) -> int | None:
    return ng.object_region(regions, ids, centre, size, yaw, stands)


def test_an_object_belongs_to_the_region_its_footprint_overlaps_most() -> None:
    """map.md §5 ``region``."""
    # in one, wherever its images were taken from: on a table there too, on no free cell
    assert region_of([1.0, 1.0], [0.4, 0.4], 30.0, [IN_RIGHT]) == 7
    # in both, its centre in one: the images do not decide
    long = ([1.9, 1.0], [1.0, 0.2])
    assert region_of(*long, stands=[IN_LEFT]) == region_of(*long, stands=[IN_RIGHT]) == 7
    # ... nor does the centre: the overlap
    ell = room((2.2, 0), (4, 0), (4, 2), (2.2, 2), (2.2, 1.2), (1.4, 1.2), (1.4, 1.02), (2.2, 1.02))
    assert region_of([1.6, 1.0], [0.2, 0.6], regions=(rect(0, 0, 2, 1.01), ell)) == 7
    assert region_of([1.6, 1.0], [0.2, 0.6], regions=(rect(0, 0.95, 2, 1.01), ell)) == 3
    # near none
    assert region_of([9.0, 9.0], [0.4, 0.4], stands=[IN_LEFT]) is None


@pytest.mark.parametrize(("centre", "size", "yaw", "near"), [
    ([1.0, 2.24], [0.4, 0.4], 0.0, True), ([1.0, 2.26], [0.4, 0.4], 0.0, False),  # by a side
    ([1.0, 2.33], [0.4, 0.4], 45.0, True), ([1.0, 2.34], [0.4, 0.4], 45.0, False),  # a corner
    # by a corner of the region alone
    ([-0.13, 1.0], [0.4, 0.2], 90.0, True), ([-0.16, 1.0], [0.4, 0.2], 90.0, False),
    ([-0.13, 2.23], [0.2, 0.4], 0.0, True), ([-0.14, 2.24], [0.2, 0.4], 0.0, False)])
def test_an_object_within_5_cm_of_a_region_may_belong_to_it(
        centre: list[float], size: list[float], yaw: float, near: bool) -> None:
    assert region_of(centre, size, yaw, regions=(LEFT,), ids=(7,)) == (7 if near else None)


def test_an_object_between_regions_belongs_to_the_one_it_was_last_seen_from() -> None:
    """map.md §5 ``region``: a door or a shelf on the wall between two rooms."""
    door = ([2.08, 1.0], [0.9, 0.05])  # more of it in the left room
    shelf = ([2.1, 1.0], [0.15, 0.5])  # in the wall, within 5 cm of both
    for thing in (door, shelf):
        assert region_of(*thing, stands=[IN_LEFT, IN_RIGHT]) == 3
        assert region_of(*thing, stands=[IN_RIGHT, IN_LEFT]) == 7
        # an image taken from neither room says nothing: the next newest
        assert region_of(*thing, stands=[IN_LEFT, IN_RIGHT, [9.0, 9.0], [2.1, 1.0]]) == 3
    # no image from either: the one it overlaps most, and as much, the lowest id
    assert region_of(*door, stands=[[9.0, 9.0]]) == region_of(*door) == 7
    assert region_of(*shelf) == 3
    # on the edge that two regions share it is inside neither
    beside = rect(2, 0, 4, 2)
    for stands, i in ([IN_LEFT, IN_RIGHT], 3), ([IN_RIGHT, IN_LEFT], 7):
        assert region_of([2.0, 1.0], [0.9, 0.05], stands=stands, regions=(LEFT, beside)) == i
    # a region that it is not near does not count
    far = rect(4.2, 0, 6, 2)
    assert region_of(*door, stands=[IN_LEFT, [5.0, 1.0]], regions=(LEFT, RIGHT, far),
                     ids=(7, 3, 1)) == 7


def test_the_area_of_an_outline_within_a_rectangle() -> None:
    half = np.array([1.0, 0.5])
    ell = np.array([[-2, -2], [2, -2], [2, 0], [0, 0], [0, 2], [-2, 2]], float)
    assert ng._clipped_area(ell, half) == pytest.approx(1.5)
    assert ng._clipped_area(ell / 10, half) == pytest.approx(0.12)
    assert ng._clipped_area(ell + 5, half) == 0.0


def test_a_chord_screened_in_but_not_walled_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 36:68] = 1
    st[5:35, 34:36] = 2
    st[16:24, 34:36] = 1
    assert len(ng._passage_chords(st, 0.1)[0]) == 1
    monkeypatch.setattr(ng, "_walled", lambda *a: False)
    assert ng._passage_chords(st, 0.1) == ([], [], [])


def test_an_obstacle_beside_the_wall_narrows_the_passage() -> None:
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 36:68] = 1
    st[5:35, 34:36] = 2
    st[16:24, 34:36] = 1
    st[22:24, 36:44] = 2  # a leaf along the wall, beside the gap's upper jamb
    (ch,), _, _ = ng._passage_chords(st, 0.1)
    assert ch[0] < 8.0 - 1e-6
    assert float(np.linalg.norm(ch[2] - ch[1])) == pytest.approx(ch[0])


def test_the_narrowest_chord_beside_the_wall_line_is_the_passage() -> None:
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 36:68] = 1
    st[5:35, 34:36] = 2
    st[12:26, 34:36] = 1  # a 1.4 m gap in the wall
    st[12:15, 31:34] = 2  # a frame, 0.3 m deep on one side, leaves 0.9 m
    st[24:26, 31:34] = 2
    f = ng.features(_grid(st))
    (p,) = f.passages
    assert p.width == pytest.approx(0.9 + 0.1, abs=0.01)  # half a cell beyond each end
    assert sorted(j[1] for j in p.jambs) == pytest.approx([1.45, 2.45], abs=0.01)
    assert 3.1 <= p.centre[0] <= 3.4 and p.centre[1] == pytest.approx(1.95)


def test_coverage_counts_floor_seen_over_free_and_enclosed_unknown() -> None:
    st = np.zeros((30, 30), np.uint8)
    st[2:28, 2:28] = 1
    st[10:14, 10:14] = 0  # an unknown hole inside the region
    lay = _grid(st)
    lay.floor_observed[:] = 0
    lay.floor_observed[2:15, 2:28] = 1
    (r,) = ng.features(lay).regions
    free = int((st == 1).sum())
    seen = int(((st == 1) & (lay.floor_observed == 1)).sum())
    assert r.coverage_share == pytest.approx(seen / (free + 16), abs=1e-4)


def test_cells_free_by_rule_get_floor_observed_2() -> None:
    K = rooms.K640
    lay = _grid(np.zeros((40, 40), np.uint8))
    lay.floor_observed[:] = 0
    lay.floor_observed[20, 8] = 1  # seen floor stays seen
    lay.state[20, 8] = 1
    ng.mark_stands(lay, [ng.Stand(rooms.camera(0.5, 2.0, 1.0, 0, -20.0), K, 320, 240)], 0.0, 0.2)
    assert lay.floor_observed[20, 5] == 2 and lay.floor_observed[20, 8] == 1
    assert lay.floor_observed[20, 30] == 0
    coarse = ng.resample(lay, 0.2)
    assert coarse.floor_observed[10, 4] == 1  # seen wins over free by rule
    assert coarse.floor_observed[10, 2] == 2


def test_one_standpoint_sweep_frees_the_whole_blind_disc() -> None:
    """A level camera 0.4955 m above the floor (640x480, vertical FOV 40.2 deg: its lower edge
    meets the floor 1.357 m ahead) sweeping 360 deg from one position in an open room: every cell
    of the blind disc is free, with ``floor_observed`` 1 or 2 (the camera cells 100 % free), even
    those that other frames' rays already made free; a table leg inside the disc stays occupied."""
    fy = 240.0 / math.tan(math.radians(40.2 / 2))
    K = np.array([[fy, 0.0, 320.0], [0.0, fy, 240.0], [0.0, 0.0, 1.0]])
    s = rooms.Scene()
    s.add((-4.0, -4.0, -0.05), (4.0, 4.0, 0.0))  # the floor
    s.add((-4.0, -4.0, 0.0), (-3.9, 4.0, 2.0)).add((3.9, -4.0, 0.0), (4.0, 4.0, 2.0))
    s.add((-4.0, -4.0, 0.0), (4.0, -3.9, 2.0)).add((-4.0, 3.9, 0.0), (4.0, 4.0, 2.0))
    s.add((0.80, 0.30, 0.0), (0.85, 0.35, 0.7))  # a table leg inside the disc
    cams = [rooms.camera(0.0, 0.0, 0.4955, yaw, 0.0) for yaw in range(0, 360, 24)]
    vol = ng.Volume()
    for i, T in enumerate(cams):
        d = s.depth(T, K, 640, 480)
        vol.integrate(f"f{i}", d, K, T, d > 0)
    floor = vol.estimate_floor(0.4955)
    assert floor == pytest.approx(0.0, abs=0.02)
    lay = ng.layers(vol, floor, 0.05, 1.8)
    lay.state[lay.cell_of([0.5, -0.5])] = ng.FREE  # free from a ray, floor unseen
    lay.floor_observed[lay.cell_of([0.5, -0.5])] = 0
    stands = [ng.Stand(T, K, 640, 480) for T in cams]
    ring = ng.blind_radius(stands[0], floor)
    assert ring == pytest.approx(1.357, abs=0.01)
    ng.mark_stands(lay, stands, floor, None)
    rr, cc = np.mgrid[0:lay.shape[0], 0:lay.shape[1]]
    centres = lay.origin[None, None, :] + (np.stack([cc, rr], -1) + 0.5) * lay.cell
    disc = np.hypot(centres[..., 0], centres[..., 1]) < ring - lay.cell
    assert lay.state[lay.cell_of([0.825, 0.325])] == ng.OCCUPIED
    near_leg = (np.abs(centres[..., 0] - 0.825) < 0.1) & (np.abs(centres[..., 1] - 0.325) < 0.1)
    disc &= ~near_leg
    assert disc.sum() > 2000
    assert (lay.state[disc] == ng.FREE).all()  # camera_cells_free 100 %
    assert np.isin(lay.floor_observed[disc], (1, 2)).all()
    assert lay.floor_observed[lay.cell_of([0.5, -0.5])] == 2


@pytest.mark.parametrize("thickness", [0.02, 0.03, 0.04])
def test_a_thin_open_leaf_seen_from_a_few_views_stays_occupied(thickness: float) -> None:
    """A door leaf 2-4 cm thick, open at 90 deg to the wall into room B, seen from three views in
    room B among a room A sweep whose rays pass beside it: its cells are occupied (other views'
    carving does not erase it) and the door's passage reports it."""
    scene = rooms.two_rooms(leaf=True, leaf_t=thickness)
    cams = [rooms.camera(2.0, 2.0, 1.0, yaw) for yaw in range(0, 360, 30)]
    cams += [rooms.camera(3.0, 1.95, 1.0, 0.0)]
    cams += [rooms.camera(5.6, 1.2, 1.0, 140.0), rooms.camera(6.2, 2.2, 1.0, 175.0),
             rooms.camera(5.5, 3.4, 1.0, -135.0)]
    vol = ng.Volume()
    for i, T in enumerate(cams):
        d = scene.depth(T)
        vol.integrate(f"f{i}", d, rooms.K640, T, d > 0)
    floor = vol.estimate_floor(1.0)
    assert floor == pytest.approx(0.0, abs=0.02)
    lay = ng.layers(vol, floor, 0.05, 1.8)
    y = rooms.DOOR[1] - thickness / 2
    leaf_cells = [lay.cell_of([x, y]) for x in np.arange(4.2, 4.85, 0.05)]
    seen = [rc for rc in leaf_cells if lay.observations[rc] > 0]
    assert len(seen) >= 8
    assert all(lay.state[rc] == ng.OCCUPIED for rc in seen)
    feat = ng.features(lay)
    door = [p for p in feat.passages if abs(p.centre[0] - 4.05) < 0.3]
    assert door and door[0].kind == "opening" and door[0].leaf is None  # no door object
    leaf = _door(4.5, y, 5, width=0.8, thick=thickness)
    door = [p for p in ng.features(lay, doors=[leaf]).passages if abs(p.centre[0] - 4.05) < 0.3]
    assert door and door[0].kind == "door" and door[0].leaf is not None
    assert door[0].leaf["object_id"] == 5 and not door[0].leaf["intrudes"]


def test_the_volume_s_own_floor_is_its_lowest_large_plane() -> None:
    """An arm on a worktop looking down past its edge at the room floor 1.1 m below: that floor.
    A base on the floor: the floor."""
    s = rooms.Scene()
    s.add((-3.0, -3.0, -1.15), (3.0, 3.0, -1.1))  # the room floor
    s.add((-0.5, -0.5, -1.1), (0.5, 0.5, 0.0))  # the worktop
    vol = ng.Volume()
    for i, yaw in enumerate(range(0, 360, 45)):
        T = rooms.camera(0.0, 0.0, 0.45, yaw, -35.0)
        d = s.depth(T)
        vol.integrate(f"a{i}", d, rooms.K640, T, d > 0)
    assert vol.estimate_floor(0.45) == pytest.approx(-1.1, abs=0.02)
    base = ng.Volume()
    scene = rooms.two_rooms()
    for i, yaw in enumerate(range(0, 360, 60)):
        T = rooms.camera(2.0, 2.0, 0.25, yaw, 0.0)
        d = scene.depth(T)
        base.integrate(f"b{i}", d, rooms.K640, T, d > 0)
    assert base.estimate_floor(0.25) == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("height", [1.0, 0.25])
def test_a_wide_double_doorway_with_both_leaves_open_into_the_room(height: float) -> None:
    """A 2 m double doorway, both leaves open 90 deg into the observer's room, the observer 1.5 m
    away, the far room seen only through the opening, door objects detected on the leaves: the
    passage is the doorway, its width the clear width between the leaves (open leaves are
    obstacles), its centre the free gap's at the jamb line, both leaves reported. Without the
    door objects the hidden wall leaves no walled chord; the blind disc frees nothing the leaves
    hide."""
    scene = rooms.double_door()
    cams = [rooms.camera(x, y, height, yaw, -15.0 if height > 0.5 else 0.0)
            for x, y in ((2.5, 2.0), (2.0, 1.3)) for yaw in range(0, 360, 30)]
    vol = ng.Volume()
    for i, T in enumerate(cams):
        d = scene.depth(T)
        vol.integrate(f"f{i}", d, rooms.K640, T, d > 0)
    floor = vol.estimate_floor(height)
    lay = ng.layers(vol, floor, 0.05, 1.8)
    ng.mark_stands(lay, [ng.Stand(T, rooms.K640, 320, 240) for T in cams], floor, 0.0)
    assert lay.state[lay.cell_of([3.5, 3.5])] == ng.UNKNOWN  # behind a leaf, inside a disc
    assert not ng.features(lay).passages
    doors = [(3.5, 1.02), (3.5, 2.98)]
    feat = ng.features(lay, doors=[_door(x, y, i, width=0.9) for i, (x, y) in
                                   enumerate(doors, start=1)])
    (p,) = feat.passages
    assert p.kind == "door" and len(feat.regions) == 2 and p.regions in ((0, 1), (1, 0))
    assert sorted(lf["object_id"] for lf in p.leaves) == [1, 2]
    assert p.width == pytest.approx(1.92, abs=0.1)
    assert float(np.linalg.norm(p.centre - [4.05, 2.0])) <= 0.1
    assert sorted(round(float(j[1]), 1) for j in p.jambs) == [1.0, 3.0]
    assert len(p.leaves) == 2 and p.leaf == p.leaves[0]
    assert all(abs(float(np.mean([q[1] for q in leaf["polygon_m"]])) - y) < 0.1
               for leaf, y in zip(sorted(p.leaves, key=lambda f: f["polygon_m"][0][1]),
                                  (1.02, 2.98), strict=True))
    # one door object at the gap's centre finds it too
    (q,) = ng.features(lay, doors=[_door(4.05, 2.0, 1)]).passages
    assert float(np.linalg.norm(q.centre - p.centre)) < 1e-6


def test_a_doorway_to_a_never_observed_side() -> None:
    """A room whose wall has a 0.8 m gap with only a sliver seen beyond it, then unknown: the
    passage goes from the room to the unobserved side (regions [a, null]), names the frontier
    there, and its normal points toward it (map.md §6). Fully seen beyond (no frontier there): no
    passage."""
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 34:36] = 2
    st[16:24, 34:36] = 1  # the gap
    st[16:24, 36:38] = 1  # a sliver seen beyond it: too small for a region
    f = ng.features(_grid(st))
    assert len(f.regions) == 1
    (p,) = f.passages
    assert p.regions == (0, None) and p.frontier is not None and p.kind == "opening"
    fr = f.frontiers[p.frontier]
    assert fr.centre[0] > 3.4  # on the far side
    assert abs(p.normal_deg) < 1.0  # toward +x, the unobserved side
    # the same doorway on the room's other side: the normal still points away from the room
    flipped = ng.features(_grid(st[:, ::-1].copy()))
    (q,) = flipped.passages
    assert q.regions == (0, None) and abs(abs(q.normal_deg) - 180.0) < 1.0
    closed = st.copy()
    closed[14:26, 38] = 2  # walled in beyond the sliver
    closed[14, 36:38] = 2
    closed[25, 36:38] = 2
    closed[16:24, 36:38] = 2
    assert ng.features(_grid(closed)).passages == []


def test_far_frontier_needs_one_ahead_and_near() -> None:
    centre, n = np.array([0.0, 0.0]), np.array([1.0, 0.0])
    behind = [np.array([[-0.5, 0.0], [-0.4, 0.1]])]
    assert ng._far_frontier(behind, centre, n) is None
    far = [np.array([[3.0, 0.0]])]
    assert ng._far_frontier(far, centre, n) is None
    both = [np.array([[0.8, 0.0]]), np.array([[0.3, 0.0]])]
    assert ng._far_frontier(both, centre, n) == 1


def test_an_open_leaf_without_a_door_object_is_no_leaf() -> None:
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 36:68] = 1
    st[5:35, 34:36] = 2
    st[16:24, 34:36] = 1
    st[24, 36:44] = 2  # an open leaf, hinged at the upper jamb, swung 90 deg into room B
    lay = _grid(st)
    (p,) = ng.features(lay).passages
    assert p.kind == "opening" and p.leaves == []
    # named by a door object near it: the leaf the grid shows, with the object's id
    (q,) = ng.features(lay, doors=[_door(4.0, 2.45, 3)]).passages
    assert q.kind == "door" and q.leaves[0]["object_id"] == 3
    assert q.leaves[0] == {**ng._leaves(st, lay, *q.jambs)[0], "object_id": 3}


def test_the_floor_band_and_the_height_cap() -> None:
    """The floor band is max(0.06 m, 3 floor sigmas) about the floor (map.md §6): a flat surface
    0.075 m up is an obstacle on a well-known floor, floor on a floor of sigma 0.03 m. ``height_m``
    keeps surfaces at or below the cap only."""
    v = ng.Volume()
    v.ensure(np.zeros(3), np.array([0.5, 0.5, 3.0]))
    Z = v.shape[0]
    zc = v.origin[2] + (np.arange(Z) + 0.5) * v.vz
    low = int(np.argmin(np.abs(zc - 0.075)))
    v.hit[low, 2, 2] = v.flat[low, 2, 2] = 3
    v.hit[low, 4, 4] = v.flat[low, 4, 4] = 3
    top = int(np.argmin(np.abs(zc - 2.475)))
    v.hit[top, 4, 4] = 3  # a ceiling over (4, 4)
    floor = float(zc[low] - 0.075)
    sharp = ng.layers(v, floor, 0.05, 1.8)
    assert sharp.state[2, 2] == ng.OCCUPIED and sharp.floor_observed[2, 2] == 0
    loose = ng.layers(v, floor, 0.05, 1.8, floor_sigma=0.03)
    assert loose.state[2, 2] == ng.FREE and loose.floor_observed[2, 2] == 1
    assert sharp.height[4, 4] == pytest.approx(0.075, abs=0.01)  # the ceiling is above 2.0 m
    high = ng.layers(v, floor, 0.05, 1.8, height_cap=2.6)
    assert high.height[4, 4] == pytest.approx(2.475, abs=0.01)


def test_a_gap_between_two_sides_of_one_region_is_no_passage() -> None:
    st = np.zeros((45, 70), np.uint8)
    st[5:40, 2:68] = 1
    st[5:35, 34:36] = 2  # a wall with a gap; the rooms also meet below its end
    st[16:24, 34:36] = 1
    f = ng.features(_grid(st))
    assert len(f.regions) == 1 and f.passages == []


def _doorway(cell: float = 0.05) -> np.ndarray:
    """Two 2.85 m by 4.8 m rooms, the wall between them (x 2.95-3.05) with a 1.5 m gap
    (y 1.75-3.25), at 5 cm cells."""
    st = np.zeros((100, 120), np.uint8)
    st[2:98, 2:118] = ng.FREE
    st[2:98, 59:61] = ng.OCCUPIED
    st[35:65, 59:61] = ng.FREE
    return st


@pytest.mark.parametrize("doors", [[], [{"id": 1, "centre_m": [3.0, 2.5, 1.0],
                                         "size_m": [0.9, 0.05, 2.0], "yaw_deg": 90.0}]])
def test_a_doorway_whose_jamb_grows_a_blob_and_specks_stays_a_passage(doors: list) -> None:
    """A later update sees a blob grown on the lower jamb into room B, and one-cell specks of
    depth noise in the gap: the chords that end on specks, or leave free space beside them, are
    no passage and suppress none; the gap still separates the rooms, now between the upper jamb
    and the blob's tip (map.md §6)."""
    st = _doorway()
    (p,) = ng.features(_grid(st, 0.05), 0.15, doors).passages
    assert p.width == pytest.approx(1.55, abs=0.01)
    st[50:65, 61:70] = ng.OCCUPIED  # the blob, attached to the lower jamb
    st[50:56, 61:63] = ng.FREE
    st[44, 64] = st[42, 58] = st[46, 60] = ng.OCCUPIED  # specks
    f = ng.features(_grid(st, 0.05), 0.15, doors)
    assert sorted(round(r.area_m2) for r in f.regions) == [13, 14]
    (q,) = f.passages
    assert set(q.regions) == {0, 1} and q.kind == ("door" if doors else "opening")
    assert 0.7 <= q.width <= 0.9 and 2.95 <= q.centre[0] <= 3.25 and 1.75 <= q.centre[1] <= 3.25


def test_specks_are_isolated_small_occupied_pieces() -> None:
    st = np.full((30, 30), ng.FREE, np.uint8)
    st[5, 5] = ng.OCCUPIED  # a speck
    st[10:12, 10:12] = ng.OCCUPIED  # a speck of four cells
    st[20:28, 20:28] = ng.OCCUPIED  # too large
    st[0, 15] = ng.OCCUPIED  # on the grid's edge
    st[15, 3] = ng.OCCUPIED  # beside an unknown cell
    st[15, 2] = ng.UNKNOWN
    sp = ng._specks(st, 0.05)
    assert sp[5, 5] and sp[10:12, 10:12].all()
    assert not sp[20:28, 20:28].any() and not sp[0, 15] and not sp[15, 3]
    assert sp.sum() == 5


def test_a_chord_separates_only_when_it_cuts_the_free_space_locally() -> None:
    st = _doorway()
    free = st == ng.FREE
    none = np.zeros(st.shape, np.uint8)
    across = (30.0, np.array([60.0, 35.0]), np.array([60.0, 65.0]), None, None)
    assert ng._separates(free, none, across, 0.05) == "cuts"
    beside = (30.0, np.array([59.0, 35.0]), np.array([59.0, 65.0]), None, None)
    drawn = none.copy()
    ng._draw(drawn, across[1], across[2])
    assert ng._separates(free, drawn, beside, 0.05) == "beside"  # the rooms were apart already
    other = st.copy()
    other[75:85, 59:61] = ng.FREE  # a second gap 1.5 m away: one region still
    assert ng._separates(other == ng.FREE, none, across, 0.05) == "no"
    along = (10.0, np.array([58.0, 10.0]), np.array([58.0, 20.0]), None, None)
    assert ng._separates(free, none, along, 0.05) == "no"  # no region on the wall's side
    # chords that cut nothing alone, together: kept unless crossing a cut one, beside one or
    # repeating an earlier one
    gap2 = (10.0, np.array([60.0, 75.0]), np.array([60.0, 85.0]), None, None)
    assert len(ng._together(other == ng.FREE, [], [across, gap2, across], 0.05)) == 2
    cross = (10.0, np.array([55.0, 50.0]), np.array([65.0, 50.0]), None, None)
    assert ng._together(free, [across], [cross, beside], 0.05) == []


def test_a_chord_that_cuts_off_a_niche_bounds_a_pocket() -> None:
    """A 0.5 m by 0.75 m niche off a room: the chord across its mouth cuts off less than
    POCKET_M2 (a pocket: it suppresses the chords beside it, kept for features' test), and the
    niche is merged back into the room, the chord dropped."""
    st = np.zeros((60, 60), np.uint8)
    st[5:55, 5:55] = ng.FREE
    st[5:20, 20:40] = ng.OCCUPIED
    st[5:20, 25:35] = ng.FREE  # the niche, open at the bottom
    free = st == ng.FREE
    mouth = (10.0, np.array([25.0, 19.5]), np.array([35.0, 19.5]), None, None)
    assert ng._separates(free, np.zeros(st.shape, np.uint8), mouth, 0.05) == "pocket"
    assert ng._pockets(free, [mouth], 0.05) == []
    st[30:46, 10:26] = ng.OCCUPIED
    st[31:45, 11:25] = ng.FREE  # a closed hole: a pocket no chord bounds stays
    assert ng._pockets(st == ng.FREE, [], 0.05) == []
    assert len(ng.features(_grid(st, 0.05)).regions) == 2


def test_a_door_whose_chords_cut_nothing_alone_keeps_the_rules_pick() -> None:
    """Two gaps 1.5 m apart in the wall between two rooms, a door object at one: no chord cuts the
    free space alone, so the door's own pick and the other gap's chord are judged together, as
    before: two passages, two regions."""
    st = _doorway()
    st[75:85, 59:61] = ng.FREE
    f = ng.features(_grid(st, 0.05), 0.15, [_door(3.0, 2.5, 1)])
    assert len(f.regions) == 2 and len(f.passages) == 2


def test_a_speck_on_the_chord_narrows_the_width() -> None:
    """A one-cell speck (a chair leg, perhaps) on the line of a 1.5 m doorway: the chord still
    ends on the jambs, but the width is the longest free run along it (map.md §6)."""
    st = _doorway()
    st[50, 59] = ng.OCCUPIED
    (p,) = ng.features(_grid(st, 0.05)).passages
    assert 0.7 <= p.width <= 0.85
    assert sorted(round(float(j[1]), 2) for j in p.jambs) == pytest.approx([1.73, 3.28], abs=0.03)
    line = np.full((3, 12), ng.FREE, np.uint8)
    e1, e2 = np.array([0.0, 1.5]), np.array([12.0, 1.5])
    assert ng._blocked(line, e1, e2) == pytest.approx(0.0)
    line[1, 3] = ng.OCCUPIED
    assert ng._blocked(line, e1, e2) == pytest.approx(4.0)  # 8 cells free beyond it


def test_door_objects_beside_chords_already_found() -> None:
    """A door object within 0.6 m of a pocket's chord gets no chord of its own; a door's fallback chord within NMS_M of a cut
    chord is not repeated."""
    st = _doorway()
    lay, free = _grid(st, 0.05), st == ng.FREE
    across = (30.0, np.array([60.0, 35.0]), np.array([60.0, 65.0]), None, None)
    picked, _ = ng._door_chords(st, lay, [], [(3.0, 2.5)], free)
    assert len(picked) == 1
    assert ng._door_chords(st, lay, [], [(3.0, 2.5)], free, [across]) == ([], [])
    # 0.7 m from the cut chord: searched, nothing more cuts, its fallback repeats the chord
    assert ng._door_chords(st, lay, [across], [(2.3, 2.5)], free) == ([], [])
    assert len(ng._door_chords(st, lay, [], [(2.3, 2.5)], free)[0]) == 1


@pytest.mark.parametrize(("rows", "width"), [((35, 65), 1.55), ((40, 60), 1.05)])
def test_a_door_seen_without_its_wall_line_takes_the_shortest_chord_that_cuts(
        monkeypatch: pytest.MonkeyPatch, rows: tuple[int, int], width: float) -> None:
    """No chord near the door lies in its wall line: the shortest one that cuts the free space,
    of a door's width (1.0 m gap) or in a wall (1.5 m gap)."""
    st = _doorway()
    st[35:65, 59:61] = ng.OCCUPIED
    st[rows[0]:rows[1], 59:61] = ng.FREE
    monkeypatch.setattr(ng, "_door_walled", lambda *a: None)
    picked, rest = ng._door_chords(st, _grid(st, 0.05), [], [(3.0, 2.5)], st == ng.FREE)
    assert len(picked) == 1 and rest == []
    assert (picked[0][0] + 1) * 0.05 == pytest.approx(width, abs=0.06)


def test_pockets_merge_smallest_first_into_the_smallest_neighbour() -> None:
    """A room, then along a 1 m wide dead end a 0.35 m² part, then a 0.65 m² one: the smallest
    goes first, into its smaller neighbour (the 0.65 m² part, not the room); together they make
    1 m², a place, and keep the chord to the room."""
    st = np.zeros((60, 70), np.uint8)
    st[2:58, 2:40] = ng.FREE
    st[20:40, 40:62] = ng.FREE
    c1 = (20.0, np.array([40.5, 20.0]), np.array([40.5, 40.0]), None, None)
    c2 = (20.0, np.array([48.5, 20.0]), np.array([48.5, 40.0]), None, None)
    assert ng._pockets(st == ng.FREE, [c1, c2], 0.05) == [c1]


def _surface_volume(z: float, n: int = 6) -> ng.Volume:
    """A volume (5 cm voxels from z -0.5 m) whose every column holds one surface at height
    ``z``, its hits' mean, off its voxel's centre."""
    Z = 60
    k = int((z + 0.5) // 0.05)
    hit = np.zeros((Z, n, n), np.uint16)
    hit[k] = 5
    dz = np.zeros((Z, n, n), np.float32)
    dz[k] = 5 * (z - (-0.5 + (k + 0.5) * 0.05))
    return ng.Volume(np.array([0.0, 0.0, -0.5]), 0.05, 0.05, np.zeros_like(hit), hit,
                     np.zeros_like(hit), np.ones((n, n), np.uint16), {}, hit_dz=dz)


def test_band_cap_and_drops_go_by_the_surface_height_not_the_voxel_centre() -> None:
    """map.md §6: only surfaces inside the requested band make a cell occupied, whatever the
    band; ``height_m`` holds the highest surface at or below the cap, ceilings above it left out;
    a drop's ``height_m`` is its surface's height. A surface at 0.505 m lies in the voxel
    centred at 0.525 m."""
    vol = _surface_volume(0.505)

    def occ(lay: ng.Layers) -> bool:
        return bool((lay.state == ng.OCCUPIED).all())

    assert not occ(ng.layers(vol, 0.0, 0.51, 0.53, 0.01))  # the centre is in, the surface not
    lay = ng.layers(vol, 0.0, 0.50, 0.508, 0.01)  # the surface is in, the centre not
    assert occ(lay) and lay.top is not None and np.allclose(lay.top, 0.505)
    lay = ng.layers(vol, 0.0, 0.05, 0.2, 0.01, height_cap=0.51)  # above the band: no obstacle
    assert not occ(lay) and np.allclose(lay.height, 0.505)  # under the cap, centre above it
    lay = ng.layers(_surface_volume(0.545), 0.0, 0.05, 0.2, 0.01, height_cap=0.53)
    assert np.isnan(lay.height).all()  # above the cap, its centre (0.525 m) below it
    lay = ng.layers(_surface_volume(-0.32), 0.0, 0.05, 1.8, 0.01)
    assert (lay.floor_observed == ng.FLOOR_DROP).all() and occ(lay)
    assert np.allclose(lay.height, -0.32)


def test_an_empty_volume_has_empty_layers() -> None:
    lay = ng.layers(ng.Volume(), 0.0, 0.05, 1.8)
    assert lay.state.shape == lay.height.shape == (0, 0) and lay.top is not None
    assert lay.top.shape == (0, 0)


def test_a_tiny_depth_grid_has_no_normals_and_the_floor_falls_back_on_layers() -> None:
    T = rooms.camera(2.0, 2.0, 1.0, 0.0, -30.0)
    K = np.array([[2.0, 0.0, 1.5], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])
    d = np.full((2, 3), 2.0, np.float32)  # two rows: no room for the normals' stencil
    v = ng.Volume()
    assert v.integrate("a", d, K, T, d > 0)
    assert v.flat_z.sum() == 0  # no flat test on so few points
    full = ng.Volume()
    d2 = rooms.two_rooms().depth(T)
    full.integrate("b", d2, rooms.K640, T, d2 > 0)
    assert full.flat_z.sum() > 0
    # nothing flat below -5 m: the layers of flat hits decide
    assert full.estimate_floor(-5.0) == pytest.approx(-0.025, abs=0.03)


def _lay(state: np.ndarray, top: bool) -> ng.Layers:
    R, C = state.shape
    return ng.Layers(np.zeros(2), 0.1, state.astype(np.uint8), np.ones((R, C), np.uint16),
                     np.full((R, C), np.nan, np.float32), np.zeros((R, C), np.uint8),
                     np.where(state == 2, 1.0, np.nan).astype(np.float32) if top else None)


def test_walls_grow_without_band_tops() -> None:
    st = np.ones((20, 30), np.uint8)
    st[10, 2:28] = 2  # a 2.6 m wall
    st[3, 3] = 2  # a leg: not a wall
    out = ng.inflate_walls(_lay(st, top=False))
    assert out.top is None and out.state[9, 10] == 2 and out.state[11, 10] == 2
    assert out.state[2, 3] == 1
    withtop = ng.inflate_walls(_lay(st, top=True))
    assert withtop.top is not None and withtop.top[9, 10] == pytest.approx(1.0)


def test_a_door_object_finds_the_gap_of_a_wall_seen_partly() -> None:
    st = np.zeros((40, 70), np.uint8)
    st[5:35, 2:34] = 1
    st[5:35, 36:68] = 1
    st[18:35, 34:36] = 2  # the wall below the gap goes on
    st[7:9, 34:36] = 2  # above it only a 0.2 m stub: no walled chord
    st[9:18, 34:36] = 1  # the gap, 0.9 m
    lay = _lay(st, top=False)
    plain = ng.features(lay)
    assert not plain.passages
    door = _door(3.5, 1.35, 1)
    f = ng.features(lay, doors=[door, _door(20.0, 20.0, 2)])  # the second: off the free space
    (p,) = f.passages
    assert p.kind == "door" and p.leaves[0]["object_id"] == 1 and abs(p.centre[1] - 1.35) < 0.1 and 0.8 <= p.width <= 1.1
    again = ng.features(lay, doors=[door, door])  # a door already given its chord
    assert len(again.passages) == 1


def _wall_view(d: float, size: int = 64) -> np.ndarray:
    return np.full((size, size), d, np.float64)


KG = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]])
FORWARD = rooms.camera(0.0, 0.0, 1.0, 0.0, 0.0)  # at 1 m, looking along x


def _cell(v: ng.Volume, x: float) -> tuple[int, int, int]:
    flat, inside = v._index(np.array([[x, 0.02, 1.02]]))
    assert inside.all()
    k, j, i = np.unravel_index(flat[0], v.shape)
    return int(k), int(j), int(i)


def test_a_surface_a_later_view_sees_through_is_gone() -> None:
    v = ng.Volume()
    for i in range(5):  # five views of a panel 1 m away, then one that sees 2.5 m past it
        assert v.integrate(f"a{i}", _wall_view(1.0), KG, FORWARD)
    c = _cell(v, 1.02)
    assert v.hit[c] > 0
    n = v.hit[c]
    # within the tolerance (depth noise and pose sigma): no change, the evidence stays
    assert v.integrate("near", _wall_view(1.25), KG, FORWARD, sigma_pos_m=0.05)
    assert v.hit[c] == n
    assert v.integrate("b", _wall_view(2.5), KG, FORWARD)
    c = _cell(v, 1.02)  # the volume grew
    assert v.hit[c] == 0 and v.flat[c] == 0
    assert v.free[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2, c[2]].any()
    assert v.hit[_cell(v, 2.52)] > 0
    assert v.hit_dz[_cell(v, 1.02)] == 0.0


def test_a_surface_in_what_earlier_views_saw_free_stands() -> None:
    v = ng.Volume()
    for i in range(4 * ng.MAX_WEIGHT + 1):
        assert v.integrate(f"a{i}", _wall_view(3.0), KG, FORWARD)
    c = _cell(v, 1.02)
    assert v.free[c] > 4 * ng.MAX_WEIGHT  # one view's hits alone would stay outvoted
    assert v.integrate("b", _wall_view(1.0), KG, FORWARD)
    assert v.hit[c] > 0 and v.free[c] == 0
    # one that measures the wall again a little nearer agrees with it: nothing is removed
    far = _cell(v, 2.72)
    was = v.free[far]
    assert was > 0
    assert v.integrate("c", _wall_view(2.7), KG, FORWARD)
    assert v.free[far] >= was


def test_one_view_s_surface_does_not_take_the_place_a_camera_stood() -> None:
    stand = ng.Stand(FORWARD, np.asarray(KG), 64, 48)
    where = ng.stood_places([stand], math.inf)
    assert where.shape == (1, 3) and where[0, 2] == ng.VOXEL_M  # no floor: its own cell
    assert ng.stood_places([], 0.0).shape == (0, 3)
    low = ng.stood_places([stand], float(FORWARD[2, 3]) - 0.6)
    assert low[0, 2] == pytest.approx(ng.blind_radius(stand, float(FORWARD[2, 3]) - 0.6))
    for stood, kept in ((None, False), (np.array([[1.02, 0.0, 0.3]]), True),
                        (np.array([[5.0, 0.0, 0.3]]), False)):
        v = ng.Volume()
        for i in range(4 * ng.MAX_WEIGHT + 1):
            assert v.integrate(f"a{i}", _wall_view(3.0), KG, FORWARD, stood=stood)
        c = _cell(v, 1.02)
        was = v.free[c]
        assert v.integrate("b", _wall_view(1.0), KG, FORWARD, stood=stood)
        assert v.hit[c] > 0 and v.free[c] == (was if kept else 0)


K_FLOOR = Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240)


def _near_occupied(lay: ng.Layers, r: float = 2.0) -> int:
    """Occupied cells within ``r`` of the origin (the room's walls lie 2.4 m away or more)."""
    R, C = lay.shape
    yy, xx = np.mgrid[0:R, 0:C]
    d = np.hypot(lay.origin[0] + (xx + 0.5) * lay.cell, lay.origin[1] + (yy + 0.5) * lay.cell)
    return int(((lay.state == ng.OCCUPIED) & (d <= r)).sum())


def _floor_volume(dz: float, floor_z: float) -> ng.Layers:
    """A flat floor at ``dz`` (ray-cast) seen by a camera turning in place at 0.34 m, the grid's
    floor at ``floor_z`` with a 0.01 m sigma."""
    room = Room(half=(2.6, 2.4), boxes=[])
    vol = ng.Volume()
    for yaw in range(0, 360, 30):
        T = look(float(yaw), (0.0, 0.0, 0.34 - dz), -20.0)
        _, z = render(room, T, K_FLOOR, supersample=1)
        T[2, 3] += dz  # the floor seen dz higher
        vol.integrate(f"y{yaw}", z, K_FLOOR.K(), T)
    return ng.layers(vol, floor_z, 0.05, 1.8, 0.01)


def test_the_floor_band_tests_the_surface_height_not_the_voxel_centre() -> None:
    """map.md §6 Floor band: a floor surface 0.055 m up lies inside the 0.06 m band
    wherever the floor falls on the voxel lattice; one 0.07 m up lies outside it."""
    assert _near_occupied(_floor_volume(0.055, 0.0)) == 0
    for f in (0.02, -0.02):
        assert _near_occupied(_floor_volume(0.055 + f, f)) == 0
    assert _near_occupied(_floor_volume(0.075, 0.0)) > 100


def test_surface_heights_survive_storage() -> None:
    room = Room(half=(2.6, 2.4), boxes=[])
    T = look(0.0, (0.0, 0.0, 0.34), -20.0)
    _, z = render(room, T, K_FLOOR, supersample=1)
    v = ng.Volume()
    v.integrate("a", z, K_FLOOR.K(), T)
    w = ng.Volume.from_bytes(v.to_bytes())
    assert np.allclose(w.surface_z(), v.surface_z())
    floor = v.surface_z()[(v.hit > 0) & (v.flat.astype(int) * 2 >= v.hit)]
    assert np.abs(floor[np.abs(floor) < 0.05]).max() < 0.012  # the hits' height: the floor's
