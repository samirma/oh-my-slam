"""A map's keyframes and their fused points (``mapping.fused_map``): what several views of one
place leave in the cloud (map.md §3 "A later observation wins"), how far a depth is fused
(README "Fusion range"), and what the map's folder keeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import fused_map as fm
from oh_my_slam.mapping.fused_map import Cloud, FusedMap, Keyframe
from oh_my_slam.mapping.map_objects import Box, ObjectMap, Struck
from oh_my_slam.mapping.matching import Features

K = Intrinsics(100.0, 100.0, 64.0, 48.0, 128, 96)
IMAGE = np.zeros((96, 128, 3), np.uint8)
FINE = Intrinsics(400.0, 400.0, 64.0, 48.0, 128, 96)


def _at(z: float) -> np.ndarray:
    """A camera moved ``z`` metres along its viewing direction."""
    T = np.eye(4)
    T[2, 3] = z
    return T


def _view(depth: np.ndarray, T: np.ndarray | None = None, image: np.ndarray = IMAGE,
          solve_m: float = 0.0, K_grid: Intrinsics = K, ignore: np.ndarray | None = None,
          name: str = "a") -> Keyframe:
    d = depth.astype(np.float32)
    if ignore is not None:
        d[ignore] = 0.0
    return Keyframe("", name, "cam", K_grid, np.eye(4) if T is None else T, 0.01, 0.1, K_grid,
                    solve_m, feats=Features(np.zeros((0, 2), np.float32),
                                            np.zeros((0, 128), np.uint8)),
                    depth=d, rgb=image, ignore=ignore)


def _fuse(m: FusedMap, depth: np.ndarray, T: np.ndarray | None = None, **k: Any) -> np.ndarray:
    """The cloud's points once a view with ``depth`` is added."""
    m.add(_view(depth, T, **k))
    return m.cloud.points()


def _flat(z: float) -> np.ndarray:
    return np.full((96, 128), z)


def test_what_crossed_an_empty_street_is_removed(tmp_path: Path) -> None:
    """Behind the pedestrian the second photo sees a background past its fusion range: it was
    no evidence of free space, and every copy of the pedestrian stayed."""
    m = FusedMap(tmp_path)
    crossing, empty = _flat(40.0), _flat(40.0)
    crossing[60:] = empty[60:] = 3.0
    crossing[30:56, 50:80] = 5.0
    assert (abs(_fuse(m, crossing)[:, 2] - 5.0) < 0.1).any()
    z = _fuse(m, empty)[:, 2]
    assert not (abs(z - 5.0) < 0.1).any() and (abs(z - 3.0) < 0.1).any()


@pytest.mark.parametrize("closer_first", [True, False])
def test_the_closer_view_draws_the_wall_once(tmp_path: Path, closer_first: bool) -> None:
    """A wall 12 m from one photo and 4 m from another, 20 cm apart in their depths: two layers
    before, now the closer photo's whatever the order."""
    m = FusedMap(tmp_path)
    views = [(_flat(4.0), _at(8.0)), (_flat(11.8), None)]
    for depth, T in views if closer_first else views[::-1]:
        P = _fuse(m, depth, T)
    middle = P[np.abs(P[:, :2]).max(axis=1) < 1.0]
    assert len(middle) and np.allclose(middle[:, 2], 12.0, atol=0.03)


def test_a_blank_pane_stands_once(tmp_path: Path) -> None:
    """Nothing on a blank window pane tells its depth: a later photo put it 12 % nearer, beyond
    the tolerance, and both panes stayed. What has a texture, or another colour, is a surface of
    its own that the later one hides."""

    def layers(later: np.ndarray) -> np.ndarray:
        m = FusedMap(tmp_path / str(len(list(tmp_path.iterdir()))))
        m.root.mkdir(parents=True, exist_ok=True)
        _fuse(m, _flat(2.5))
        P = _fuse(m, _flat(2.2), image=later)
        return np.unique(P[np.abs(P[:, :2]).max(axis=1) < 0.8, 2].round(1))

    assert layers(IMAGE).tolist() == [2.2]
    assert layers(np.full_like(IMAGE, 200)).tolist() == [2.2, 2.5]
    checks = np.indices((96, 128)).sum(axis=0) % 2 * 60
    assert layers(np.repeat(checks[..., None], 3, 2).astype(np.uint8)).tolist() == [2.2, 2.5]


def _slanted(z: float, slope: float) -> np.ndarray:
    """``FINE``'s view of the wall that crosses the optical axis at ``z``."""
    return np.tile(z / (1.0 - slope * (np.arange(128) + 0.5 - 64.0) / 400.0), (96, 1))


@pytest.mark.parametrize(("slope", "kept"), [(3.0, True), (0.0, False)])
def test_a_far_view_cuts_nothing_a_closer_one_measured(tmp_path: Path, slope: float, kept: bool
                                                       ) -> None:
    """A wall 30 m off or more and almost edge-on reads a fifth too far: that is no free space
    in front of it. One seen from the front does not: there the later photo shows a change (map.md §3)."""
    m = FusedMap(tmp_path)
    before = _fuse(m, _slanted(4.0, slope), _at(41.0), K_grid=FINE)
    P = _fuse(m, 1.19 * _slanted(45.0, slope), K_grid=FINE)
    n = (abs(P[:, 2] - slope * P[:, 0] - 45.0) < 0.1).sum()
    assert n == (len(before) if kept else 0)


@pytest.mark.parametrize("slope", [1.8, 2.5])
@pytest.mark.parametrize(("wall", "far"), [(7.0, 6.0), (8.0, 7.0), (10.0, 8.5), (12.0, 10.2)])
def test_what_is_gone_from_beside_a_wall_seen_along_it_goes(tmp_path: Path, slope: float,
                                                            wall: float, far: float) -> None:
    """map.md §3: the fifth a far wall reads too far is the depth's error at 30 m; from 7-12 m a
    person who stood 1-2 m before a wall seen 61 or 68 degrees off its normal is gone."""
    m = FusedMap(tmp_path)
    first = _slanted(wall - far + 2.0, slope)
    first[36:60, 54:74] = 2.0

    def person(P: np.ndarray) -> int:
        return int(((abs(P[:, 2] - far) < 0.03) & (np.abs(P[:, :2]).max(axis=1) < 0.07)).sum())

    assert person(_fuse(m, first, _at(far - 2.0), K_grid=FINE)) > 30
    P = _fuse(m, _slanted(wall, slope), K_grid=FINE)
    assert person(P) == 0
    behind = np.abs(P[:, :2]).max(axis=1) < 0.05
    assert (abs(P[behind, 2] - slope * P[behind, 0] - wall) < 0.05).any()


@pytest.mark.parametrize(("wall", "far"), [(5.0, 4.0), (4.5, 4.0), (14.0, 10.0),
                                           (7.0, 6.0), (8.0, 7.0), (12.0, 10.2)])
def test_what_is_gone_goes_however_close_it_was_seen(tmp_path: Path, wall: float, far: float
                                                     ) -> None:
    """map.md §3: an object seen from 2 m, then gone in a photo from twice as far or more: the
    later photo sees through its place, so it goes and the surface behind it is filled."""
    m = FusedMap(tmp_path)
    first = _flat(wall - far + 2.0)
    first[30:66, 44:84] = 2.0
    assert (abs(_fuse(m, first, _at(far - 2.0))[:, 2] - far) < 0.05).any()
    P = _fuse(m, _flat(wall))
    assert not (abs(P[:, 2] - far) < 0.05).any()
    behind = np.abs(P[:, :2]).max(axis=1) < 0.3
    assert (abs(P[behind, 2] - wall) < 0.05).any()


def test_a_solve_s_own_error_is_no_change(tmp_path: Path) -> None:
    """map.md §3: the tolerance holds the pose's sigma too. Two photos of one wall, the second
    placed 0.3 m off by a solve that disagrees with the map by as much, agree; one whose solve
    fits the map sees a change, whatever its sigma to the map's origin."""
    for solve_m, kept in ((0.3, True), (0.0, False)):
        m = FusedMap(tmp_path / str(solve_m))
        n = len(_fuse(m, _flat(3.0)))
        P = _fuse(m, _flat(3.3), solve_m=solve_m)
        assert bool((abs(P[:, 2] - 3.0) < 0.05).sum() == n) is kept


def test_a_wall_seen_aslant_is_not_cut_by_its_own_slope(tmp_path: Path) -> None:
    """The depth of a slanted wall changes by more than the noise from pixel to pixel; a pose
    two pixels off must not carve it."""
    m = FusedMap(tmp_path)
    slant = np.tile(np.linspace(4.0, 9.0, 128), (96, 1))
    n = len(_fuse(m, slant))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.02, 0.0]))[0]
    assert len(_fuse(m, slant, T)) >= n


def test_far_surfaces_keep_every_pixel(tmp_path: Path) -> None:
    """At the stride a wall 20 m away is a grid of dots 40 cm apart here."""
    near, far = FusedMap(tmp_path / "a"), FusedMap(tmp_path / "b")
    assert len(_fuse(far, _flat(20.0))) > 3 * len(_fuse(near, _flat(3.0)))


@pytest.mark.parametrize("axis", [0, 1], ids=["floor", "wall"])
def test_a_surface_seen_aslant_keeps_every_pixel_along_its_slope(tmp_path: Path, axis: int
                                                                 ) -> None:
    """The wall and the floor of a corridor: from pixel to pixel the depth steps 4.5 cm, at
    the stride 9 cm. Across the slope the samples lie close: the stride."""
    px = np.arange(96 if axis == 0 else 128, dtype=float)
    line = 2.0 + 0.045 * px
    line[line > 3.9] = 0.0  # from 4 m every pixel is kept
    depth = np.broadcast_to(line[:, None] if axis == 0 else line, (96, 128)).copy()
    pts = _fuse(FusedMap(tmp_path / "a"), depth)
    steps = np.unique(np.round(pts[:, 2], 2))
    assert np.diff(steps)[1:-1].max() < 0.07  # but at the photo's border
    assert len(pts) < 0.6 * np.count_nonzero(depth)


def test_the_viewing_distances_are_kept_with_the_cloud(tmp_path: Path) -> None:
    m = FusedMap(tmp_path / "m")
    _fuse(m, _flat(4.0))
    path = tmp_path / "cloud.npz"
    m.cloud.save(path)
    got = Cloud.load(path)
    assert np.array_equal(got.near, m.cloud.near) and (got.near >= 3.9).all()


def test_a_later_keyframe_carves_what_it_sees_through(tmp_path: Path) -> None:
    """Fusing a keyframe removes the voxels in front of the surface it measures; those at the
    surface, behind it, outside its view or in front of an edge or an ignored pixel stay."""
    m = FusedMap(tmp_path)
    wall = len(_fuse(m, _flat(2.0)))
    stale = np.array([[0.0, 0.0, 1.0],  # seen through: carved
                      [0.1, 0.0, 1.95],  # at the surface, within tolerance
                      [0.0, 0.1, 3.0],  # behind it
                      [5.0, 0.0, 1.0],  # outside its view
                      [0.0, 0.0, -1.0],  # behind the camera
                      [-0.6, 0.0, 1.0],  # before pixels without a depth
                      [0.0, 0.2, 1.5]])  # before ignored pixels
    m.cloud.add(stale, np.zeros((len(stale), 3)))
    ignore = np.zeros((96, 128), bool)
    ignore[58:66, 58:70] = True
    edge = _flat(2.0)
    edge[:, :14] = 0.0
    got = _fuse(m, edge, ignore=ignore)
    off = [np.linalg.norm(got - p, axis=1).min() for p in stale]
    assert off[0] > 0.02 and max(off[1:]) < 0.03 and len(got) >= wall


def test_ignored_pixels_give_no_points(tmp_path: Path) -> None:
    ignore = np.zeros((96, 128), bool)
    ignore[:, 64:] = True
    P = _fuse(FusedMap(tmp_path), _flat(2.0), ignore=ignore)
    assert len(P) and P[:, 0].max() < 0.02


def test_the_later_added_view_wins(tmp_path: Path) -> None:
    """The same two views in either order: the thing one of them shows stays only when that one
    came last."""
    thing = _flat(3.0)
    thing[36:60, 52:76] = 1.5

    def left(views: list[np.ndarray], root: Path) -> int:
        m = FusedMap(root)
        for v in views:
            P = _fuse(m, v)
        return int((abs(P[:, 2] - 1.5) < 0.05).sum())

    assert left([thing, _flat(3.0)], tmp_path / "a") == 0
    assert left([_flat(3.0), thing], tmp_path / "b") > 50


def test_the_range_follows_the_depth() -> None:
    """2.5 times its median, never under 6 m nor over 30; pixels without depth do not count."""
    def at(m: float) -> float:
        d = np.full((4, 4), m, np.float32)
        d[0], d[1, 0] = 0.0, np.nan
        return fm.fusion_range_m(d)

    assert [at(1.5), at(4.0), at(20.0)] == [6.0, 10.0, 30.0]
    assert fm.fusion_range_m(np.zeros((4, 4), np.float32)) == 6.0


def test_a_facade_across_the_street_is_fused_but_not_the_street_s_end(tmp_path: Path) -> None:
    d = _flat(12.0)
    d[72:], d[:24] = 3.0, 80.0
    assert _fuse(FusedMap(tmp_path), d)[:, 2].max() == pytest.approx(12.0, abs=0.02)


def test_the_cloud_s_voxels(tmp_path: Path) -> None:
    c = Cloud()
    c.add(np.zeros((0, 3)), np.zeros((0, 3)))
    assert len(c.keys) == 0
    c.add(np.array([[0.001, 0.0, 0.0], [0.003, 0.0, 0.0], [1.0, 1.0, 1.0]]), np.ones((3, 3)))
    c.add(np.array([[0.002, 0.001, 0.001]]), np.ones((1, 3)) * 4)
    assert len(c.keys) == 2 and sorted(c.count.tolist()) == [1, 3]
    c.save(tmp_path / "c.npz")
    assert np.allclose(Cloud.load(tmp_path / "c.npz").points(), c.points())
    assert len(Cloud.load(tmp_path / "none.npz").keys) == 0


def test_a_map_on_a_sent_height_has_its_floor_without_points(tmp_path: Path) -> None:
    """Its only image's content is withheld: the camera height alone says where the floor is."""
    m = FusedMap(tmp_path)
    m.on_floor = True
    withheld = _view(_flat(2.0))
    withheld.floor_unjudged = True
    m.add(withheld)
    assert not len(m.cloud.points()) and m.floor() == (0.0, 0.02)
    m.on_floor = False
    m.floor_was = None
    assert m.floor() == (None, 0.02)


def test_a_stored_map_is_read_back(tmp_path: Path) -> None:
    """The next update has the images, depths, ignored pixels and features of the stored
    keyframes, and its own come after them."""
    m = FusedMap(tmp_path)
    m.scale_source, m.scale_sigma_rel, m.on_floor = "camera_height", 0.04, True
    ignore = np.zeros((96, 128), bool)
    ignore[:10] = True
    image = np.full((96, 128, 3), (200, 40, 90), np.uint8)
    a = _view(_flat(2.0), image=image, ignore=ignore, name="a")
    a.feats = Features(np.ones((3, 2), np.float32), np.full((3, 128), 7, np.uint8))
    a.height_m = 0.5
    m.add(a)
    b = _view(_flat(2.0), name="b")
    b.height_wrong = True  # its content is withheld
    n = len(m.cloud.keys)
    m.add(b)
    assert len(m.cloud.keys) == n
    m.floor()
    m.save()

    got = FusedMap.load(tmp_path)
    assert (got.scale_source, got.scale_sigma_rel, got.on_floor, got.next_id) \
        == ("camera_height", 0.04, True, 2)
    assert got.floor_z == m.floor_z and np.array_equal(got.cloud.keys, m.cloud.keys)
    ka, kb = got.keyframes
    assert (ka.name, ka.order, ka.height_m, kb.contributes()) == ("a", 0, 0.5, False)
    assert np.abs(got.image_of(ka).astype(int) - image).max() < 6
    assert np.array_equal(got.ignore_of(ka), ignore) and got.ignore_of(kb) is None
    assert (got.depth_of(ka)[~ignore] == 2.0).all() and (got.depth_of(ka)[ignore] == 0).all()
    assert np.array_equal(got.feats_of(ka).desc, a.feats.desc)
    got.add(_view(_flat(2.0), name="c"))
    assert (got.keyframes[2].id, got.keyframes[2].order) == ("k000002", 2)
    assert got.witness("k000009") is None


def test_a_place_is_carved_but_for_what_later_keyframes_show_there(tmp_path: Path) -> None:
    """map.md §3, §5: the thing is back in the third view, after the second saw its place empty,
    and gone again in the last: the second clears nothing of it, the last all."""
    thing = _flat(3.0)
    thing[36:60, 52:76] = 1.5
    box = Box(np.array([0.0, 0.0, 1.5]), np.array([0.5, 0.5, 0.2]), 0.0)
    m = FusedMap(tmp_path)
    _fuse(m, thing)
    _fuse(m, _flat(3.0))
    _fuse(m, thing)
    away = np.diag([-1.0, 1.0, -1.0, 1.0])
    xyz = _fuse(m, _flat(3.0), away)  # one that looks the other way shows nothing here
    there = int((abs(xyz[:, 2] - 1.5) < 0.05).sum())

    def carved(by: str, shown: bool = True) -> int:
        w = m.witness(by)
        assert w is not None
        return int(ObjectMap(m.root).carve([Struck(box, [w])] * 2, xyz,
                                           m.shown_after() if shown else None).sum())

    assert there > 50 and carved("k000001", shown=False) > 0.8 * there
    assert carved("k000001") == 0
    assert m.shown_after()([], np.zeros((0, 3))).shape == (0, 0)
    m.add(_view(_flat(3.0)))
    assert carved("k000004") > 0.8 * there
