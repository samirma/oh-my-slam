"""What several views of one place leave in the cloud (map.md §3 "What a later observation
does", README "Views of one surface"), and where the map's up comes from (§1)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an

K = Intrinsics(100.0, 100.0, 64.0, 48.0, 128, 96)
IMAGE = np.zeros((96, 128, 3), np.uint8)
FINE = Intrinsics(400.0, 400.0, 64.0, 48.0, 128, 96)


def _at(z: float) -> np.ndarray:
    """A camera moved ``z`` metres along its viewing direction."""
    T = np.eye(4)
    T[2, 3] = z
    return T


def _fuse(m: an.AnchoredMap, depth: np.ndarray, T: np.ndarray | None = None,
          multi_view: bool = True, image: np.ndarray = IMAGE, solve_m: float | None = None,
          K_grid: Intrinsics = K) -> np.ndarray:
    """The cloud's points once a view with ``depth`` is fused."""
    kf = an.Keyframe(f"k{len(m.keyframes):06d}", "a", "cam", K_grid, np.eye(4) if T is None else T,
                     0.01, 0.1, "fused", None, "mono", multi_view=multi_view)
    if solve_m is not None:
        m.record_placement(kf, an.Placement("a", "registered", None, kf.T, 0.9, 0.1,
                                            solve_m=solve_m))
    m._fuse(image, None, kf, depth.astype(np.float32), K_grid)
    return m.cloud.points()


def _flat(z: float) -> np.ndarray:
    return np.full((96, 128), z)


def test_what_crossed_an_empty_street_is_removed(tmp_path: Path) -> None:
    """Behind the pedestrian the second photo sees a background past its fusion range: it was
    no evidence of free space, and every copy of the pedestrian stayed."""
    m = an.AnchoredMap(tmp_path)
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
    m = an.AnchoredMap(tmp_path)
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
        m = an.AnchoredMap(tmp_path / str(len(list(tmp_path.iterdir()))))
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
    m = an.AnchoredMap(tmp_path)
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
    m = an.AnchoredMap(tmp_path)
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
    m = an.AnchoredMap(tmp_path)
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
        m = an.AnchoredMap(tmp_path / str(solve_m))
        n = len(_fuse(m, _flat(3.0)))
        P = _fuse(m, _flat(3.3), solve_m=solve_m)
        assert bool((abs(P[:, 2] - 3.0) < 0.05).sum() == n) is kept


def test_a_wall_seen_aslant_is_not_cut_by_its_own_slope(tmp_path: Path) -> None:
    """The depth of a slanted wall changes by more than the noise from pixel to pixel; a pose
    two pixels off must not carve it."""
    m = an.AnchoredMap(tmp_path)
    slant = np.tile(np.linspace(4.0, 9.0, 128), (96, 1))
    n = len(_fuse(m, slant))
    T = np.eye(4)
    T[:3, :3] = an.exp_so3(np.array([0.0, 0.02, 0.0]))
    assert len(_fuse(m, slant, T)) >= n


def test_far_surfaces_keep_every_pixel(tmp_path: Path) -> None:
    """At the stride a wall 20 m away is a grid of dots 40 cm apart here."""
    near, far = an.AnchoredMap(tmp_path / "a"), an.AnchoredMap(tmp_path / "b")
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
    pts = _fuse(an.AnchoredMap(tmp_path / "a"), depth)
    steps = np.unique(np.round(pts[:, 2], 2))
    assert np.diff(steps)[1:-1].max() < 0.07  # but at the photo's border
    assert len(pts) < 0.6 * np.count_nonzero(depth)
    # a depth image keeps the stride
    assert len(_fuse(an.AnchoredMap(tmp_path / "b"), depth, multi_view=False)) <= 48 * 64


def test_single_images_of_one_wall_draw_it_once(tmp_path: Path) -> None:
    """One wall in three photos taken from one place, their monocular scales 6 % apart: within
    the tolerance, three walls before. A real change is still drawn."""
    m = an.AnchoredMap(tmp_path)
    n = len(_fuse(m, _flat(2.0), multi_view=False))
    for scale in (1.06, 0.94):
        P = _fuse(m, _flat(2.0 * scale), multi_view=False)
    assert len(P) == n and np.allclose(P[:, 2], 2.0, atol=0.02)
    moved = _flat(2.0)
    moved[30:60, 40:80] = 1.0  # something new stands in front of it
    assert (abs(_fuse(m, moved, multi_view=False)[:, 2] - 1.0) < 0.02).any()


def test_the_viewing_distances_are_kept_with_the_cloud(tmp_path: Path) -> None:
    m = an.AnchoredMap(tmp_path / "m")
    _fuse(m, _flat(4.0))
    path = tmp_path / "cloud.npz"
    m.cloud.save(path)
    got = an.Cloud.load(path)
    assert np.array_equal(got.near, m.cloud.near) and (got.near >= 3.9).all()
    # a cloud stored before they were kept: not known
    with np.load(path) as z:
        old = {k: z[k] for k in z.files if k != "near"}
    np.savez(path, **old)
    assert not an.Cloud.load(path).near.any()
    assert an.Cloud.load(path).near.shape == (len(got.keys), 2)


def _tilted(deg: float) -> np.ndarray:
    """The up direction leaning ``deg`` toward x."""
    a = math.radians(deg)
    return np.array([math.sin(a), 0.0, math.cos(a)])


def _new_map(root: Path, floor_deg: float, ups: list[float]) -> an.AnchoredMap:
    """A new camera-only map: cameras 1.5 m above a floor leaning ``floor_deg``, the images'
    gravity leaning ``ups`` in the map frame (the origin's is +z)."""
    m = an.AnchoredMap(root)
    m.created_with = "none"
    m.begin_job()
    look = an.first_camera(None)
    for i in range(len(ups) + 1):
        T = look.copy()
        T[0, 3] = 0.1 * i
        m.keyframes.append(an.Keyframe(f"k{i:06d}", f"{i}", "cam", K, T, 0.01, 0.1, "fused",
                                       None, "mono"))
        if i:
            m.ups[f"k{i:06d}"] = T[:3, :3].T @ _tilted(ups[i - 1])
    x, y = (a.ravel() for a in np.meshgrid(np.arange(-3, 3, 0.05), np.arange(-3, 3, 0.05)))
    z = -1.5 - np.tan(math.radians(floor_deg)) * x
    m.cloud.add(np.column_stack([x, y, z]), np.zeros((len(x), 3)))
    return m


def _leans(m: an.AnchoredMap) -> float:
    """How far the first camera's up turned (deg): the correction ``_level`` applied."""
    before = [k.T.copy() for k in m.keyframes]
    m._level([])
    R = m.keyframes[0].T[:3, :3] @ before[0][:3, :3].T
    return math.degrees(math.acos(min(1.0, float(R[2, 2]))))


def test_a_sloping_street_does_not_tilt_the_map(tmp_path: Path) -> None:
    """Forty images say the first one's up is right; the largest plane below them climbs 4 deg.
    The map turned onto it (3.6 deg on a street, 8 on a window sill's room)."""
    m = _new_map(tmp_path, 4.0, [0.2, -0.3, 0.1, 0.4] * 10)
    assert _leans(m) < 0.5


def test_every_image_s_gravity_corrects_the_first_one_s(tmp_path: Path) -> None:
    """The first image's gravity is 5 deg off, as 40 others say but for some wild ones."""
    m = _new_map(tmp_path, 15.0, [5.0] * 30 + [40.0] * 10)
    assert _leans(m) == pytest.approx(5.0, abs=0.5)


def test_the_floor_plane_refines_a_gravity_it_agrees_with(tmp_path: Path) -> None:
    m = _new_map(tmp_path, 2.0, [1.6, 1.5, 1.4] * 12)
    assert _leans(m) == pytest.approx(2.0, abs=0.1)


def test_clutter_does_not_tilt_the_map(tmp_path: Path) -> None:
    """The largest plane below the cameras is what lies on a desk: which of its points are
    sampled decides its tilt. One that happened to pass turned an office by 2.7 deg."""
    m = _new_map(tmp_path, 0.0, [0.0] * 3)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-0.6, 0.6, (2, 20000))
    m.cloud = an.Cloud()
    m.cloud.add(np.column_stack([x, y, rng.uniform(-1.35, -1.15, 20000)]), np.zeros((20000, 3)))
    assert _leans(m) == 0.0


def test_a_stored_map_is_never_levelled_again(tmp_path: Path) -> None:
    m = _new_map(tmp_path, 4.0, [])
    assert m.levels()
    m.begin_job()
    assert not m.levels()
