"""Geometric registration (``mapping.anchored``) on a ray-cast textured room
(``tests.synth.room``): cold starts, sweeps with and without depth images, the depth scale's
sources and the incremental cloud."""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.core.constants import FLOOR_SIGMA_DEFAULT_M
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import sigmas, standpoint
from oh_my_slam.mapping.anchored import AnchoredMap, Cloud, FrameIn, ScaleState
from tests.synth.room import Room, base_pose, look, render

K = Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240)
ROOM = Room()


@functools.lru_cache(maxsize=256)
def _render(key: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    T = np.array(key).reshape(4, 4)
    return render(ROOM, T, K)


def shot(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _render(tuple(np.round(T, 9).ravel().tolist()))


def mono_of(z: np.ndarray, scale: float = 1.0, up: Any = (0.0, -1.0, 0.0),
            descriptor: Any = None) -> Any:
    d = (z * scale).astype(np.float32)
    return lambda: (d, K, descriptor, None if up is None else np.array(up))


def frame(name: str, T: np.ndarray, *,
          depth: bool = True, mono: float | None = None, height: float | None = None,
          ignore: np.ndarray | None = None, descriptor: Any = None, up: Any = (0.0, -1.0, 0.0),
          rgb: np.ndarray | None = None) -> FrameIn:
    img, z = shot(T)
    return FrameIn(name, "cam", img if rgb is None else rgb, K, z if depth else None,
                   ignore, height, None, None if mono is None else mono_of(z, mono, up, descriptor))


def sweep(step: float, n: int, start: float = 0.0, **kw: Any) -> list[FrameIn]:
    return [frame(f"s{k}", base_pose(start + k * step), **kw) for k in range(n)]


def err(T: np.ndarray, G: np.ndarray) -> tuple[float, float]:
    return an.pose_residual(T, G)


def in_map(m: AnchoredMap, T0: np.ndarray, T: np.ndarray) -> np.ndarray:
    """The room's pose ``T`` in the map frame of ``m``, whose first keyframe stands at ``T0``."""
    out: np.ndarray = m.keyframes[0].T @ np.linalg.inv(T0) @ T
    return out


# -- small pieces ----------------------------------------------------------------------------------


def test_geometry_helpers() -> None:
    R = an.exp_so3(np.array([0.1, -0.2, 0.3]))
    assert np.allclose(R, cv2.Rodrigues(np.array([0.1, -0.2, 0.3]))[0])
    a = np.random.default_rng(0).normal(size=(10, 3))
    assert np.allclose(an.kabsch(a, a @ R.T), R)
    T = an.first_camera((0.0, -1.0, 0.0))
    assert np.allclose(T[:3, 2], [1.0, 0.0, 0.0]) and np.allclose(T[:3, 0], [0.0, -1.0, 0.0])
    assert np.allclose(an.first_camera(None), T)
    assert an.lowest_layer(np.zeros(10), 1.0) is None
    z = np.concatenate([np.full(500, -0.5), np.full(300, 0.4)])
    assert an.lowest_layer(z, 1.0) == pytest.approx(-0.5)


def test_features_and_matching() -> None:
    img, _ = shot(base_pose(0))
    f = an.features(img)
    assert len(f.kps) > 500 and f.desc.dtype == np.uint8
    ign = np.zeros(img.shape[:2], bool)
    ign[:, :160] = True
    assert (an.features(img, ign).kps[:, 0] >= 150).all()
    blank = np.full_like(img, 128)
    assert len(an.features(blank).kps) == 0
    ia, ib = an.match(f.desc, f.desc)
    assert len(ia) > 400 and (f.kps[ia] == f.kps[ib]).all()
    e = an.match(f.desc[:1], f.desc)
    assert len(e[0]) == 0


def test_sample_depth() -> None:
    z = np.full((24, 32), 2.0, np.float32)
    z[:, 16:] = 4.0  # an edge
    z[0, 0] = 0.0
    Kg = K.resized(32, 24)
    uv = np.array([[40.0, 120.0], [-50.0, 0.0], [160.0, 120.0], [300.0, 120.0], [5.0, 5.0]])
    d = an.sample_depth(z, Kg, K, uv)
    assert d[0] == 2.0 and d[3] == 4.0 and np.isnan(d[1]) and np.isnan(d[2]) and np.isnan(d[4])


def _refs(c: np.ndarray, sz: float = 0.03, med: float = 2.0) -> an.Refs:
    return an.Refs(np.asarray(c, float).reshape(1, 3), np.array([sz]), np.array([med]))


def test_refine_pose_and_pnp() -> None:
    rng = np.random.default_rng(1)
    T = base_pose(20)
    X = T[:3, 3] + (rng.uniform(-1, 1, (200, 3)) * [1, 1, 0.3] + [0, 0, 2]) @ T[:3, :3].T
    uv = an._project(T[:3, :3], T[:3, 3], X, K, False) + rng.normal(0, 0.3, (200, 2))
    got = an.pnp(X, uv, K, 2.0)
    assert got is not None
    d = an.unit(X - T[:3, 3])
    ref = np.zeros(200, np.intp)
    s, sc = an.refine_pose(got[0], got[1], uv, X, d, ref, _refs(T[:3, 3]), K)
    assert err(s.T, T)[0] < 0.01 and err(s.T, T)[1] < 0.2 and abs(sc[0] - 1) < 0.01
    sp, sr = s.sigmas()
    assert 0 < sp < 0.05 and 0 < sr < 0.5
    assert an.pnp(X[:5], uv[:5], K, 2.0) is None
    assert an.pnp(rng.normal(size=(50, 3)) + [0, 0, 5], rng.uniform(0, 300, (50, 2)), K,
                  0.5) is None
    # without depth: directions, the centre held
    nan = np.full_like(X, np.nan)
    r, _ = an.refine_pose(an.exp_so3(np.array([0.02, 0, 0])) @ T[:3, :3], T[:3, 3], uv, nan, d,
                          ref, _refs(T[:3, 3]), K, fix_centre=True)
    assert err(r.T, T)[1] < 0.2
    # points scaled 10 % about their reference: the scale parameter takes its part, the
    # rotation stays
    C = T[:3, 3] + np.array([0.3, 0.0, 0.0])
    f, sc = an.refine_pose(T[:3, :3], T[:3, 3], uv, C + 1.1 * (X - C), d, ref, _refs(C, 0.3), K)
    assert err(f.T, T)[1] < 0.2 and err(f.T, T)[0] < 0.04 and sc[0] == pytest.approx(1.0, abs=0.1)


def test_rotation_ransac() -> None:
    rng = np.random.default_rng(2)
    R = an.exp_so3(np.array([0.0, 0.3, 0.1]))
    b = an.unit(rng.normal(size=(60, 3)))
    got = an.rotation_ransac(b @ R.T, b, 0.01)
    assert got is not None and an.rot_deg(got[0].T @ R) < 0.01
    assert an.rotation_ransac(b[:2], b[:2], 0.01) is None
    same = np.tile([[0.0, 0.0, 1.0]], (5, 1))
    assert an.rotation_ransac(same, same, 0.01) is None  # every pair is degenerate
    assert an.rotation_ransac(an.unit(rng.normal(size=(40, 3))), b[:40], 1e-4) is None


def test_cloud_roundtrip(tmp_path: Path) -> None:
    c = Cloud()
    c.add(np.zeros((0, 3)), np.zeros((0, 3)))
    assert len(c.keys) == 0
    c.add(np.array([[0.001, 0.0, 0.0], [0.003, 0.0, 0.0], [1.0, 1.0, 1.0]]), np.ones((3, 3)))
    c.add(np.array([[0.002, 0.001, 0.001]]), np.ones((1, 3)) * 4)
    assert len(c.keys) == 2 and sorted(c.count.tolist()) == [1, 3]
    c.save(tmp_path / "c.npz")
    d = Cloud.load(tmp_path / "c.npz")
    assert np.allclose(d.points(), c.points())
    assert len(Cloud.load(tmp_path / "none.npz").keys) == 0


def test_scale_state() -> None:
    s = ScaleState()
    s.estimate()
    assert (s.k, s.source) == (1.0, "monocular")
    s.heights = [[0.04, 0.5], [0.04, 0.52, 0.9]]
    s.height_yaws = [0.0, 0.0]
    s.estimate()
    assert s.source == "camera_height" and s.k == pytest.approx(math.sqrt(0.5 * 0.52), rel=1e-3)
    assert ScaleState.from_json(s.to_json()).k == s.k


# -- the map ---------------------------------------------------------------------------------------


def new_map(tmp_path: Path) -> AnchoredMap:
    return AnchoredMap(tmp_path / "m")


def test_a_map_turning_in_place(tmp_path: Path) -> None:
    """The first frame is the origin, level by its gravity; a sweep registers by
    the images alone and the camera height sets the scale."""
    m = new_map(tmp_path)
    T0 = base_pose(0, pitch_deg=0.0)
    first = m.update([frame("a", T0, depth=False, mono=1.3, height=0.5)])[0]
    assert first.status == "registered" and first.method == "origin"
    assert np.allclose(m.keyframes[0].T[:3, 2], [1, 0, 0])
    to_map = m.keyframes[0].T @ np.linalg.inv(T0)
    pls = m.update([frame(f"s{k}", base_pose(30.0 * k, pitch_deg=0.0), depth=False,
                          mono=1.3, height=0.5) for k in range(1, 7)])
    assert all(p.status == "registered" for p in pls)
    for k, p in enumerate(pls, start=1):
        assert err(p.T, to_map @ base_pose(30.0 * k, pitch_deg=0.0))[1] < 1.0
    assert m.scale.source == "camera_height" and m.scale.k == pytest.approx(1 / 1.3, rel=0.05)


def test_a_map_is_levelled_by_its_floor_plane(tmp_path: Path) -> None:
    """map.md §1: +z from gravity and the floor plane. A gravity estimate 3 deg
    off is corrected by the floor the depth sees; the origin camera still looks along +x."""
    T0 = base_pose(0, pitch_deg=0.0)
    up = T0[:3, :3].T @ np.array([0.0, 0.0, 1.0])  # the true up in the optical frame
    a = math.radians(3.0)
    tilted = np.array([up[0], up[1] * math.cos(a) - up[2] * math.sin(a),
                       up[1] * math.sin(a) + up[2] * math.cos(a)])
    m = new_map(tmp_path)
    m.update([frame("a", T0, mono=1.0, up=tuple(tilted))])
    R = m.keyframes[0].T[:3, :3]
    got = R.T @ np.array([0.0, 0.0, 1.0])  # the map's up in the optical frame
    assert math.degrees(math.acos(float(np.clip(got @ up, -1, 1)))) < 0.5
    assert abs(float(R[:3, 2][1])) < 1e-6 and float(R[:3, 2][0]) > 0  # +x on the plane
    # level already, or without a floor: nothing turns
    m2 = new_map(tmp_path / "level")
    m2.update([frame("a", T0, mono=1.0, up=tuple(up))])
    assert np.allclose(m2.keyframes[0].T, an.first_camera(tuple(up)), atol=1e-3)
    m3 = new_map(tmp_path / "nofloor")
    m3.update([frame("a", T0, depth=False, rgb=np.full((K.height, K.width, 3), 9,
                                                                np.uint8))])
    assert np.allclose(m3.keyframes[0].T, an.first_camera(None))
    assert len(an.Cloud().rotated(np.eye(3)).keys) == 0


def test_cold_start_sweep_with_depth(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    up = base_pose(0)[:3, :3].T @ [0.0, 0.0, 1.0]  # the gravity its image shows
    first = m.update([frame("a0", base_pose(0), mono=1.0, up=up)])
    assert first[0].status == "registered" and first[0].method == "origin"
    pls = m.update(sweep(30.0, 11))
    # s0 stands where a0 does: a pose duplicate of it (api.md §4)
    assert (pls[0].status, pls[0].reason, pls[0].duplicate_of) == ("rejected", "duplicate", "a0")
    assert [p.status for p in pls[1:]] == ["registered"] * 10
    for k, p in enumerate(pls):
        if k == 0:
            continue
        assert p.T is not None
        e = err(p.T, in_map(m, base_pose(0), base_pose(30.0 * k)))
        assert e[0] < 0.02 and e[1] < 0.5, (k, e)
    # from the depth images' residuals against the map (rendered: consistent), with the
    # sensor's own scale error
    src, sig = m.scale_summary()
    assert src == "depth" and an.DEPTH_SENSOR_SIGMA_REL <= sig < an.DEPTH_SIGMA_REL
    floor, pts = m.floor_and_bounds()
    assert floor == pytest.approx(-base_pose(0)[2, 3], abs=0.03) and len(pts) > 1000
    # the state's one floor estimate, with its height sigma (map.md §5): a rendered floor
    z, sigma = m.floor()
    assert z == floor and 0.0 < sigma < 0.02 and len(m.bounds()) == len(pts)
    # a larger plane 1.1 m lower: the lowest large plane is the floor (map.md §6)
    g = np.mgrid[-4.0:4.0:0.02, -4.0:4.0:0.02].reshape(2, -1).T
    lower = np.column_stack([g, np.full(len(g), z - 1.1)])
    m.cloud.add(lower, np.zeros((len(lower), 3)))
    floor, _ = m.floor_and_bounds()
    assert floor == pytest.approx(z - 1.1, abs=0.03)
    m.cloud.drop(m.cloud.points()[:, 2] < z - 1.0)
    m.save()
    again = AnchoredMap.load(m.root)
    assert len(again.keyframes) == 11 and again.keyframes[0].feats is None
    more = again.update([frame("b", base_pose(45))])
    assert more[0].status == "registered" and \
        err(more[0].T, in_map(again, base_pose(0), base_pose(45)))[1] < 0.5


def test_sweep_with_monocular_depth_and_camera_height(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), depth=False, mono=1.2, height=0.5)])
    pls = m.update(sweep(30.0, 6, depth=False, mono=1.2, height=0.5))
    assert pls[0].reason == "duplicate"  # where the origin stands
    assert all(p.status == "registered" for p in pls[1:])
    src, sig = m.scale_summary()
    assert src == "camera_height" and sig < 0.05
    assert m.scale.k == pytest.approx(1 / 1.2, rel=0.05)
    floor, _ = m.floor_and_bounds()
    assert floor is not None and abs(floor) < 0.05  # the cloud fused at the corrected scale


def test_frames_the_images_do_not_place_are_rejected(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0)), frame("a1", base_pose(30))])
    before = [k.T.copy() for k in m.keyframes]
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    # no features at all, with or without its depth image: no_overlap (few_features is only the
    # checks' verdict, api.md §4)
    for depth in (False, True):
        p = m.update([frame("blank", base_pose(10), rgb=blank, depth=depth, mono=1.0)])[0]
        assert (p.status, p.reason, p.T) == ("rejected", "no_overlap", None)
    # a view of what no keyframe saw
    p = m.update([frame("away", base_pose(180))])[0]
    assert (p.status, p.reason) == ("rejected", "no_overlap")
    # nothing of them is stored, and nothing stored moved
    assert [k.name for k in m.keyframes] == ["a0", "a1"]
    assert all(np.array_equal(k.T, T) for k, T in zip(m.keyframes, before, strict=True))


def test_the_descriptors_choose_the_keyframes_a_frame_is_matched_against(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    desc = np.ones(8, np.float32)
    m.update([frame("a0", base_pose(0), descriptor=desc, depth=False, mono=1.0),
              frame("a1", base_pose(30), descriptor=desc * 2, depth=False, mono=1.0)])
    p = m.update([frame("n", base_pose(15), depth=False, mono=1.0, descriptor=desc)])[0]
    assert p.status == "registered" and \
        p.method == "pnp" and err(p.T, in_map(m, base_pose(0), base_pose(15)))[1] < 1.0
    away = m.update([frame("x", base_pose(180), depth=False, mono=1.0,
                           descriptor=desc)])[0]
    assert (away.status, away.reason) == ("rejected", "no_overlap")
    # without a descriptor anywhere: the most recent keyframes
    m2 = new_map(tmp_path / "2")
    m2.update([frame("a0", base_pose(0))])
    q = m2.update([frame("n", base_pose(10))])[0]
    assert q.status == "registered"
    # a descriptor while no keyframe has one: the most recent keyframes
    q2 = m2.update([frame("n2", base_pose(12), depth=False, mono=1.0,
                          descriptor=desc)])[0]
    assert q2.status == "registered"


def test_rotation_only_without_depth(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", look(0, (0.0, 0.0, 0.5)), depth=False)])  # no depth at all
    assert m.keyframes[0].depth_kind == "none" and len(m.cloud.keys) == 0
    p = m.update([frame("r", look(25, (0.0, 0.0, 0.5)), depth=False)])[0]
    assert p.status == "registered" and p.method == "rotation"
    assert err(p.T, in_map(m, look(0, (0.0, 0.0, 0.5)), look(25, (0.0, 0.0, 0.5))))[1] < 0.3
    # at the best-matched keyframe's centre
    q = m.update([frame("q", look(-20, (0.0, 0.0, 0.5)), depth=False)])[0]
    assert q.status == "registered" and q.method == "rotation"
    # its own position sigma: at least the unanchored one; the monocular noise floor (0.15 m) is
    # larger
    assert q.own_sigma_pos() == pytest.approx(max(an.UNANCHORED_SIGMA_POS_M,
                                              sigmas.floor_of(False)[0]), abs=0.005)


def test_a_failed_rotation_places_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                          ) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", look(0, (0.0, 0.0, 0.5)), depth=False)])
    monkeypatch.setattr(an, "rotation_ransac", lambda *a, **k: None)
    assert m.update([frame("q", look(5, (0.0, 0.0, 0.5)), depth=False)])[0].status \
        == "rejected"
    monkeypatch.setattr(an, "rotation_ransac", lambda d, b, t, **k: (
        np.eye(3), np.arange(len(d)) < 5))
    assert m.update([frame("r2", look(25, (0.0, 0.0, 0.5)), depth=False)])[0].status \
        == "rejected"


def test_init_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    f = frame("b", base_pose(20))
    feats = an.features(f.rgb)
    cands = m.candidates_for(None)
    corr = m._correspondences(feats, cands)
    monkeypatch.setattr(an, "pnp", lambda *a, **k: None)
    got = m._init(f, corr, cands)
    assert got is not None and got[3]  # rotation-only at the best-matched keyframe's centre
    monkeypatch.setattr(an, "pnp", lambda X, uv, K_, t, **k: (
        np.eye(3), np.zeros(3), np.arange(len(X)) < 5))
    monkeypatch.setattr(an, "rotation_ransac", lambda *a, **k: None)
    assert m._init(f, corr, cands) is None
    T = base_pose(20)
    monkeypatch.setattr(an, "pnp", lambda X, uv, K_, t, **k: (
        T[:3, :3], T[:3, 3], np.ones(len(X), bool)))
    monkeypatch.setattr(an, "refine_pose", lambda R, c, uv, *a, **k: (an.Solve(
        R, c, np.eye(6), np.zeros(len(uv), bool)), np.ones(1)))
    p = m.update([frame("c", base_pose(25))])[0]
    assert (p.status, p.reason) == ("rejected", "no_overlap")


def test_height_evidence_edges(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    T = base_pose(0)
    _, z = shot(T)
    f = frame("a", T, depth=False, mono=1.0, height=0.0)
    m.add_height_evidence(f, T, z, K)
    f.height_m = 0.5
    m.add_height_evidence(f, T, np.zeros_like(z), K)
    up = look(0, (0.0, 0.0, 0.5), 80.0)  # looking at the ceiling: no floor below
    m.add_height_evidence(f, up, shot(up)[1], K)
    assert m.scale.heights == []
    m.add_height_evidence(f, T, z, K)
    assert m.scale.heights[0][0] == pytest.approx(an.DEFAULT_HEIGHT_SIGMA_M / 0.5)


def test_fusion_ignores_masked_pixels(tmp_path: Path) -> None:
    whole = new_map(tmp_path / "whole")
    whole.update([frame("a0", base_pose(0))])
    m = new_map(tmp_path)
    ign = np.ones((K.height, K.width), bool)
    ign[:, :160] = False  # the right half masked
    m.update([frame("a0", base_pose(0), ignore=ign)])
    n = len(m.cloud.keys)
    assert 0 < n < 0.7 * len(whole.cloud.keys)
    m.update([frame("a2", base_pose(10, 0.05))])
    assert len(m.cloud.keys) > n


def test_an_empty_map_has_no_floor(tmp_path: Path) -> None:
    floor, pts = AnchoredMap(tmp_path / "e").floor_and_bounds()
    assert floor is None and len(pts) == 0
    assert AnchoredMap(tmp_path / "e").floor() == (None, FLOOR_SIGMA_DEFAULT_M)


def test_floor_spread_is_the_floor_points_sigma() -> None:
    rng = np.random.default_rng(3)
    z = np.r_[rng.normal(0.4, 0.01, 5000), rng.uniform(0.6, 2.0, 3000)]
    assert an.floor_spread(z, 0.4) == pytest.approx(0.01, rel=0.35)
    assert an.floor_spread(z[:50], 0.4) == FLOOR_SIGMA_DEFAULT_M  # too few floor points


def test_summary_and_candidates(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    assert m.scale_summary() == ("depth", an.DEPTH_SIGMA_REL)
    # a keyframe far away or facing elsewhere is no candidate
    assert m._near(m.keyframes[0].T) == m.keyframes
    assert m._near(base_pose(180, 10.0, 0.0)) == []


def test_kf_without_features(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    m.update([frame("a0", base_pose(0), rgb=blank)])
    assert len(m.keyframes[0].kdepth) == 0
    m.save()
    m2 = AnchoredMap.load(m.root)
    p = m2.update([frame("a1", base_pose(10), depth=False, mono=1.0)])[0]
    assert (p.status, p.reason) == ("rejected", "no_overlap")
    k = m2.keyframes[0]
    assert standpoint.stored_views(m2, [(k.T[:3, :3], k.centre)]) == []  # nothing to match


def test_an_unmatched_frame_with_few_features_is_no_overlap(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    blank = np.full((K.height, K.width, 3), 120, np.uint8)
    p = m.update([frame("x", base_pose(0), rgb=blank)])[0]
    assert (p.status, p.reason) == ("rejected", "no_overlap")  # few_features: the checks' only


def test_progress_and_timings(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    seen: list[str] = []
    m.update([frame("a0", base_pose(0))], seen.append)
    assert seen and set(m.timings) == {"register", "fuse", "total"}


def test_cv2_rng_seeded() -> None:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3)) + [0, 0, 4]
    T = np.eye(4)
    uv = an._project(T[:3, :3], T[:3, 3], X, K, False)
    a = an.pnp(X, uv, K, 1.0, seed=7)
    b = an.pnp(X, uv, K, 1.0, seed=7)
    assert a is not None and b is not None and np.allclose(a[0], b[0])
    assert cv2.__version__


def test_refine_pose_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(4)
    T = base_pose(0)
    X = T[:3, 3] + (rng.uniform(-1, 1, (50, 3)) + [0, 0, 3]) @ T[:3, :3].T
    uv = an._project(T[:3, :3], T[:3, 3], X, K, False)
    d = an.unit(X - T[:3, 3])
    ref = np.zeros(50, np.intp)
    monkeypatch.setattr(an, "GN_ITERATIONS", 1)
    s, _ = an.refine_pose(T[:3, :3], T[:3, 3] + 0.05, uv, X, d, ref, _refs(T[:3, 3]), K)
    assert err(s.T, T)[0] < 0.05
    monkeypatch.undo()
    s, _ = an.refine_pose(T[:3, :3], T[:3, 3], rng.uniform(0, 300, (50, 2)), X, d, ref,
                          _refs(T[:3, 3]), K)
    assert s.inliers.sum() < 10


def test_suspicious_frames_too_close_by_their_monocular_depth(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    near = frame("near", base_pose(10), depth=False, mono=0.05)
    near.check_close = True
    ok = frame("ok", base_pose(20), depth=False, mono=1.0)
    ok.check_close = True
    pls = m.update([near, ok])
    # this well registered, a frame is never rejected for distance alone (api.md §4)
    assert pls[0].status == "registered" and pls[0].inliers >= an.TOO_CLOSE_INLIERS
    assert pls[1].status == "registered"
    monkeypatch.setattr(an, "TOO_CLOSE_INLIERS", 10 ** 6)
    near2 = frame("near2", base_pose(15), depth=False, mono=0.05)
    near2.check_close = True
    p = m.update([near2])[0]
    assert (p.status, p.reason) == ("rejected", "too_close")  # its scene distance reported
    assert p.scene_m is not None and p.scene_m < an.TOO_CLOSE_M


def test_a_too_close_origin_gives_way_to_the_next_frame(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    # the origin is tried in canonical order (map.md §2): the too-close "a0" first
    near = frame("a0", base_pose(0), depth=False, mono=0.05)
    near.check_close = True
    pls = m.update([near, frame("a1", base_pose(10))])
    assert (pls[0].status, pls[0].reason) == ("rejected", "too_close")
    assert pls[0].scene_m is not None
    assert pls[1].method == "origin" and [k.name for k in m.keyframes] == ["a1"]
    m2 = new_map(tmp_path / "m2")
    pls = m2.update([near])
    assert [(p.status, p.reason) for p in pls] == [("rejected", "too_close")]
    assert m2.keyframes == [] and len(m2.cloud.keys) == 0
    # a later update's first frame that passes becomes the origin
    p = m2.update([frame("a1", base_pose(10))])[0]
    assert (p.status, p.method) == ("registered", "origin")


def test_depth_alignment() -> None:
    T = base_pose(0)
    _, z = shot(T)
    uv = np.stack(np.meshgrid(np.arange(20, 300, 20.0), np.arange(20, 220, 20.0)), -1).reshape(-1, 2)
    X = T[:3, 3] + (an.rays(K, uv) * an.sample_depth(z, K, K, uv)[:, None]) @ T[:3, :3].T
    ok = np.isfinite(X).all(axis=1)
    assert an.depth_alignment(T, X[ok], uv[ok], z * 0.8, K, K) == pytest.approx(1.25, rel=1e-3)
    assert an.depth_alignment(T, X[ok][:5], uv[ok][:5], z, K, K) is None
    assert an.depth_alignment(T, X[ok], uv[ok], np.zeros_like(z), K, K) is None
    assert an.depth_alignment(T, X[ok], uv[ok], z * 0.2, K, K) is None


def test_a_disagreeing_monocular_depth_is_kept_as_it_is(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), depth=False, mono=1.0)])
    monkeypatch.setattr(an, "depth_alignment", lambda *a: None)
    assert m.update([frame("b", base_pose(20), depth=False, mono=1.0)])[0].status == "registered"


def test_floor_candidates_and_the_vote() -> None:
    """Each frame offers its horizontal planes; the frames vote for the floor: a counter seen
    by one frame, or a lower floor seen through a door, does not win."""
    rng = np.random.default_rng(5)

    def plane(h: float, n: int) -> np.ndarray:
        return np.column_stack([rng.uniform(-2, 2, n), rng.uniform(0.5, 4, n),
                                np.full(n, -h) + rng.normal(0, 0.002, n)])

    wall = np.column_stack([rng.uniform(-2, 2, 3000), np.full(3000, 3.0),
                            rng.uniform(-0.6, 1.0, 3000)])
    pts = np.vstack([plane(0.5, 4000), plane(0.2, 1500), wall])
    c = an.floor_candidates(pts)
    assert c[0] == pytest.approx(0.5, abs=0.01) and any(abs(h - 0.2) < 0.01 for h in c)
    assert an.floor_candidates(wall[:100]) == []
    assert an.horizontal_plane(plane(0.5, 50), 0.5) is None
    assert an.floor_candidates(np.column_stack([wall[:, :2], -np.abs(wall[:, 2]) - 0.1])) == []
    s = ScaleState(heights=[[0.04, 1.0, 2.5], [0.04, 1.02], [0.04, 0.98, 0.4], [0.04, 3.0]],
                   height_yaws=[0.0] * 4)
    s.estimate()
    assert s.source == "camera_height" and s.k == pytest.approx(1.0, abs=0.03)


def test_keyframe_images_and_depth_are_kept(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), depth=False, mono=1.0)])
    m.save()
    again = AnchoredMap.load(m.root)
    kid = again.keyframes[0].id
    p = again.image_path(kid)
    assert p is not None and cv2.imread(str(p)).shape == (K.height, K.width, 3)
    d = again.depth_of(kid)
    assert d is not None and d.shape == (K.height, K.width) and again.keyframes[0].K_grid == K
    again.scale.k *= 2.0  # a monocular keyframe's depth follows the map's depth scale
    assert np.allclose(again.depth_of(kid), 2.0 * d, rtol=1e-3)
    assert again.depth_of("nope") is None and again.image_path("nope") is None
    (again.root / an.KF_DIR / f"{kid}.depth.npy").unlink()
    assert again.depth_of(kid) is None


def test_keyframes_load_once_across_threads(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dry run places frames on several threads against a map loaded from disk: a keyframe's
    features are never seen without its keypoint depths (they load under a lock, features
    last)."""
    import threading
    import time as _time

    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0)), frame("a1", base_pose(30))])
    m.save()
    real = np.lib.npyio.NpzFile.__getitem__

    def slow(self: Any, key: str) -> Any:
        if key == "kdepth":
            _time.sleep(0.05)  # widen the window between features and depths
        return real(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", slow)
    m2 = AnchoredMap.load(m.root)
    fs = [frame(f"n{k}", base_pose(5 + 3 * k)) for k in range(6)]
    feats = [an.features(f.rgb, f.ignore) for f in fs]
    out: list[Any] = [None] * len(fs)

    def one(k: int) -> None:
        out[k] = m2.place(fs[k], feats[k], m2.candidates_for(None))

    threads = [threading.Thread(target=one, args=(k,)) for k in range(len(fs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [p.status for p in out] == ["registered"] * len(fs)
    # the lock's second look: another thread loaded it meanwhile
    k0 = AnchoredMap.load(m.root).keyframes[0]
    m3 = AnchoredMap.load(m.root)

    class Loaded:
        def __enter__(self) -> None:
            k0.feats = an.Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))

        def __exit__(self, *a: Any) -> None:
            return None

    m3._kf_lock = Loaded()  # type: ignore[assignment]
    m3._load_kf(k0)
    assert k0.kdepth is None and k0.feats is not None and not len(k0.feats.kps)


def test_duplicate_test_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pose duplicate without features is the pose alone; an image without features
    agrees with nothing; a candidate without features is no duplicate; correspondences on no
    keyframe are no depth evidence; a sensor keyframe whose depth disagrees as a whole adds no
    residual; a map with a camera height and no plane keeps the floor at 0."""
    T = base_pose(0)
    feats = an.features(shot(T)[0])
    cands = [("k", "cam", T, lambda: None)]
    assert an.duplicate_among("cam", T, None, cands) == "k"
    assert an.duplicate_among("cam", T, feats, cands) is None
    empty = an.Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    assert not an.images_agree(empty, feats)
    assert not AnchoredMap._on_sensor([], np.zeros(0, np.intp))
    m = new_map(tmp_path)
    monkeypatch.setattr(an, "depth_alignment", lambda *a, **k: None)
    m.update([frame("a0", base_pose(0)), frame("a1", base_pose(20))])
    assert "sensor" not in m.scale.depth_residuals
    c = new_map(tmp_path / "c")
    c.origin_height_m = 0.5
    c.cloud.add(np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]), np.zeros((2, 3)))
    monkeypatch.setattr(an, "floor_candidates", lambda *a, **k: [])
    assert c.floor()[0] == 0.0
