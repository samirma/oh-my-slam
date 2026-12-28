"""The texture-aliasing guards of registration (depth consistency, floor points) and the floor rule
of locate (map.md §2, api.md §6)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import relocalize as rl
from oh_my_slam.mapping.anchored import AnchoredMap, FrameIn, Placement

K = Intrinsics(300.0, 300.0, 320.0, 240.0, 640, 480)
TILE = np.array([0.6, 0.0, 0.0])  # the floor texture repeats every 0.6 m along x
DATA = Path(__file__).resolve().parents[1] / "data" / "aliasing"


def cam(c: tuple[float, float, float], yaw_deg: float = 0.0, pitch_deg: float = 25.0
        ) -> np.ndarray:
    """A camera at ``c`` looking along yaw, pitched down (optical frame: x right, y down)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    z = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    x = np.array([math.sin(y), -math.cos(y), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = c
    return T


A = cam((0.0, 0.0, 0.5))


def project(T: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc = (X - T[:3, 3]) @ T[:3, :3]
    return pc[:, :2] / pc[:, 2:3] * [K.fx, K.fy] + [K.cx, K.cy], pc[:, 2]


def scene(rng: np.random.Generator, floor: int = 200, wall: int = 40
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A tiled floor and a wall seen from ``A``: the pixels, the map points they are matched to
    (each floor pixel to the same texture one tile further: a pose 0.6 m ahead explains them all)
    and which are floor."""
    F = np.column_stack([rng.uniform(1.0, 2.5, floor), rng.uniform(-0.6, 0.6, floor),
                         np.zeros(floor)])
    W = np.column_stack([np.full(wall, 3.0), rng.uniform(-0.8, 0.8, wall),
                         rng.uniform(0.2, 0.9, wall)])
    X = np.vstack([F, W])
    uv, z = project(A, X)
    ok = (z > 0) & (uv[:, 0] > 0) & (uv[:, 0] < K.width) & (uv[:, 1] > 0) & (uv[:, 1] < K.height)
    is_floor = np.arange(len(X)) < floor
    matched = np.where(is_floor[:, None], X + TILE, X)
    return uv[ok], matched[ok], is_floor[ok]


def ref_keyframe(c: tuple[float, float, float] = (-0.3, 0.0, 0.5)) -> an.Keyframe:
    return an.Keyframe("k000000", "r", "cam", K, cam(c), 0.01, 0.1, "mono", 1.0, 1.5)


def mapper(tmp_path: Path, floor: bool = True) -> AnchoredMap:
    m = AnchoredMap(tmp_path / "m")
    m.scale.source, m.scale.sigma_rel = "camera_height", 0.05
    m.floor_z, m.floor_z_sigma = (0.0, 0.0) if floor else (None, 0.0)
    return m


def corr_of(uv: np.ndarray, X: np.ndarray, ref: an.Keyframe) -> Any:
    return an._Corr(uv.astype(np.float64), X, an.unit(X - ref.centre), np.zeros(len(uv), np.intp))


def image_pose(m: AnchoredMap, uv: np.ndarray, X: np.ndarray,
               own: tuple[np.ndarray, Intrinsics, str] | None = None) -> Any:
    ref = ref_keyframe()
    f = FrameIn("q", "cam", np.zeros((K.height, K.width, 3), np.uint8), K)
    if own is not None:
        grid, Kg, kind = own
        if kind == "sensor":
            f.depth = grid
        else:  # at the map's scale k 1
            f.mono = lambda: (grid, Kg, None, None)
    feats = an.Features(uv.astype(np.float32), np.zeros((len(uv), 128), np.uint8))
    return m._image_pose(f, feats, corr_of(uv, X, ref), [ref])


# -- floor points ------------------------------------------------------------------------------


def test_floor_points_band() -> None:
    X = np.array([[0.0, 0.0, 0.05], [0.0, 0.0, 0.1], [np.nan, np.nan, np.nan], [0, 0, -0.2]])
    assert not an.floor_points(X, None).any()
    assert an.floor_points(X, (0.0, 0.0)).tolist() == [True, False, False, False]
    # a point's own height sigma widens its band: 3 x 0.07 = 0.21
    assert an.floor_points(X, (0.0, 0.0), 0.07).tolist() == [True, True, False, True]
    assert rl.floor_points(X[[0, 1]], (0.0, 0.0)).tolist() == [True, False]
    assert not rl.floor_points(X, None).any()


def test_aliased_floor_never_places_a_frame_alone(tmp_path: Path) -> None:
    """A tiled floor matched one tile off places the frame 0.6 m ahead on 200 inliers; with a map
    floor that fit has no off-floor inlier and the fit on the wall alone is the frame's pose."""
    uv, X, is_floor = scene(np.random.default_rng(1))
    got = image_pose(mapper(tmp_path, floor=False), uv, X)
    assert got is not None and got.floor_share is None  # no map floor: no floor share
    assert np.linalg.norm(got.solve.c - (A[:3, 3] + TILE)) < 0.02  # the alias wins without the guard
    got = image_pose(mapper(tmp_path), uv, X)
    assert got is not None
    assert got.method == "pnp" and np.linalg.norm(got.solve.c - A[:3, 3]) < 0.02
    assert got.inliers >= an.MIN_INLIERS and got.floor_share == 0.0
    assert len(got.corr.uv) == int((~is_floor).sum())  # fitted on the off-floor matches


def test_a_floor_only_fit_is_no_pose(tmp_path: Path) -> None:
    uv, X, _ = scene(np.random.default_rng(2), wall=0)
    assert image_pose(mapper(tmp_path, floor=False), uv, X) is not None
    assert image_pose(mapper(tmp_path), uv, X) is None


def test_a_correct_mixed_fit_keeps_its_floor_inliers(tmp_path: Path) -> None:
    """Floor points that agree with the off-floor ones support the pose: the share reports them."""
    uv, X, is_floor = scene(np.random.default_rng(3))
    X = np.where(is_floor[:, None], X - TILE, X)  # the floor matched to its own texture
    got = image_pose(mapper(tmp_path), uv, X)
    assert got is not None and np.linalg.norm(got.solve.c - A[:3, 3]) < 0.02
    assert got.floor_share is not None and got.floor_share > 0.7


def test_the_mapper_floor_follows_a_references_own_scale(tmp_path: Path) -> None:
    """A monocular reference lifted at k twice its own floor-check scale puts its floor at
    c_z - 2 x its height: those points are floor points."""
    m = mapper(tmp_path)
    k = ref_keyframe()
    k.k_used, k.floor_factor = 0.5, 1.0  # lifted at k / k_used = 2 x its own scale
    assert m._floor_ratio(k) == pytest.approx(2.0)
    refs = m._refs([k])
    X = np.array([[1.0, 0.0, 0.5 - 2 * 0.5], [1.0, 0.0, 0.0], [1.0, 0.0, 0.3]])
    assert m._on_floor(X, np.zeros(3, np.intp), refs).tolist() == [True, False, False]
    sensor = ref_keyframe()
    sensor.depth_kind = "sensor"
    assert m._floor_ratio(sensor) == 1.0 and m._floor_ratio(ref_keyframe()) == 1.0
    assert not mapper(tmp_path, floor=False)._on_floor(X, np.zeros(3, np.intp), refs).any()
    plain = an.Refs(refs.c, refs.scale_sigma, refs.median)  # defaults: ratio 1, point floor
    assert m._on_floor(X, np.zeros(3, np.intp), plain).tolist() == [False, True, False]


# -- depth consistency -------------------------------------------------------------------------


def test_depth_consistency_drops_and_rejects() -> None:
    pred = np.full(40, 1.0)
    keep, whole = an.depth_consistency(pred.copy(), pred, np.full(40, 0.05))
    assert keep.all() and whole
    own = pred.copy()
    own[:5] = 3.0  # five inliers far from their predicted depth
    own[5] = np.nan  # one without own depth stays
    keep, whole = an.depth_consistency(own, pred, np.full(40, 0.05))
    assert keep.tolist() == [False] * 5 + [True] * 35 and whole
    keep, whole = an.depth_consistency(pred * 2.0, pred, np.full(40, 0.05))
    assert not keep.any() and not whole  # a 2 x panel: inconsistent as a whole
    keep, whole = an.depth_consistency(pred * 2.0, pred, np.full(40, 0.05), free_scale=True)
    assert keep.all() and whole  # a monocular frame's own scale is free
    keep, whole = an.depth_consistency(pred[:5] * 2.0, pred[:5], np.full(5, 0.05))
    assert whole  # too few to judge the whole fit


def _panel(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A wall seen from ``A``, matched truly, and ``A``'s depth image of it."""
    W = np.column_stack([np.full(120, 3.0), rng.uniform(-1.2, 1.2, 120),
                         rng.uniform(0.1, 1.2, 120)])
    uv, _ = project(A, W)
    u, v = np.meshgrid(np.arange(K.width) + 0.0, np.arange(K.height) + 0.0)
    d = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u)], -1) @ A[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (3.0 - A[0, 3]) / d[..., 0]
    grid = np.where(np.isfinite(t) & (t > 0), t, 0.0).astype(np.float32)
    return uv, W, grid


def test_a_frame_whose_own_depth_contradicts_the_fit_has_no_pose(tmp_path: Path) -> None:
    uv, W, grid = _panel(np.random.default_rng(4))
    m = mapper(tmp_path, floor=False)
    got = image_pose(m, uv, W, (grid, K, "sensor"))
    assert got is not None and got.inliers == len(uv)
    assert image_pose(m, uv, W, (grid * 2.0, K, "sensor")) is None
    # a monocular frame: its depth's shape is tested, not its scale (the floor check's)
    got = image_pose(m, uv, W, (grid * 2.0, K, "mono"))
    assert got is not None and got.inliers == len(uv)
    # a few inliers its depth contradicts are left out; too many leave no pose
    bad = grid.copy()
    left = uv[:, 0] < 120
    bad[:, :120] *= 3.0
    got = image_pose(m, uv, W, (bad, K, "sensor"))
    assert got is not None and got.inliers <= len(uv) - int(left.sum()) + 2
    assert image_pose(m, uv[:20], W[:20], (np.where(np.arange(K.width) < 600, grid * 3,
                                                    grid).astype(np.float32), K, "sensor")) is None


def _twin_of(m: AnchoredMap, keep: Any, shift: np.ndarray | None = None) -> None:
    """``depth_confirms`` picking a twin: the same pose on the correspondences ``keep`` takes."""
    def confirms(f: Any, s: Any, ref_of: Any, cands: Any, corr: Any, feats: Any) -> Any:
        sel = keep(corr)
        sub = (corr.uv[sel], corr.X[sel], corr.d[sel], corr.kf[sel])
        c = s.c if shift is None else s.c + shift
        return an.dataclasses.replace(s, c=c, inliers=np.ones(int(sel.sum()), bool)), sub

    m.depth_confirms = confirms  # type: ignore[method-assign]


def test_a_twin_passes_the_guards_too(tmp_path: Path) -> None:
    uv, X, is_floor = scene(np.random.default_rng(3))
    X = np.where(is_floor[:, None], X - TILE, X)  # a correct mixed fit
    m = mapper(tmp_path)
    _twin_of(m, lambda c: np.ones(len(c.uv), bool))
    got = image_pose(m, uv, X)
    assert got is not None and got.floor_share is not None and got.floor_share > 0.7
    # a twin resting on the floor alone
    _twin_of(m, lambda c: c.X[:, 2] < 0.05, TILE)
    assert image_pose(m, uv, X) is None


def test_locate_points_are_at_each_keyframes_own_scale(tmp_path: Path) -> None:
    """The locate index lifts content depth (a monocular keyframe's own floor-check scale): a
    floor seen 0.5 m below a camera stays on the floor, where registration's lifting at k (twice
    the keyframe's own scale here) puts it 0.5 m lower (api.md §6 "Floor points")."""
    from oh_my_slam.service.backend import read_anchored

    m = AnchoredMap(tmp_path / "map")
    k = ref_keyframe((0.0, 0.0, 0.5))
    k.k_used, k.floor_factor, k.K_grid = 0.5, 1.0, K
    m.keyframes = [k]
    m.scale.k = 1.0
    m.save()
    grid = np.full((K.height, K.width), 0.5 / math.sin(math.radians(25.0)), np.float32)
    np.save(m.root / an.KF_DIR / f"{k.id}.depth.npy", grid.astype(np.float16))
    centre = np.array([[K.cx, K.cy]], np.float32)  # the optical axis: down 25 deg to the floor
    content = read_anchored(m.root).depth(k.id)
    assert content is not None
    on = rl.keyframe_points(centre, K.K(), content, k.T)
    assert abs(float(on[0, 2])) < 0.01 and rl.floor_points(on.astype(np.float64), (0.0, 0.0))[0]
    lifted = rl.keyframe_points(centre, K.K(), m.depth_of(k.id), k.T)
    assert float(lifted[0, 2]) == pytest.approx(-0.5, abs=0.01)


def test_own_depth_sources(tmp_path: Path) -> None:
    m = mapper(tmp_path)
    m.scale.k = 2.0
    rgb = np.zeros((4, 4, 3), np.uint8)
    f = FrameIn("a", "c", rgb, K)
    assert m._own_depth(f) is None
    d = np.ones((4, 4), np.float32)
    f.mono = lambda: (d, K, None, None)
    grid, _, kind = m._own_depth(f)  # type: ignore[misc]
    assert kind == "mono" and float(grid[0, 0]) == 2.0
    f.depth = d * 3
    assert m._own_depth(f)[2] == "sensor"  # type: ignore[index]
    assert m._kind_scale_sigma("sensor") == an.SENSOR_SCALE_SIGMA_REL
    assert m._kind_scale_sigma("mono") == 0.05
    m.scale.source = "monocular"
    assert m._kind_scale_sigma("mono") == an.MONOCULAR_REGISTRATION_SIGMA_REL


# -- locate ------------------------------------------------------------------------------------


def _index(rng: np.random.Generator, wall: int = 40, floor: bool = True, alias: bool = True
           ) -> tuple[rl.Index, rl.Query]:
    uv, X, is_floor = scene(rng, wall=wall)
    if not alias:
        X = np.where(is_floor[:, None], X - TILE, X)
    desc = rng.integers(0, 256, (len(uv), 128)).astype(np.uint8)
    kfs = []
    for j, c in enumerate(((-0.2, 0.15, 0.5), (-0.2, -0.15, 0.5))):
        T = cam(c)
        sel = np.arange(len(uv)) % 2 == j
        kuv, _ = project(T, X[sel])
        kfs.append(rl.Keyframe(f"k{j}", T, K.K(), kuv.astype(np.float32), desc[sel],
                               X[sel].astype(np.float32)))
    q = rl.Query(uv.astype(np.float32), desc, K.K(), K.width, K.height)
    return rl.Index(kfs, (0.0, 0.0) if floor else None), q


def test_locate_reports_the_off_floor_fit_and_the_alias_as_a_rival() -> None:
    idx, q = _index(np.random.default_rng(5))
    o = rl.locate(q, idx)
    assert o.located and o.T is not None and np.linalg.norm(o.T[:3, 3] - A[:3, 3]) < 0.03
    assert o.ambiguity is not None and o.ambiguity["pos_m"] == pytest.approx(0.6, abs=0.05)
    assert o.floor_share is not None and o.floor_share < 0.2
    idx, q = _index(np.random.default_rng(5), floor=False)
    o = rl.locate(q, idx)
    assert o.T is not None and np.linalg.norm(o.T[:3, 3] - (A[:3, 3] + TILE)) < 0.03
    assert o.floor_share is None


def test_a_failed_pooled_solve_still_tries_the_off_floor_fit(monkeypatch: pytest.MonkeyPatch
                                                             ) -> None:
    """api.md §6 "Floor points": the hypotheses include the off-floor fit even when the pooled
    solve on every correspondence finds no pose."""
    real, calls = rl.pnp, [0]

    def pooled_fails(*a: Any, **k: Any) -> Any:
        calls[0] += 1
        return None if calls[0] == 1 else real(*a, **k)

    monkeypatch.setattr(rl, "pnp", pooled_fails)
    idx, q = _index(np.random.default_rng(5))
    o = rl.locate(q, idx)
    assert o.located and o.T is not None and np.linalg.norm(o.T[:3, 3] - A[:3, 3]) < 0.03
    assert o.floor_share is not None and o.floor_share < 0.2
    for wall, floor in ((0, True), (40, False)):  # nothing off the floor; no floor to leave
        calls[0] = 0
        idx, q = _index(np.random.default_rng(5), wall=wall, floor=floor)
        assert not rl.locate(q, idx).located


def test_a_refinement_that_leaves_the_off_floor_points_is_not_taken(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §6 "Floor points": a pose must stand on points off the floor, the refined one too;
    one that keeps the floor's only is dropped for the pose before its refinement."""
    idx, q = _index(np.random.default_rng(5))

    def to_the_floor(h: rl.Hypothesis, hypothesis: Any, q: rl.Query, uv: np.ndarray,
                     xyz: np.ndarray, *a: Any) -> tuple[rl.Hypothesis, None]:
        T = h.T.copy()
        T[:3, 3] += TILE  # the alias: the floor's matches agree with it
        return hypothesis(T), None

    monkeypatch.setattr(rl, "_refined", to_the_floor)
    o = rl.locate(q, idx)
    assert o.located and o.T is not None and np.linalg.norm(o.T[:3, 3] - A[:3, 3]) < 0.03


def test_locate_on_the_floor_alone_is_no_pose() -> None:
    idx, q = _index(np.random.default_rng(6), wall=0)
    o = rl.locate(q, idx)
    assert not o.located and o.reason is None
    idx, q = _index(np.random.default_rng(6), wall=0, floor=False)
    assert rl.locate(q, idx).located


# -- a client's maps (offline replay on small copies) ------------------------------------------


def _replay(q: str, r: str, tag: str = "") -> Placement:
    meta = json.loads((DATA / f"{tag}meta.json").read_text())
    z = np.load(DATA / f"{tag}{q}_{r}.npz")
    m = AnchoredMap(Path("/nonexistent"))
    m.scale = an.ScaleState(float(meta["scale"]["k"]), meta["scale"]["source"],
                            float(meta["scale"]["sigma_rel"]))
    m.floor_z, m.floor_z_sigma = float(meta["floor_z_m"]), 0.0
    rk = meta["keyframes"][r]
    ref = an.Keyframe(r, rk["name"], rk["camera_id"], Intrinsics.from_dict(rk["K"]),
                      np.asarray(rk["T"], np.float64), rk["sigma_pos_m"], rk["sigma_rot_deg"],
                      "mono", rk["k_used"], rk["median_depth"], floor_factor=rk["floor_factor"],
                      grid_scale=rk["grid_scale"],
                      floor_unjudged=bool(rk.get("floor_unjudged", False)))
    ref.feats = an.Features(z["r_kps"], z["r_desc"])
    ref.kdepth = z["r_kdepth"]
    qk = meta["keyframes"][q]
    Kq = Intrinsics.from_dict(qk["K"])
    Kg = Intrinsics.from_dict(qk["K_grid"]).resized(80, 60)
    own = z["q_depth"].astype(np.float32) / qk["k_used"]
    f = FrameIn(qk["name"], qk["camera_id"], np.zeros((Kq.height, Kq.width, 3), np.uint8), Kq,
                mono=lambda: (own, Kg, None, None))
    return m.place(f, an.Features(z["q_kps"], z["q_desc"]), [ref])


def test_a_view_on_repeating_planks_does_not_register_at_the_wrong_place() -> None:
    """dev_ainex_j3: the later lap frame k000011 matched the start spot's planks (k000002), 0.2 m
    from it; its fit off the floor places it where the lap was, 2.5 m further."""
    pl = _replay("k000011", "k000002")
    assert pl.status == "registered" and pl.T is not None
    assert np.linalg.norm(pl.T[:2, 3] - np.array([-0.18, 2.57])) < 0.3


@pytest.mark.parametrize(("q", "r", "tag"), [
    ("k000013", "k000007", ""), ("k000001", "k000000", "j5_"), ("k000005", "k000004", "j6_"),
    ("k000006", "k000005", "j6_")])
def test_views_of_the_floor_alone_are_no_poses(q: str, r: str, tag: str) -> None:
    """Up to 187 inliers, all but at most 4 on the floor: such a fit places no frame."""
    pl = _replay(q, r, tag)
    assert (pl.status, pl.reason) == ("rejected", "no_overlap")


@pytest.mark.parametrize(("q", "r", "at"), [("k000009", "k000008", (-0.069, 0.732)),
                                            ("k000011", "k000009", (0.041, 1.578))])
def test_an_unjudged_reference_still_lifts_a_pose(q: str, r: str, at: tuple[float, float]) -> None:
    """dev_ainex_j6: the lap frames' references are monocular keyframes the floor check did not
    judge (own scales 1.3-2.0 x k); their depth lifts a later frame's pose, so both register near
    the truth (base positions, the camera a few centimetres off; one reference each)."""
    pl = _replay(q, r, "j6_")
    assert pl.status == "registered" and pl.method == "pnp" and pl.T is not None
    assert np.linalg.norm(pl.T[:2, 3] - np.array(at)) < 0.35


def test_few_features_counts_what_registration_extracts() -> None:
    """api.md §6 ``few_features``: keypoints at registration's contrast threshold; a
    faint texture OpenCV's default contrast barely sees still registers (dev_ainex_j6 k000005: 3
    keypoints at the default, 105 inliers in registration). ``suspicious`` keeps the default."""
    from oh_my_slam.mapping import checks

    rng = np.random.default_rng(0)
    img = np.full((240, 320), 128.0)
    for _ in range(300):  # faint blobs
        x, y = rng.integers(10, 310), rng.integers(10, 230)
        img[y - 2:y + 3, x - 2:x + 3] += rng.choice([-6.0, 6.0])
    rgb = np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    m = checks.measure(rgb)
    assert m.strong is not None and m.features > m.strong and m.features >= checks.FEW_FEATURES
    assert m.suspicious == (m.strong < checks.SUSPECT_FEATURES or m.texture < checks.SUSPECT_TEXTURE)
    assert checks.Measures(500, 0.2, 0.3).suspicious is False  # strong defaults to features
    assert checks.Measures(500, 0.2, 0.3, 10).suspicious is True


def test_a_small_fit_never_recurses(tmp_path: Path) -> None:
    """dev_ainex_e205 replay: a fit below the registration minimum, all off the floor, from a
    frame without depth of its own, was refitted on the same correspondences forever. A fit
    with fewer than ``MIN_INLIERS`` inliers is no pose."""
    uv, X, _ = scene(np.random.default_rng(10), floor=0, wall=40)
    m = mapper(tmp_path)
    ref = ref_keyframe()
    f = FrameIn("q", "cam", np.zeros((K.height, K.width, 3), np.uint8), K)
    feats = an.Features(uv.astype(np.float32), np.zeros((len(uv), 128), np.uint8))
    real = an.refine_pose

    def few(*a: Any, **k: Any) -> Any:
        s, sc = real(*a, **k)
        inl = np.zeros(len(s.inliers), bool)
        inl[:5] = True
        return an.dataclasses.replace(s, inliers=inl), sc

    an.refine_pose = few  # type: ignore[assignment]
    try:
        assert m._image_pose(f, feats, corr_of(uv, X, ref), [ref]) is None
    finally:
        an.refine_pose = real
