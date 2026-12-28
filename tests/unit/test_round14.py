"""Round 14: the per-frame floor check (sensor and monocular), the sent camera height as a z
measurement of the registration, a robust ``floor_sigma_m`` and a floor band tested on the
surface's height."""

from __future__ import annotations

import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import navgrid
from oh_my_slam.mapping.anchored import AnchoredMap, FrameIn, Keyframe
from oh_my_slam.service.derived import _occupies
from tests.synth.room import Room, base_pose, look, render
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import (
    CAM,
    client,  # noqa: F401
    dry,
    frames_for,
)

K = Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240)
ROOM = Room()
H = 0.5  # base_pose's camera height


@functools.lru_cache(maxsize=512)
def _render(key: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    return render(ROOM, np.array(key).reshape(4, 4), K)


def shot(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _render(tuple(np.round(T, 9).ravel().tolist()))


def frame(name: str, T: np.ndarray, *, depth: float | None = 1.0, mono: float | None = None,
          height: float | None = H, hs: float | None = None) -> FrameIn:
    """A frame of the synthetic room: its depth image times ``depth`` (None: none), its
    monocular depth times ``mono`` (None: none) with the up direction the image shows (a frame
    with a depth image has it too)."""
    img, z = shot(T)
    if mono is None and depth is not None:
        mono = 1.0
    m = None if mono is None else (lambda d=(z * mono).astype(np.float32): (
        d, K, None, T[2, :3].copy()))
    return FrameIn(name, "cam", img, K, None if depth is None else z * depth, None, height, hs, m)


# -- pieces ----------------------------------------------------------------------------------------


def test_measurement_fusion_reduces_to_the_isotropic_rules() -> None:
    """``fuse_measures``: two isotropic estimates give the weighted mean and its own sigma;
    a height measurement pulls the centre's z and, by the image's correlation, its pitch."""
    R, c = base_pose(20.0)[:3, :3], np.array([1.0, 2.0, 0.5])
    x = np.array([0.01, -0.02, 0.03, 0.03, -0.02, 0.05])
    cov = np.diag([1e-6] * 3 + [1e-4] * 3)
    w = np.linalg.pinv(an._scaled_cov(cov, 0.05, 1.0))
    iso = np.diag([math.radians(1.5) ** 2] * 3 + [0.02 ** 2] * 3)
    ms = [an.Measure(np.zeros(6), w, an._scaled_cov(cov, 0.04, 0.8)),
          an.Measure(x, np.linalg.inv(iso), iso)]
    T, sp, _ = an.fuse_measures(R, c, ms)
    wa, wb = 1 / 0.05 ** 2, 1 / 0.02 ** 2
    assert np.allclose(T[:3, 3], (c * wa + (c + x[3:]) * wb) / (wa + wb))
    g = wb / (wa + wb)
    assert sp == pytest.approx(math.hypot((1 - g) * 0.04, g * 0.02))
    iso = an._scaled_cov(np.zeros((6, 6)), 0.05, 1.0)  # a degenerate covariance: isotropic
    assert np.allclose(np.diag(iso), [math.radians(1.0) ** 2] * 3 + [0.0025] * 3)
    # z and pitch correlated (a camera turning in place): the height corrects both
    C = np.eye(6) * 1e-6
    C[5, 5], C[0, 0] = 1e-4, 1e-4
    C[0, 5] = C[5, 0] = 0.9e-4
    W = np.linalg.pinv(an._scaled_cov(C, 0.05, 1.0))
    T2, _, _ = an.fuse_measures(R, c, [an.Measure(np.zeros(6), W, an._scaled_cov(
        C, 0.05, 1.0)), an.height_measure(c, 0.4, 0.01)])
    assert T2[2, 3] < c[2] - 0.05 and an.rot_deg(T2[:3, :3] @ R.T) > 0.5


def test_floor_sigma_is_a_robust_standard_deviation() -> None:
    """map.md §6 "Floor sigma": 1.4826 MAD of the floor points' heights, not a half-width: a
    sheet of a few bad frames 0.15 m up does not move it, nor shrink it."""
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 0.01, 4000)
    assert an.floor_spread(z, 0.0) == pytest.approx(0.01, rel=0.1)
    sheet = np.concatenate([z, rng.normal(0.11, 0.005, 400)])  # 10 %: outside the MAD's reach
    assert an.floor_spread(sheet, 0.0) < 0.013
    wide = np.concatenate([rng.normal(0.0, 0.01, 2000), rng.normal(0.0, 0.04, 2000)])
    assert an.floor_spread(wide, 0.0) > 0.015  # a thick floor is reported thick


def _near_occupied(lay: navgrid.Layers, r: float = 2.0) -> int:
    """Occupied cells within ``r`` of the origin (the room's walls lie 2.4 m away or more)."""
    R, C = lay.shape
    yy, xx = np.mgrid[0:R, 0:C]
    d = np.hypot(lay.origin[0] + (xx + 0.5) * lay.cell, lay.origin[1] + (yy + 0.5) * lay.cell)
    return int(((lay.state == navgrid.OCCUPIED) & (d <= r)).sum())


def _floor_volume(dz: float, floor_z: float) -> navgrid.Layers:
    """A flat floor at ``dz`` (ray-cast) seen by a camera turning in place at 0.34 m, the grid's
    floor at ``floor_z`` with a 0.01 m sigma."""
    room = Room(half=(2.6, 2.4), boxes=[])
    vol = navgrid.Volume()
    for yaw in range(0, 360, 30):
        T = look(float(yaw), (0.0, 0.0, 0.34 - dz), -20.0)
        _, z = render(room, T, K, supersample=1)
        T[2, 3] += dz  # the floor seen dz higher
        vol.integrate(f"y{yaw}", z, K.K(), T)
    return navgrid.layers(vol, floor_z, 0.05, 1.8, 0.01)


def test_the_floor_band_tests_the_surface_height_not_the_voxel_centre() -> None:
    """map.md §6 Floor band: a floor surface 0.055 m up lies inside the 0.06 m band
    wherever the floor falls on the voxel lattice (before: the voxel centred at 0.075 m made 300+
    obstacles); one 0.07 m up lies outside it."""
    assert _near_occupied(_floor_volume(0.055, 0.0)) == 0
    for f in (0.02, -0.02):
        assert _near_occupied(_floor_volume(0.055 + f, f)) == 0
    assert _near_occupied(_floor_volume(0.075, 0.0)) > 100


def test_surface_heights_survive_storage_and_older_volumes_use_centres() -> None:
    room = Room(half=(2.6, 2.4), boxes=[])
    T = look(0.0, (0.0, 0.0, 0.34), -20.0)
    _, z = render(room, T, K, supersample=1)
    v = navgrid.Volume()
    v.integrate("a", z, K.K(), T)
    w = navgrid.Volume.from_bytes(v.to_bytes())
    assert w.hit_dz is not None and np.allclose(w.surface_z(), v.surface_z())
    floor = v.surface_z()[(v.hit > 0) & (v.flat.astype(int) * 2 >= v.hit)]
    assert np.abs(floor[np.abs(floor) < 0.05]).max() < 0.012  # the hits' height: the floor's
    # a volume of a state derived before oms/2.4: its voxel centres stand in
    import io

    data = dict(np.load(io.BytesIO(v.to_bytes())))
    del data["hit_dz"]
    buf = io.BytesIO()
    np.savez(buf, **data)
    old = navgrid.Volume.from_bytes(buf.getvalue())
    assert old.hit_dz is None
    zc = old.origin[2] + (np.arange(old.shape[0]) + 0.5) * old.vz
    assert np.allclose(old.surface_z()[:, 0, 0], zc)
    old.integrate("b", z, K.K(), look(90.0, (0.0, 0.0, 0.34), -20.0))  # grows, no heights
    assert old.hit_dz is None
    # a hand-made volume whose hits were set without heights: their voxels' centres
    hand = navgrid.Volume()
    hand.ensure(np.zeros(3), np.ones(3))
    hand.hit_dz = np.zeros((1, 1, 1), np.float32)
    assert hand.ensure(np.array([-2.0, 0, 0]), np.ones(3))  # a mismatched one is not padded
    assert hand.surface_z().shape == hand.hit.shape


# -- the floor check -------------------------------------------------------------------------------


def _floor_points(h: float, n: int = 64) -> tuple[np.ndarray, Intrinsics, np.ndarray]:
    """A depth grid of a level floor ``h`` below a camera pitched 30 deg down."""
    T = look(0.0, (0.0, 0.0, h), -30.0)
    room = Room(half=(20.0, 20.0), boxes=[])
    Kg = K.resized(n, n * 3 // 4)
    _, z = render(room, T, Kg, supersample=1)
    return z, Kg, T


def test_floor_verdicts() -> None:
    z, Kg, T = _floor_points(0.5)
    # a depth image: within its bound, or out by 0.1 m
    assert an.floor_verdict("sensor", 0.5, 0.01, T, 0.01, z, Kg) == an.FloorCheck()
    assert not an.floor_verdict("sensor", 0.5, 0.01, T, 0.01, z * 1.2, Kg).ok
    assert an.floor_verdict("sensor", 0.5, None, T, 0.01, z * 1.06, Kg).ok  # default sigma
    # a monocular depth: its own scale, H / h_f, or out beyond the bound
    got = an.floor_verdict("mono", 0.5, 0.01, T, 0.05, z * 1.2, Kg)
    assert got.ok and got.factor == pytest.approx(1 / 1.2, rel=0.02)
    # beyond the bound: not judged, kept at k
    assert an.floor_verdict("mono", 0.5, 0.01, T, 0.05, z * 2.0, Kg) == an.FloorCheck(judged=False)
    assert not an.floor_verdict("mono", 0.5, 0.01, T, 0.05, z * 1.2, Kg, rel=1.6).judged
    # not checked: no height, no depth, no plane
    assert an.floor_verdict("mono", None, 0.01, T, 0.05, z, Kg) == an.FloorCheck()
    assert an.floor_verdict("none", 0.5, 0.01, T, 0.05, z, Kg) == an.FloorCheck()
    assert an.floor_verdict("sensor", 0.5, 0.01, T, 0.05, np.zeros_like(z), Kg) == an.FloorCheck()
    wall = np.full_like(z, 2.0)  # a frontal wall: no floor plane below
    assert an.floor_verdict("sensor", 0.5, 0.01, T, 0.05, wall, Kg) == an.FloorCheck()
    assert an.own_floor(z, Kg, T[:3, :3], 0.5, 0.06) == pytest.approx(0.5, abs=0.01)


def test_a_monocular_frame_with_a_wrong_scale_gives_no_content(tmp_path: Path) -> None:
    """Diagnosis test 2 (F1): a 360 deg monocular sweep with two adjacent frames whose depth is
    half the others' (as look008/009 were): they stay registered and are not judged:
    they keep k and their pose, are not listed and give no content; the others take their own
    scale."""
    m = AnchoredMap(tmp_path / "m")
    m.update([frame("a0", base_pose(0), depth=None, mono=1.3)])
    half = {"s5", "s6"}
    pls = m.update([frame(f"s{k}", base_pose(30.0 * k + 15.0), depth=None,
                          mono=0.65 if f"s{k}" in half else 1.3) for k in range(12)])
    assert all(p.status == "registered" for p in pls)
    assert m.floor_inconsistent == []
    kf = {k.name: k for k in m.keyframes}
    for n in half:
        assert kf[n].floor_ok and kf[n].floor_unjudged and not kf[n].contributes()
        assert kf[n].floor_withheld() and kf[n].depth_scale is None
    kept = [k for k in m.keyframes if k.name not in half and k.depth_scale is not None]
    assert len(kept) >= 6
    for k in kept:  # the own scale brings the raw depth (1.3 x true) onto metres
        assert k.depth_scale == pytest.approx(1 / 1.3, rel=0.05)
    floor, sigma = m.floor()
    assert floor is not None and abs(floor) < 0.03 and sigma <= 0.02


def test_a_sensor_frame_whose_depth_disagrees_with_its_height(tmp_path: Path) -> None:
    """Diagnosis test 3 (F1, depth images): a depth image scaled 1.3 at a correct pose is left
    out of content; its status, pose and sigmas stay."""
    m = AnchoredMap(tmp_path / "m")
    pl = m.update([frame("a0", base_pose(0), hs=0.01, depth=1.3)])[0]
    assert pl.status == "registered" and m.floor_inconsistent == ["a0"]
    k = m.keyframe(pl.keyframe or "")
    assert k is not None and not k.floor_ok and not k.contributes()
    assert k.T[2, 3] == pytest.approx(H, abs=1e-6) and len(m.cloud.keys) == 0
    # added outside an update too: a keyframe, never in the cloud
    f = frame("a1", base_pose(0), hs=0.01, depth=1.3)
    assert f.depth is not None
    late = m.add(f, an.features(f.rgb), pl, f.depth.astype(np.float32), K, "sensor", None)
    assert not late.floor_ok and len(m.cloud.keys) == 0
    # within its bound: kept
    m2 = AnchoredMap(tmp_path / "m2")
    m2.update([frame("a0", base_pose(0), hs=0.01, depth=1.02)])
    assert m2.floor_inconsistent == [] and len(m2.cloud.keys) > 0


def test_a_monocular_keyframe_s_own_scale_is_its_content_s_only(tmp_path: Path) -> None:
    """map.md §2 "Floor check": the scale a monocular keyframe takes from its own floor
    (``floor_factor``) is its content's; registration keeps the map's k. It is stored."""
    m = AnchoredMap(tmp_path / "m")
    m.update([frame("a0", base_pose(0), depth=None, mono=1.3)])
    m.update([frame("b1", base_pose(30.0), depth=None, mono=1.3)])
    k = m.keyframes[1]
    assert k.floor_factor is not None and k.depth_scale == pytest.approx(1 / 1.3, rel=0.05)
    grid = m.content_grid(k)
    assert grid is not None and k.grid is not None
    assert np.allclose(grid, k.grid * k.floor_factor)
    assert m._depth_factor(k) == pytest.approx(m.scale.k / k.k_used)
    d = Keyframe.from_json(json.loads(json.dumps(k.to_json())))
    assert d.floor_ok and (d.grid_scale, d.floor_factor) == (k.grid_scale, k.floor_factor)
    assert an.FloorCheck() == an.FloorCheck(True, 1.0, None)
    assert AnchoredMap(tmp_path / "x").floor_check("mono", H, 0.01, base_pose(0), 0.01,
                                                   np.zeros((3, 4), np.float32), K, 1.0).ok


# -- the sent height in registration ----------------------------------------------------------------


def test_the_height_gate_tests_the_image_only_pose(tmp_path: Path) -> None:
    """Diagnosis test 5 (map.md §2): a frame whose image-only z is 0.10 m off stays listed in
    ``height_inconsistent`` though the height pulls its committed pose near the sent one."""
    m = AnchoredMap(tmp_path / "m")
    m.update([frame("a0", base_pose(0), hs=0.01)])
    pl = m.update([frame("b1", base_pose(30.0), hs=0.01, height=H + 0.10)])[0]
    assert pl.status == "registered" and pl.height_term
    assert "b1" in m.height_inconsistent
    assert pl.align_T is not None and abs(pl.align_T[2, 3] - H) < 0.02  # the image says 0.5
    assert pl.T is not None and pl.T[2, 3] > H + 0.02  # the height pulled it up
    # without a height sigma, no height term: the gate on the committed pose
    m2 = AnchoredMap(tmp_path / "m2")
    m2.update([frame("a0", base_pose(0))])
    p2 = m2.update([frame("b1", base_pose(30.0))])[0]
    assert not p2.height_term and m2.height_inconsistent == []


# -- the service: rows, quality and input statuses -------------------------------------------------


def test_floor_inconsistent_rows_feed_no_occupancy() -> None:
    assert _occupies({})
    assert not _occupies({"floor_inconsistent": True})
    assert not _occupies({"height_inconsistent": True})


def test_the_service_reports_the_floor_check(client: Client) -> None:  # noqa: F811
    """api.md §4: a monocular frame the floor check rescales reports ``depth_scale``;
    one beyond the monocular bound is not judged: in no ``floor_inconsistent``
    (a dry run's neither), ``detail`` ``floor_not_judged``, its row in the map without content."""
    cam = {**CAM, "height_above_floor_m": 0.5, "height_sigma_m": 0.01}
    fr, files = frames_for(client, [base_pose(0)], tag="a", depth=False)
    assert client.update("m", fr, files, cameras={"cam": cam})["state"] == "committed"
    poses = [base_pose(15.0 + 30.0 * k) for k in range(5)]
    fr, files = frames_for(client, poses, tag="s", depth=False)
    key = hashlib.sha256(files["s2"]).hexdigest()
    client.backend.mono_depth[key] = client.backend.mono_depth[key] * 0.5
    d = dry(client, "m", fr, files)
    assert d["quality"]["floor_inconsistent"] == []
    job = client.update("m", fr, files)
    assert job["state"] == "committed"
    assert job["quality"]["floor_inconsistent"] == []
    rows = {i["name"]: i for i in job["inputs"]}
    assert "depth_scale" not in rows["s2"] and rows["s2"]["status"] == "registered"
    assert rows["s2"]["detail"] == "floor_not_judged"
    assert all(rows[f"s{k}"].get("depth_scale", 0) > 0 for k in (0, 1, 3, 4))
    rec = {f["name"]: f for f in client.record("m")["frames"]}
    assert not _occupies(rec["s2"]) and rec["s2"]["floor_inconsistent"]  # withheld, not listed
    assert all(_occupies(rec[f"s{k}"]) for k in (0, 1, 3, 4))


# -- a phantom floor on monocular keyframes (the client's task_map, synthetic) ----------------------


CAM_H = 0.339  # the client's camera height
EMPTY = Room(boxes=[])


def _phantom_frames(lifts: tuple[float, ...] = (0.06, 0.065, 0.07, 0.075)
                   ) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """A turn in place of monocular keyframes in the empty room, camera 0.339 m high: every
    other frame's depth is scaled so that its own floor lies ``lifts`` high (0.06-0.075 m: a
    monocular scale 18-22 % too small, within the monocular bound; the client's 0.15-0.22 m,
    35-56 %, lie beyond it), the others at the true scale."""
    out = []
    it = iter(lifts)
    for k in range(8):
        T = base_pose(45.0 * k, 0.3, -0.2, CAM_H, 0.05, -20.0)
        _, z = render(EMPTY, T, K)
        scale = 1.0 if k % 2 == 0 else (CAM_H - next(it)) / CAM_H
        out.append((T, (z * scale).astype(np.float32), "mono"))
    return out


def _grid_of(frames: list[tuple[np.ndarray, np.ndarray, str]], check: bool, floor: float = 0.0,
             floor_sigma: float = 0.02) -> tuple[int, float, float]:
    """The grid of a map rebuilt from its keyframes' depth as ``service.derived`` does (half
    resolution), with or without the floor check (``floor_verdict``: the sent camera height,
    each frame's own floor): the occupied cells within 1 m of the cameras, and the SD and
    robust SD (1.4826 MAD) of the volume's flat points' heights within 0.25 m of the floor."""
    vol = navgrid.Volume()
    cams = []
    for k, (T, d, kind) in enumerate(frames):
        cams.append(T[:3, 3])
        if check:
            chk = an.floor_verdict(kind, CAM_H, None, T, 0.02, d, K)
            if not chk.ok or not chk.judged:  # excluded, or not judged: no content
                continue
            d = (d * chk.factor).astype(np.float32)
        d = d[1::2, 1::2]
        Kh = K.resized(d.shape[1], d.shape[0])
        vol.integrate(f"k{k}", d, Kh.K(), T, an.valid_depth(d))
    C = np.array(cams)
    vol.ensure(C.min(0) - [0, 0, 3.0], C.max(0) + [0, 0, 2.0])
    zc = vol.origin[2] + (np.arange(len(vol.flat_z)) + 0.5) * navgrid.FLOOR_BIN_M
    sel = np.abs(zc - floor) < 0.25
    w, z = vol.flat_z[sel], zc[sel]
    mean = float((w * z).sum() / w.sum())
    sd = math.sqrt(float((w * (z - mean) ** 2).sum() / w.sum()))
    pts = np.repeat(z, np.round(w).astype(np.int64))
    robust = 1.4826 * float(np.median(np.abs(pts - np.median(pts))))
    lay = navgrid.layers(vol, floor, 0.05, 1.8, floor_sigma)
    R, Cc = lay.shape
    yy, xx = np.mgrid[0:R, 0:Cc]
    cx = lay.origin[0] + (xx + 0.5) * lay.cell
    cy = lay.origin[1] + (yy + 0.5) * lay.cell
    c0 = C[:, :2].mean(0)
    near = np.hypot(cx - c0[0], cy - c0[1]) <= 1.0
    return int(((lay.state == navgrid.OCCUPIED) & near).sum()), sd, robust


def test_monocular_keyframes_with_a_raised_floor_lose_their_phantom_floor() -> None:
    """Regression of the client's ``task_map`` (monocular keyframes, camera 0.339 m), on a
    synthetic copy: monocular frames whose own floor lies 0.06-0.075 m high make many occupied
    cells within 1 m of the cameras on the empty floor; under the floor check (map.md §2:
    each takes its own scale from the sent height) about none, and the SD of the
    floor's heights about halves. The client's 0.15-0.22 m (an own scale beyond the monocular
    bound) are not judged and give no content: their phantom floor is gone too (no occupied cell; the frames at the true scale remain)."""
    frames = _phantom_frames()
    before, sd0, r0 = _grid_of(frames, False)
    after, sd1, r1 = _grid_of(frames, True)
    assert before >= 100  # 182 here
    assert after <= 10  # 0
    assert sd1 <= 0.6 * sd0 and r1 <= r0  # 0.033 m -> 0.0 m
    far = _phantom_frames((0.15, 0.17, 0.20, 0.22))
    far_before, _, _ = _grid_of(far, False)
    far_after, _, _ = _grid_of(far, True)
    assert far_before >= 100  # the phantom floor of the raised frames, unchecked
    assert far_after == 0  # not judged, no content: gone


def test_a_frame_takes_the_sent_height(tmp_path: Path) -> None:
    """map.md §2: the sent height is a z measurement of a frame (its image pose is the other), on a
    map whose first frame had a camera height."""
    m = AnchoredMap(tmp_path / "m")

    def bare(name: str, T: np.ndarray, h: float) -> FrameIn:
        img, z = shot(T)
        return FrameIn(name, "cam", img, K, z, None, h, 0.005)

    m.update([bare("a0", base_pose(0.0), H)])
    assert m.origin_height_m == H
    pl = m.update([bare("b1", base_pose(30.0), H + 0.03)])[0]
    assert pl.status == "registered" and pl.height_term
    assert pl.T is not None and pl.align_T is not None and pl.T[2, 3] > pl.align_T[2, 3] + 0.01
    assert pl.image_sigmas is not None and pl.map_residual is not None
    assert pl.map_residual[0] > 0.01  # the height moved it: its displacement counts it
