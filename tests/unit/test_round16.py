"""Round 16: the monocular noise floor, the sent height measured from the map's floor, the floor
across updates, a monocular frame beyond the scale bound not judged by the floor check (it keeps k
and its pose, its content is excluded), a real plane extent for the floor, the floor-check scale
for content only, and the service log's job and locate lines."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.log import ContextFilter, log_context
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import sigmas
from oh_my_slam.mapping.anchored import AnchoredMap
from tests.synth.room import base_pose, look
from tests.unit.test_round14 import H, _floor_points, frame
from tests.unit.test_service_api import Client
from tests.unit.test_service_nav import decode
from tests.unit.test_service_prior_first import (
    CAM,
    client,  # noqa: F401
    dry,
    frames_for,
)
from tests.unit.test_service_prior_first import shot as service_shot

# -- the monocular noise floor --------------------------------------------------------------


def test_the_monocular_noise_floor_is_0_15_m_and_tunable(monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §6: without depth 0.15 m, with it 0.012 m."""
    assert sigmas.floor_of(False) == (0.15, 2.1)
    assert sigmas.floor_of(True) == (0.012, 1.25)
    monkeypatch.setenv(sigmas.SIGMA_FLOORS_ENV, json.dumps({"nodepth": [0.2, 3.0]}))
    assert sigmas.floor_of(False) == (0.2, 3.0)
    assert sigmas.floor_of(True) == (0.012, 1.25)


# -- the height measured from the map's floor --------------------------------------------------------


def _sensor_map(tmp_path: Path, name: str = "m", height: float | None = H) -> AnchoredMap:
    m = AnchoredMap(tmp_path / name)
    m.update([frame("a0", base_pose(0), height=height),
              frame("a1", base_pose(30.0), height=height)])
    return m


def _lifted(m: AnchoredMap, dz: float) -> None:
    """The map's cloud moved up by ``dz`` (a floor estimate biased by its depth)."""
    m.cloud = m.cloud.rotated(np.eye(3), np.array([0.0, 0.0, dz]))


def test_the_floor_weighs_the_sent_height(tmp_path: Path) -> None:
    """map.md §2 "Sent height in registration", §6: the height's target is the map's floor plus
    the height, weighted by hypot(height sigma, its floor_sigma_m), and, for an observed plane on
    monocular depth, also scale_sigma_rel × the height."""
    m = _sensor_map(tmp_path)
    _lifted(m, 0.0005)  # the observed plane, 1.1 mm up before, within 3 x its own spread of z 0
    z, sig = m.floor()
    assert z == pytest.approx(0.0016, abs=2e-4) and 0.0 < z <= 3 * sig
    m.begin_job()
    assert m.floor_z == z and m.floor_z_sigma == sig and m.floor_z_rel == 0.0
    f = frame("b1", base_pose(60.0), hs=0.01)
    hz = m._height_z(f)
    assert hz is not None and hz[0] == pytest.approx(z + H)
    assert hz[1] == pytest.approx(math.hypot(0.01, sig))
    for k in m.keyframes:  # the same plane, measured on monocular depth
        k.depth_kind = "mono"
    assert m._mono_cloud()
    got = m.map_floor()
    assert got is not None and got[2] == m.scale_summary()[1] > 0
    m.floor_z_rel = got[2]
    hz = m._height_z(f)
    assert hz is not None and hz[1] == pytest.approx(math.hypot(0.01, sig, got[2] * H))
    # a first update: the floor the camera height defines, z 0; none without a height
    c = AnchoredMap(tmp_path / "c")
    assert c.map_floor() is None
    c.origin_height_m = H
    assert c.map_floor() == (0.0, 0.0, 0.0)


def test_an_observed_floor_at_z0_carries_the_scale_term(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2 Sent height in registration: an observed plane measured on
    monocular depth carries scale_sigma_rel × the height, also when it lies at z 0 exactly;
    the floor the first camera height defines (no plane observed) never does."""
    m = _sensor_map(tmp_path)
    m.origin_height_m = H
    for k in m.keyframes:
        k.depth_kind = "mono"
    monkeypatch.setattr(an, "floor_candidates", lambda *a, **k: [])
    got = m.map_floor()
    assert got is not None and got[0] == 0.0 and got[2] == 0.0
    below = min(float(k.centre[2]) for k in m.keyframes)
    monkeypatch.setattr(an, "floor_candidates", lambda *a, **k: [below])
    got = m.map_floor()
    assert got is not None and got[0] == 0.0 and got[2] == m.scale_summary()[1] > 0
    m.floor_prev = 0.0  # the previous state's z 0, kept: the convention
    monkeypatch.setattr(an, "FLOOR_BAND_SIGMAS", 1e6)  # a plane 1 mm up is accepted
    monkeypatch.setattr(an, "floor_candidates", lambda *a, **k: [below - 0.001])
    assert m._floor_estimate()[0] == pytest.approx(0.001)
    got = m.map_floor()
    assert got is not None and got[0] == 0.0 and got[2] == 0.0


# -- the floor across updates ---------------------------------------------------------------


def test_an_update_keeps_the_previous_floor_within_the_band(tmp_path: Path) -> None:
    """map.md §6 "Floor across updates": the previous ``floor_z_m`` stays while the new estimate
    lies within max(0.06 m, 3 × its floor_sigma_m) of it, and it is written with the map
    (``state.json``)."""
    m = _sensor_map(tmp_path, height=None)
    est, sig = m._floor_estimate()
    assert est == pytest.approx(-H, abs=0.03)
    near, far = est - 0.02, est - max(0.06, 3.0 * sig) - 0.05
    m.floor_prev = near  # within the band: kept
    assert m.floor()[0] == near
    m.floor_prev = far  # beyond it: the new estimate
    assert m.floor()[0] == est
    m.floor_prev = est  # the same: as it is
    assert m.floor()[0] == est
    m.floor_prev = near
    m.floor()
    m.save()
    again = AnchoredMap.load(m.root)
    assert again.floor_prev == near and again.floor()[0] == near
    # a save without an estimate made estimates it
    m2 = _sensor_map(tmp_path, "m2")
    m2._last_floor = None
    m2.save()
    assert AnchoredMap.load(m2.root).floor_prev == m2._floor_estimate()[0]
    # a map with a camera height too (its z 0 refined by the plane)
    c = AnchoredMap(tmp_path / "c")
    fs = [frame(n, base_pose(y), hs=0.01) for n, y in (("a0", 0.0), ("a1", 30.0))]
    c.update(fs)
    assert c.origin_height_m == H
    zc = c._floor_estimate()[0]
    assert zc is not None
    c.floor_prev = zc + 0.03
    assert c.floor()[0] == zc + 0.03


# -- a real plane extent ---------------------------------------------------------------------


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


@pytest.mark.parametrize("Hc", [0.34, 0.5, 0.8])
def test_a_wall_slice_is_no_floor(Hc: float) -> None:
    """Diagnosis item 6 (map.md §2 "Floor check"): a noisy wall-only depth image holds no
    measurable floor plane (a horizontal slice of it spreads along one axis only): the frame is
    not checked, whether its depth is a sensor's or monocular."""
    z, Kw, T = _wall(Hc, 0.004)
    assert an.own_floor(z, Kw, T[:3, :3], Hc, 0.06) is None
    for kind in ("sensor", "mono"):
        assert an.floor_verdict(kind, Hc, 0.01, T, 0.05, z, Kw) == an.FloorCheck()
    # a real floor still measures within 1 cm, and a tilted plane's own normal is no floor
    zf, Kg, Tf = _floor_points(Hc)
    assert an.own_floor(zf, Kg, Tf[:3, :3], Hc, 0.06) == pytest.approx(Hc, abs=0.01)
    q = np.random.default_rng(1).uniform(-1.0, 1.0, (4000, 3))
    q[:, 2] = -Hc + 0.03 * q[:, 0]  # 1.7 deg: a floor
    assert an.horizontal_plane(q, Hc) is not None
    q[:, 1] *= 0.01  # a thin ribbon: no extent across
    assert an.horizontal_plane(q, Hc) is None


# -- a monocular frame beyond the scale bound is not judged --------------------------------


def test_a_monocular_frame_beyond_the_bound_is_not_judged() -> None:
    """map.md §2: its own scale beyond the monocular bound, it keeps k (no own scale)
    and is not excluded for it; sensor depth unchanged."""
    z, Kg, T = _floor_points(0.5)
    got = an.floor_verdict("mono", 0.5, 0.01, T, 0.05, z * 2.0, Kg)
    assert got == an.FloorCheck(True, 1.0, None, False)
    assert an.floor_verdict("mono", 0.5, 0.01, T, 0.05, z * 1.2, Kg).judged
    assert not an.floor_verdict("sensor", 0.5, 0.01, T, 0.01, z * 1.2, Kg).ok


def _half_scale_sweep(tmp_path: Path, fused: list[str] | None = None) -> tuple[AnchoredMap, set[str]]:
    """The diagnosis's sweep: a monocular map whose frames s5 and s6 have half the others' depth.
    ``fused`` collects the names of the keyframes whose depth goes into the cloud."""
    m = AnchoredMap(tmp_path / "m")
    if fused is not None:
        fuse = m._fuse

        def spy(image: Any, ignore: Any, kf: Any, depth: Any, K_grid: Any, *gone: Any) -> None:
            fused.append(kf.name)
            fuse(image, ignore, kf, depth, K_grid, *gone)

        m._fuse = spy  # type: ignore[method-assign]
    m.update([frame("a0", base_pose(0), depth=None, mono=1.3)])
    half = {"s5", "s6"}
    pls = m.update([frame(f"s{k}", base_pose(30.0 * k + 15.0), depth=None,
                          mono=0.65 if f"s{k}" in half else 1.3) for k in range(12)])
    assert all(p.status == "registered" for p in pls)
    return m, half


def test_unjudged_monocular_keyframes_keep_k_and_their_pose_but_no_content(
        tmp_path: Path) -> None:
    """The diagnosis's half-scale frames (item 4): registered with their pose and sigmas, not
    in ``floor_inconsistent``, without a depth scale (k kept), but withheld exactly
    as a frame the check excluded: no cloud points, no objects; the others take their own
    scale."""
    fused: list[str] = []
    m, half = _half_scale_sweep(tmp_path, fused)
    assert m.floor_inconsistent == []
    kf = {k.name: k for k in m.keyframes}
    for n in half:
        k = kf[n]
        assert k.floor_ok and k.floor_unjudged and k.floor_withheld()
        assert k.reference()  # a registered frame, a reference
        assert k.sigma_pos_m > 0 and k.T[2, 3] == pytest.approx(H, abs=0.05)  # its pose kept
        assert not k.contributes()  # no cloud, no objects
        assert k.depth_scale is None and k.floor_factor is None
        assert n not in fused
    rescaled = [k for k in m.keyframes if k.depth_scale is not None]
    assert len(rescaled) >= 6 and not any(k.floor_unjudged for k in rescaled)
    assert all(k.contributes() and k.name in fused for k in rescaled)
    assert not any(k.floor_withheld() for k in rescaled)
    # stored and loaded again
    d = an.Keyframe.from_json(json.loads(json.dumps(kf["s5"].to_json())))
    assert d.floor_unjudged and d.floor_withheld() and not d.contributes()
    # the floor estimate is made from the others' cloud only
    floor, sigma = m.floor()
    assert floor is not None and abs(floor) < 0.03 and sigma <= 0.02


def test_an_unjudged_frame_is_no_scale_evidence_and_no_cloud(tmp_path: Path) -> None:
    """A frame whose own scale lies beyond the monocular bound, registered last, leaves the
    map's scale, its evidence and its cloud as they are without it (what it recorded is taken
    back: ``AnchoredMap.refine_scale``)."""
    def build(name: str, odd: bool) -> AnchoredMap:
        m = AnchoredMap(tmp_path / name)
        m.update([frame("a0", base_pose(0), depth=None, mono=1.3)])
        fs = [frame(f"s{k}", base_pose(30.0 * k + 15.0), depth=None, mono=1.3)
              for k in range(5)]
        if odd:
            fs.append(frame("odd", base_pose(165.0), depth=None, mono=0.65))
        m.update(fs)
        return m

    a, b = build("a", True), build("b", False)
    assert [k.name for k in a.keyframes if k.floor_unjudged] == ["odd"]
    assert a.scale.k == b.scale.k and a.scale.source == b.scale.source
    assert a.scale.heights == b.scale.heights and len(a.scale.heights) == 6
    assert a.scale.height_yaws == b.scale.height_yaws
    assert a.scale.depth_residuals == b.scale.depth_residuals
    assert a.scale.sigma_rel == b.scale.sigma_rel
    assert np.array_equal(a.cloud.keys, b.cloud.keys) and len(a.cloud.keys) > 0
    # the same frame judged (its own scale within the bound) is evidence and content
    c = AnchoredMap(tmp_path / "c")
    c.update([frame("a0", base_pose(0), depth=None, mono=1.3)])
    c.update([frame("odd", base_pose(15.0), depth=None, mono=1.3)])
    assert len(c.scale.heights) == 2 and c.keyframes[-1].contributes()


def test_unjudged_frames_give_no_objects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``fuse_objects`` takes no view of a frame the check did not judge, nor of one it
    excluded (``Keyframe.contributes``)."""
    from concurrent.futures import Future

    from oh_my_slam.mapping.anchored_objects import ObjectMap, fuse_objects

    m, half = _half_scale_sweep(tmp_path)
    pls = [an.Placement(k.name, "registered", None, k.T, k.sigma_pos_m, k.sigma_rot_deg, 100,
                        keyframe=k.id) for k in m.keyframes]
    seen: list[list[str]] = []
    update = ObjectMap.update

    def spy(self: ObjectMap, views: Any, *a: Any, **k: Any) -> Any:
        seen.append([v.kid for v in views])
        return update(self, views, *a, **k)

    monkeypatch.setattr(ObjectMap, "update", spy)
    futures = []
    for _ in pls:
        fut: Future[list[Any]] = Future()
        fut.set_result([])
        futures.append(fut)
    frames = [(pl, None, Path("kf.jpg"), fut) for pl, fut in zip(pls, futures, strict=True)]
    fuse_objects(m, frames, lambda path, regions, dets, size: dets)
    unjudged = {k.id for k in m.keyframes if k.name in half}
    assert seen and unjudged.isdisjoint(seen[0]) and len(seen[0]) == len(m.keyframes) - 2


# -- the floor-check scale is for content only -----------------------------------------------


def test_the_floor_factor_applies_to_content_only(tmp_path: Path) -> None:
    """map.md §2 "Floor check": a monocular keyframe's own scale is its cloud's, grid evidence's
    and objects'; registration lifting, depth confirmation, ``depth_of`` and scale evidence keep
    k."""
    m = AnchoredMap(tmp_path / "m")
    m.update([frame("a0", base_pose(0), depth=None, mono=1.3)])
    m.update([frame("b1", base_pose(30.0), depth=None, mono=1.3)])
    k = m.keyframes[1]
    assert k.floor_factor is not None and k.depth_scale == pytest.approx(1 / 1.3, rel=0.05)
    k.floor_factor = 0.8  # an own scale 20 % below the map's
    assert m._depth_factor(k) == pytest.approx(m.scale.k / k.k_used)
    m.save()
    reg, content = m.depth_of(k.id), m.content_depth(k.id)
    assert reg is not None and content is not None
    ok = reg > 0
    assert np.median(content[ok] / reg[ok]) == pytest.approx(k.floor_factor / m._depth_factor(k),
                                                             rel=1e-2)
    grid = m.content_grid(k)
    assert grid is not None and k.grid is not None
    assert np.allclose(grid, k.grid * k.floor_factor)
    ref, ref_c = m._grid(k), m._grid(k, content=True)
    assert ref is not None and ref_c is not None
    assert np.allclose(ref_c.depth, k.grid * k.floor_factor)
    # its stored keypoint depths stay at k (its grid's, not its own scale's): registration lifts
    assert k.feats is not None and k.K_grid is not None and k.kdepth is not None
    at = an.sample_depth(k.grid, k.K_grid, k.K, k.feats.kps)
    both = np.isfinite(at) & np.isfinite(k.kdepth)
    assert both.sum() > 100 and np.allclose(k.kdepth[both], at[both], rtol=1e-3)
    k.floor_factor = None
    assert m.content_grid(k) is k.grid


# -- the service ------------------------------------------------------------------------------------


def test_a_gated_job_reports_the_poses_it_would_commit(client: Client) -> None:  # noqa: F811
    """api.md §4: on a job ``accept_if`` rejects, the frames keep their statuses, and their
    ``T_map_cam`` and sigmas are those the job would have committed; a rejected frame has none.
    Committed, the poses are the map's."""
    poses = [base_pose(0), base_pose(30.0)]
    for name in ("g", "c"):
        fr, files = frames_for(client, poses[:1], tag="a")
        assert client.update(name, fr, files, cameras={"cam": CAM})["state"] == "committed"
    fr, files = frames_for(client, poses[1:], tag="b")
    files["p"] = io.BytesIO(b"not an image").getvalue()
    fr.append({"name": "p", "image": "p", "camera_id": "cam"})
    gated = client.update("g", fr, files, accept_if={"max_rejected_share": 0.1})
    done = client.update("c", fr, files)
    assert gated["state"] == "rejected" and done["state"] == "committed"
    assert "max_rejected_share" in gated["quality"]["failed_checks"]
    for a, b in zip(gated["inputs"], done["inputs"], strict=True):
        for key in ("status", "T_map_cam", "sigma_pos_m", "sigma_rot_deg"):
            assert a[key] == b[key], key
    rej = [r for r in gated["inputs"] if r["status"] == "rejected"]
    assert rej and all(r["T_map_cam"] is None and r["sigma_pos_m"] is None for r in rej)
    frames = {f["name"]: f for f in client.record("c")["frames"]}
    for r in done["inputs"]:
        if r["status"] == "registered":
            assert np.allclose(frames[r["name"]]["T_map_cam"], r["T_map_cam"], atol=1e-5)


def test_the_service_reports_floor_not_judged(client: Client) -> None:  # noqa: F811
    """api.md §4: a monocular frame beyond the scale bound is registered with
    ``detail`` ``floor_not_judged``, no ``depth_scale``, and is not in ``floor_inconsistent``."""
    cam = {**CAM, "height_above_floor_m": 0.5, "height_sigma_m": 0.01}
    fr, files = frames_for(client, [base_pose(0)], tag="a", depth=False)
    assert client.update("m", fr, files, cameras={"cam": cam})["state"] == "committed"
    fr, files = frames_for(client, [base_pose(15.0 + 30.0 * k) for k in range(5)], tag="s",
                           depth=False)
    key = hashlib.sha256(files["s2"]).hexdigest()
    client.backend.mono_depth[key] = client.backend.mono_depth[key] * 0.5
    job = client.update("m", fr, files)
    assert job["state"] == "committed" and job["quality"]["floor_inconsistent"] == []
    rows = {i["name"]: i for i in job["inputs"]}
    assert rows["s2"]["status"] == "registered" and rows["s2"]["detail"] == "floor_not_judged"
    assert "depth_scale" not in rows["s2"]
    assert all(rows[f"s{k}"]["detail"] is None for k in (0, 1, 3, 4))


def _behind_map(c: Client, name: str, u_scale: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """A monocular map with a camera height (``a0``), then a job of three frames turning at the
    origin and ``u``, 0.9 m behind it, whose monocular depth is ``u_scale`` times the true
    one (0.5: its own scale beyond the bound). Returns the dry run of the job and the job."""
    cam = {**CAM, "height_above_floor_m": 0.5, "height_sigma_m": 0.01}
    fr, files = frames_for(c, [base_pose(0)], tag="a", depth=False)
    assert c.update(name, fr, files, cameras={"cam": cam})["state"] == "committed"
    poses = [base_pose(15.0 * (k + 1)) for k in range(3)] + [base_pose(0.0, -0.9)]
    fr, files = frames_for(c, poses, tag="s", depth=False)
    key = hashlib.sha256(files["s3"]).hexdigest()
    c.backend.mono_depth[key] = c.backend.mono_depth[key] * u_scale
    d = dry(c, name, fr, files)
    return d, c.update(name, fr, files)


def test_the_service_withholds_an_unjudged_frames_content_but_not_its_stand(
        client: Client) -> None:  # noqa: F811
    """The unjudged frame ``s3`` keeps its registration and pose, is no
    rejection and is not in ``floor_inconsistent``, but its row in the map has no content: it gives
    no occupancy, no free space from its depth, no floor seen; it still marks free-by-rule cells
    (its stand). A dry run predicts the same quality as the job."""
    d, job = _behind_map(client, "m", 0.5)
    _, ctrl = _behind_map(client, "c", 1.0)
    assert job["state"] == ctrl["state"] == "committed"
    rows = {i["name"]: i for i in job["inputs"]}
    assert rows["s3"]["status"] == "registered" and rows["s3"]["detail"] == "floor_not_judged"
    assert rows["s3"]["T_map_cam"] is not None and "depth_scale" not in rows["s3"]
    assert rows["s3"]["sigma_pos_m"] is not None
    assert {i["name"]: i["detail"] for i in ctrl["inputs"]}["s3"] is None  # the control: judged
    assert job["quality"]["floor_inconsistent"] == ctrl["quality"]["floor_inconsistent"] == []
    # the dry run predicts what the job reports
    assert d["quality"]["floor_inconsistent"] == []
    for key in ("height_inconsistent", "rejected_share"):
        assert d["quality"][key] == job["quality"][key]
    assert [r["predicted_status"] for r in d["frames"]] == ["registered"] * 4
    rec = {f["name"]: f for f in client.record("m")["frames"]}
    assert rec["s3"]["floor_inconsistent"] and not rec["s2"]["floor_inconsistent"]
    # the grid: what the control sees through s3 is missing, its stand is free by rule
    g, c = (client.get(f"/api/maps/{n}/grid", "Grid") for n in ("m", "c"))
    assert g["origin_m"] == c["origin_m"] and g["shape"] == c["shape"]
    state, cstate = (decode(x["layers"]["state"]) for x in (g, c))
    seen, cseen = (decode(x["layers"]["floor_observed"]) for x in (g, c))
    assert int((cseen == 1).sum()) > int((seen == 1).sum())  # floor it saw, not seen now
    assert int((cstate == 2).sum()) > int((state == 2).sum())  # occupancy it gave, none now
    ox, oy = g["origin_m"]
    r, col = int((rec["s3"]["T_map_cam"][1][3] - oy) / g["cell_m"]), \
        int((rec["s3"]["T_map_cam"][0][3] - ox) / g["cell_m"])
    assert state[r, col] == 1 and seen[r, col] == 2  # free by rule, floor not seen


# -- containment logging ----------------------------------------------------------------------------


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.addFilter(ContextFilter())
        self.setFormatter(logging.Formatter("%(name)s%(context)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


@pytest.fixture
def lines() -> Any:
    h = _Lines()
    root = logging.getLogger("oh_my_slam")
    root.addHandler(h)
    yield h.lines
    root.removeHandler(h)


def test_log_context_tags_lines(lines: list[str]) -> None:
    log = logging.getLogger("oh_my_slam.x")
    log.info("outside")
    with log_context("job j1"):
        log.info("inside")
    assert lines == ["oh_my_slam.x: outside", "oh_my_slam.x [job j1]: inside"]


def test_the_service_log_holds_job_and_locate_summaries(client: Client,  # noqa: F811
                                                        lines: list[str]) -> None:
    """README "Service log": each update job's lines carry its id, and it ends with one summary
    line (its inputs' statuses and sigmas); each locate answer one line with its sigmas."""
    fr, files = frames_for(client, [base_pose(0), base_pose(30.0)], tag="a")
    job = client.update("m", fr, files, cameras={"cam": CAM})
    tag = f"[job {job['job_id']}]"
    summary = [ln for ln in lines if "job summary" in ln]
    assert len(summary) == 1 and tag in summary[0]
    doc = json.loads(summary[0].split("job summary ", 1)[1])
    assert doc["job_id"] == job["job_id"]
    rows = {r["name"]: r for r in doc["inputs"]}
    assert rows["a1"]["sigma_pos_m"] == job["inputs"][1]["sigma_pos_m"]
    assert any(tag in ln and "summary" not in ln for ln in lines)
    from tests.fakes.service import multipart

    img, _, _ = service_shot(base_pose(15.0))
    req = {"frames": [{"name": "q", "image": "q", "camera_id": "cam"}]}
    data, ctype = multipart(req, {"q": img})
    r = client.http.post("/api/maps/m/locate", content=data, headers={"content-type": ctype})
    assert r.status_code == 200, r.text
    loc = [ln for ln in lines if "locate summary" in ln]
    assert loc and "[locate m]" in loc[-1]
    got = json.loads(loc[-1].split("locate summary ", 1)[1])
    res = r.json()["frames"][0]
    assert got["name"] == "q" and got["sigma_pos_m"] == res["sigma_pos_m"]
    # an ended job without inputs logs no summary
    from oh_my_slam.service.jobs import Job, job_summary

    assert job_summary(Job("x", "m", 0.0)) is None
