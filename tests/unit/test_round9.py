"""Round 9: the drift closed over the cross-engine phase (R-16), the supporting frames (SI-19,
P17) and locate's height_sigma over registered references (SI-20, P17)."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import relocalize
from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.mapping.anchored import AnchoredMap, Drift
from oh_my_slam.service import prior_first
from oh_my_slam.service.update import Updater, _Anchored
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, new_map, prior
from tests.unit.test_round7 import _drifting
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import CAM, frames_for
from tests.unit.test_service_prior_first import client as _client  # noqa: F401


def _moved(T: np.ndarray, dx: float) -> np.ndarray:
    W = T.copy()
    W[:3, 3] += [dx, 0.0, 0.0]
    return W


# -- R-16: a drifting frame only the cross-engine retries confirmed -----------------------------


def test_a_drifting_frame_only_a_retry_confirmed_closes_the_drift(tmp_path: Path) -> None:
    """R-16 (map.md §1 "Supporting frames", §2): a held job's drifting frame the prior-first
    engine kept for want of an image pose, confirmed by ``retry_kept``, becomes a supporting
    frame and the drift reference at the job's close (``close_job``), like a frame the job's
    own registration confirmed."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), p="drifting")])
    p = frame("p", base_pose(95), p="drifting")
    pls = m.update([p], hold=True)
    assert (pls[0].status, pls[0].detail) == ("kept_at_prior", "no_image_pose")
    kp = next(k for k in m.keyframes if k.name == "p")
    n = frame("n", base_pose(90))
    nk = m.add(n, an.features(n.rgb),
               an.Placement("n", "registered", None, base_pose(90), 0.01, 0.1, 500, "pnp"),
               n.depth, K, "sensor", None)  # type: ignore[arg-type]
    m.candidates_for = lambda f, *a, **k: [nk]  # type: ignore[method-assign]
    got = m.retry_kept([(p, kp)], [nk])
    assert got["p"].status == "registered" and got["p"].T is not None
    centre = np.asarray(p.prior["T_map_cam"])[:3, 3].tolist()  # type: ignore[index]
    assert centre not in m.drift.support  # the job's own close did not see it
    m.close_job([p], [got["p"]])
    assert centre in m.drift.support
    # the reference at its prior: the weighted fit of its image-only pose against its prior as
    # sent (oms/2.5, map.md §1), not its committed pose itself; here both lie at the truth
    assert m.drift.ref_T is not None and m.drift.ref_prior is not None
    assert np.allclose(m.drift.ref_prior, np.asarray(p.prior["T_map_cam"]))  # type: ignore[index]
    dp, dr = an.pose_residual(m.drift.ref_T, got["p"].T)
    assert dp < 0.01 and dr < 0.5
    m.end_job([got["p"]], False)
    assert m._close_base is None


def test_the_job_s_close_is_canonical_and_confirms_each_frame_once(tmp_path: Path) -> None:
    """R-16: ``close_job`` closes from the estimate the job's registration closed from, every
    registered drifting frame once, in canonical order: the reference, the supporting frames
    and the odometry-scale evidence do not depend on the request order, and a frame the job's
    registration confirmed is not confirmed twice."""
    base = Drift(base_pose(0), base_pose(0))
    Ts = {"d1": _moved(base_pose(0), 1.0), "d2": _moved(base_pose(0), 2.1),
          "d10": _moved(base_pose(0), 3.0)}
    fs = {n: frame(n, base_pose(0), p=prior(_moved(T, 0.0), "drifting")) for n, T in Ts.items()}
    fs["m"] = frame("m", base_pose(0))  # a metric prior: not the drift's
    fs["k"] = frame("k", base_pose(0), p=prior(_moved(base_pose(0), 5.0), "drifting"))
    pl = {n: an.Placement(n, "registered", None, T, 0.01, 0.1, 500, "pnp")
          for n, T in Ts.items()}
    pl["m"] = an.Placement("m", "registered", None, base_pose(0), 0.01, 0.1, 500, "pnp")
    pl["k"] = an.Placement("k", "kept_at_prior", "no_overlap", base_pose(0), 0.02, 1.0, 0)
    states = []
    for order in (["d10", "m", "d2", "k", "d1"], ["d1", "k", "d2", "m", "d10"]):
        m = new_map(tmp_path / order[0])
        m.close_job([fs[n] for n in order], [pl[n] for n in order])  # no held job: nothing
        assert m.drift.ref_T is None
        m._close_base = copy.deepcopy(base)
        # the job's registration confirmed d1 already: closing again starts from the base
        m.drift = copy.deepcopy(base)
        m.drift.confirm(Ts["d1"], np.asarray(fs["d1"].prior["T_map_cam"]))  # type: ignore[index]
        m.close_job([fs[n] for n in order], [pl[n] for n in order])
        states.append(m.drift.to_json())
    assert states[0] == states[1]
    d = states[0]
    assert np.allclose(d["ref_T"], Ts["d10"])  # natural order: d1, d2, d10
    assert len(d["evidence"]) == 3 and len(d["support"]) == 3
    assert [c[0] for c in d["support"]] == pytest.approx(
        [float(Ts[n][0, 3]) for n in ("d1", "d2", "d10")])


def test_a_mapanything_job_closes_its_drift_after_the_retries(
        _client: Client, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """R-16 through ``run_anchored``: the held job's drift is closed after the cross-engine
    phase, before ``end_job``, over the prior-first engine's frames."""
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    calls: list[tuple[list[str], list[str]]] = []
    real = AnchoredMap.close_job

    def spy(self: AnchoredMap, frames: list[an.FrameIn], pls: list[an.Placement]) -> None:
        calls.append(([f.name for f in frames], [p.name for p in pls]))
        assert self._job_used is not None or not frames  # before ``end_job``
        real(self, frames, pls)

    monkeypatch.setattr(AnchoredMap, "close_job", spy)
    fr, files = frames_for(_client, [base_pose(0, 0.0)], tag="a", trust="drifting")
    for f, T in zip(fr, [base_pose(0, 0.0)], strict=True):
        _client.backend.mv_add(files[f["image"]], T)
    assert _client.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    assert calls == [(["a0"], ["a0"])]


# -- SI-19: the supporting frames ---------------------------------------------------------------


def test_the_supporting_frames_have_no_count_bound_and_each_frame_once() -> None:
    """map.md §1 "Supporting frames" (P17): no count bound; a frame confirmed again is one
    supporting frame."""
    d = Drift()
    for k in range(an.MAX_EVIDENCE + 10):
        d.confirm(_moved(np.eye(4), 0.01 * k), _moved(np.eye(4), 0.01 * k))
    assert len(d.support) == an.MAX_EVIDENCE + 10
    d.confirm(np.eye(4), np.eye(4))
    assert len(d.support) == an.MAX_EVIDENCE + 10


def test_a_changed_estimate_resets_the_supporting_frames(tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """P17 on the prior-first engine: when a fit changes the estimate, its supporting frames
    are the new fit's inliers (and the frames confirmed under it), none of the old ones."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), p="drifting")])
    old = [[99.0, 99.0, 99.0]]
    m.drift.support = list(old)
    fitted = Drift(base_pose(0), base_pose(0), support=[[1.0, 2.0, 3.0]])
    calls: list[int] = []

    def fit(self: AnchoredMap, *a: Any) -> tuple[Drift | None, dict[int, an.Placement]]:
        calls.append(1)
        return (copy.deepcopy(fitted) if len(calls) == 1 else None), {}

    monkeypatch.setattr(AnchoredMap, "_fit_drift", fit)
    m.update([frame("d1", base_pose(20), p="drifting")])
    assert old[0] not in m.drift.support and [1.0, 2.0, 3.0] in m.drift.support


def _older(name: str, T: np.ndarray, index: int, trust: str = "drifting",
           internal: bool = True) -> Any:
    fr = _drifting(name, T, T, index, 500)
    fr.work.trust = fr.work.prior["trust"] = trust
    fr.work.camera_id = "cam"
    if not internal:
        fr.internal = None
    return fr


def test_the_older_mapper_s_n_counts_frames_a_rerun_left_out() -> None:
    """map.md §1 "Drift estimate": n counts every drifting frame of the job that can support
    the estimate, whatever its final status. Three frames agreeing make a first estimate on
    their own; on a re-run that left out four more that could support it in the first attempt
    (``held``: their measured image-only poses stay in the fit's pool and in n, map.md §1 "Across
    reruns"), each disagreeing with the others, three of seven are under half: refused, the
    drift stays the identity."""
    shift = np.eye(4)
    shift[0, 3] = 0.5
    poses = [base_pose(20 * k) for k in range(3)]

    def job() -> list[Any]:
        return [_drifting(f"d{k}", T, shift @ T, k, 500) for k, T in enumerate(poses)]

    def gone(k: int) -> Any:
        T = base_pose(20 * k + 10)
        off = np.eye(4)
        off[2, 3] = 2.0 * (k + 1)  # each its own conflict: no two agree
        fr = _drifting(f"h{k}", T, off @ T, 10 + k, 500)
        fr.drift_obs = (T, 0.01, 0.2)
        return fr

    sim, _, _, _ = Updater._drift_estimate(job(), Sim3(), None)  # type: ignore[arg-type]
    assert sim is not None
    held = [gone(k) for k in range(4)]
    sim, sig, support, kept = Updater._drift_estimate(job(), Sim3(), None, held)  # type: ignore[arg-type]
    assert (sim, sig, support, kept) == (None, None, None, False)
    # held frames that agree with the job's are fit inliers and supporting ones
    agree = []
    for k in range(4):
        fr = gone(k)
        T = base_pose(20 * k + 10)
        fr.work.prior["T_map_cam"] = (shift @ T).tolist()
        agree.append(fr)
    sim, _, support, _ = Updater._drift_estimate(job(), Sim3(), None, agree)  # type: ignore[arg-type]
    assert sim is not None and support is not None and len(support) == 7
    # a frame the post-checks keep too close is in neither the pool nor n; alone, nothing fits
    frames = job()
    sim, _, _, _ = Updater._drift_estimate(  # type: ignore[arg-type]
        frames, Sim3(), None, held[:1], frozenset({0, 1, 2}))
    assert sim is None and all(fr.drift_obs is None and not fr.drift_outlier for fr in frames)
    assert all(fr.prior_residual is not None for fr in frames)
    frames = job()
    sim, _, _, kept = Updater._drift_estimate(  # type: ignore[arg-type]
        frames, Sim3(), None, (), frozenset({0, 1, 2}))
    assert sim is None and not kept and frames[0].prior_residual == pytest.approx((0.5, 0.0))


def test_the_older_mapper_s_supporting_frames() -> None:
    """P17 on the older mapper: a changed estimate's fit gives its inliers; under the estimate
    in force (kept or changed), its registered drifting frames join
    (canonical order, each once, no count bound), never a kept, a metric or a prior-less one."""
    shift = np.eye(4)
    shift[0, 3] = 0.5
    poses = [base_pose(20 * k) for k in range(3)]
    frames = [_drifting(f"d{k}", T, shift @ T, k, 500) for k, T in enumerate(poses)]
    prev = {"drift_sim": Sim3().to_dict(), "drift_sigma": [0.01, 0.2],
            "drift_support": [[99.0, 99.0, 99.0]]}
    sim, _, support, kept = Updater._drift_estimate(frames, Sim3(), prev)  # type: ignore[arg-type]
    assert sim is not None and not kept and support is not None
    assert [99.0, 99.0, 99.0] not in support and len(support) == 3
    # refused: the previous estimate stays
    weak = [_drifting(f"w{k}", T, shift @ T, k, 10) for k, T in enumerate(poses)]
    got = Updater._drift_estimate(weak, Sim3(), prev)  # type: ignore[arg-type]
    assert got[2] == prev["drift_support"] and got[3]
    assert Updater._drift_estimate([], Sim3(), prev)[3]  # type: ignore[arg-type]
    assert not Updater._drift_estimate([], Sim3(), None)[3]  # type: ignore[arg-type]
    an_ = _Anchored(Sim3(), "priors", 0.01, 0.0, drift_sim=Sim3(),
                    drift_support=[[99.0, 99.0, 99.0]], drift_kept=True)
    regs = [_older("r10", _moved(np.eye(4), 3.0), 0), _older("r2", _moved(np.eye(4), 2.0), 1),
            _older("r2b", _moved(np.eye(4), 2.0), 2),
            _older("k", _moved(np.eye(4), 5.0), 3, internal=False),
            _older("m", _moved(np.eye(4), 6.0), 4, trust="metric")]
    none = _older("n", _moved(np.eye(4), 7.0), 5)
    none.work.prior = None
    Updater._confirmed_support(an_, [*regs, none])  # type: ignore[arg-type]
    assert an_.drift_support == [[99.0, 99.0, 99.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    changed = _Anchored(Sim3(), "priors", 0.01, 0.0, drift_sim=Sim3(),
                        drift_support=[[1.0, 0.0, 0.0]])
    Updater._confirmed_support(changed, regs)  # type: ignore[arg-type]
    # a changed estimate: its new fit's inliers, then the job's registered drifting frames
    # confirmed under it, fit inliers or not (map.md §1 "Supporting frames")
    assert changed.drift_support == [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    # the new fit's outliers never join the support, even registered (map.md §1, R0896)
    outlier = _older("o", _moved(np.eye(4), 8.0), 6)
    outlier.drift_outlier = True
    changed.drift_support = [[1.0, 0.0, 0.0]]
    Updater._confirmed_support(changed, [*regs, outlier])  # type: ignore[arg-type]
    assert changed.drift_support == [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    identity = _Anchored(Sim3(), "priors", 0.01, 0.0)  # no estimate: no supporting frame
    Updater._confirmed_support(identity, regs)  # type: ignore[arg-type]
    assert identity.drift_support is None
    empty = _Anchored(Sim3(), "priors", 0.01, 0.0, drift_kept=True)
    Updater._confirmed_support(empty, regs[:1])  # type: ignore[arg-type]
    assert empty.drift_support == [[3.0, 0.0, 0.0]]


def test_the_older_mapper_s_floor_sigma_is_its_kept_frames_under_the_robot() -> None:
    """map.md §6 "Floor sigma", every engine: the older mapper's ``floor_sigma_m`` is the spread
    of the floor-level heights of the points under the robot from the fused frames the floor
    check kept; a frame it excluded or did not judge (``floor_inconsistent``) adds none, nor a
    wall beyond ``FLOOR_NEAR_M`` of every camera, nor a kept frame."""
    from oh_my_slam.service.cameras import Camera
    from oh_my_slam.service.update import kept_floor_sigma
    from tests.fakes.service import CAMERA

    rng = np.random.default_rng(3)
    down = np.eye(4)
    down[:3, :3] = np.diag([1.0, -1.0, -1.0])  # looking straight down from 1 m
    down[2, 3] = 1.0
    ahead = np.eye(4)  # looking along +x at a wall 3 m away, its foot at the floor's level
    ahead[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    ahead[2, 3] = 0.05
    grids = {"a": (1.0 + rng.normal(0.0, 0.003, (24, 32))).astype(np.float32),
             "b": (1.0 + rng.normal(0.0, 0.05, (24, 32))).astype(np.float32),
             "w": np.full((24, 32), 3.0, np.float32)}
    internal = SimpleNamespace(depth=lambda name: grids.get(name))
    cams = {"cam": Camera.from_json(CAMERA)}

    def row(name: str, T: np.ndarray, **kw: Any) -> dict[str, Any]:
        return {"name": name, "internal": name, "camera_id": "cam", "T_map_cam": T.tolist(),
                "pose_state": "fused", **kw}

    rows = [row("a", down), row("b", down, floor_inconsistent=True),
            {**row("k", down), "pose_state": "kept_at_prior", "internal": None},
            row("x", down, camera_id="other"), row("w", ahead), row("n", down)]  # n: no depth
    sigma = kept_floor_sigma(rows, internal, Sim3(), cams, 0.0)  # type: ignore[arg-type]
    assert sigma == pytest.approx(0.003, abs=0.001)
    assert kept_floor_sigma(rows[1:2], internal, Sim3(), cams, 0.0) \
        == an.FLOOR_SIGMA_DEFAULT_M  # type: ignore[arg-type]


# -- SI-20: locate's height_sigma over registered references ------------------------------------


def _kf(name: str, sp: float, registered: bool, hs: float | None = None) -> relocalize.Keyframe:
    return relocalize.Keyframe(name, np.eye(4), K.K(),
                               np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8),
                               np.zeros((0, 3), np.float32), sp, 0.1, False, hs, registered)


def test_height_sigma_step_3_counts_registered_references_only() -> None:
    """api.md §6 height_sigma step 3 (P17, SI-20): the median sigma_pos_m / √3 of the
    registered references, kept ones skipped; none left: the default (step 4)."""
    q = SimpleNamespace(camera_z_sigma_given=False, camera_z_sigma=relocalize.DEFAULT_HEIGHT_SIGMA_M)
    idx = relocalize.Index([_kf("r", 0.03, True), _kf("k", 0.9, False), _kf("r2", 0.05, True)])
    got = relocalize._ref_z_sigma(q, np.array([0, 1, 2]), idx)  # type: ignore[arg-type]
    assert got == pytest.approx(0.04 / np.sqrt(3.0))
    only_kept = relocalize._ref_z_sigma(q, np.array([1]), idx)  # type: ignore[arg-type]
    assert only_kept == relocalize.DEFAULT_HEIGHT_SIGMA_M
    # step 2 is unchanged: the sigma every reference carried when sent
    idx2 = relocalize.Index([_kf("k", 0.9, False, 0.07)])
    assert relocalize._ref_z_sigma(q, np.array([0]), idx2) == 0.07  # type: ignore[arg-type]


def test_the_locate_index_carries_each_reference_s_status(tmp_path: Path) -> None:
    """SI-20: ``derived._build_index`` sets ``Keyframe.registered`` from the row's
    ``pose_state``."""
    from oh_my_slam.service import derived

    names = ["f", "k"]
    z_f = {"uv": np.zeros((0, 2), np.float32), "desc": np.zeros((0, 32), np.uint8),
           "size": np.array([64, 48])}
    feats = tmp_path / "m" / "features"
    feats.mkdir(parents=True)
    for n in names:
        np.savez(feats / f"{n}.npz", **z_f)
    vdir = tmp_path / "v"
    vdir.mkdir()
    # the second keyframe's lifted mask, the first's missing (an index written before oms/2.12)
    np.savez(vdir / "locate.npz", p0=np.zeros((0, 3), np.float32),
             p1=np.zeros((0, 3), np.float32), l1=np.zeros(0, bool))
    rows = [{"name": "f", "camera_id": "cam", "T_map_cam": np.eye(4).tolist(),
             "sigma_pos_m": 0.01, "pose_state": "fused"},
            {"name": "k", "camera_id": "cam", "T_map_cam": np.eye(4).tolist(),
             "sigma_pos_m": 0.02, "pose_state": "kept_at_prior", "depth_scale_sigma_rel": 0.08}]
    # a monocular version recorded with the nominal 0.10: its depth's scale sigma is the measured
    # constant (oms/2.12); a keyframe with its own depth scale takes its own
    dv = SimpleNamespace(name="m", dir=vdir, record={"frames": rows, "scale_source": "monocular",
                                                     "scale_sigma_rel": 0.1},
                         meta={"keyframes": names, "keys": {n: n for n in names}})
    # an index written before oms/2.17: its sensor depth from the mapper map (none here)
    self = SimpleNamespace(store=None, dir=lambda name: tmp_path / name,
                           _sensor_grids=lambda dv: {})
    cams = {"cam": CAM}
    idx = derived.Derived._build_index(self, dv, cams)  # type: ignore[arg-type]
    assert [k.registered for k in idx.keyframes] == [True, False]
    assert [k.scale_sigma_rel for k in idx.keyframes] == [0.65, 0.08]
    assert idx.keyframes[0].lifted is None and idx.keyframes[1].lifted is not None


def test_the_older_mapper_s_drifting_displacement_is_in_map_metres() -> None:
    """map.md §1 (displacement): on the older mapper a drifting frame's ``prior_residual`` is
    its committed pose against the prior as placed in the map frame through the drift estimate
    (``drift_sim.inverse()``), in map metres, not in the priors' odometry metres."""
    from oh_my_slam.mapping import anchor
    from oh_my_slam.mapping.anchor import Anchor

    S = Sim3(2.0, np.eye(3), np.array([0.3, 0.0, 0.0]))  # the odometry runs at twice the map
    poses = [base_pose(20 * k) for k in range(5)]
    priors = [S.pose(T) for T in poses]
    priors[4][0, 3] += 0.02  # 1 cm in the map, 2 cm of odometry
    frames = [_drifting(f"d{k}", T, P, k, 500) for k, (T, P) in enumerate(zip(poses, priors,
                                                                               strict=True))]
    sim, _, _, _ = Updater._drift_estimate(frames, Sim3(), None)  # type: ignore[arg-type]
    assert sim is not None and sim.s == pytest.approx(2.0, rel=0.05)
    for fr, T, P in zip(frames, poses, priors, strict=True):
        dp, dr = fr.prior_residual
        want = float(np.linalg.norm(T[:3, 3] - sim.inverse().pose(P)[:3, 3]))
        assert dp == pytest.approx(want, abs=1e-9)
        odo = anchor.residual(sim, Anchor(fr.work.name, "drifting", T, P))[0]
        assert dp == pytest.approx(odo / sim.s, rel=1e-6, abs=1e-9)
    assert frames[4].prior_residual[0] > 0.004


def test_the_older_mapper_keeps_its_floor_by_the_kept_frames_sigma() -> None:
    """map.md §6 "Floor across versions" (oms/2.5) on the older mapper: the retention band is
    the new estimate's own ``floor_sigma_m`` (the kept frames' spread about it,
    ``kept_floor_sigma``), not the mapper cloud's; the sigma recorded is the one about the floor
    kept."""
    from oh_my_slam.service.update import floor_across

    asked: list[float] = []

    def sigma_of(z: float) -> float:
        asked.append(z)
        return 0.04 if z == 0.2 else 0.01  # 3 x 0.04 = 0.12 m about the new estimate

    # 0.1 m apart: beyond the 0.06 m band the cloud's sigma (default) gives, within the 0.12 m
    # one the kept frames' gives: the previous floor stays, with the spread about it
    assert floor_across(0.1, 0.2, sigma_of, 0.02) == (0.1, 0.01) and asked == [0.2, 0.1]
    asked.clear()
    assert floor_across(0.5, 0.2, sigma_of, 0.02) == (0.2, 0.04) and asked == [0.2]
    assert floor_across(None, 0.2, sigma_of, 0.02) == (0.2, 0.04)
    assert floor_across(0.1, None, sigma_of, 0.02) == (None, 0.02)


def test_a_heightless_base_volume_is_rebuilt(tmp_path: Path) -> None:
    """map.md §6 Floor band: a version's volume never extends one derived before surface
    heights (no ``hit_dz``, voxel centres): it is rebuilt from its frames."""
    import io

    from oh_my_slam.mapping import navgrid
    from oh_my_slam.service.derived import Derived
    from tests.synth.room import Room, look, render

    room = Room(half=(2.0, 2.0), boxes=[])
    T = look(0.0, (0.0, 0.0, 0.5), -20.0)
    _, z = render(room, T, K, supersample=1)
    v = navgrid.Volume()
    v.integrate("a", z, K.K(), T)
    store = SimpleNamespace(dir=lambda name: tmp_path, listeners=[], pruned=[], replacing=[],
                            preparing=[])
    d = Derived(store, lambda p: None)  # type: ignore[arg-type,return-value,arg-type]
    (tmp_path / "derived" / "1").mkdir(parents=True)
    (tmp_path / "derived" / "1" / "volume.npz").write_bytes(v.to_bytes())
    assert set(d._base_volume("m", 2).frames) == {"a"}
    data = dict(np.load(io.BytesIO(v.to_bytes())))
    del data["hit_dz"]
    buf = io.BytesIO()
    np.savez(buf, **data)
    (tmp_path / "derived" / "1" / "volume.npz").write_bytes(buf.getvalue())
    base = d._base_volume("m", 2)
    assert base.empty and base.hit_dz is not None and not base.frames
