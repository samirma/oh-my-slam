"""The older mapper's drift estimate (map.md §1 "Drift estimate", "Odometry epochs"; every
engine): a stale epoch's frame gives nothing and is placed as sent, a newer epoch restarts the
estimate, the candidate pool is in canonical name order, and each trial estimate judges its
frames by their priors' sigmas drift-grown under it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import anchor
from oh_my_slam.mapping.anchor import Anchor, Sim3
from oh_my_slam.service.update import (
    Updater,
    _Anchored,
    _trial_grown,
    job_epoch,
    mapper_drift_correction,
)
from tests.synth.room import base_pose
from tests.unit.test_dry_run_mapper import client  # noqa: F401  (the older mapper's service)
from tests.unit.test_round7 import _drifting


def _of(fr: Any, epoch: int) -> Any:
    fr.work.prior["odometry_epoch"] = epoch
    return fr


def _metric(epoch: int) -> Any:
    return SimpleNamespace(work=SimpleNamespace(trust="metric", prior={
        "trust": "metric", "odometry_epoch": epoch}))


def test_the_job_epoch() -> None:
    T = base_pose(0)
    d = [_of(_drifting(f"d{k}", T, T, k, 500), e) for k, e in enumerate((0, 2))]
    # a map's first job: its newest epoch, metric priors included; no restart
    assert job_epoch([d[0], _metric(3)], None) == (3, False)
    assert job_epoch([], None) == (0, False)
    # a later job: a newer drifting epoch restarts the estimate; else the previous one's stays
    assert job_epoch(d, {"drift_epoch": 1}) == (2, True)
    assert job_epoch(d[:1], {"drift_epoch": 1}) == (1, False)
    assert job_epoch([_metric(5)], {}) == (0, False)  # only drifting priors restart it


def _shifted(n: int, epoch: int = 0) -> list[Any]:
    shift = np.eye(4)
    shift[0, 3] = 0.5
    poses = [base_pose(20 * k) for k in range(n)]
    return [_of(_drifting(f"d{k}", T, shift @ T, k, 500), epoch) for k, T in enumerate(poses)]


def test_a_stale_epoch_s_frames_give_nothing_and_are_placed_as_sent() -> None:
    """Two frames of the estimate's epoch support a first estimate (n = 2); three of a stale
    epoch, far off their priors, are no fit observation, not in n (with them, 2 of 5 would not
    support it) and never fit outliers: their residuals are against their priors as sent."""
    frames = _shifted(2, epoch=1)
    stale = _shifted(3)
    for k, fr in enumerate(stale):
        fr.work.name, fr.work.index = f"s{k}", 10 + k
        P = np.array(fr.work.prior["T_map_cam"])
        P[1, 3] += 2.0
        fr.work.prior["T_map_cam"] = P.tolist()
    prev = {"drift_sim": None, "drift_epoch": 1}
    sim, _, support, kept = Updater._drift_estimate([*frames, *stale], Sim3(), prev)
    assert sim is not None and not kept and support is not None and len(support) == 2
    assert not any(fr.drift_outlier for fr in [*frames, *stale])
    assert all(fr.drift_obs is None for fr in stale)
    for fr in stale:  # its internal pose is the true one
        assert fr.prior_residual[0] == pytest.approx(np.hypot(0.5, 2.0), abs=1e-6)


def test_a_newer_epoch_restarts_the_estimate() -> None:
    frames = _shifted(4, epoch=2)
    before = Sim3(1.0, np.eye(3), np.array([5.0, 0.0, 0.0]))
    prev = {"drift_sim": before.to_dict(), "drift_sigma": [0.01, 0.1], "drift_support": [[0.0,
            0.0, 0.0]], "drift_epoch": 1}
    assert Updater._previous_drift(prev, frames) == (None, None, None)
    assert Updater._previous_drift(prev)[0] is not None
    sim, _, _, kept = Updater._drift_estimate(frames, Sim3(), prev)
    # a first estimate in the new epoch (not a change from the old one, which is dropped)
    assert sim is not None and not kept
    assert sim.inverse().t[0] == pytest.approx(-0.5, abs=1e-3)


def test_stale_frames_are_kept_as_sent_ungrown_and_unsupporting() -> None:
    fr = _of(_drifting("s", base_pose(0), base_pose(30), 0, 500), 0)
    fr.unconfirmed, fr.sigma_pos_m, fr.sigma_rot_deg, fr.pose = "no_overlap", None, None, None
    drift = Sim3(1.0, np.eye(3), np.array([1.0, 0.0, 0.0]))
    Updater._keep_at_prior(fr, drift, (0.05, 0.5), [[9.0, 0.0, 0.0]], epoch=1)
    np.testing.assert_allclose(fr.pose, base_pose(30))
    assert fr.sigma_pos_m == pytest.approx(0.02)
    Updater._keep_at_prior(fr, drift, (0.05, 0.5), [[9.0, 0.0, 0.0]], epoch=0)
    assert fr.sigma_pos_m > 0.05 and not np.allclose(fr.pose, base_pose(30))
    # the correction a stale prior gets: none
    got = mapper_drift_correction([fr], drift, 1)
    assert got is not None and got["translation_m"] == 0.0
    assert mapper_drift_correction([fr], drift, 0)["translation_m"] == pytest.approx(1.0)
    # its bound is its prior's own, ungrown; and it is no supporting frame
    a = _Anchored(Sim3(), "priors", 0.01, 0.0, drift_sim=drift, drift_sigma=(5.0, 50.0),
                  drift_support=[[0.0, 0.0, 0.0]], drift_epoch=1)
    fr.prior_residual, fr.prior_tilt, fr.drift_outlier = (0.5, 0.0), None, False
    assert Updater._conflicts(fr, a, None)  # (grown by 5 m it would not conflict)
    a.drift_epoch = 0
    assert not Updater._conflicts(fr, a, None)
    a.drift_epoch, a.drift_kept = 1, True
    Updater._confirmed_support(a, [fr])
    assert a.drift_support == [[0.0, 0.0, 0.0]]


def test_the_pool_is_in_canonical_name_order() -> None:
    """Held set-aside frames join the pool among the placed ones by name, not after them."""
    seen: list[list[str]] = []
    real = anchor.fit

    def spy(anchors: list[Anchor], *a: Any, **k: Any) -> Any:
        seen.append([x.name for x in anchors])
        return real(anchors, *a, **k)

    frames = _shifted(4)
    names = ["d10", "d2", "d1", "d3"]
    for fr, n in zip(frames, names, strict=True):
        fr.work.name = n
    held = frames[2]
    held.drift_obs = (held.internal.T, 0.05, 0.5)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(anchor, "fit", spy)
        Updater._drift_estimate([frames[0], frames[1], frames[3]], Sim3(), None, [held])
    assert seen == [["d1", "d2", "d3", "d10"]]


def test_each_trial_judges_by_drift_grown_prior_sigmas() -> None:
    """map.md §1: a frame's residual against a trial estimate is judged by its prior's sigma
    drift-grown under that estimate: one far from the trial's supporting frames may lie farther
    from it than its sigma as sent allows and still be an inlier."""
    T = [base_pose(20 * k) for k in range(4)]
    far = base_pose(0, x=12.0)
    src = [*T, far]
    dst = [t.copy() for t in src]
    dst[4][1, 3] += 0.4  # 0.4 m off: beyond 3 x 0.05, within 3 x its grown sigma (1.2 m away)
    anchors = [Anchor(f"a{k}", "drifting", s, d, 0.05, 0.5) for k, (s, d)
               in enumerate(zip(src, dst, strict=True))]
    prior = {"trust": "drifting", "sigma_pos_m": 0.05, "sigma_rot_deg": 0.5}
    grown = _trial_grown([(a, prior, (0.0, 0.0)) for a in anchors])
    plain = anchor.fit(anchors, scale=1.0)
    assert plain.inliers == [True] * 4 + [False]
    fit = anchor.fit(anchors, scale=1.0, grown=grown)
    assert fit.inliers == [True] * 5
    g = grown([0])
    assert g[0].sigma_pos_m == pytest.approx(0.05)  # the trial's own reference: as sent
    assert g[4].sigma_pos_m > 1.0  # 12 m from it


def test_the_older_mapper_reports_a_signalled_restart() -> None:
    """map.md §1 "Odometry epochs": ``quality.drift_correction.restarted`` is ``signalled`` on
    the older mapper when the job's drifting priors name a newer epoch than the previous
    version's estimate (``job_epoch``), on a job and on a dry run; null otherwise (R0936)."""
    from oh_my_slam.service.dry_run import _mapper_drift

    frames = _shifted(2, epoch=2)
    got = mapper_drift_correction(frames, None, 2, True)
    assert got is not None and got["restarted"] == "signalled"
    assert mapper_drift_correction(frames, None, 2)["restarted"] is None
    before = Sim3(1.0, np.eye(3), np.array([5.0, 0.0, 0.0]))
    prev = {"drift_sim": before.to_dict(), "drift_sigma": [0.01, 0.1],
            "drift_support": [[0.0, 0.0, 0.0]], "drift_epoch": 1}
    dry = _mapper_drift(Updater, frames, prev)  # type: ignore[arg-type]
    assert dry is not None and dry["restarted"] == "signalled"
    assert dry["translation_m"] == 0.0  # the identity of the new epoch
    same = _mapper_drift(Updater, _shifted(2, epoch=1), prev)  # type: ignore[arg-type]
    assert same is not None and same["restarted"] is None


# -- an unsignalled re-anchor (map.md §1 "Odometry epochs", R0936) --------------------------------


def _reanchored_job(hits: int, n: int) -> list[Any]:
    """``n`` frames measured at their true poses, ``hits`` with priors as sent there, the
    others with priors that the previous estimate (1 m along x) places there."""
    out = []
    shift = np.eye(4)
    shift[0, 3] = 1.0
    for k in range(n):
        T = base_pose(20 * k)
        fr = _drifting(f"d{k}", T, T if k < hits else shift @ T, k, 500)
        fr.drift_obs = (T, 0.02, 0.5)
        out.append(fr)
    return out


def test_the_unsignalled_test_needs_support_and_a_majority() -> None:
    prev = {"drift_sim": Sim3(1.0, np.eye(3), np.array([1.0, 0.0, 0.0])).to_dict(),
            "drift_sigma": [0.01, 0.1], "drift_epoch": 0,
            "drift_support": [base_pose(0)[:3, 3].tolist()]}
    found = Updater._reanchored
    assert found(_reanchored_job(3, 3), prev, (0, False))
    assert found(_reanchored_job(3, 5), prev, (0, False))
    assert not found(_reanchored_job(3, 6), prev, (0, False))  # half of them, not more
    assert not found(_reanchored_job(2, 2), prev, (0, False))  # below DRIFT_MIN_SUPPORT
    frames = _reanchored_job(3, 3)
    assert not found(frames, {"drift_epoch": 0}, (0, False))  # no estimate
    assert not found(frames, prev, (1, True))  # signalled: restarted already
    frames[0].drift_obs = None  # it cannot support an estimate: neither a hit nor counted
    assert not found(frames, prev, (0, False))
    assert found([*frames, *_reanchored_job(3, 3)], prev, (0, False))


def _drift_job(c: Any, tag: str, seed: int, dx: float, extra: float = 0.0) -> dict[str, Any]:
    """Three drifting frames whose priors lie ``dx`` m along x off their true poses."""
    from tests.fakes.service import pose, textured

    frames, files = [], {}
    for k in range(3):
        T = pose(25.0 * k, 0.4 * k + extra, 0.3)
        files[f"{tag}{k}"] = c.backend.add(textured(seed + k), T)
        P = T.copy()
        P[0, 3] += dx
        frames.append({"name": f"{tag}{k}", "image": f"{tag}{k}", "camera_id": "cam",
                       "prior": {"trust": "drifting", "T_map_cam": P.tolist(),
                                 "sigma_pos_m": 0.02, "sigma_rot_deg": 1.0}})
    return {"frames": frames, "files": files}


def _drifted_map(c: Any) -> None:
    """A map of metric frames, then a drift estimate of 1 m along x."""
    from tests.fakes.service import CAMERA, pose, textured

    frames, files = [], {}
    for k in range(3):
        T = pose(30.0 * k, 0.5 * k, 0.0)
        files[f"m{k}"] = c.backend.add(textured(k), T)
        frames.append({"name": f"m{k}", "image": f"m{k}", "camera_id": "cam",
                       "prior": {"trust": "metric", "T_map_cam": T.tolist(),
                                 "sigma_pos_m": 0.02, "sigma_rot_deg": 1.0}})
    c.update("m", frames, files, {"cam": CAMERA})
    job = c.update("m", **_drift_job(c, "d", 20, 1.0))
    assert job["quality"]["drift_correction"]["translation_m"] == pytest.approx(1.0, abs=0.02)
    assert job["quality"]["drift_correction"]["restarted"] is None


def test_an_unsignalled_reanchor_restarts_and_registers_again(client: Any) -> None:  # noqa: F811
    """The priors jump back 1 m without a new epoch: the older mapper restarts the estimate,
    registers the whole job again under it and reports ``detected``; nothing conflicts."""
    _drifted_map(client)
    calls = len(client.backend.calls)
    job = client.update("m", **_drift_job(client, "r", 40, 0.0, 0.1))
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 3
    got = job["quality"]["drift_correction"]
    assert got["restarted"] == "detected"
    assert got["translation_m"] == pytest.approx(0.0, abs=0.02)
    assert client.backend.calls[calls:] == [client.backend.calls[calls]] * 2  # all, twice
    v = client.service.store.version("m")
    assert v["drift_epoch"] == 0
    assert Updater._previous_drift(v)[0].t == pytest.approx([0.0] * 3, abs=0.02)
    # the next job runs under the restarted estimate: no second restart
    job = client.update("m", **_drift_job(client, "s", 60, 0.0, 0.2))
    assert job["quality"]["drift_correction"]["restarted"] is None


def test_a_restarted_job_the_mapper_then_leaves_unplaced_keeps_its_priors_as_sent(
        client: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The second registration places nothing: the frames are kept at their priors under the
    restarted estimate (the identity), never the previous one."""
    _drifted_map(client)
    real = client.backend.register

    def once(*a: Any, **k: Any) -> Any:
        out = real(*a, **k)
        client.backend.nothing = True
        return out

    monkeypatch.setattr(client.backend, "register", once)
    req = _drift_job(client, "r", 40, 0.0, 0.1)
    job = client.update("m", **req)
    assert [i["status"] for i in job["inputs"]] == ["kept_at_prior"] * 3
    for row, f in zip(job["inputs"], req["frames"], strict=True):
        np.testing.assert_allclose(row["T_map_cam"], f["prior"]["T_map_cam"], atol=1e-6)
    assert job["quality"]["drift_correction"]["restarted"] == "detected"
    assert job["quality"]["drift_correction"]["translation_m"] == 0.0
    assert client.service.store.version("m")["drift_sim"] is None
