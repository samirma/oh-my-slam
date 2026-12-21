"""The drift estimate's candidate pool (map.md §1 "Drift estimate"): prior-placed poses (the
origin, a component seed) are no observation, confirmation or supporting frame of the prior-first
engine's fit, and the older mapper measures a drifting frame's residual against its prior as
placed in map metres through the estimate's odometry scale."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.mapping.anchored import AnchoredMap, FrameIn, Placement
from oh_my_slam.service.update import Updater
from tests.synth.room import base_pose
from tests.unit.test_round7 import _drifting
from tests.unit.test_texture_aliasing import K, cam


def _prior_frame(name: str, P: np.ndarray) -> FrameIn:
    return FrameIn(name, "cam", np.zeros((2, 2, 3), np.uint8), K,
                   prior={"trust": "drifting", "T_map_cam": P.tolist(), "sigma_pos_m": 0.3,
                          "sigma_rot_deg": 5.0})


@pytest.mark.parametrize("method", ["origin", "prior"])
def test_a_prior_placed_pose_is_no_drift_evidence(tmp_path: Path, method: str) -> None:
    """The origin or a component seed placed at its drifting prior has no independent image-only
    pose: it is in no fit's candidate pool, confirms nothing and supports nothing (map.md §1)."""
    m = AnchoredMap(tmp_path / "m")
    m.created_with = "drifting"
    P = cam((2.0, 0.0, 0.5))
    f = _prior_frame("o", P)
    pl = Placement("o", "registered", None, P, 0.01, 0.1, 0, method, (0.0, 0.0),
                   has_prior=True, prior_share=(1.0, 1.0))
    assert m._drift_evidence([f], {0: pl}) == []
    m._close_drift([f], {0: pl}, m.drift)
    assert m.drift.ref_T is None and m.drift.support == []


def test_an_image_confirmed_pose_is_drift_evidence(tmp_path: Path) -> None:
    m = AnchoredMap(tmp_path / "m")
    m.created_with = "drifting"
    P = cam((2.0, 0.0, 0.5))
    V = P.copy()
    V[0, 3] += 0.05
    f = _prior_frame("a", P)
    pl = Placement("a", "registered", None, V, 0.05, 0.5, 200, "pnp", (0.0, 0.0), align_T=V,
                   image_sigmas=(0.05, 0.5), inlier_share=0.5, measurable=True)
    assert [o.name for o in m._drift_evidence([f], {0: pl})] == ["a"]
    m._close_drift([f], {0: pl}, m.drift)
    assert m.drift.ref_T is not None and m.drift.support == [P[:3, 3].tolist()]


def test_the_older_mapper_s_drifting_residual_is_in_map_metres() -> None:
    """A drifting prior as placed through an estimate whose odometry over-counts by 25 %: the
    residual of a frame 1 m off it is 1 m in the map, not 1.25 m of odometry (map.md §1
    "New-frame displacement", R0859)."""
    S = Sim3(1.25, np.eye(3), np.array([0.2, -0.1, 0.0]))
    poses = [base_pose(0, 0.8 * k, 0.3 * (k % 2)) for k in range(4)]
    frames: list[Any] = []
    for k, T in enumerate(poses):
        moved = T.copy()
        if k == 3:
            moved[:3, 3] += [0.0, 1.0, 0.0]  # its prior lies 1 m (map) off its image pose
        frames.append(_drifting(f"d{k}", T, S.pose(moved), k, 500))
    sim, _, _, _ = Updater._drift_estimate(frames, Sim3(), None)
    assert sim is not None and sim.s == pytest.approx(1.25, rel=1e-3)
    assert frames[3].drift_outlier
    assert frames[3].prior_residual[0] == pytest.approx(1.0, abs=0.01)
    assert frames[0].prior_residual[0] == pytest.approx(0.0, abs=0.01)


def test_a_later_keyframe_carves_what_it_sees_through(tmp_path: Path) -> None:
    """map.md §3 "What a later observation does": fusing a keyframe removes the cloud's voxels in
    front of the surface it measures beyond fusion's tolerance (stale content), keeps those at the
    surface (averaged), behind it (occluded) or outside its view, and is never fooled by an edge
    or an ignored pixel."""
    from oh_my_slam.core.types import Intrinsics
    from oh_my_slam.mapping import anchored as an

    m = AnchoredMap(tmp_path / "m")
    m.scale.sigma_rel = 0.01  # a map scaled by depth images (the scale sigma widens the tolerance)
    Kg = Intrinsics(50.0, 50.0, 32.0, 24.0, 64, 48)
    T = np.eye(4)  # looking along +z from the origin
    kf = an.Keyframe("k000001", "b", "cam", Kg, T, 0.01, 0.1, "fused", None, "sensor")
    depth = np.full((48, 64), 2.0, np.float32)
    rgb = np.full((48, 64, 3), 90, np.uint8)
    m._fuse(rgb, None, kf, depth, Kg)  # an empty cloud: nothing to carve, the wall fused
    wall = len(m.cloud.keys)
    stale = np.array([[0.0, 0.0, 1.0],  # seen through: carved
                      [0.1, 0.0, 1.99],  # at the surface, within tolerance: kept
                      [0.0, 0.1, 3.0],  # behind it: occluded, kept
                      [5.0, 0.0, 1.0],  # outside its view: kept
                      [0.0, 0.0, -1.0],  # behind the camera: kept
                      [-0.44, 0.0, 1.0]])  # in front of the wall's edge pixels: kept
    m.cloud.add(stale, np.zeros((len(stale), 3)))
    ignore = np.zeros((48, 64), bool)
    ignore[29:33, 30:35] = True  # a masked person here: no carving through it
    m.cloud.add(np.array([[0.0, 0.2, 1.5]]), np.zeros((1, 3)))
    edge = depth.copy()
    edge[:, :10] = 0.0  # no depth there: the voxel in front of its edge is never carved
    m._fuse(rgb, ignore, kf, edge, Kg)
    got = m.cloud.points()
    near = np.linalg.norm(got - [0.0, 0.0, 1.0], axis=1).min()
    assert near > 0.02  # the stale voxel is gone
    for p in stale[1:]:
        assert np.linalg.norm(got - p, axis=1).min() < 0.03, p
    assert np.linalg.norm(got - [0.0, 0.2, 1.5], axis=1).min() < 0.03  # behind an ignored pixel
    assert len(m.cloud.keys) >= wall
    # monocular depth is looser: a voxel 5 cm in front of its surface is noise, not a change
    m2 = AnchoredMap(tmp_path / "m2")
    m2.scale.sigma_rel = 0.01
    mono = an.Keyframe("k000002", "c", "cam", Kg, T, 0.01, 0.1, "fused", None, "mono")
    m2.cloud.add(np.array([[0.0, 0.0, 1.95]]), np.zeros((1, 3)))
    m2._fuse(rgb, None, mono, depth, Kg)
    assert np.linalg.norm(m2.cloud.points() - [0.0, 0.0, 1.95], axis=1).min() < 0.03
    # the map's common scale sigma cancels in a same-scale visibility comparison: a monocular
    # map's loose scale (0.65) does not disable carving (map.md §3)
    m3 = AnchoredMap(tmp_path / "m3")
    m3.scale.sigma_rel = 0.65
    m3.cloud.add(np.array([[0.0, 0.0, 1.0]]), np.zeros((1, 3)))
    m3._fuse(rgb, None, an.Keyframe("k000003", "d", "cam", Kg, T, 0.01, 0.1, "fused", None,
                                    "mono"), depth, Kg)
    assert np.linalg.norm(m3.cloud.points() - [0.0, 0.0, 1.0], axis=1).min() > 0.02


def test_the_cloud_is_fused_in_request_order(tmp_path: Path) -> None:
    """map.md §3 "Order of addition" (C13, R0400): the frames of a job register in canonical
    name order, but the later one in the request wins in the cloud: what it sees through goes,
    whatever the names; an agreeing pair gives the same cloud either way. The order is kept
    with the map (a re-fusion follows it) and never changes the registration's."""
    from tests.unit.test_anchored import frame

    def with_box(name: str, yaw: float) -> Any:
        """A view with something 0.4 of the way to the wall in its middle."""
        f = frame(name, base_pose(yaw))
        assert f.depth is not None
        d = f.depth.copy()
        h, w = d.shape
        d[h // 2 - 12:h // 2 + 12, w // 2 - 12:w // 2 + 12] *= 0.6
        f.depth = d
        return f

    def run(folder: str, frames: list[Any]) -> tuple[AnchoredMap, Any]:
        m = AnchoredMap(tmp_path / folder)
        pls = m.update(frames)
        assert [pl.status for pl in pls] == ["registered"] * 2
        assert [k.name for k in m.keyframes] == ["a", "z"]  # canonical, as before
        return m, {k.name: k.order for k in m.keyframes}

    def stale(m: AnchoredMap) -> int:
        """Voxels where the box stood, in the frame that saw it."""
        T = base_pose(0)
        z = frame("t", T).depth
        assert z is not None
        h, w = z.shape
        X = (m.cloud.points() - T[:3, 3]) @ T[:3, :3]
        near = np.abs(X[:, :2]).max(axis=1) < 0.05
        return int((near & (np.abs(X[:, 2] - 0.6 * z[h // 2, w // 2]) < 0.1)).sum())

    m, order = run("gone", [with_box("z", 0.0), frame("a", base_pose(5.0))])
    assert order == {"z": 0, "a": 1} and stale(m) == 0
    m.save(final=True)
    back = AnchoredMap.load(m.root)
    assert {k.name: k.order for k in back.keyframes} == order
    back._refuse(set())
    assert stale(back) == 0
    there, order = run("there", [frame("a", base_pose(5.0)), with_box("z", 0.0)])
    assert order == {"a": 0, "z": 1} and stale(there) > 0
    # a map stored before the order was kept: its keyframes in their list's, then the job's
    for k in m.keyframes:
        k.order = None
    m.update([frame("c", base_pose(20.0)), frame("b", base_pose(25.0))])
    assert m._addition() == {k.id: {"a": 0, "z": 1, "c": 2, "b": 3}[k.name] for k in m.keyframes}
    # agreeing observations: the same cloud in either order
    x, _ = run("x", [frame("z", base_pose(0.0)), frame("a", base_pose(5.0))])
    y, _ = run("y", [frame("a", base_pose(5.0)), frame("z", base_pose(0.0))])
    np.testing.assert_array_equal(x.cloud.keys, y.cloud.keys)
    np.testing.assert_allclose(x.cloud.points(), y.cloud.points(), atol=1e-9)


def test_the_service_gives_the_engines_the_request_order(tmp_path: Path) -> None:
    """``service.prior_first``: the order of fusion is the request's over both engines' frames,
    a frame rejected before registration left out."""
    from oh_my_slam.service.store import Store
    from oh_my_slam.service.update import Updater

    seen: list[str] = []
    real = AnchoredMap._fuse

    def spy(self: AnchoredMap, image: Any, ignore: Any, kf: Any, *a: Any) -> None:
        seen.append(kf.name)
        real(self, image, ignore, kf, *a)

    from oh_my_slam.service.jobs import Job
    from oh_my_slam.service.update import FrameWork, UpdateWork
    from tests.fakes.service import FakeBackend
    from tests.unit.test_service_prior_first import CAM, prior, shot

    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    work = []
    for i, (name, dy) in enumerate([("c", -0.6), ("a", 0.0), ("b", 0.6)]):
        T = base_pose(0, dy)
        img, dep, z = shot(T)
        backend.mono_depth[hashlib.sha256(img).hexdigest()] = z
        # "a" without a prior nor depth: MapAnything's
        backend.mv_add(img, T)
        work.append(FrameWork(i, name, "cam", img, None if name == "a" else dep,
                              None if name == "a" else prior(T)))
    job = Job("j", "m", 0.0)
    job.work = UpdateWork("m", work, cameras={"cam": CAM})
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OH_MY_SLAM_NONE_ENGINE", "mapanything")
        mp.setattr(AnchoredMap, "_fuse", spy)
        Updater(store, backend)(job, lambda: None)
    assert job.state == "committed", (job.error, job.quality)
    assert seen == ["c", "a", "b"]
