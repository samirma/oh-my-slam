"""Fusing an update's keyframes into the cloud (map.md §3): what a later observation removes, and
the order of addition."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping.anchored import AnchoredMap
from oh_my_slam.service.update import Updater
from tests.synth.room import base_pose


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
    kf = an.Keyframe("k000001", "b", "cam", Kg, T, 0.01, 0.1, "sensor")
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
    mono = an.Keyframe("k000002", "c", "cam", Kg, T, 0.01, 0.1, "mono")
    m2.cloud.add(np.array([[0.0, 0.0, 1.95]]), np.zeros((1, 3)))
    m2._fuse(rgb, None, mono, depth, Kg)
    assert np.linalg.norm(m2.cloud.points() - [0.0, 0.0, 1.95], axis=1).min() < 0.03
    # the map's common scale sigma cancels in a same-scale visibility comparison: a monocular
    # map's loose scale (0.65) does not disable carving (map.md §3)
    m3 = AnchoredMap(tmp_path / "m3")
    m3.scale.sigma_rel = 0.65
    m3.cloud.add(np.array([[0.0, 0.0, 1.0]]), np.zeros((1, 3)))
    m3._fuse(rgb, None, an.Keyframe("k000003", "d", "cam", Kg, T, 0.01, 0.1, "mono"), depth, Kg)
    assert np.linalg.norm(m3.cloud.points() - [0.0, 0.0, 1.0], axis=1).min() > 0.02


def test_the_cloud_is_fused_in_request_order(tmp_path: Path) -> None:
    """map.md §3 "Order of addition": the frames of a job register in canonical
    name order, but the later one in the request wins in the cloud: what it sees through goes,
    whatever the names; an agreeing pair gives the same cloud either way. The order is kept
    with the map and never changes the registration's."""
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
        z = frame("t", base_pose(0)).depth
        assert z is not None
        h, w = z.shape
        T = next(k.T for k in m.keyframes if k.name == "z")
        X = (m.cloud.points() - T[:3, 3]) @ T[:3, :3]
        near = np.abs(X[:, :2]).max(axis=1) < 0.05
        return int((near & (np.abs(X[:, 2] - 0.6 * z[h // 2, w // 2]) < 0.1)).sum())

    m, order = run("gone", [with_box("z", 0.0), frame("a", base_pose(5.0))])
    assert order == {"z": 0, "a": 1} and stale(m) == 0
    m.save(final=True)
    back = AnchoredMap.load(m.root)
    assert {k.name: k.order for k in back.keyframes} == order
    there, order = run("there", [frame("a", base_pose(5.0)), with_box("z", 0.0)])
    assert order == {"a": 0, "z": 1} and stale(there) > 0
    m.update([frame("c", base_pose(20.0)), frame("b", base_pose(25.0))])
    assert {k.name: k.order for k in m.keyframes} == {"z": 0, "a": 1, "c": 2, "b": 3}
    # agreeing observations: the same cloud in either order
    x, _ = run("x", [frame("z", base_pose(0.0)), frame("a", base_pose(5.0))])
    y, _ = run("y", [frame("a", base_pose(5.0)), frame("z", base_pose(0.0))])
    np.testing.assert_array_equal(x.cloud.keys, y.cloud.keys)
    np.testing.assert_allclose(x.cloud.points(), y.cloud.points(), atol=1e-9)


def test_the_service_gives_the_engines_the_request_order(tmp_path: Path) -> None:
    """The job: the order of fusion is the request's over both engines' frames,
    a frame rejected before registration left out."""
    from oh_my_slam.service.store import Store

    seen: list[str] = []
    real = AnchoredMap._fuse

    def spy(self: AnchoredMap, image: Any, ignore: Any, kf: Any, *a: Any) -> None:
        seen.append(kf.name)
        real(self, image, ignore, kf, *a)

    from oh_my_slam.service.jobs import Job
    from oh_my_slam.service.update import FrameWork, UpdateWork
    from tests.fakes.service import FakeBackend
    from tests.unit.test_service_prior_first import CAM, shot

    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    work = []
    for i, (name, dy) in enumerate([("c", -0.6), ("a", 0.0), ("b", 0.6)]):
        T = base_pose(0, dy)
        img, dep, z = shot(T)
        backend.mono_depth[hashlib.sha256(img).hexdigest()] = z
        backend.mv_add(img, T)  # "a" without depth: MapAnything's
        work.append(FrameWork(i, name, "cam", img, None if name == "a" else dep))
    job = Job("j", "m", 0.0)
    job.work = UpdateWork("m", work, cameras={"cam": CAM})
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OH_MY_SLAM_NONE_ENGINE", "mapanything")
        mp.setattr(AnchoredMap, "_fuse", spy)
        Updater(store, backend)(job, lambda: None)
    assert job.state == "committed", (job.error, job.quality)
    assert seen == ["c", "a", "b"]
