"""The drift estimate's candidate pool (map.md §1 "Drift estimate"): prior-placed poses (the
origin, a component seed) are no observation, confirmation or supporting frame of the
fit."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping.anchored import AnchoredMap, FrameIn, Placement
from oh_my_slam.service.update import Updater
from tests.synth.room import base_pose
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


# -- closing a job (map.md §1 "Closing a job") -----------------------------------------------------


def _yawed(P: np.ndarray, deg: float) -> np.ndarray:
    """``P`` turned about the map's z axis through the origin."""
    a = np.radians(deg)
    Z = np.eye(4)
    Z[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return Z @ P


def _seen(name: str, P: np.ndarray, yaw: float, refs: tuple[float, float] | None,
          sent: tuple[float, float] = (0.3, 5.0), method: str = "pnp", tilt: float | None = None
          ) -> tuple[FrameIn, Placement]:
    """A frame sent at ``P`` that the images place with the correction ``yaw`` (deg), measured
    against references of the sigmas ``refs``."""
    f = _prior_frame(name, P)
    assert f.prior is not None
    f.prior.update(sigma_pos_m=sent[0], sigma_rot_deg=sent[1])
    if tilt is not None:
        f.prior["sigma_tilt_deg"] = tilt
    T = _yawed(P, yaw)
    return f, Placement(name, "registered", None, T, 0.05, 1.0, 200, method, (0.0, 0.0),
                        align_T=T, image_sigmas=(0.03, 1.0), inlier_share=0.5, measurable=True,
                        ref_sigmas=refs)


def _closed(m: AnchoredMap, *seen: tuple[FrameIn, Placement]) -> float:
    """The correction (yaw, deg) after a job of the frames ``seen``."""
    m._close_drift([f for f, _ in seen], dict(enumerate(pl for _, pl in seen)), m.drift)
    d = m.drift
    assert d.ref_T is not None and d.ref_prior is not None
    R = d.ref_T[:3, :3] @ d.ref_prior[:3, :3].T
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def _map(tmp_path: Path) -> AnchoredMap:
    m = AnchoredMap(tmp_path / "m")
    m.created_with = "drifting"
    return m


def test_a_loosely_held_view_does_not_undo_a_correction(tmp_path: Path) -> None:
    """The recorded fault: a correction seen against well-held references was replaced by one view
    of a group the map holds only at its seed's prior, however well the view matches it."""
    m = _map(tmp_path)
    P = [cam((2.0 + 0.1 * i, 0.0, 0.5)) for i in range(4)]
    first = _closed(m, _seen("a", P[0], 15.0, (0.1, 1.0)), _seen("b", P[1], 15.0, (0.1, 1.0)))
    assert first == pytest.approx(15.0, abs=1.5)
    held = _closed(m, _seen("c", P[2], 0.0, (3.0, 20.0)))
    assert held == pytest.approx(first, abs=0.5)
    # however many of them: they share their seed's error, so together they count as one
    m2 = _map(tmp_path)
    _closed(m2, _seen("a", P[0], 15.0, (0.1, 1.0)), _seen("b", P[1], 15.0, (0.1, 1.0)))
    crowd = [_seen(f"c{i:02}", cam((2.2 + 0.001 * i, 0.0, 0.5)), 0.0, (0.6, 4.0))
             for i in range(20)]
    for _, pl in crowd:
        pl.ref_group = "k9"
    assert _closed(m2, *crowd) > 13.0
    assert _closed(m, _seen("d", P[3], 0.0, (3.0, 20.0))) == pytest.approx(first, abs=1.0)


def test_a_well_held_view_still_corrects_a_loose_estimate(tmp_path: Path) -> None:
    m = _map(tmp_path)
    P = [cam((2.0 + 0.1 * i, 0.0, 0.5)) for i in range(2)]
    _closed(m, _seen("a", P[0], 10.0, (3.0, 20.0), sent=(3.0, 20.0)))
    assert _closed(m, _seen("b", P[1], 2.0, (0.02, 0.5), sent=(3.0, 20.0))) == pytest.approx(
        2.0, abs=0.3)


def test_travel_since_the_reference_loosens_the_estimate(tmp_path: Path) -> None:
    """The estimate's sigma grows with the client's own and with the distance."""
    m = _map(tmp_path)
    P = cam((2.0, 0.0, 0.5))
    _closed(m, _seen("a", P, 5.0, (0.1, 1.0)))
    d = m.drift
    assert d.sigma is not None and d.sent == (0.3, 5.0)
    assert d.sigma_since(P, (0.3, 5.0)) == (0.0, 0.0)
    assert d.sigma_since(P, (0.1, 1.0)) == (0.0, 0.0)  # a client's fix: never negative
    far = P.copy()
    far[0, 3] += 2.0
    sp, sr = d.sigma_since(far, (0.5, 13.0))  # type: ignore[misc]
    assert sp == pytest.approx(np.hypot(0.4, 0.2)) and sr == pytest.approx(np.hypot(12.0, 4.0))


def test_a_group_the_estimate_placed_follows_its_images(tmp_path: Path) -> None:
    """References as loose as the estimate that placed them share its error: a view of them
    measures the odometry's drift since, and the estimate follows it."""
    m = _map(tmp_path)
    P = [cam((2.0 + 0.3 * i, 0.0, 0.5)) for i in range(2)]
    _closed(m, _seen("a", P[0], 0.0, (3.0, 20.0), sent=(3.0, 20.0)))
    assert m.drift.sigma == pytest.approx((3.0, 20.0), rel=0.01)
    assert _closed(m, _seen("b", P[1], 8.0, (3.0, 20.0), sent=(3.1, 21.0))) > 7.0


def test_rotation_only_views_and_tilt_sigmas_close_a_job(tmp_path: Path) -> None:
    """A rotation-only view says nothing of the position, and a prior's tilt sigma holds the
    correction level."""
    m = _map(tmp_path)
    P = [cam((2.0 + 0.1 * i, 0.0, 0.5)) for i in range(3)]
    _closed(m, _seen("a", P[0], 4.0, None, method="rotation"))
    assert m.drift.sigma is not None and m.drift.sigma[0] == 0.3  # its prior's alone
    f, pl = _seen("b", P[1], 4.0, (0.1, 1.0), tilt=0.1)
    lean = np.eye(4)
    c, s = np.cos(np.radians(5.0)), np.sin(np.radians(5.0))
    lean[:3, :3] = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    assert pl.align_T is not None
    pl.align_T = pl.align_T @ np.linalg.inv(P[1]) @ lean @ P[1]
    before = m.drift.sigma[0]
    _closed(m, (f, pl), _seen("c", P[2], 4.0, None, method="rotation"))
    assert m.drift.ref_T is not None and m.drift.ref_prior is not None
    R = m.drift.ref_T[:3, :3] @ m.drift.ref_prior[:3, :3].T
    assert np.degrees(np.arccos(min(1.0, R[2, 2]))) < 0.5
    assert m.drift.sigma[0] <= before


def test_the_estimate_keeps_its_sigma_when_stored(tmp_path: Path) -> None:
    """... and one stored before it had any keeps its correction (map.md §1): its fit's sigma,
    or the prior's as sent when no fit made it."""
    from oh_my_slam.mapping.anchored import Drift

    P = [cam((2.0 + 0.1 * i, 0.0, 0.5)) for i in range(2)]
    m = _map(tmp_path)
    _closed(m, _seen("a", P[0], 16.0, (0.1, 1.0), sent=(3.0, 20.0)))
    d = Drift.from_json(m.drift.to_json())
    assert d.sigma == m.drift.sigma and d.sent == m.drift.sent == (3.0, 20.0)
    old = m.drift.to_json()
    del old["sigma"], old["sent"]
    for fit, least, most in (((0.3, 1.5), 14.0, 16.5), ((0.0, 0.0), 0.0, 1.0)):
        old["fit_sigma"] = list(fit)
        m.drift = Drift.from_json(old)
        assert m.drift.sigma is None
        got = _closed(m, _seen("b", P[1], 0.0, (3.0, 19.0), sent=(3.0, 20.0)))
        assert least <= got <= most and m.drift.sigma is not None


def test_a_fit_of_the_job_is_not_counted_again(tmp_path: Path) -> None:
    """Closing the job the estimate was fitted in leaves the frames it was made from out: the
    priors as sent keep their say (map.md §1)."""
    m = _map(tmp_path)
    seen = [_seen(n, cam((2.0 + 0.4 * i, 0.0, 0.5)), 12.0, (0.1, 1.0), sent=(0.5, 3.0))
            for i, n in enumerate("abc")]
    frames, out = [f for f, _ in seen], dict(enumerate(pl for _, pl in seen))
    obs = m._drift_evidence(frames, out)
    fitted, _ = m._fit_obs(obs, {0, 1, 2}, m.drift)
    assert fitted is not None and fitted.made == {"a", "b", "c"} and fitted.sigma is not None

    def yaw(d: Any) -> float:
        R = d.ref_T[:3, :3] @ d.ref_prior[:3, :3].T
        return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))

    before = yaw(fitted)
    assert before < 11.9
    m._close_drift(frames, out, fitted)
    assert yaw(m.drift) == pytest.approx(before, abs=1e-6) and m.drift.made == set()
    assert m.drift.sigma is not None and m.drift.sigma[1] >= fitted.sigma[1]


def test_a_trial_its_own_frame_disagrees_with_still_fits(tmp_path: Path) -> None:
    """With a tilt sigma the winning trial's frame can conflict with its own prediction, which
    is levelled toward its prior's gravity."""
    m = _map(tmp_path)
    seen = [_seen(n, cam((2.0 + 0.4 * i, 0.0, 0.5)), 30.0, (0.1, 1.0), sent=(3.0, 3.0), tilt=0.5)
            for i, n in enumerate("abcd")]
    pl = seen[0][1]
    c, s = np.cos(np.radians(8.0)), np.sin(np.radians(8.0))
    assert pl.align_T is not None
    pl.align_T = pl.align_T.copy()
    pl.align_T[:3, :3] = np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]]) @ pl.align_T[:3, :3]
    frames, out = [f for f, _ in seen], dict(enumerate(pl for _, pl in seen))
    fitted, _ = m._fit_obs(m._drift_evidence(frames, out), {0, 1, 2, 3}, m.drift)
    assert fitted is not None and fitted.made == {"b", "c", "d"}
    assert fitted.sent == (3.0, 3.0)


def test_a_group_names_its_seed_and_its_yaw_sigma(tmp_path: Path) -> None:
    """api.md §4 ``group_seed`` (oms/2.26), and a seed's yaw sigma out of its RMS."""
    from oh_my_slam.mapping import sigmas
    from oh_my_slam.mapping.anchored import Keyframe
    from oh_my_slam.service.prior_first import group_seed

    m = _map(tmp_path)
    P = cam((2.0, 0.0, 0.5))
    pl = Placement("b", "registered", None, P, keyframe="k2")
    assert group_seed(None, pl) is None and group_seed(m, pl) is None
    m.keyframes = [Keyframe(k, n, "cam", K, P, 0.1, 1.0, "fused", None, "none")
                   for k, n in (("k1", "a"), ("k2", "b"))]
    a, b = m.keyframes
    assert group_seed(m, pl) is None and m._yaw_sigma(b) == 1.0  # tied to the origin
    rms = sigmas.axes_rms(19.0, 0.5)
    a.seed = b.seed = "k1"
    a.seed_sigma = b.seed_sigma = (0.1, rms)
    a.sigma_rot_deg, b.sigma_rot_deg = rms, float(np.hypot(rms, 2.0))
    assert group_seed(m, pl) == "a"
    assert m._yaw_sigma(b) == b.sigma_rot_deg  # a seed without a tilt sigma
    a.prior = {"trust": "drifting", "sigma_tilt_deg": 0.5}
    assert m._yaw_sigma(a) == pytest.approx(19.0)
    assert m._yaw_sigma(b) == pytest.approx(np.hypot(19.0, 2.0))
    m.keyframes = [b]  # the seed dropped as a duplicate
    assert group_seed(m, pl) == "b"
    assert m._yaw_sigma(b) == b.sigma_rot_deg  # no tilt sigma left in the group
    c = Keyframe("k3", "c", "cam", K, P, 0.1, 1.0, "fused",
                 {"trust": "drifting", "sigma_tilt_deg": 0.5}, "none", seed="k1",
                 seed_sigma=(0.1, rms))
    m.keyframes = [b, c]  # the first one there is stands in for the seed's
    assert m._yaw_sigma(b) == pytest.approx(np.hypot(19.0, 2.0))


def test_a_confirmed_frame_without_an_image_only_pose_closes_a_job(tmp_path: Path) -> None:
    """The last confirmed frame may be no observation: the reference is at its prior all the
    same; a job with no observation at all leaves the estimate's sigma unknown."""
    m = _map(tmp_path)
    P = [cam((2.0 + 0.1 * i, 0.0, 0.5)) for i in range(3)]
    bare = _seen("z", P[1], 5.0, (0.1, 1.0), sent=(0.4, 6.0))
    bare[1].align_T = bare[1].image_sigmas = None
    assert _closed(m, _seen("a", P[0], 5.0, (0.1, 1.0)), bare) == pytest.approx(5.0, abs=0.5)
    assert m.drift.sent == (0.4, 6.0) and m.drift.sigma is not None
    m._close_drift([bare[0]], {0: bare[1]}, m.drift)
    assert m.drift.ref_T is not None and m.drift.sigma is None


@pytest.mark.parametrize("measurable", [True, False])
def test_a_conflicting_view_knows_its_references(tmp_path: Path, measurable: bool,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame its images place against its prior is rejected ``prior_conflict``, or kept
    ``conflict_unsupported`` when no pair is measurable; as placed and as the drift fit leaves it
    out, it carries how well the map holds what it was measured against, and whose error that
    is (map.md §1 "Closing a job")."""
    from oh_my_slam.mapping import anchored as an
    from tests.unit.test_match_graph_engine import _drift_map, _rot_z, frame, prior

    if not measurable:
        monkeypatch.setattr(an, "measurable_pose", lambda *a: False)
    m = _drift_map(tmp_path)
    for k in m.keyframes:
        k.sigma_pos_m, k.sigma_rot_deg = 0.7, 4.0
        k.seed, k.seed_sigma = "k1", (0.7, 4.0)
    placed: list[Placement] = []
    real = AnchoredMap._place_images

    def spy(self: AnchoredMap, *a: Any) -> Placement:
        placed.append(real(self, *a))
        return placed[-1]

    monkeypatch.setattr(AnchoredMap, "_place_images", spy)
    T = base_pose(50)
    pl = m.update([frame("s", T, p=prior(_rot_z(T, 25.0), "drifting", sr=5.0))])[0]
    want = ("rejected", "prior_conflict", None) if measurable else (
        "kept_at_prior", "no_overlap", "conflict_unsupported")
    for got in (placed[0], pl):
        assert (got.status, got.reason, got.detail) == want
        assert got.ref_sigmas == pytest.approx((0.7, 4.0)) and got.ref_group == "k1"
        assert got.main_ref is None and got.own_sigmas is None  # nothing composed
    # one that agrees registers: the seed's sigma is its floor, composed once (``_seed_floor``)
    T = base_pose(20)
    ok = m.update([frame("t", T, p=prior(T, "drifting"))])[0]
    assert ok.status == "registered" and ok.main_ref is not None and ok.own_sigmas is None
    assert ok.ref_sigmas == pytest.approx((0.7, 4.0)) and ok.ref_group == "k1"


def test_a_fit_from_conflicting_views_is_no_better_than_their_references(tmp_path: Path) -> None:
    """Three frames that conflict make a new estimate: its closing sigma counts how loosely the
    map holds the references they were all measured against."""
    from tests.unit.test_match_graph_engine import _drift_map, _rot_z, frame, prior

    got = []
    for name, held in (("tight", 0.1), ("loose", 8.0)):
        m = _drift_map(tmp_path / name)
        for k in m.keyframes:
            k.sigma_rot_deg = held
        pls = m.update([frame(f"s{y}", base_pose(y), p=prior(_rot_z(base_pose(y), 25.0),
                                                             "drifting", sr=5.0))
                        for y in (65, 80, 100)])
        assert [p.status for p in pls] == ["registered"] * 3
        assert m.drift.sigma is not None
        got.append(m.drift.sigma[1])
    assert got[0] < 2.0 and got[1] >= 5.0  # the priors' sigma: the images say less
