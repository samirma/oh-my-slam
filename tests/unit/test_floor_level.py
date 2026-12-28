"""The map floor of a camera-height map (map.md §2 "Sent height in registration", §6
``floor_z_m``): the cameras stay at their sent heights above it, its sigma is taken under the
robot, a sliver below it is no floor; the camera heights' own sigma is common to the frames
(``scale_sigma_rel``); an analysed frame's floor takes the band of its scale check."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.mapping import analysis
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import AnchoredMap, ScaleState
from oh_my_slam.service.analyse import Analyser
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference
from tests.synth.room import base_pose
from tests.unit.test_round14 import H, K, frame
from tests.unit.test_service_analyse import An
from tests.unit.test_service_prior_first import CAM
from tests.unit.test_service_prior_first import shot as service_shot

BIAS = 1.3  # the monocular model's depth over the true depth, the same for every frame
HS = 0.03  # the sent height's sigma


AT = (-4.0, 0.35)  # where the camera of the unit maps stands


def _tilted_floor(n: int = 6000, tilt_deg: float = 1.8, z0: float = 0.0) -> np.ndarray:
    """Floor points seen around a camera at ``AT``: a plane through ``z0`` under the camera,
    tilted by ``tilt_deg`` about the map's y axis, falling toward the map's origin."""
    rng = np.random.default_rng(3)
    xy = np.asarray(AT) + rng.uniform(-1.5, 1.5, (n, 2))
    z = z0 - math.tan(math.radians(tilt_deg)) * (xy[:, 0] - AT[0]) + rng.normal(0, 0.003, n)
    return np.column_stack([xy, z])


def test_a_plane_s_level_is_the_height_of_its_points() -> None:
    """``horizontal_plane``: the distance to the origin (a camera's height above its own floor)
    and the level (how far the plane's points lie below z 0, by which ``standing_floor`` compares
    planes), which differ as soon as the plane tilts and the origin is not among its points."""
    floor = _tilted_floor()
    q = floor - np.array([0.0, 0.0, 0.37])  # below a camera 0.37 m up, the origin 4 m away
    got = an.horizontal_plane(q, 0.37)
    assert got is not None
    normal, dist, n, level, _ = got
    assert n > 1000 and math.degrees(math.acos(normal[2])) == pytest.approx(1.8, abs=0.3)
    assert level == pytest.approx(0.37, abs=0.04)  # where it was seen: within its own heights
    assert dist == pytest.approx(0.37 + 4.0 * math.tan(math.radians(1.8)), abs=0.02)  # at 0, 0
    # a camera's own points: the two agree (the camera is above its floor)
    own = floor - np.array([*AT, 0.37])
    d, _, lv, _ = an.horizontal_plane(own, 0.37)[1:]  # type: ignore[index]
    assert d == pytest.approx(0.37, abs=0.005) and lv == pytest.approx(0.37, abs=0.04)


def _map_with(tmp_path: Path, cloud: np.ndarray) -> AnchoredMap:
    """A map without a camera height: one camera 0.37 m up at ``AT`` and its cloud."""
    m = AnchoredMap(tmp_path / "m")
    T = np.eye(4)
    T[:3, 3] = (*AT, 0.37)
    m.keyframes = [an.Keyframe("k000000", "a", "cam", K, T, 0.05, 1.0, "mono")]
    m.cloud.add(cloud, np.zeros((len(cloud), 3)))
    return m


def _loop(tmp_path: Path) -> tuple[AnchoredMap, list[float], list[float]]:
    """The client's session on the synthetic room: a monocular camera 0.5 m up, its model depth
    1.3 × the truth, one frame per update while it turns. Returns the map, the floor after each
    update and each frame's committed camera height above it."""
    floors, above = [], []
    for i, yaw in enumerate((0.0, 20.0, -20.0, 40.0, -40.0)):
        m = AnchoredMap.load(tmp_path / "m") if i else AnchoredMap(tmp_path / "m")
        f = frame(f"f{i}", base_pose(yaw), depth=None, mono=BIAS, hs=HS)
        assert f.mono is not None
        depth, Kg, _, _ = f.mono()
        f.mono = lambda d=depth, k=Kg, up=base_pose(yaw)[2, :3]: (  # type: ignore[misc]
            d, k, None, up)
        pl = m.update([f])[0]
        assert pl.status == "registered" and pl.T is not None
        z, _ = m.floor()
        assert z is not None
        m.save()
        floors.append(z)
        above.append(float(pl.T[2, 3]) - z)
    return m, floors, above


def test_cameras_stay_at_their_sent_height_above_the_floor(tmp_path: Path) -> None:
    """After every update the floor lies at z 0, every committed camera at its sent height above
    it within the height's sigma, nothing is left out, and each frame's content takes the scale
    its own floor gives (1 / 1.3)."""
    m, floors, above = _loop(tmp_path)
    assert floors == pytest.approx([0.0] * 5, abs=0.02)
    assert all(abs(h - H) <= HS for h in above), above
    assert m.height_inconsistent == [] and m.floor_inconsistent == []
    assert not any(k.floor_unjudged for k in m.keyframes)
    for k in m.keyframes:
        assert k.depth_scale == pytest.approx(1.0 / BIAS, rel=0.03)
    # the scale: the camera heights', its sigma never below the sent height's own
    source, sigma = m.scale_summary()
    assert source == "camera_height" and sigma >= HS / H - 1e-9
    assert m.scale.k == pytest.approx(1.0 / BIAS, rel=0.03)


def test_the_sent_heights_own_sigma_is_common_to_the_frames() -> None:
    """``scale_sigma_rel`` of camera heights (map.md §1: any horizontal distance within 3
    sigma): a height sent with every frame is one measurement, so nine frames that agree leave
    its relative sigma as it is; their spread about the median is averaged, the spread between
    viewing directions is not."""
    s = ScaleState(heights=[[0.08, 0.75]] * 9, height_yaws=[40.0 * i for i in range(9)])
    s.estimate()
    assert s.source == "camera_height" and s.k == pytest.approx(0.75)
    assert s.sigma_rel == pytest.approx(0.08)
    one = ScaleState(heights=[[0.08, 0.75]], height_yaws=[0.0])
    one.estimate()
    assert one.sigma_rel == pytest.approx(0.08)
    # a spread between the frames adds to it, over the root of their count
    spread = ScaleState(heights=[[0.08, v] for v in (0.70, 0.75, 0.80, 0.75)],
                        height_yaws=[0.0, 1.0, 2.0, 3.0])
    spread.estimate()
    lr = np.log([0.70, 0.75, 0.80, 0.75])
    mad = 1.4826 * float(np.median(np.abs(lr - np.median(lr))))
    assert mad > 0 and spread.sigma_rel == pytest.approx(math.hypot(0.08, mad / 2.0))


# -- through the service ------------------------------------


@pytest.fixture
def svc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[An]:
    """A service with an analyser whose monocular model answers ``BIAS`` × the true depth, its
    frames registered by the geometric engine."""
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", "geometric")
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    backend.mono_scale = BIAS
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run, derived=derived,
                      analyser=Analyser(store, backend))
    with TestClient(create_app(service)) as http:
        yield An(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


def _sent(c: An, name: str, yaw: float) -> tuple[dict[str, Any], dict[str, bytes]]:
    """A monocular frame of the room: the request's frame and its files."""
    img, _, z = service_shot(base_pose(yaw))
    sha = hashlib.sha256(img).hexdigest()
    c.backend.mono_depth[sha], c.backend.ups[sha] = z, base_pose(yaw)[2, :3]
    return {"name": name, "image": name, "camera_id": "cam"}, {name: img}


def test_the_service_keeps_the_floor_at_the_sent_height(svc: An) -> None:
    """One monocular frame per update with a camera height: the map's floor stays at z 0 and its
    cameras at the sent height above it; ``scale_sigma_rel`` is at least the height's own."""
    cam = {**CAM, "height_above_floor_m": H, "height_sigma_m": HS}
    for i, yaw in enumerate((0.0, 20.0, -20.0, 40.0)):
        f, files = _sent(svc, f"f{i}", yaw)
        job = svc.update("m", [f], files, cameras={"cam": cam} if i == 0 else None)
        assert job["state"] == "committed", job
        assert job["inputs"][0]["status"] == "registered"
        assert job["quality"]["height_inconsistent"] == []
        floor = svc.get("/api/maps/m", "MapSummary")["floor_z_m"]
        assert floor == pytest.approx(0.0, abs=0.02)
        assert abs(job["inputs"][0]["T_map_cam"][2][3] - H) <= HS
        assert job["scale_source"] == "camera_height"
        assert job["scale_sigma_rel"] >= round(HS / H, 5)


def _level_floor(n: int, rng: np.random.Generator, half: float = 1.5) -> np.ndarray:
    """A level floor at z 0 around the camera at ``AT``, 3 mm noise."""
    xy = np.asarray(AT) + rng.uniform(-half, half, (n, 2))
    return np.column_stack([xy, rng.normal(0.0, 0.003, n)])


def test_the_floor_sigma_is_taken_under_the_robot(tmp_path: Path) -> None:
    """map.md §6 "Floor sigma": the floor's spread is that of the points under the robot at the
    floor's level (within ``FLOOR_SPREAD_M``); walls and counters within 0.12 m of z 0 but
    farther than ``FLOOR_NEAR_M`` from every camera do not widen it."""
    rng = np.random.default_rng(5)
    floor = _level_floor(6000, rng, an.FLOOR_NEAR_M * 0.9)
    far = np.column_stack([AT[0] + rng.uniform(2.5, 3.0, 6000), AT[1] + rng.uniform(-1, 1, 6000),
                           rng.uniform(-0.12, 0.12, 6000)])
    assert (np.hypot(far[:, 0] - AT[0], far[:, 1] - AT[1]) > an.FLOOR_NEAR_M).all()
    cloud = np.vstack([floor, far])
    m = _map_with(tmp_path, cloud)
    z, sigma = m._floor_estimate()
    assert z == pytest.approx(0.0, abs=0.01)
    assert sigma == pytest.approx(0.003, abs=0.001)  # the floor's noise only
    every = an.floor_spread(m.cloud.points()[:, 2], z)
    assert every > 2.5 * sigma  # the far points would widen it


def test_a_map_without_points_has_no_floor(tmp_path: Path) -> None:
    """map.md §6 floor_z_m: no plane, no dense layer and no camera height: none."""
    m = _map_with(tmp_path, np.zeros((0, 3)))
    assert m._floor_estimate() == (None, an.FLOOR_SIGMA_DEFAULT_M)


def test_a_map_takes_no_sliver_below_its_floor(tmp_path: Path) -> None:
    """map.md §2, §6: one minimum share (``FLOOR_MIN_SHARE`` of all the points) makes a plane
    large at map level too. A map whose cloud holds a 0.4 m patch 1 m below its
    floor (1.5 % of the points, but half the floor's sampled inliers) keeps the floor at z 0;
    before, the patch was the lowest candidate and became ``floor_z_m``."""
    rng = np.random.default_rng(6)
    floor = _level_floor(200_000, rng)
    patch = np.column_stack([AT[0] + rng.uniform(-0.2, 0.2, 3000),
                             AT[1] + rng.uniform(-0.2, 0.2, 3000),
                             rng.normal(-1.0, 0.003, 3000)])
    cloud = np.vstack([floor, patch])
    assert len(patch) < an.FLOOR_MIN_SHARE * len(cloud)
    m = _map_with(tmp_path, cloud)
    q = cloud - np.array([0.0, 0.0, 0.37])
    # the patch is a candidate on the sampled share alone, not with the minimum share
    every = an.floor_candidates(q, an.MAP_FLOOR_SHARE, sampled=True)
    assert sorted({round(h, 1) for h in every}) == [0.4, 1.4]
    assert [round(h, 1) for h in an.floor_candidates(
        q, an.MAP_FLOOR_SHARE, min_share=an.FLOOR_MIN_SHARE, sampled=True)] == [0.4]
    z, _ = m._floor_estimate()
    assert z == pytest.approx(0.0, abs=0.01)


def test_the_frame_s_floor_takes_the_band_of_its_scale_check(
        svc: An, monkeypatch: pytest.MonkeyPatch) -> None:
    """The analysis's own floor (``own_floor_z``) is asked with the
    depth's kind and the sent height's sigma, the band ``scale_check`` and ``height_factor``
    take (``floor_band``)."""
    seen: list[tuple[Any, ...]] = []
    real = analysis.own_floor_z

    def spy(*a: Any) -> Any:
        seen.append(a[3:])
        return real(*a)

    monkeypatch.setattr(analysis, "own_floor_z", spy)
    _, files = _sent(svc, "q", 10.0)
    _, dep, _ = service_shot(base_pose(10.0))
    cam = {**CAM, "height_above_floor_m": H, "height_sigma_m": 0.1}
    svc.analyse({"image": "i", "depth": "d", "camera": cam, "outputs": ["depth"]},
                {"i": files["q"], "d": dep})
    svc.analyse({"image": "i", "camera": cam, "outputs": ["depth"]}, {"i": files["q"]})
    assert seen == [(H, "sensor", 0.1), (H, "mono", 0.1)]
