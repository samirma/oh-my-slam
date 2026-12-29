from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.core.geometry import angle_between_deg
from oh_my_slam.core.types import Intrinsics, Pose
from oh_my_slam.reconstruction.api import level_up, reconstruct_image
from oh_my_slam.reconstruction.multiview import views
from tests.fakes.client import FakeClient, FakeFrame
from tests.synth.scene import default_room, look_at, matrix, render

K = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240)


@pytest.fixture
def scene(tmp_path: Path) -> tuple[FakeClient, Path, Pose]:
    room = default_room()
    pose = look_at(np.array([2.5, 2.0, 1.5]), np.array([0.0, 0.0, 0.4]))
    r = render(room, pose, K)
    client = FakeClient()
    up = pose.R.T @ np.array([0.0, 0.0, 1.0])
    img = client.add(tmp_path / "a.png", r.rgb, FakeFrame(r.depth, K, up, pose=pose))
    return client, img, pose


def test_reconstruct_image_model_intrinsics_and_gravity(scene) -> None:  # type: ignore[no-untyped-def]
    client, img, pose = scene
    f = reconstruct_image(img, client=client)
    assert f.intrinsics.source == "model" and f.intrinsics.fx == pytest.approx(260.0)
    assert f.depth.shape == (240, 320)
    assert f.gravity is not None and f.gravity.source == "geocalib+floor"
    true_up = pose.R.T @ np.array([0.0, 0.0, 1.0])
    assert angle_between_deg(f.gravity.up_cam, true_up) < 1.0
    assert client.calls["geometry"] == 1 and client.calls["gravity"] == 1


def test_the_floor_of_a_depth_refines_the_images_gravity(tmp_path: Path) -> None:
    """The image's own gravity, 1.5 degrees off here, is kept beside the one its floor refines; a
    depth image of the same view refines it alike, one without a value leaves it."""
    pose = look_at(np.array([2.5, 2.0, 1.5]), np.array([0.0, 0.0, 0.4]))
    r = render(default_room(), pose, K)
    true_up = pose.R.T @ np.array([0.0, 0.0, 1.0])
    a = np.radians(1.5)
    image_up = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)],
                         [0.0, np.sin(a), np.cos(a)]]) @ true_up
    client = FakeClient()
    f = reconstruct_image(client.add(tmp_path / "a.png", r.rgb, FakeFrame(r.depth, K, image_up)),
                          client=client)
    assert f.image_gravity is not None and f.image_gravity.source == "geocalib"
    assert np.allclose(f.image_gravity.up_cam, image_up)
    assert f.gravity is not None and angle_between_deg(f.gravity.up_cam, true_up) < 0.5
    assert angle_between_deg(level_up(r.depth, K, image_up), true_up) < 0.5
    assert np.allclose(level_up(np.zeros_like(r.depth), K, image_up), image_up)


def test_given_intrinsics_are_passed_as_fov_and_kept(scene) -> None:  # type: ignore[no-untyped-def]
    client, img, _ = scene
    given = Intrinsics(300.0, 300.0, 160.0, 120.0, 320, 240, "exif")
    f = reconstruct_image(img, client=client, intrinsics=given, want_gravity=False)
    assert f.intrinsics == given and f.gravity is None
    assert f.K_grid.fx == pytest.approx(300.0)


def test_work_dir_keeps_server_files(scene, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    client, img, _ = scene
    work = tmp_path / "work"
    reconstruct_image(img, client=client, work_dir=work, want_gravity=False)
    assert (work / "depth.npy").exists()


def test_views_gives_each_image_s_pose_lens_and_depth(scene, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    client, img, pose = scene
    r = render(default_room(), other := look_at(np.array([2.0, 2.2, 1.5]), np.zeros(3)), K)
    second = client.add(tmp_path / "b.png", r.rgb, FakeFrame(r.depth, K, np.zeros(3), pose=other))
    a, b = views([img, second], tmp_path / "out", client)
    np.testing.assert_allclose(a.T, np.eye(4), atol=1e-9)
    np.testing.assert_allclose(matrix(pose) @ b.T, matrix(other), atol=1e-9)
    np.testing.assert_allclose(b.before, b.T)
    assert a.fx == K.fx and b.depth.shape == (240, 320) and b.depth.dtype == np.float32


def test_the_service_reaches_the_client_through_the_owner_of_depth(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.reconstruction import api

    client = object()
    monkeypatch.setattr(api, "connect", lambda: client)
    assert api.connect_server() is client
