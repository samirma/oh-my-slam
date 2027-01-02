"""Real-model integration tests (``-m models``): the inference server must be running
(``./server.sh``) and ``OH_MY_SLAM_TEST_REAL_SERVER=1`` set so the tests talk
to the real runtime directory."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.client import protocol as p
from oh_my_slam.client.client import InferenceClient
from oh_my_slam.core import rle

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(os.environ.get("OH_MY_SLAM_TEST_REAL_SERVER") != "1",
                       reason="set OH_MY_SLAM_TEST_REAL_SERVER=1 with a running server"),
]

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SAMPLE = EXAMPLES / "ainex-captures" / "001_bootstrap_level.jpg"  # one example image


@pytest.fixture(scope="module")
def client() -> InferenceClient:
    c = InferenceClient()
    h = c.require_ready()
    assert h.status == "ready"
    return c


@pytest.fixture(scope="module")
def sample() -> Path:
    if not SAMPLE.exists():
        pytest.skip(f"sample image missing: {SAMPLE}")
    return SAMPLE


def test_smoke_health_reports_models(client: InferenceClient) -> None:
    h = client.health()
    assert h.models["geometry"].loaded and h.models["segment_yoloe"].loaded
    assert h.device in ("mps", "cpu")


def test_smoke_geometry(client: InferenceClient, sample: Path, tmp_path: Path) -> None:
    t = time.perf_counter()
    g = client.geometry(p.GeometryRequest(image_path=str(sample), out_dir=str(tmp_path)))
    assert time.perf_counter() - t < 30
    d = np.load(g.depth_path)
    assert d.shape == (g.height, g.width) and max(g.width, g.height) <= 1024
    assert np.isfinite(d).all() and (d > 0).mean() > 0.5


def test_smoke_gravity(client: InferenceClient, sample: Path) -> None:
    gr = client.gravity(p.GravityRequest(image_path=str(sample)))
    assert abs(np.linalg.norm(gr.up_cam) - 1) < 1e-3
    again = client.gravity(p.GravityRequest(image_path=str(sample)))
    assert again.up_cam == gr.up_cam  # the same image, the same answer
    assert gr.up_cam[1] < -0.5  # roughly level photo: up points to -y (OpenCV)


def test_smoke_segment(client: InferenceClient, sample: Path) -> None:
    s = client.segment_image(p.SegmentRequest(image_path=str(sample), labels=["door", "book"],
                                              scored=["book"]))
    assert s.instances
    for inst in s.instances[:5]:
        m = rle.decode(inst.mask)
        assert m.shape == (s.height, s.width) and m.any()
        assert inst.label in ("door", "book")
        # the score of its own label is the one it is detected with, that of another is lower
        assert (inst.scores["book"] == inst.score) == (inst.label == "book")


@pytest.mark.parametrize("folder,pattern", [
    (EXAMPLES / "ainex-captures", "00[1-4]_*.jpg"),
    (EXAMPLES / "camera", "img_*_p0[89]_*.jpg"),  # full HD: two pan positions, three tilts
], ids=["ainex", "camera"])
def test_multiview(client: InferenceClient, folder: Path, pattern: str, tmp_path: Path) -> None:
    frames = sorted(folder.glob(pattern))
    if len(frames) < 3:
        pytest.skip(f"{folder.name} frames missing")
    mv = client.multiview(p.MultiviewRequest(image_paths=[str(f) for f in frames],
                                             out_dir=str(tmp_path)))
    depths = [np.load(v.depth_path) for v in mv.views]
    assert len(depths) == len(frames)
    for v, d in zip(mv.views, depths, strict=True):
        assert d.shape == depths[0].shape and max(d.shape) == 384  # images of one shape
        assert (d > 0).all() and v.fx_px > 0
    for T0 in (mv.views[0].pose_before, mv.views[0].pose):  # relative to the first image
        assert np.allclose(T0, np.eye(4), atol=1e-4)
