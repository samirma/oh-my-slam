"""Round 7: locate's height_sigma from the answer's reference keyframes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import relocalize as rl
from tests.synth.room import base_pose
from tests.unit.test_service_api import Client
from tests.unit.test_service_nav import nav  # noqa: F401
from tests.unit.test_service_prior_first import client  # noqa: F401

# -- locate's height_sigma (api.md §6) -----------------------------------------------------


def _query() -> rl.Query:
    q = rl.Query(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), np.eye(3), 640,
                 480)
    q.camera_z, q.camera_z_sigma, q.height_scale = 0.5, 0.01, True
    return q


def test_height_sigma_is_the_frame_s_else_the_references_else_the_default() -> None:
    """api.md §6, in order: 1. the frame's own height_sigma_m; 2. else the median
    height_sigma_m the answer's reference keyframes carried; 3. else the median of their
    sigma_pos_m / sqrt(3); 4. else the README default."""
    q = _query()
    q.camera_z_sigma_given = True  # 1. the frame's own, whatever the references carry
    assert rl.z_sigma(q, [0.1, 0.3], [0.3, 0.6]) == 0.01
    q.camera_z_sigma_given = False
    assert rl.z_sigma(q, [0.1, None, 0.3, 0.2], [3.0] * 4) == pytest.approx(0.2)  # 2. median
    r3 = math.sqrt(3.0)
    assert rl.z_sigma(q, [None, None], [0.3 * r3, 0.1 * r3, 0.2 * r3]) == pytest.approx(0.2)
    assert rl.z_sigma(q, [None], [0.0]) == 0.01  # 4. no sigma at all: the default
    assert rl.z_sigma(q, []) == 0.01
    assert rl.DEFAULT_HEIGHT_SIGMA_M == 0.02  # the README default
    T = base_pose(0, height=0.9)  # 0.4 m above the expected height
    assert rl.height_consistent(q, T, 0.01) is False
    assert rl.height_consistent(q, T, 0.01, 0.2) is True  # the references' sigma
    kf = rl.Keyframe("k", np.eye(4), np.eye(3), np.zeros((0, 2), np.float32),
                     np.zeros((0, 128), np.uint8), np.zeros((0, 3), np.float32),
                     height_sigma_m=0.3)
    idx = rl.Index([kf, rl.Keyframe("j", np.eye(4), np.eye(3), np.zeros((0, 2), np.float32),
                                    np.zeros((0, 128), np.uint8),
                                    np.zeros((0, 3), np.float32))])
    assert rl._ref_z_sigma(q, np.array([0, 0, 1]), idx) == 0.3
    assert rl._ref_z_sigma(q, np.array([1]), idx) == 0.01
    idx.keyframes[1].sigma_pos_m = 0.3 * math.sqrt(3.0)  # 3. its pose sigma
    assert rl._ref_z_sigma(q, np.array([1]), idx) == pytest.approx(0.3)
    # ranking takes each hypothesis's own height_sigma
    low, high = base_pose(0, height=0.5), base_pose(0, 1.0, height=0.9)
    assert rl.choose(q, [high, low], [100, 60], [(0.01, 0.5)] * 2) == 1
    assert rl.choose(q, [high, low], [100, 60], [(0.01, 0.5)] * 2, [0.3, 0.01]) == 0


def test_locate_reports_with_the_references_height_sigma(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The map's frames record the camera height sigma they carried (the index's
    keyframes take it), and a locate frame without its own sigma is tested with the one its
    answer's references give."""
    from tests.fakes.service import multipart
    from tests.unit.test_service_prior_first import CAM, frames_for, shot

    cam = {**CAM, "height_above_floor_m": 0.5, "height_sigma_m": 0.01}
    fr, files = frames_for(client, [base_pose(15.0 * k) for k in range(4)], tag="a",
                           depth=False)
    job = client.update("m", fr, files, cameras={"cam": cam})
    assert job["state"] == "committed" and job["scale_source"] == "camera_height"
    seen: list[Any] = []
    real = rl.locate

    def spy(q: rl.Query, index: rl.Index) -> rl.Outcome:
        seen.append(([k.height_sigma_m for k in index.keyframes], q.camera_z_sigma_given))
        o = real(q, index)
        seen.append(o.height_sigma_m)
        return o

    monkeypatch.setattr(rl, "locate", spy)
    img, _, _ = shot(base_pose(20))
    data, ctype = multipart({"frames": [{"name": "q", "image": "q", "camera_id": "cam",
                                         "height_above_floor_m": 0.5}]}, {"q": img})
    r = client.http.post("/api/maps/m/locate", content=data, headers={"content-type": ctype})
    assert r.status_code == 200, r.text
    assert client.check(r, "Locate")["frames"][0]["status"] == "located"
    sig, given = seen[0]
    assert sig and all(s == 0.01 for s in sig) and given is False
    assert seen[1] == 0.01
