"""The engine's match graph (``mapping.anchored``): its edge (the registration minimum), the
height gate and static image content."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import AnchoredMap
from tests.synth.room import base_pose
from tests.unit.test_anchored import err, frame, in_map, new_map


def _few_matches(monkeypatch: pytest.MonkeyPatch, n: int, desc: np.ndarray) -> None:
    """At most ``n`` matches for the frame of descriptors ``desc``."""
    real = an.match

    def match(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ia, ib = real(a, b)
        if a is desc or b is desc:
            return ia[:n], ib[:n]
        return ia, ib

    monkeypatch.setattr(an, "match", match)


@pytest.mark.parametrize(("n", "registered"), [(40, True), (10, False)])
def test_an_edge_needs_the_registration_minimum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                n: int, registered: bool) -> None:
    """map.md §2: about 40 inliers to a keyframe register the frame; 10 (below ``MIN_INLIERS``)
    are no edge: it is rejected ``no_overlap``."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    f = frame("b", base_pose(10))
    feats = an.features(f.rgb)
    monkeypatch.setattr(an, "features", lambda *a, **k: feats)
    _few_matches(monkeypatch, n, feats.desc)
    p = m.update([f])[0]
    if registered:
        assert p.status == "registered" and an.MIN_INLIERS <= p.inliers <= n
        assert err(p.T, in_map(m, base_pose(0), base_pose(10)))[0] < 0.05  # type: ignore[arg-type]
    else:
        assert (p.status, p.reason, p.inliers) == ("rejected", "no_overlap", 0)


def test_an_edge_needs_the_registration_minimum_with_one_reference(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2 step 1: an edge joins the frame and one reference; inliers spread over two
    references, fewer than ``MIN_INLIERS`` with each, are no edge however many in all."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0)), frame("a1", base_pose(6))])
    assert len(m.keyframes) == 2
    f = frame("b", base_pose(3))
    feats = an.features(f.rgb)
    monkeypatch.setattr(an, "features", lambda *a, **k: feats)
    _few_matches(monkeypatch, an.MIN_INLIERS - 3, feats.desc)
    p = m.update([f])[0]
    assert (p.status, p.reason) == ("rejected", "no_overlap")
    assert an._edge_inliers(np.array([0, 1, 1], np.intp)) == 2
    assert an._edge_inliers(np.zeros(0, np.intp)) == 0


def test_the_height_gate_keeps_a_registered_frame_out_of_content(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2: a frame whose committed camera height disagrees with the one sent by more than
    3 × sqrt(height_sigma² + σ_z²) stays registered (a reference) but adds nothing to the
    cloud, and is listed in ``height_inconsistent``. (Its committed pose, 0.3 m high, also
    contradicts the others' depth: the depth-consistency resolution would reject
    it ``depth_inconsistent``, map.md §4; left out here, the gate is the subject.)"""
    monkeypatch.setattr(AnchoredMap, "plan_depth_rerun", lambda self, pls: False)
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), height=0.5)])
    n = len(m.cloud.keys)
    ok = frame("ok", base_pose(20), height=0.5)
    ok.height_sigma_m = 0.01
    off = frame("off", base_pose(40), height=0.8)
    off.height_sigma_m = 0.01
    pls = m.update([ok]) + m.update([off])
    assert [p.status for p in pls] == ["registered", "registered"]
    assert m.height_inconsistent == ["off"]
    k_ok, k_off = m.keyframe(pls[0].keyframe), m.keyframe(pls[1].keyframe)  # type: ignore[arg-type]
    assert k_ok.height_ok and not k_off.height_ok  # type: ignore[union-attr]
    assert k_off.reference() and not k_off.contributes()  # type: ignore[union-attr]
    assert len(m.cloud.keys) > n
    # without a height sigma, or on a map without a camera height: no gate
    f = frame("x", base_pose(30), height=0.8)
    assert m.height_consistent(f, pls[1])
    m2 = new_map(tmp_path / "c")
    f.height_sigma_m = 0.01
    assert m2.height_consistent(f, pls[1])


def _with_blob(rgb: np.ndarray) -> np.ndarray:
    """A textured patch fixed in the image (the robot's own shadow, a lens mark)."""
    out = rgb.copy()
    rng = np.random.default_rng(7)
    out[180:236, 20:120] = rng.integers(0, 255, (56, 100, 1), dtype=np.uint8)
    out[180:236, 20:120] = cv2.GaussianBlur(out[180:236, 20:120], (3, 3), 0)
    return out


def _blob_feats(f: Any) -> int:
    k = f.kps
    return int(((k[:, 0] >= 20) & (k[:, 0] < 120) & (k[:, 1] >= 180) & (k[:, 1] < 236)).sum())


def test_static_content_is_left_out_of_matching_in_a_turn() -> None:
    """map.md §1 "Static image content": a blob fixed in the image across three frames turned by
    more than 5° from each other is left out of their features; a job that does not turn keeps
    all its features."""
    turn = [frame(f"t{k}", base_pose(10 * k)) for k in range(3)]
    for f in turn:
        f.rgb = _with_blob(f.rgb)
    prep = [an._Prep(an.features(f.rgb), None, False, None) for f in turn]
    before = [(_blob_feats(p.feats), len(p.feats.kps)) for p in prep]
    an.static_content(turn, prep)
    for (blob, total), p in zip(before, prep, strict=True):
        # the blob's features out (but those at its rim, whose descriptors see the scene
        # move behind them), the scene's kept
        gone = blob - _blob_feats(p.feats)
        assert gone > 0.6 * blob and total - len(p.feats.kps) <= gone + 5
    still = [frame(f"s{k}", base_pose(0, 0.02 * k)) for k in range(3)]
    for f in still:
        f.rgb = _with_blob(f.rgb)
    prep = [an._Prep(an.features(f.rgb), None, False, None) for f in still]
    n = [len(p.feats.kps) for p in prep]
    an.static_content(still, prep)
    assert [len(p.feats.kps) for p in prep] == n
    # a frame without a feature among them has none to leave out
    turn[1].rgb = np.full_like(turn[1].rgb, 120)
    fs = [*turn, frame("t3", base_pose(30))]
    prep = [an._Prep(an.features(f.rgb), None, False, None) for f in fs]
    an.static_content(fs, prep)
    assert len(prep[1].feats.kps) == 0 and len(prep[0].feats.kps) > 100
    # two frames are no job to measure
    prep = [an._Prep(an.features(f.rgb), None, False, None) for f in turn[:2]]
    n = [len(p.feats.kps) for p in prep]
    an.static_content(turn[:2], prep)
    assert [len(p.feats.kps) for p in prep] == n


def test_static_content_measures_each_pair_in_canonical_order(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2 match graph, step 7: a pair's rotation is measured with its frames in canonical
    name order (the ratio test and the fit are directional), whatever the request's order."""
    seen: list[tuple[str, str]] = []

    def rotation(fa: Any, a: Any, fb: Any, b: Any) -> float:
        seen.append((fa.name, fb.name))
        return 30.0

    monkeypatch.setattr(an, "_pair_rotation", rotation)
    blob = _feats([(10.0, 10.0)], 1)
    for names in (["t2", "t10", "t1"], ["t1", "t2", "t10"]):
        fs = [frame(n, base_pose(0)) for n in names]
        prep = [an._Prep(blob, None, False, None) for _ in fs]
        seen.clear()
        an.static_content(fs, prep)
        assert sorted(seen) == [("t1", "t10"), ("t1", "t2"), ("t2", "t10")]
        assert [len(p.feats.kps) for p in prep] == [0, 0, 0]


def test_pair_rotation_without_enough_matches() -> None:
    a, b = frame("a", base_pose(0)), frame("b", base_pose(180))
    empty = an.Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    assert an._pair_rotation(a, empty, b, empty) is None


def _feats(kps: list[tuple[float, float]], seed: int = 0) -> an.Features:
    rng = np.random.default_rng(seed)
    d = rng.random((len(kps), 128)) + 0.01
    d = np.sqrt(d / d.sum(axis=1, keepdims=True))
    return an.Features(np.array(kps, np.float32), np.round(d * an.ROOTSIFT_QUANT).astype(np.uint8))


def test_static_content_needs_three_frames_turned_from_each_other(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A keypoint fixed in frames that did not turn from each other stays; a frame with no
    keypoint near another's is passed over."""
    yaw = {"t0": 0.0, "t1": 2.0, "t2": 20.0, "t3": 40.0}
    monkeypatch.setattr(an, "_pair_rotation",
                        lambda fa, a, fb, b: abs(yaw[fa.name] - yaw[fb.name]))
    fs = [frame(n, base_pose(y)) for n, y in yaw.items()]
    blob = _feats([(10.0, 10.0)], 1)
    far = _feats([(300.0, 200.0)], 2)
    prep = [an._Prep(blob, None, False, None), an._Prep(blob, None, False, None),
            an._Prep(far, None, False, None), an._Prep(blob, None, False, None)]
    an.static_content(fs, prep)
    # t0 and t1 turned 2° apart: one of them in the group; t0, t3 and one more frame are not
    # three frames turned pairwise beyond 5°, t2 holds nothing there
    assert [len(p.feats.kps) for p in prep] == [1, 1, 1, 1]
    prep[2] = an._Prep(blob, None, False, None)
    an.static_content(fs, prep)
    # t1 is fixed across t1, t2, t3 (turned pairwise): every frame loses it
    assert [len(p.feats.kps) for p in prep] == [0, 0, 0, 0]


def test_a_missing_depth_grid(tmp_path: Path) -> None:
    """A keyframe whose depth file is gone has no grid."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    m.save()
    (m.root / an.KF_DIR / f"{m.keyframes[0].id}.depth.npy").unlink()
    m = AnchoredMap.load(m.root)
    assert m._grid(m.keyframes[0]) is None
