"""Round-5 rules on their edges: the MapAnything depth residual and the re-registration
overlap without features."""

from __future__ import annotations

from pathlib import Path

from oh_my_slam.mapping import anchored as an
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, new_map


def test_depth_residual_needs_seen_points_and_overlaps_need_features(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    before = list(m.scale.depth_residuals.get("sensor", []))
    f = frame("far", base_pose(180))
    assert f.depth is not None
    m.depth_residual(f, base_pose(180), f.depth, K)  # looking away: nothing seen
    assert m.scale.depth_residuals.get("sensor", []) == before
    g = frame("near", base_pose(5))
    assert g.depth is not None
    m.depth_residual(g, base_pose(5), g.depth, K)
    assert len(m.scale.depth_residuals["sensor"]) == len(before) + 1
    ghost = an.Keyframe("g", "g", "cam", K, base_pose(0), 0.01, 0.1, "provisional", None, "none")
    assert not m.overlaps(ghost, m.keyframes[0])  # its features are nowhere
