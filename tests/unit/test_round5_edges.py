"""The MapAnything depth residual on its edge: a frame that sees nothing of the map."""

from __future__ import annotations

from pathlib import Path

from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, in_map, new_map


def test_depth_residual_needs_seen_points(tmp_path: Path) -> None:
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    before = list(m.scale.depth_residuals.get("sensor", []))
    f = frame("far", base_pose(180))
    assert f.depth is not None
    # looking away: nothing seen
    m.depth_residual(f, in_map(m, base_pose(0), base_pose(180)), f.depth, K)
    assert m.scale.depth_residuals.get("sensor", []) == before
    g = frame("near", base_pose(5))
    assert g.depth is not None
    m.depth_residual(g, in_map(m, base_pose(0), base_pose(5)), g.depth, K)
    assert len(m.scale.depth_residuals["sensor"]) == len(before) + 1
