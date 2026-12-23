"""How far a keyframe's depth is fused (README "Fusion range"). A depth image counts to 6 m; the
same cut on a multi-view engine's depth left out 70 % of the wall pixels of a street
(a video not in the repository: every pixel of the photos of a facade 12 m away)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an

K = Intrinsics(50.0, 50.0, 32.0, 24.0, 64, 48)


def _far(root: Path, depth: np.ndarray, multi_view: bool, kind: str = "mono") -> float:
    """The depth of the farthest point a keyframe with this depth grid adds to an empty map."""
    m = an.AnchoredMap(root)
    kf = an.Keyframe("k000001", "a", "cam", K, np.eye(4), 0.01, 0.1, "fused", None, kind,
                     multi_view=multi_view)
    m._fuse(np.zeros((48, 64, 3), np.uint8), None, kf, depth.astype(np.float32), K)
    z = m.cloud.points()[:, 2]
    return float(z.max()) if len(z) else 0.0


def _street(facade: float, far: float = 80.0) -> np.ndarray:
    """Ground at 3 m, a facade, and the end of the street."""
    d = np.full((48, 64), facade)
    d[36:], d[:12] = 3.0, far
    return d


def test_a_facade_across_the_street_is_fused(tmp_path: Path) -> None:
    assert _far(tmp_path / "a", _street(12.0), True) == pytest.approx(12.0, abs=0.02)
    # neither a depth image nor one view's own monocular depth reaches further than before
    assert _far(tmp_path / "b", _street(12.0), False) == pytest.approx(3.0, abs=0.02)
    assert _far(tmp_path / "c", _street(12.0), False, "sensor") == pytest.approx(3.0, abs=0.02)


def test_the_range_follows_the_keyframe() -> None:
    """2.5 times its median depth, never under a depth image's range nor over 30 m; pixels
    without depth do not count."""
    def at(m: float) -> float:
        d = np.full((4, 4), m, np.float32)
        d[0], d[1, 0] = 0.0, np.nan
        return an.fusion_range_m(d)

    assert [at(1.5), at(4.0), at(20.0)] == [6.0, 10.0, 30.0]
    assert an.fusion_range_m(np.zeros((4, 4), np.float32)) == an.FUSE_MAX_DEPTH_M


def test_a_stored_keyframe_keeps_its_range() -> None:
    """A re-fusion (``_refuse``) reaches as far as the first one; a map written before the field
    keeps the range it was fused with."""
    kf = an.Keyframe("k000001", "a", "cam", K, np.eye(4), 0.01, 0.1, "fused", None, "mono",
                     multi_view=True)
    d = json.loads(json.dumps(kf.to_json()))
    assert an.Keyframe.from_json(d).multi_view
    del d["multi_view"]
    assert not an.Keyframe.from_json(d).multi_view
