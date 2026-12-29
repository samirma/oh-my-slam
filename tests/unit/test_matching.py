"""``mapping.matching``: which images show the same, by their features (README "How images are
placed")."""

from __future__ import annotations

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import matching as mt
from tests.synth.room import Room, base_pose, render

K = Intrinsics(135.0, 135.0, 160.0, 120.0, 320, 240, "given")


def _shot(yaw: float, x: float = 0.0) -> np.ndarray:
    return render(Room(), base_pose(yaw, x, 0.0, height=0.5), K, supersample=1)[0]


def test_two_views_of_one_thing_match_and_others_do_not() -> None:
    a, b, away = (mt.features(_shot(*p)) for p in ((0.0,), (10.0, 0.1), (180.0,)))
    assert mt.verified(a, K, b, K) > mt.MIN_MATCHES
    assert mt.verified(a, K, away, K) == 0
    none = mt.features(np.full((240, 320, 3), 128, np.uint8))
    assert none.at.shape == (0, 2) and mt.verified(a, K, none, K) == 0


def test_a_place_that_shows_the_same() -> None:
    """api.md §4 ``duplicate``: the same view, brighter or a little turned, and not one that
    shows something else."""
    a = _shot(0.0)
    fa = mt.features(a)
    brighter = np.clip(a.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    assert mt.shows_same(brighter, mt.features(brighter), a, fa)
    turned = _shot(1.5)
    assert mt.shows_same(turned, mt.features(turned), a, fa)
    changed = a.copy()
    changed[60:160, 100:220] = 255 - changed[60:160, 100:220]
    fc = mt.features(changed)
    assert not mt.shows_same(changed, fc, a, fa)
    small = a.copy()
    small[100:128, 140:168] = 255 - small[100:128, 140:168]  # 1 % of it
    assert not mt.shows_same(small, mt.features(small), a, fa)
    ignore = np.zeros(a.shape[:2], bool)
    ignore[50:170, 90:230] = True  # what is left out does not count
    assert mt.shows_same(changed, fc, a, fa, ignore)
    # so it is when only the other image leaves it out, and on a coarser grid (a stored image's)
    assert mt.shows_same(changed, fc, a, fa, None, ignore[::2, ::2])
    assert mt.shows_same(changed, fc, a, fa, ignore[::2, ::2])
    assert not mt.shows_same(changed, fc, a, fa, None, np.roll(ignore, 100, 1)[::2, ::2])
    # nothing left to compare, or nothing that says how to turn the one onto the other
    assert not mt.shows_same(a, fa, a, fa, np.ones(a.shape[:2], bool))
    away = _shot(180.0)
    assert not mt.shows_same(away, mt.features(away), a, fa)
    point = mt.Features(np.full_like(fa.at, 50.0), fa.desc)
    assert not mt.shows_same(a, point, a, point)


@pytest.mark.parametrize("masked", [False, True])
def test_no_feature_lies_on_ignored_pixels(masked: bool) -> None:
    ignore = np.zeros((240, 320), bool)
    ignore[:, 160:] = True
    at = mt.features(_shot(0.0), ignore if masked else None).at
    assert len(at) > 50 and (at[:, 0] >= 160).any() != masked
