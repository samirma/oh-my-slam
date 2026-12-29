"""The quality report of an update and its gate (``mapping.quality``; map.md §4, api.md §4)."""

from __future__ import annotations

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import quality
from oh_my_slam.mapping.fused_map import Keyframe


def test_the_scale_check_is_the_median_the_spread_and_the_count() -> None:
    assert quality.scale_check([]) is None
    assert quality.scale_check([1.2]) == {"median_ratio": 1.2, "spread": 0.0, "frames": 1}
    got = quality.scale_check([1.0, 1.0, 2.0, 1.0, 1.0])
    assert got == {"median_ratio": 1.0, "spread": 0.0, "frames": 5}
    got = quality.scale_check([0.9, 1.0, 1.1, 1.0, 3.0])  # MAD 0.1 over the median 1
    assert got is not None and got["spread"] == pytest.approx(1.4826 * 0.1)


def test_the_share_of_low_confidence_counts_the_sigmas_above_10_cm() -> None:
    kept = [Keyframe("", "a", "cam", Intrinsics(1, 1, 1, 1, 2, 2), np.eye(4), s, 1.2,
                     Intrinsics(1, 1, 1, 1, 2, 2), 0.0) for s in (0.05, 0.099, 0.10, 0.101)]
    q = quality.report(kept, 5, 7, [], False, None)
    assert q["low_confidence_share"] == 0.25 and q["rejected_share"] == pytest.approx(0.2)
    assert q["previous_residuals"] == {"median_m": 0.0, "max_m": 0.0, "median_deg": 0.0,
                                       "max_deg": 0.0, "count": 7}
    assert quality.report([], 1, None, [], False, None)["low_confidence_share"] == 0.0


@pytest.mark.parametrize("key", ["max_residual_m", "max_gauge_shift_m", "max_displacement_m",
                                 "max_displacement_deg", "max_rejected_share"])
def test_each_acceptance_limit_checks_its_own_value(key: str) -> None:
    """map.md §4: an update fails exactly the ``accept_if`` limits its report exceeds."""
    q = {"previous_residuals": {"max_m": 0.2}, "gauge_shift": {"translation_m": 0.2},
         "max_displacement_m": 0.2, "max_displacement_deg": 0.2, "rejected_share": 0.2}
    got = quality.gate(dict(q), True, {key: 0.1})
    assert not got["accepted"] and got["failed_checks"] == [key]
    assert quality.gate(dict(q), True, {key: 0.2})["accepted"]


def test_what_no_limit_can_accept() -> None:
    q = {"previous_residuals": None, "gauge_shift": None, "max_displacement_m": None,
         "max_displacement_deg": None, "rejected_share": 1.0}
    assert quality.gate(dict(q), False, {"max_displacement_m": 0.0})["failed_checks"] == [
        "hard_limit"]
    assert quality.gate(dict(q), True, None, True)["failed_checks"] == ["rotation_inconsistent"]
