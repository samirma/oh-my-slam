"""Calibrated sigmas (``mapping.sigmas``, api.md §4, §6)."""

from __future__ import annotations

import math

import pytest

from oh_my_slam.mapping import sigmas


def test_calibration_adds_the_noise_floor_of_the_data_kind(monkeypatch: pytest.MonkeyPatch
                                                            ) -> None:
    fp, fr = sigmas.NOISE_FLOORS["depth"]
    assert sigmas.calibrated(0.0017, 0.24, True) == pytest.approx(
        (math.hypot(0.0017, fp), math.hypot(0.24, fr)))
    # combined with a rotation known to 2 deg the floor gives the measured 1.06 deg
    assert 1.0 / math.sqrt(1 / fr ** 2 + 1 / 2.0 ** 2) == pytest.approx(1.06, abs=0.02)
    monkeypatch.setenv(sigmas.SIGMA_FLOORS_ENV, '{"depth": [0, 0]}')
    monkeypatch.setenv(sigmas.SIGMA_SCALE_ENV, "2")
    assert sigmas.calibrated(0.01, 0.5, True) == pytest.approx((0.02, 1.0))
    assert sigmas.floor_of(False) == sigmas.NOISE_FLOORS["nodepth"]
    for bad in ('{"other": [1, 1]}', '{"depth": [1]}', '{"depth": [-1, 0]}'):
        monkeypatch.setenv(sigmas.SIGMA_FLOORS_ENV, bad)
        with pytest.raises(ValueError, match="expected one of"):
            sigmas.floors()
    monkeypatch.delenv(sigmas.SIGMA_FLOORS_ENV)
    monkeypatch.setenv(sigmas.SIGMA_SCALE_ENV, "0")
    with pytest.raises(ValueError, match="positive"):
        sigmas.scale()
    monkeypatch.delenv(sigmas.SIGMA_SCALE_ENV)
    assert sigmas.scale() == sigmas.SIGMA_SCALE


def test_the_weak_consensus_minimum_is_a_tunable_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §6 "Weak consensus": 0.05 m and 1.0 deg are defaults, tunable (README "Locate")."""
    monkeypatch.delenv(sigmas.WEAK_CONSENSUS_ENV, raising=False)
    assert sigmas.weak_consensus() == sigmas.WEAK_CONSENSUS_SIGMA == (0.05, 1.0)
    assert sigmas.LOW_RATIO == 0.4
    monkeypatch.setenv(sigmas.WEAK_CONSENSUS_ENV, "[0.1, 2]")
    assert sigmas.weak_consensus() == (0.1, 2.0)
    for bad in ('{"m": 1}', "[1]", "[-1, 0]"):
        monkeypatch.setenv(sigmas.WEAK_CONSENSUS_ENV, bad)
        with pytest.raises(ValueError, match=r"expected \[m, deg\]"):
            sigmas.weak_consensus()
