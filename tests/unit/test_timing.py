"""Per-stage timing instrumentation (core.timing): exclusive nested stages, concurrent parts,
server request records, no-op outside a collection, the stderr summary and the JSON file."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oh_my_slam.core import timing


def test_calls_outside_a_collection_are_no_ops() -> None:
    assert timing.current() is None
    with timing.stage("a"), timing.part("b"):
        pass
    timing.record_request("/v1/geometry", 1.0, 0.1, 0.5)
    timing.count(x=1)
    assert timing.current() is None


def test_nested_stages_are_exclusive_and_add_up(monkeypatch: pytest.MonkeyPatch) -> None:
    # the clock the timing module reads is driven by hand: the split is exact, whatever the
    # machine's load (a real sleep only bounds the time from below)
    now = [1000.0]

    def sleep(s: float) -> None:
        now[0] += s

    def clock() -> float:
        return now[0]

    monkeypatch.setattr(timing, "time", SimpleNamespace(perf_counter=clock, time=clock))
    with timing.collect() as t:
        with timing.stage("outer"):
            sleep(0.02)
            with timing.stage("inner"):
                sleep(0.03)
        with timing.stage("inner"):  # repeated stages accumulate
            sleep(0.01)
    d = t.to_dict()
    assert d["stages_s"]["inner"] == pytest.approx(0.04, abs=1e-9)
    assert d["stages_s"]["outer"] == pytest.approx(0.02, abs=1e-9)
    # every figure is rounded to the millisecond: the rounded stages may exceed the rounded
    # total by half a millisecond each, and the total by half another
    assert sum(d["stages_s"].values()) <= d["total_s"] + 5e-4 * (len(d["stages_s"]) + 1) + 1e-9
    assert timing.current() is None  # collection restored


def test_parts_and_requests_from_threads() -> None:
    with timing.collect() as t:
        def work() -> None:
            for _ in range(10):
                with timing.part("geometry"):
                    pass
                timing.record_request("/v1/geometry", 0.2, 0.05, 0.1)

        threads = [threading.Thread(target=work) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        timing.count(keyframes_sampled=3)
    d = t.to_dict()
    assert d["parts"]["geometry"]["count"] == 40
    srv = d["server"]["geometry"]  # route shortened to the endpoint name
    assert srv["count"] == 40
    assert srv["compute_s"] == pytest.approx(4.0)
    assert srv["queue_s"] == pytest.approx(2.0)
    assert srv["wall_s"] == pytest.approx(8.0)
    assert d["counts"] == {"keyframes_sampled": 3}
    assert d["peak_rss_mb"]["self"] > 10


def test_peak_memory_per_stage_and_the_stage_windows() -> None:
    """Each stage's peak resident set comes from the sampler (and the boundary readings); peaks
    include nested stages; every stage has its wall-clock window after ``t0_unix``. Run in a fresh
    process: after earlier tests the process keeps freed pages resident and reuses them, so the
    200 MB of the "big" stage would not show in its resident set."""
    repo = Path(__file__).resolve().parents[2]
    res = subprocess.run([sys.executable, "-c", "from tests.unit.test_timing import "
                          "check_peak_memory_per_stage; check_peak_memory_per_stage()"],
                         cwd=repo, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr


def check_peak_memory_per_stage() -> None:
    t_start = time.time()
    with timing.collect(sample_every=0.01) as t:
        with timing.stage("small"):
            time.sleep(0.08)
        with timing.stage("outer"):
            with timing.stage("big"):
                a = np.ones(25_000_000)  # 200 MB, touched
                time.sleep(0.08)
                del a
            time.sleep(0.02)
        with timing.stage("after"):
            time.sleep(0.08)
    d = t.to_dict()
    peaks = d["stages_peak_rss_mb"]
    assert list(peaks) == list(d["stages_s"])  # same stages, deterministic structure
    assert peaks["big"] >= peaks["small"] + 150
    assert peaks["outer"] >= peaks["big"]  # inclusive of the nested stage
    assert peaks["after"] > 10  # (macOS may keep freed pages resident: no drop is asserted)
    assert t_start - 1e-3 <= d["t0_unix"] <= t_start + 1  # rounded to ms
    names = [w[0] for w in d["stage_windows"]]
    assert names == ["small", "outer", "big", "after"]  # by start time
    small, outer, big, after = d["stage_windows"]
    assert 0 <= small[1] < small[2] <= outer[1] <= big[1] < big[2] <= outer[2] <= after[1]
    assert big[2] - big[1] == pytest.approx(d["stages_s"]["big"], abs=0.01)
    assert t._sampler is None  # the sampler stops with the collection


def test_without_sampling_the_boundaries_still_give_peaks() -> None:
    t = timing.Timings(sample_every=None)
    with t.stage("x"):
        pass
    assert t.to_dict()["stages_peak_rss_mb"]["x"] > 10
