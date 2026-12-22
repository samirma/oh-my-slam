"""Interactive requests before an external engine's call (``server.turns``): when its process is
suspended, the bounds of that, and that a suspended one ends with everything that ends a call."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from oh_my_slam.server import turns as tn
from oh_my_slam.server.runners import launch


class _Proc:
    def __init__(self) -> None:
        self.sent: list[signal.Signals] = []

    def send_signal(self, s: signal.Signals) -> None:
        self.sent.append(s)

    @property
    def stopped(self) -> bool:
        return bool(self.sent) and self.sent[-1] == signal.SIGSTOP


class _Clock:
    now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr(tn, "time", c)
    return c


def test_a_request_suspends_the_process_until_shortly_after_its_answer(clock: _Clock) -> None:
    t, proc = tn.Turns(), _Proc()
    with t.interactive():
        assert t.step() == 0.0  # no call: nothing to suspend
    clock.now += 1
    t.start(proc, 60.0)  # type: ignore[arg-type]
    assert proc.sent == []
    with t.interactive():
        assert proc.stopped  # at once, not at the next step
        with t.interactive():
            clock.now += 0.5
        t.step()
        assert proc.stopped  # the other one still waits
        clock.now += 0.5
    clock.now += tn.LINGER_S / 2
    t.step()
    assert proc.stopped  # a next request may follow
    clock.now += tn.LINGER_S
    assert t.step() == pytest.approx(1.0 + 1.5 * tn.LINGER_S)
    assert proc.sent == [signal.SIGSTOP, signal.SIGCONT] and t.pauses == 1
    t.end()
    with t.interactive():
        assert t.step() == t.paused_s and len(proc.sent) == 2  # reaped: never signalled again


@pytest.mark.parametrize("gap", [0.0, 0.3])
def test_continuous_requests_leave_the_process_its_share(clock: _Clock, gap: float) -> None:
    """Requests of 0.7 s, back to back or with a gap: no pause exceeds ``PAUSE_MAX_S``, the
    process runs ``RUN_MIN_S`` for each of them, and the pauses of a call end at its limit."""
    t, proc = tn.Turns(), _Proc()
    t.start(proc, 30.0)  # type: ignore[arg-type]
    dt, run, longest, here = 0.05, 0.0, 0.0, 0.0
    for _ in range(40):
        with t.interactive():
            for _ in range(14):
                clock.now += dt
                here = here + dt if proc.stopped else 0.0
                run += 0.0 if proc.stopped else dt
                longest = max(longest, here)
                t.step()
        for _ in range(round(gap / dt)):
            clock.now += dt
            here = here + dt if proc.stopped else 0.0
            run += 0.0 if proc.stopped else dt
            t.step()
        if t.paused_s < 30.0:
            assert run >= t.paused_s * tn.RUN_MIN_S / tn.PAUSE_MAX_S - tn.RUN_MIN_S - 2 * dt
    assert longest <= tn.PAUSE_MAX_S + 2 * dt
    assert t.paused_s <= 30.0 + 2 * dt
    if gap == 0.0:
        assert t.paused_s >= 24.0 and t.pauses > 1


def test_a_call_that_starts_beside_a_request_waits_for_it(clock: _Clock) -> None:
    t, proc = tn.Turns(), _Proc()
    with t.interactive():
        t.start(proc, 60.0)  # type: ignore[arg-type]
        assert proc.stopped


def test_no_suspended_process_outlives_a_server_that_crashes(tmp_path: Path) -> None:
    """The server's SIGKILL while the engine's process is suspended: its process group (its own)
    is orphaned, so the system continues it, and it ends (also where SIGHUP is ignored, as under
    nohup: ``launch.watch_parent``)."""
    child = textwrap.dedent(f"""
        import os, sys, threading, time
        sys.path.insert(0, {str(Path(launch.__file__).parents[3])!r})
        from oh_my_slam.server.runners import launch
        threading.Thread(target=launch.watch_parent, args=(os.getppid(),), daemon=True).start()
        print("up", flush=True)
        time.sleep(60)""")
    server = textwrap.dedent(f"""
        import signal, subprocess, sys, time
        from oh_my_slam.server.turns import Turns
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        p = subprocess.Popen([sys.executable, "-c", {child!r}], stdout=subprocess.PIPE,
                             process_group=0)
        p.stdout.readline()
        t = Turns()
        t.start(p, 60.0)
        with t.interactive():
            print(p.pid, flush=True)
            time.sleep(60)""")
    up = subprocess.Popen([sys.executable, "-c", server], stdout=subprocess.PIPE, text=True,
                          start_new_session=True)
    assert up.stdout is not None
    pid = int(up.stdout.readline())

    def state() -> str:
        return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                              text=True, check=False).stdout.strip()

    try:
        end = time.monotonic() + 10
        while not state().startswith("T"):
            assert time.monotonic() < end
            time.sleep(0.05)
        up.kill()
        up.wait()
        while state() not in ("", "Z"):
            assert time.monotonic() < end, state()
            time.sleep(0.05)
    finally:
        up.stdout.close()
        if state():  # pragma: no cover - only when the test fails
            os.kill(pid, signal.SIGKILL)
