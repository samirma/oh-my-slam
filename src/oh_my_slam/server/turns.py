"""Interactive requests before a LoopMap call: its process is suspended while one waits for the
device or runs on it (README "LoopMap", *Turns*).

The device serves two processes at once by sharing its time, whatever the worker's queue says, so
an interactive request beside a LoopMap call takes several times its own time. The inference
server owns LoopMap's process and stops it (SIGSTOP) from the request's arrival to its answer
and ``LINGER_S`` more, for a next request that follows at once. What the process had already sent to
the device still runs: ``run_loopmap.short_queue`` keeps that short.

Bounds, whatever the traffic: a pause lasts ``PAUSE_MAX_S`` at most, and the process then runs
until it has made up ``RUN_MIN_S`` for each ``PAUSE_MAX_S`` paused (``_owed``); all pauses of a
call together last its own timeout at most, which does not count them. The process
outlives the call: it runs again at its end."""

from __future__ import annotations

import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

LINGER_S = 0.1
PAUSE_MAX_S = 4.0
RUN_MIN_S = 0.5


class Turns:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._asking = 0  # interactive requests waiting for the device or on it
        self._asked = float("-inf")  # when the last one was answered
        self._since = 0.0  # the last ``_book``
        self._stopped = False
        self._owed = 0.0  # seconds of its own the process has yet to run before a new pause
        self._most = 0.0
        self.paused_s = 0.0  # of this call, in all
        self.pauses = 0

    @contextmanager
    def interactive(self) -> Iterator[None]:
        """Around an interactive request's time in the worker's queue and on the device."""
        with self._lock:
            self._asking += 1
            self._step()
        try:
            yield
        finally:
            with self._lock:
                self._asking -= 1
                self._asked = time.monotonic()

    def start(self, proc: subprocess.Popen[str], most_s: float) -> None:
        """A call's process, which may be paused for ``most_s`` seconds in all."""
        with self._lock:
            self._proc, self._most = proc, most_s
            self._since, self._stopped = time.monotonic(), False
            self._owed, self.paused_s, self.pauses = 0.0, 0.0, 0
            self._step()

    def end(self) -> None:
        """The process runs, and no signal reaches it after this."""
        with self._lock:
            self._book()
            if self._proc is not None and self._stopped:
                self._proc.send_signal(signal.SIGCONT)
            self._proc = None

    def step(self) -> float:
        """Suspend or resume the process as the requests and the bounds ask now; the seconds
        this call has been paused. Called often (``multiview_loopmap.POLL_S``)."""
        with self._lock:
            self._step()
            return self.paused_s

    def _book(self) -> None:
        now = time.monotonic()
        spent, self._since = now - self._since, now
        if self._stopped:
            self.paused_s += spent
            self._owed += spent * RUN_MIN_S / PAUSE_MAX_S
        else:
            self._owed = max(0.0, self._owed - spent)

    def _step(self) -> None:
        if self._proc is None:
            return
        self._book()
        wanted = self._asking > 0 or time.monotonic() - self._asked < LINGER_S
        if self._stopped:
            stop = wanted and self._owed < RUN_MIN_S and self.paused_s < self._most
        else:  # a new pause only once the last ones are made up
            stop = wanted and self._owed == 0.0 and self.paused_s < self._most
        if stop != self._stopped:
            # ``send_signal`` polls first: a process that ended by itself gets none
            self._proc.send_signal(signal.SIGSTOP if stop else signal.SIGCONT)
            self._stopped = stop
            self.pauses += stop
