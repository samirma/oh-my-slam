"""LoopMap (README "LoopMap"): poses and depth of a few images together, in a process of its own
(``run_loopmap.py``), because its packages and this process's do not go together.

Its code and weights are not part of this repository (their licence forbids it): they are pinned
here and verified when the server starts. The process starts with the server and stays loaded, so
no call waits for the model (inference.md, No start-up wait). A call that gives no answer (an error,
a cancel, a crash, ``TIMEOUT_S``) ends it, and a new one loads at once for the next: until it has,
the server is ``degraded`` (``running``). Calls run one after another on a thread of their own, so
the device thread serves the other models meanwhile, with LoopMap suspended while an interactive
request needs the device (``server.turns``)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import select
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from oh_my_slam.client.protocol import MultiviewRequest, cancel_requested
from oh_my_slam.server.gpu_worker import CpuFinish, WorkerStoppedError
from oh_my_slam.server.lifecycle import ending
from oh_my_slam.server.models.hub import cached_file
from oh_my_slam.server.turns import Turns

log = logging.getLogger(__name__)

HOME_ENV = "OH_MY_SLAM_LOOPMAP_HOME"  # its folder: the checkout ``repo``, its environment ``.venv``
DEFAULT_HOME = "~/oh-my-slam-data/ports/loopmap"
REPO_ID = "facebook/loopmap"
REVISION = "62fda9617533dc0da792a8ac0062b5fb86dfd051"
PINS = {
    "commit": "7f1723b2d8b5a0f3895d989c10513406e456e738",
    "sources": "46b3c3cae6b54bf24c38cbe5c8092937e7422cb18a8a72d10bb850ef0e10e4a2",
    "weights": "7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57",
}
RUNNER = Path(__file__).with_name("run_loopmap.py")
TIMEOUT_S = 300.0  # of one answer, the time it was suspended not counted
POLL_S = 0.05


def source_digest(package: Path) -> str:
    """The SHA-256 of a package's ``*.py`` files: their relative paths and digests, in path
    order."""
    h = hashlib.sha256()
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*.py")}
    for rel in sorted(files):
        h.update(rel.encode() + b"\0" + hashlib.sha256(files[rel].read_bytes()).digest())
    return h.hexdigest()


def command(device: str) -> list[str]:
    """The process's command line, once the checkout and the weights are the pinned ones."""
    home = Path(os.environ.get(HOME_ENV) or DEFAULT_HOME).expanduser()
    python, repo = home / ".venv" / "bin" / "python", home / "repo"
    weights = cached_file(REPO_ID, "model.safetensors", REVISION)
    if not python.exists() or not repo.exists() or weights is None:
        raise RuntimeError(f"LoopMap or its weights are not installed (README \"LoopMap\"): "
                           f"{home} ({HOME_ENV}), {REPO_ID} at {REVISION}")
    with Path(weights).open("rb") as f:
        found = {"commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip(),
                 "sources": source_digest(repo / "loopmap"),
                 "weights": hashlib.file_digest(f, "sha256").hexdigest()}
    if found != PINS:
        raise RuntimeError(f"LoopMap under {home} is not the pinned one: {found}, not {PINS}")
    return [str(python), "-P", str(RUNNER), str(repo), weights, device]


def environment() -> dict[str, str]:
    """The process's environment: this one's, offline, without this process's modules."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME",
                                                           "VIRTUAL_ENV")}
    return {**env, "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            # out of memory at Metal's recommended working set, not at 1.7 times it (swapping)
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "1.0"}


class LoopMapMultiview:
    key = "multiview"
    name = "LoopMap"

    def __init__(self) -> None:
        self.turns = Turns()
        self._calls = ThreadPoolExecutor(1, thread_name_prefix="loopmap")
        self._proc: subprocess.Popen[str] | None = None
        self._loaded = False  # the process said so
        self._closed = False

    def load(self, device: str) -> None:
        self.device, self.command = device, command(device)
        self.detail = f"commit {PINS['commit'][:12]}"
        self._start()

    def warmup(self) -> None:
        self._answer(self._open)

    @property
    def running(self) -> bool:
        """Whether its process holds the model."""
        proc = self._proc  # first: a new process is there only once ``_loaded`` is false
        return proc is not None and proc.poll() is None and self._loaded

    def close(self) -> None:
        """The server stops. Also called from its signal handler: no lock is taken here."""
        self._closed = True
        if self._proc is not None:
            self._proc.kill()

    def run(self, req: MultiviewRequest) -> CpuFinish:
        for i in req.image_paths:
            if not Path(i).is_file():
                raise FileNotFoundError(f"no image {i}")
        if self.device == "mps":  # what this process holds and does not need meanwhile
            import torch

            torch.mps.empty_cache()
        return CpuFinish(lambda: self._call(req), self._calls)

    def _call(self, req: MultiviewRequest) -> dict[str, Any]:
        def check() -> None:
            """Raise when nobody waits for the call any more."""
            self._open()
            if cancel_requested(req):
                raise RuntimeError("LoopMap: cancelled")

        check()
        t0 = time.monotonic()
        try:
            if self._proc is None or self._proc.poll() is not None:  # it crashed since
                self._end()
                self._start()
            if not self._loaded:
                self._answer(check)
            Path(req.out_dir).mkdir(parents=True, exist_ok=True)
            res = self._answer(check, {"images": req.image_paths, "out_dir": req.out_dir})
        finally:
            if self._proc is None and not self._closed:
                self._start()
                self._calls.submit(self._load)
        log.info("LoopMap: %d images in %.1f s, suspended for %.1f s of them",
                 len(req.image_paths), time.monotonic() - t0, self.turns.paused_s)
        return {**res, "timings": {}}

    def _load(self) -> None:
        """Wait for a new process's model, unless a call has since."""
        try:
            if not self._loaded:
                self._answer(self._open)
        except Exception:
            if not self._closed:
                log.exception("LoopMap did not load again")

    def _open(self) -> None:
        if self._closed:
            raise WorkerStoppedError("server stopping")

    def _start(self) -> None:
        self._loaded = False
        self._proc = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            # a group of its own: were it the server's, a server that dies while the process is
            # suspended would leave it so for ever; so, the system continues it (POSIX, orphaned
            # process groups) and it ends with its input
            env=environment(), process_group=0)

    def _answer(self, check: Callable[[], None], request: dict[str, Any] | None = None
                ) -> dict[str, Any]:
        """The process's next line: ``{}`` once its model is loaded, then one per ``request``.
        Without one the process ends."""
        proc, t0 = self._proc, time.monotonic()
        try:
            if request is not None:
                print(json.dumps(request), file=proc.stdin, flush=True)
            self.turns.start(proc, TIMEOUT_S)
            try:
                while not select.select([proc.stdout], [], [], POLL_S)[0]:
                    check()
                    if time.monotonic() - t0 - self.turns.step() > TIMEOUT_S:
                        raise RuntimeError(f"LoopMap: no answer after {TIMEOUT_S:.0f} s")
            finally:
                self.turns.end()
            line = proc.stdout.readline()
            check()  # ``close`` ends the process too
            if not line:
                raise RuntimeError(f"LoopMap: its process crashed ({ending(proc.wait(5))}; see "
                                   "the server's log)")
            res: dict[str, Any] = json.loads(line)
            if "error" in res:
                raise RuntimeError(f"LoopMap: {res['error']}")
        except BaseException:
            self._end()
            raise
        self._loaded = True
        return res

    def _end(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.kill()  # SIGKILL: it ends a suspended process too
            with contextlib.suppress(BrokenPipeError), proc:  # closes its pipes and reaps it
                pass
