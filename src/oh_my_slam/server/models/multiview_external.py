"""The multi-view slot: an external engine (``core.multiview_engines``; README "External
multi-view engines") answers the requests that name it, MapAnything the others. Without an
external engine MapAnything answers all.

The engine runs in a process of its own, started for one call in the engine's own environment
(``server/runners/launch.py``), which ends with its answer: its 5-9 GB go back at once and its
packages never meet this process's. MapAnything is not loaded at the start but by the first
request that needs it, whatever the engine, and leaves the device before
the engine starts. That release is the device thread's part of a request; waiting for the process
is not (``CpuFinish``), so interactive requests are served meanwhile, with the engine's process
suspended while they need the device (``server.turns``). One engine process runs at a time."""

from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from oh_my_slam.client.protocol import (
    MAPANYTHING,
    MULTIVIEW_ENGINE,
    MultiviewRequest,
    cancel_requested,
)
from oh_my_slam.core.multiview_engines import Engine, EngineUnavailableError
from oh_my_slam.server import runners
from oh_my_slam.server.gpu_worker import CpuFinish, WorkerStoppedError
from oh_my_slam.server.models.multiview_mapanything import MapAnythingMultiview
from oh_my_slam.server.turns import Turns

log = logging.getLogger(__name__)

RUNNERS = Path(runners.__file__).parent
POLL_S = 0.05
LOG_TAIL = 400  # characters of the process's output in an error


class EngineFailedError(RuntimeError):
    """The external engine is missing or gave no answer (``MULTIVIEW_ENGINE`` to the client)."""

    code = MULTIVIEW_ENGINE


def engine_env() -> dict[str, str]:
    """The engine process's environment: this one's, offline, without this process's modules."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME",
                                                           "VIRTUAL_ENV")}
    return {**env, "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            # out of memory at Metal's recommended working set, not at 1.7 times it (swapping)
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "1.0"}


class ExternalMultiview:
    key = "multiview"

    def __init__(self, engine: Engine | None) -> None:
        self.engine = engine
        self.detail: str | None = None
        self.device = "cpu"
        self.problem: str | None = None  # why the engine cannot run (checked at the start)
        self.fallback = MapAnythingMultiview()
        self.fallback_loaded = False
        self.name = self.fallback.name if engine is None else f"{engine.title} (external)"
        self.turns = Turns()
        self._one = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._closed = False

    def load(self, device: str) -> None:
        """Verify the pinned checkout and weights; nothing is loaded. A missing engine is no
        failed server: MapAnything answers in its place, and requests that name the engine
        answer ``MULTIVIEW_ENGINE``."""
        self.device = device
        if self.engine is None:
            self.detail = "on demand"
            return
        try:
            self.engine.verify()
            self.detail = f"{self.engine.name} at commit {self.engine.commit[:12]}, on demand"
        except EngineUnavailableError as exc:
            self.problem = str(exc)
            self.detail = f"{self.fallback.name} answers, on demand; unavailable: {exc}"
            log.warning("multi-view engine unavailable, %s in its place: %s",
                        self.fallback.name, exc)

    def warmup(self) -> None:
        pass

    def close(self) -> None:
        """End a running engine process (the server stops)."""
        self._closed = True
        if self._proc is not None:
            self._proc.kill()

    def run(self, req: MultiviewRequest) -> dict[str, Any] | CpuFinish:
        if req.engine == MAPANYTHING:
            self._load_fallback()
            return self.fallback.run(req)
        if self.engine is None or req.engine != self.engine.name:
            runs = MAPANYTHING if self.engine is None else self.engine.name
            raise EngineFailedError(f"this server runs {runs}, not {req.engine}")
        if self.problem is not None:
            raise EngineFailedError(self.problem)
        self._release()
        return CpuFinish(lambda: self._joint(req))

    def _load_fallback(self) -> None:
        if not self.fallback_loaded:
            log.info("loading %s", self.fallback.name)
            self.fallback.load(self.device)
            self.fallback_loaded = True

    def _release(self) -> None:
        """Give the device back what this process holds and does not need meanwhile."""
        if self.fallback_loaded:
            self.fallback = MapAnythingMultiview()
            self.fallback_loaded = False
        gc.collect()
        if self.device == "mps":
            import torch

            torch.mps.empty_cache()

    def _joint(self, req: MultiviewRequest) -> dict[str, Any]:
        """The engine's answer. An image that does not exist is the caller's error, whatever the
        engine; everything else that goes wrong around the process (its environment removed or
        replaced since ``load``, an answer cut short) is the engine's failure, which MapAnything
        takes over (map.md §2 step 8)."""
        for i in req.image_paths:
            if not Path(i).is_file():
                raise FileNotFoundError(f"no image {i}")
        try:
            return self._call(req)
        except (OSError, ValueError, KeyError) as exc:
            why = f"{self.engine.name}: {type(exc).__name__}: {exc}"
            log.warning("%s", why)
            raise EngineFailedError(why) from exc

    def _call(self, req: MultiviewRequest) -> dict[str, Any]:
        e = self.engine
        n = len(req.image_paths)
        if n > e.max_views:
            raise EngineFailedError(f"{n} views, {e.name} takes {e.max_views} at most")
        out = Path(req.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ask, got, said = (out / f"joint.{x}" for x in ("request.json", "response.json", "log"))
        got.unlink(missing_ok=True)
        ask.write_text(json.dumps({
            "images": req.image_paths, "repo": str(e.checkout), "device": self.device,
            "weights": [str(w) for w in e.weight_files()], "out_dir": str(out)}))
        runner = RUNNERS / f"run_{e.name.replace('-', '_')}.py"
        while not self._one.acquire(timeout=POLL_S):  # another call's process runs
            self._check(req)
        try:
            self._check(req)
            t0 = time.perf_counter()
            why = None
            with said.open("wb") as fh:
                self._proc = subprocess.Popen(
                    [str(e.python), "-P", str(RUNNERS / "launch.py"), str(runner), str(ask),
                     str(got)], stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, env=engine_env(),
                    # a group of its own: were it the server's, a server that dies while the
                    # process is suspended would leave it so for ever; so, the system continues
                    # it (POSIX, orphaned process groups) and it ends (``launch.watch_parent``)
                    process_group=0)
                try:
                    self.turns.start(self._proc, e.timeout_s)
                    while self._proc.poll() is None and why is None:
                        self._check(req)
                        if time.perf_counter() - t0 - self.turns.step() > e.timeout_s:
                            why = f"no answer after {e.timeout_s:.0f} s"
                        else:
                            time.sleep(POLL_S)
                finally:  # however it ended, it is reaped here
                    self.turns.end()
                    self._proc.kill()  # SIGKILL: it ends a suspended process too
                    code = self._proc.wait()
            self._check(req)  # ``close`` ended it
            took = time.perf_counter() - t0
        finally:
            self._one.release()
        res = json.loads(got.read_text()) if why is None and got.exists() else {}
        if "views" not in res:
            why = why or res.get("error") or (f"it ended with code {code}: "
                                              + said.read_text(errors="replace")[-LOG_TAIL:])
            log.warning("%s failed on %d views after %.1f s: %s", e.name, n, took, why)
            raise EngineFailedError(f"{e.name}: {why}")
        log.info("%s: %d views in %.1f s (load %.1f s, inference %.1f s; paused %.1f s in %d "
                 "turns of interactive requests)", e.name, n, took, res["load_s"], res["wall_s"],
                 self.turns.paused_s, self.turns.pauses)
        return {"views": [self._view(req, i, v) for i, v in enumerate(res["views"])],
                "engine": e.name, "metric_scale": 1.0, "timings": {}}

    def _check(self, req: MultiviewRequest) -> None:
        """Raise when the call is not wanted any more: the server stops (no failure of the
        engine: nothing takes over), or the job was cancelled."""
        assert self.engine is not None  # ``run`` checked it
        if self._closed:
            raise WorkerStoppedError("server stopping")
        if cancel_requested(req):
            raise EngineFailedError(f"{self.engine.name}: cancelled")

    @staticmethod
    def _view(req: MultiviewRequest, i: int, v: dict[str, Any]) -> dict[str, Any]:
        """A view of the answer on its depth's grid. Its intrinsics are the request's, never
        the engine's (its focal lengths can be 10-20 % off in single views)."""
        import numpy as np

        h, w = np.load(v["depth"], mmap_mode="r").shape
        K = None if req.intrinsics is None else req.intrinsics[i]
        if K is None:
            raise EngineFailedError("an external engine needs every view's intrinsics")
        sx, sy, ox, oy = v["grid_to_image"]
        return {"pose": v["pose"], "width": w, "height": h, "depth_path": v["depth"],
                "fx_px": v["fx_px"],
                "intrinsics": [[K[0][0] / sx, 0.0, (K[0][2] - ox) / sx],
                               [0.0, K[1][1] / sy, (K[1][2] - oy) / sy], [0.0, 0.0, 1.0]]}
