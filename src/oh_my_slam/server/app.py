"""FastAPI application: a non-blocking ``/health`` and one POST route per model.

Every model call is handed to the single :class:`GpuWorker`; the HTTP event loop only awaits
futures, so ``/health`` never waits on the device. A request whose ``p.PRIORITY_HEADER`` is
``p.INTERACTIVE`` (locate, dry runs, frame analysis) is queued ahead of the others (fusion). The part of
a call that needs no device of this process (``CpuFinish``: GeoCalib's least-squares refinement,
LoopMap's process) then runs on another thread. After every job the worker calls
:meth:`ServerState.after_job` on its thread, which frees and measures the device memory that
``/health`` reports (``memory``, ``last_oom`` and the ``degraded`` status).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from oh_my_slam.client import protocol as p
from oh_my_slam.core.errors import InputError
from oh_my_slam.server.gpu_worker import (
    BULK,
    INTERACTIVE,
    CpuFinish,
    GpuWorker,
    QueueFullError,
    WorkerStoppedError,
)
from oh_my_slam.server.models import Registry
from oh_my_slam.version import PROTOCOL_VERSION

log = logging.getLogger(__name__)

GIB = float(1 << 30)
# Memory still in use after a job, as a fraction of the cap, from which the server is degraded
# (a request then has under a tenth of the cap for its own tensors), and from which a successful
# job also releases the allocator's cache.
NEAR_LIMIT = 0.9
CANCEL_POLL_S = 0.5  # a queued LoopMap call's cancel
# CPU threads for the device-free part of the calls (``CpuFinish``): the mapper keeps two frames
# in flight
CPU_THREADS = 2


def is_out_of_memory(exc: BaseException) -> bool:
    """MPS's "MPS backend out of memory", torch's OutOfMemoryError, or a MemoryError."""
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def device_memory(torch: Any, limit: float) -> p.DeviceMemory:
    """The MPS memory now (GPU thread only), against the cap ``limit`` in bytes."""
    return p.DeviceMemory(allocated_gib=torch.mps.current_allocated_memory() / GIB,
                          driver_gib=torch.mps.driver_allocated_memory() / GIB,
                          limit_gib=limit / GIB)


@dataclass
class ServerState:
    registry: Registry
    worker: GpuWorker
    started_at: float = field(default_factory=time.time)
    loading: bool = True
    stopping: bool = False
    versions: dict[str, str] = field(default_factory=dict)
    memory_limit: float = 0.0  # the MPS cap in bytes (set when the models load on MPS)
    memory: p.DeviceMemory | None = None
    last_oom: str | None = None
    last_job_oom: bool = False
    cpu_pool: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(
        CPU_THREADS, thread_name_prefix="cpu-finish"))

    def status(self) -> str:
        if self.stopping:
            return "stopping"
        if self.loading:
            return "loading"
        status = self.registry.status()
        if status == "ready" and (self.last_job_oom or self._near_limit(self.memory)):
            return "degraded"
        return status

    @staticmethod
    def _near_limit(mem: p.DeviceMemory | None) -> bool:
        return mem is not None and mem.allocated_gib >= NEAR_LIMIT * mem.limit_gib

    def out_of_memory(self, exc: BaseException) -> bool:
        """Whether a failure was for want of memory, then kept for ``/health``."""
        found = is_out_of_memory(exc)
        if found:
            self.last_oom = f"{type(exc).__name__}: {exc}"
        return found

    def after_job(self, exc: BaseException | None) -> None:
        """On the GPU thread after every job: records an out-of-memory failure, and on MPS frees
        what the job left (Python's cycles and the allocator's cache) after a failure or when the
        memory in use is near the cap, then measures the memory."""
        self.last_job_oom = exc is not None and self.out_of_memory(exc)
        if self.registry.device != "mps" or not self.memory_limit:
            return
        import torch

        mem = device_memory(torch, self.memory_limit)
        if exc is not None or self._near_limit(mem):
            gc.collect()
            torch.mps.empty_cache()
            mem = device_memory(torch, self.memory_limit)
        self.memory = mem

    def turn(self, key: str, priority: int) -> contextlib.AbstractContextManager[None]:
        """Around the device part of a request for the model ``key``: an interactive one suspends
        LoopMap's process meanwhile (``server.turns``), but for a call of LoopMap itself."""
        turns = getattr(self.registry.adapters.get("multiview"), "turns", None)
        return contextlib.nullcontext() if turns is None or priority != INTERACTIVE \
            or key == "multiview" else turns.interactive()  # type: ignore[no-any-return]

    def health(self) -> p.Health:
        reg = self.registry
        models = {
            key: p.ModelStatus(
                name=getattr(a, "name", key),
                loaded=reg.state[key].loaded and getattr(a, "running", True),
                error=reg.state[key].error,
                detail=reg.state[key].detail,
            )
            for key, a in reg.adapters.items()
        }
        return p.Health(
            status=self.status(),  # type: ignore[arg-type]
            models=models,
            device=reg.device,
            precision=reg.precision,
            versions=self.versions,
            pid=os.getpid(),
            protocol=PROTOCOL_VERSION,
            queue_depth=self.worker.depth,
            queue_limit=self.worker.max_queue,
            uptime_s=time.time() - self.started_at,
            memory=self.memory,
            last_oom=self.last_oom,
        )


def _error(status: int, error: str, detail: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=p.ErrorBody(error=error, detail=detail).model_dump())


def create_app(state: ServerState) -> FastAPI:
    app = FastAPI(title="oh-my-slam inference server", docs_url=None, redoc_url=None)

    async def dispatch(key: str, req: Any, model: type, request: Request,
                       cancelled: Callable[[], bool] | None = None) -> Any:
        def call(adapter: Any) -> Any:
            # first, so that the log of a crash tells the work in hand
            log.info("%s: %s", key, req.model_dump_json(exclude_defaults=True))
            return adapter.run(req)

        status = state.status()
        if status in ("loading", "stopping"):
            return _error(503, f"server {status}")
        adapter = state.registry.get(key)
        if adapter is None:
            err = state.registry.state.get(key)
            return _error(500, f"model '{key}' unavailable", err.error if err else None)
        try:
            priority = INTERACTIVE if request.headers.get(p.PRIORITY_HEADER) == p.INTERACTIVE \
                else BULK
            with state.turn(key, priority):
                result = await _wait(state.worker.submit_at(priority, call, adapter), cancelled)
            if isinstance(result, CpuFinish):
                result = await _finish(result, cancelled)
        except QueueFullError as exc:
            return _error(503, "busy", str(exc))
        except WorkerStoppedError:
            return _error(503, "server stopping")
        except (InputError, FileNotFoundError, ValueError) as exc:
            return _error(400, type(exc).__name__, str(exc))
        except Exception as exc:
            log.exception("%s failed", key)
            return _error(500, p.OUT_OF_MEMORY if state.out_of_memory(exc)
                          else type(exc).__name__, str(exc))
        return model.model_validate(result)

    async def _wait(fut: Future[Any], cancelled: Callable[[], bool] | None) -> Any:
        """``fut``'s result. With ``cancelled``, a call still queued ends within
        ``CANCEL_POLL_S`` of its cancel or the server's stop; one that runs looks itself."""
        got = asyncio.wrap_future(fut)
        while cancelled is not None and not got.done():
            await asyncio.wait({got}, timeout=CANCEL_POLL_S)
            if (state.stopping or cancelled()) and fut.cancel():
                if state.stopping:
                    raise WorkerStoppedError("server stopping")
                raise RuntimeError("cancelled while queued")
        return await got

    async def _finish(part: CpuFinish, cancelled: Callable[[], bool] | None) -> dict[str, Any]:
        """``part``'s response, computed on its thread; its time adds to the device part's."""
        t0 = time.perf_counter()
        out = await _wait((part.pool or state.cpu_pool).submit(part.finish), cancelled)
        out["timings"] = {"queue_s": part.queue_s,
                          "compute_s": part.compute_s + time.perf_counter() - t0}
        return out

    @app.get(p.ROUTE_HEALTH, response_model=p.Health)
    def health() -> p.Health:
        return state.health()

    @app.post(p.ROUTE_GEOMETRY, response_model=p.GeometryResponse)
    async def geometry(req: p.GeometryRequest, request: Request) -> Any:
        return await dispatch("geometry", req, p.GeometryResponse, request)

    @app.post(p.ROUTE_GRAVITY, response_model=p.GravityResponse)
    async def gravity(req: p.GravityRequest, request: Request) -> Any:
        return await dispatch("gravity", req, p.GravityResponse, request)

    @app.post(p.ROUTE_SEGMENT, response_model=p.SegmentResponse)
    async def segment(req: p.SegmentRequest, request: Request) -> Any:
        return await dispatch("segment_yoloe", req, p.SegmentResponse, request)

    @app.post(p.ROUTE_MULTIVIEW, response_model=p.MultiviewResponse)
    async def multiview(req: p.MultiviewRequest, request: Request) -> Any:
        return await dispatch("multiview", req, p.MultiviewResponse, request,
                              lambda: p.cancel_requested(req))

    return app
