"""Server process entry point: ``python -m oh_my_slam.server.main``.

Takes the single-instance lock, binds the 0600 Unix socket, starts the HTTP server immediately
(``/health`` says ``loading``) and loads the models on the GPU worker thread.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import signal
import sys
import time
from collections.abc import Callable
from importlib import metadata
from types import FrameType

from oh_my_slam.core import paths
from oh_my_slam.server.app import ServerState, create_app
from oh_my_slam.server.gpu_worker import GpuWorker
from oh_my_slam.server.lifecycle import (
    AlreadyRunningError,
    ServerLock,
    bind_socket,
    cleanup_stale_socket,
    clear_state,
    read_state,
    write_state,
)
from oh_my_slam.server.models import Registry, build_registry, select_device
from oh_my_slam.version import __version__

log = logging.getLogger("oh_my_slam.server")

_VERSION_PACKAGES = ("torch", "ultralytics", "moge", "geocalib")
# The per-process MPS cap, as a fraction of Metal's recommended working set
MEMORY_FRACTION = 1.0
QUEUE_LIMIT = 8  # jobs waiting for the GPU thread; beyond that the server answers 503


def _versions() -> dict[str, str]:
    out = {"oh-my-slam": __version__}
    for pkg in _VERSION_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def _load_models(state: ServerState, device: str | None) -> None:
    """Runs on the GPU thread: device selection, memory cap, model loading, warm-up."""
    t0 = time.perf_counter()
    try:
        device = device or select_device()
        if device == "mps":
            import torch

            torch.mps.set_per_process_memory_fraction(MEMORY_FRACTION)
            state.memory_limit = torch.mps.recommended_max_memory() * MEMORY_FRACTION
        state.registry.load_all(device, log=log.info)
    finally:
        state.loading = False
        log.info("models loaded in %.1f s: status %s", time.perf_counter() - t0, state.status())


def main() -> int:
    return serve(build_registry)


def serve(make_registry: Callable[[], Registry], device: str | None = None) -> int:
    """Run the server with the adapters ``make_registry`` returns, on ``device`` (default: the
    preferred one, see ``select_device``)."""
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    faulthandler.enable()  # the stacks of a crash in native code (Metal), to stderr: the log
    lock = ServerLock()
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        log.error("%s", exc)
        return 1
    if (before := read_state()) is not None:  # a normal end removes it
        log.error("the server before this one (pid %s) crashed or was killed: see the lines above",
                  before.get("pid"))
    sock_path = paths.socket_path()
    try:
        cleanup_stale_socket(sock_path)
        os.chdir(paths.weights_dir())  # Ultralytics downloads relative assets into the cwd
        registry = make_registry()
        worker = GpuWorker(max_queue=QUEUE_LIMIT)
        worker.start()
        state = ServerState(registry=registry, worker=worker, versions=_versions())
        worker.after_job = state.after_job
        app = create_app(state)

        import uvicorn

        sock = bind_socket(sock_path)
        config = uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off")
        server = uvicorn.Server(config)

        def on_signal(signum: int, frame: FrameType | None) -> None:
            state.stopping = True
            server.should_exit = True

        handle_exit = server.handle_exit

        def stop(signum: int, frame: FrameType | None) -> None:
            """uvicorn's handler waits for the open requests: LoopMap's process ends first, or
            its call would hold the stop."""
            state.stopping = True
            registry.close()
            handle_exit(signum, frame)

        server.handle_exit = stop  # type: ignore
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
        worker.submit(_load_models, state, device)
        write_state(sock_path, __version__, paths.server_log())
        log.info("listening on %s (pid %d)", sock_path, os.getpid())
        # uvicorn swaps in its own SIGINT/SIGTERM handlers while serving and re-raises the signal
        # to ours afterwards, which only marks the state as stopping; cleanup runs below.
        server.run(sockets=[sock])
        state.stopping = True
        registry.close()
        worker.stop(timeout=10.0)
        state.cpu_pool.shutdown(wait=False, cancel_futures=True)
        return 0
    except Exception:
        log.exception("the server crashed")
        raise
    finally:
        clear_state(sock_path)
        lock.release()
        log.info("server stopped")


if __name__ == "__main__":
    sys.exit(main())
