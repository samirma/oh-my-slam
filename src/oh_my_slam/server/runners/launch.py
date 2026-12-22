"""``<engine's python> -P launch.py run_<engine>.py request.json response.json``: one joint call.

The request holds ``images`` (absolute paths, in call order), ``repo`` (the verified checkout),
``weights`` (the verified files), ``device`` and ``out_dir``. The response holds one entry per
view: ``pose`` (4x4 camera to world, OpenCV axes, any world and any one scale), ``depth`` (float32
z-depth ``.npy`` in the same units, 0 = none) and ``grid_to_image`` (``u_img = sx u + ox``,
pixel corners at 0) and ``fx_px`` (the engine's own horizontal focal length in pixels of the
image, its grid undone; null without a finite one), plus ``load_s`` and ``wall_s``; or ``error``. The process ends with its
answer, which gives its device memory back, and at once when the inference server is gone."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

PARENT_CHECK_S = 1.0
HEAVY = ("scaled_dot_product_attention", "linear")


def watch_parent(parent: int) -> None:
    """End this process once ``parent`` is no longer its parent."""
    while os.getppid() == parent:
        time.sleep(PARENT_CHECK_S)
    os._exit(1)


def short_queue(device: str) -> contextlib.AbstractContextManager[Any]:
    """Metal's queue of this process kept to one heavy operation (``HEAVY``) at a time. PyTorch
    encodes seconds of work ahead of the device, which goes on when the process is suspended
    (``server.turns``): the interactive request it was suspended for waited behind it. LoopMap
    on 32 views: at most 0.65 s ahead instead of several seconds, the same time in all, 1 GB
    less at the peak, the answer bit for bit."""
    if device != "mps":
        return contextlib.nullcontext()
    import torch
    from torch.overrides import TorchFunctionMode

    class Waits(TorchFunctionMode):
        def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None
                               ) -> Any:
            out = func(*args, **(kwargs or {}))
            if getattr(func, "__name__", "") in HEAVY:
                torch.mps.synchronize()
            return out

    waits: contextlib.AbstractContextManager[Any] = Waits()
    return waits


def load_runner(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def answer(path: Path, req: dict[str, Any]) -> dict[str, Any]:
    sys.path.insert(0, req["repo"])  # the verified checkout before anything installed
    runner = load_runner(path)
    t0 = time.perf_counter()
    model = runner.load(req["weights"], req["device"])
    t1 = time.perf_counter()
    with short_queue(req["device"]):
        poses, depths, grids, focals = runner.run(model, req["images"], req["device"])
    views = []
    for i, (T, d, g, f) in enumerate(zip(poses, depths, grids, focals, strict=True)):
        path = Path(req["out_dir"]) / f"joint_depth_{i:04d}.npy"
        ok = np.isfinite(d) & (d > 0)
        np.save(path, np.where(ok, d, 0.0).astype(np.float32))
        fx = float(f) * float(g[0])
        views.append({"pose": np.asarray(T, np.float64).tolist(), "depth": str(path),
                      "grid_to_image": [float(v) for v in g],
                      "fx_px": fx if np.isfinite(fx) and fx > 0 else None})
    return {"views": views, "load_s": t1 - t0, "wall_s": time.perf_counter() - t1}


def main(argv: list[str]) -> int:
    threading.Thread(target=watch_parent, args=(os.getppid(),), daemon=True).start()
    try:
        out = answer(Path(argv[0]), json.loads(Path(argv[1]).read_text()))
    except Exception as exc:
        out = {"error": f"{type(exc).__name__}: {exc}"}
    Path(argv[2]).write_text(json.dumps(out))
    return int("error" in out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
