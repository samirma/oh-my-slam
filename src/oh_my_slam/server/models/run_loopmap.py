"""LoopMap's own process: ``<its python> -P run_loopmap.py REPO WEIGHTS DEVICE``, started by
``multiview_loopmap`` in LoopMap's environment, where this package is not installed: nothing of it
is imported here.

It loads the model once and says so with the line ``{}``, then answers a line of JSON with a line of
JSON: ``{"images": [path, ...], "out_dir": folder}`` with the fields of
``client.protocol.MultiviewResponse``, or with ``{"error": ...}``, its last words. It ends when its input does: with
the server, however that ended."""

from __future__ import annotations

import contextlib
import faulthandler
import json
import os
import sys
import traceback
from typing import Any

import numpy as np

STEPS = 4
LONG_SIDE = 384
HEAVY = ("scaled_dot_product_attention", "linear")


def load(weights: str, device: str) -> Any:
    """The mapper ``LoopMapper.from_checkpoint`` gives, bit for bit, without its random weights
    and its second copy of the 4.6 GB: the weights stay mapped from the file until the device
    has them."""
    from loopmap import LoopMap, LoopMapper
    from safetensors.torch import load_file  # no pickle
    from torch.nn import init

    # this process builds no other model
    for draw in ("kaiming_uniform_", "trunc_normal_"):
        setattr(init, draw, lambda tensor, *_, **__: tensor)
    model = LoopMap()
    state = {k: v for k, v in load_file(weights, device="cpu").items()
             if not k.startswith("dense_head.proj_conf.")}  # unused, as ``from_checkpoint``
    model.load_state_dict(state, strict=True, assign=True)  # strict: no weight stays unset
    return LoopMapper(model, device)


def run(mapper: Any, images: list[str], out_dir: str) -> dict[str, Any]:
    """The cameras of the last two passes, the depth and the focal lengths of the last."""
    from loopmap import load_image_sequence

    seq = load_image_sequence(images, long_side=LONG_SIDE, resize_policy="stretch")
    res = mapper.loop(seq.images, max_steps=STEPS, adaptive_stopping=False,
                      decode_steps=[STEPS - 1, STEPS])
    before, last = (res.reconstructions[k].to_numpy() for k in (STEPS - 1, STEPS))
    views = []
    for i, depth in enumerate(last["depth"]):
        path = f"{out_dir}/depth_{i:04d}.npy"
        np.save(path, depth)
        views.append({"pose_before": before["camera_to_world"][i].tolist(),
                      "pose": last["camera_to_world"][i].tolist(),
                      "fx_px": float(last["intrinsics"][i, 0, 0]), "depth_path": path})
    height, width = seq.images.shape[-2:]
    return {"width": width, "height": height, "views": views}


def short_queue(device: str) -> contextlib.AbstractContextManager[Any]:
    """Metal's queue of this process kept to one heavy operation (``HEAVY``) at a time. PyTorch
    encodes seconds of work ahead of the device, which goes on when the process is suspended
    (``server.turns``): the interactive request it was suspended for waited behind it. The same
    time in all, the answer bit for bit."""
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


def main(repo: str, weights: str, device: str) -> None:
    faulthandler.enable()  # the stacks of a crash in native code (Metal), to the server's log
    sys.path.insert(0, repo)
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # what a library prints goes to the server's log
    try:
        mapper = load(weights, device)
        print("{}", file=answers, flush=True)  # loaded
        with short_queue(device):
            for line in sys.stdin:
                print(json.dumps(run(mapper, **json.loads(line))), file=answers, flush=True)
    except Exception as exc:
        traceback.print_exc()
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=answers, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
