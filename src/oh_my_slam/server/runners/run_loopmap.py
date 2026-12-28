"""LoopMap (``core/engines/loopmap.json``): 4 fixed passes, never its adaptive default, on a grid
of 512 pixels a side. It gives no confidence, and one view without a finite positive depth fails
the whole call."""

from __future__ import annotations

from typing import Any

STEPS = 4
LONG_SIDE = 512


def load(weights: list[str], device: str) -> Any:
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
    state = {k: v for k, v in load_file(weights[0], device="cpu").items()
             if not k.startswith("dense_head.proj_conf.")}  # unused, as ``from_checkpoint``
    model.load_state_dict(state, strict=True, assign=True)  # strict: no weight stays unset
    return LoopMapper(model, device)


def run(model: Any, images: list[str], device: str) -> tuple[Any, Any, Any, Any]:
    """Poses, depths, grids and the horizontal focal lengths on those grids."""
    from loopmap import load_image_sequence

    seq = load_image_sequence(images, long_side=LONG_SIDE)
    res = model.loop(seq.images, max_steps=STEPS, adaptive_stopping=False).latest.to_numpy()
    h, w = seq.images.shape[-2:]
    grids = [(t.source_hw[1] / w, t.source_hw[0] / h, 0.0, 0.0) for t in seq.transforms]
    return res["camera_to_world"], res["depth"], grids, res["intrinsics"][:, 0, 0]
