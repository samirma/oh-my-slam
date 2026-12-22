"""LoopMap (``core/engines/loopmap.json``): 4 fixed passes, never its adaptive default, on a grid
of 512 pixels a side. It gives no confidence, and one view without a finite positive depth fails
the whole call."""

from __future__ import annotations

from typing import Any

STEPS = 4
LONG_SIDE = 512


def load(weights: list[str], device: str) -> Any:
    from loopmap import LoopMapper

    return LoopMapper.from_checkpoint(weights[0], device=device)  # safetensors: no pickle


def run(model: Any, images: list[str], device: str) -> tuple[Any, Any, Any, Any]:
    """Poses, depths, grids and the horizontal focal lengths on those grids."""
    from loopmap import load_image_sequence

    seq = load_image_sequence(images, long_side=LONG_SIDE)
    res = model.loop(seq.images, max_steps=STEPS, adaptive_stopping=False).latest.to_numpy()
    h, w = seq.images.shape[-2:]
    grids = [(t.source_hw[1] / w, t.source_hw[0] / h, 0.0, 0.0) for t in seq.transforms]
    return res["camera_to_world"], res["depth"], grids, res["intrinsics"][:, 0, 0]
