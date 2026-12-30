"""Where a few images were taken together, and their depth (LoopMap, behind the inference
server): in one frame and one unknown unit. Poses are camera-to-world with OpenCV axes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.client.client import InferenceClient
from oh_my_slam.client.protocol import MULTIVIEW_MAX_IMAGES, MultiviewRequest

MAX_IMAGES = MULTIVIEW_MAX_IMAGES  # of one call


@dataclass
class Answer:
    """What the model says of one image of a call: its pose after the last pass and after the one
    before (each pass has a unit of its own), its depth in the last one's, and its focal length in
    pixels of the depth's grid."""

    before: NDArray[np.float64]
    T: NDArray[np.float64]
    fx: float
    depth: NDArray[np.float32]


def views(images: list[Path], out_dir: Path, client: InferenceClient) -> list[Answer]:
    """The model's answer on ``images``, in the same order; ``out_dir``: a folder of the call's
    own (``protocol.CANCEL_FILE`` in it ends the call)."""
    got = client.multiview(MultiviewRequest(image_paths=[str(p.resolve()) for p in images],
                                            out_dir=str(out_dir.resolve())))
    return [Answer(np.asarray(v.pose_before, np.float64), np.asarray(v.pose, np.float64), v.fx_px,
                   np.load(v.depth_path).astype(np.float32)) for v in got.views]
