"""The MoGe-2 adapter loads no normal head: its other outputs are those of the model with it."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

# MoGe-2's architecture at a toy size with random weights, on the CPU in its own process: the server
# adapter against MoGe's own ``infer``.
_TINY_MOGE = r"""
import json, sys
import numpy as np, torch
from moge.model.v2 import MoGeModel
from oh_my_slam.server.models import geometry_moge as gm

torch.manual_seed(0)
dims = [64, 32, 16, 16, 16]
heads = dict(dim_in=dims, dim_res_blocks=dims, num_res_blocks=[0, 1, 1, 1, 0],
             res_block_in_norm="none", res_block_hidden_norm="none",
             resamplers=["conv_transpose"] * 3 + ["bilinear"])
tiny = MoGeModel(
    encoder=dict(backbone="dinov2_vits14", intermediate_layers=[2, 5, 8, 11], dim_out=64),
    neck=dict(heads, dim_in=[66, 2, 2, 2, 2], dim_out=None, num_res_blocks=[0, 2, 2, 2, 0]),
    points_head=dict(heads, dim_out=[None] * 4 + [3]),
    normal_head=dict(heads, dim_out=[None] * 4 + [3]),
    mask_head=dict(heads, dim_out=[None] * 4 + [1]),
    scale_head=dict(dims=[384, 64, 1]), remap_output="exp").eval()
mask_out = [m for m in tiny.mask_head.modules() if isinstance(m, torch.nn.Conv2d)][-1]
assert mask_out.out_channels == 1
mask_out.bias.data += 0.45  # a mask with both values (logits about -0.4..0.4)
rng = np.random.default_rng(0)
img = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
tokens = 100
with_normals = tiny.infer(torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0),
                          num_tokens=tokens, use_fp16=False)
MoGeModel.from_pretrained = classmethod(lambda cls, *a, **k: tiny)
g = gm.MoGeGeometry()
g.load("cpu")
g.warmup()
first = g.infer_array(img, None, tokens)
rerun = g.infer_array(img, 70.0, tokens)
print(json.dumps({
    "no_normal_head": not hasattr(g.model, "normal_head"),
    "as_with_normals": all(np.array_equal(first[k], with_normals[k].float().numpy(),
                                          equal_nan=True) for k in ("depth", "mask", "intrinsics")),
    "focal_matters": not np.array_equal(first["depth"], rerun["depth"]),
    "mask_mixed": bool(0 < first["mask"].mean() < 1),
}))
"""


def test_the_model_without_its_normal_head_gives_the_same_outputs() -> None:
    proc = subprocess.run([sys.executable, "-c", _TINY_MOGE], capture_output=True, text=True,
                          timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
    r: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    assert r["no_normal_head"] and r["as_with_normals"]
    assert r["focal_matters"] and r["mask_mixed"]
