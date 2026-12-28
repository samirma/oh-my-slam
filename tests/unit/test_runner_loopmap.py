"""LoopMap's runner (``server/runners/run_loopmap.py``) around a double of its package."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np

from oh_my_slam.server.runners import run_loopmap
from tests.fakes.fake_torch import installed, libraries


def test_loopmap_takes_the_checkpoints_tensors_without_random_weights() -> None:
    def random(*_: Any, **__: Any) -> None:
        raise AssertionError("a weight was drawn")

    init = {"kaiming_uniform_": random, "trunc_normal_": random}
    tensors = {"fusion.weight": object(), "dense_head.proj_conf.weight": object()}
    calls: list[Any] = []

    class Model:
        def __init__(self) -> None:
            nn = sys.modules["torch.nn.init"]
            assert nn.kaiming_uniform_("w", a=5) == "w" and nn.trunc_normal_("w", std=0.02) == "w"

        def load_state_dict(self, state: Any, **kw: Any) -> None:
            calls.append((state, kw))

    def load_file(path: str, device: str) -> Any:
        calls.append((path, device))
        return tensors

    with installed(libraries({
            "loopmap": {"LoopMap": Model, "LoopMapper": lambda model, device: (model, device)},
            "torch.nn.init": init, "safetensors.torch": {"load_file": load_file}})):
        model, device = run_loopmap.load(["w.safetensors"], "mps")
    assert isinstance(model, Model) and device == "mps"
    assert calls == [("w.safetensors", "cpu"), ({"fusion.weight": tensors["fusion.weight"]},
                                                {"strict": True, "assign": True})]


def test_loopmap_runs_four_fixed_passes_and_gives_z_depth() -> None:
    calls: list[Any] = []
    T, d = np.stack([np.eye(4)] * 2), np.full((2, 384, 512), 1.5)
    Ks = np.stack([np.diag([400.0, 410.0, 1.0]), np.diag([420.0, 430.0, 1.0])])

    class Mapper:
        def loop(self, images: Any, **kw: Any) -> Any:
            calls.append(kw)
            rec = types.SimpleNamespace(to_numpy=lambda: {"camera_to_world": T, "depth": d, "intrinsics": Ks})
            return types.SimpleNamespace(latest=rec)

    def sequence(paths: list[str], **kw: Any) -> Any:
        calls.append((paths, kw))
        return types.SimpleNamespace(images=np.zeros((2, 3, 384, 512)), transforms=[
            types.SimpleNamespace(source_hw=(480, 640))] * 2)

    with installed(libraries({"loopmap": {"load_image_sequence": sequence}})):
        poses, depths, grids, focals = run_loopmap.run(Mapper(), ["a", "b"], "mps")
    assert calls == [(["a", "b"], {"long_side": 512}),
                     {"max_steps": 4, "adaptive_stopping": False}]
    assert poses is T and depths is d and grids == [(1.25, 1.25, 0.0, 0.0)] * 2
    assert focals.tolist() == [400.0, 420.0]  # on the grid
