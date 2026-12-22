"""LoopMap's runner (``server/runners/run_loopmap.py``) around a double of its package."""

from __future__ import annotations

import types
from typing import Any

import numpy as np

from oh_my_slam.server.runners import run_loopmap
from tests.fakes.fake_torch import installed, libraries


def test_loopmap_runs_four_fixed_passes_and_gives_z_depth() -> None:
    calls: list[Any] = []
    T, d = np.stack([np.eye(4)] * 2), np.full((2, 384, 512), 1.5)
    Ks = np.stack([np.diag([400.0, 410.0, 1.0]), np.diag([420.0, 430.0, 1.0])])

    class Mapper:
        @classmethod
        def from_checkpoint(cls, path: str, **kw: Any) -> Mapper:
            calls.append((path, kw))
            return cls()

        def loop(self, images: Any, **kw: Any) -> Any:
            calls.append(kw)
            rec = types.SimpleNamespace(to_numpy=lambda: {"camera_to_world": T, "depth": d, "intrinsics": Ks})
            return types.SimpleNamespace(latest=rec)

    def sequence(paths: list[str], **kw: Any) -> Any:
        calls.append((paths, kw))
        return types.SimpleNamespace(images=np.zeros((2, 3, 384, 512)), transforms=[
            types.SimpleNamespace(source_hw=(480, 640))] * 2)

    with installed(libraries({"loopmap": {"LoopMapper": Mapper, "load_image_sequence": sequence}})):
        model = run_loopmap.load(["w.safetensors"], "mps")
        poses, depths, grids, focals = run_loopmap.run(model, ["a", "b"], "mps")
    assert calls == [("w.safetensors", {"device": "mps"}), (["a", "b"], {"long_side": 512}),
                     {"max_steps": 4, "adaptive_stopping": False}]
    assert poses is T and depths is d and grids == [(1.25, 1.25, 0.0, 0.0)] * 2
    assert focals.tolist() == [400.0, 420.0]  # on the grid
