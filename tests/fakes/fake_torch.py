"""A NumPy stand-in for the few parts of ``torch`` the server's model adapters use.

The adapters (``oh_my_slam.server.models``) import ``torch`` and their model libraries inside their
methods. The unit tests run offline in a process that never loads real torch (it lives in the
inference server's process only), so they put this module — and fake model
libraries built on it — into ``sys.modules`` (:func:`installed`) and run the adapters' real pre- and
post-processing without weights or a device.

Like torch, a tensor on a device other than the CPU refuses ``.numpy()``: an adapter that forgets
``.cpu()`` before reading a result back fails here as it would on MPS.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import numpy as np


class Device:
    active: ClassVar[list[str]] = []  # entered as the default device (``with torch.device``)

    def __init__(self, name: str | Device) -> None:
        self.type = str(name)

    def __enter__(self) -> Device:
        Device.active.append(self.type)
        return self

    def __exit__(self, *exc: object) -> None:
        Device.active.pop()

    def __str__(self) -> str:
        return self.type

    def __eq__(self, other: object) -> bool:
        return str(other) == self.type

    def __hash__(self) -> int:
        return hash(self.type)


class Tensor:
    def __init__(self, data: Any, device: str | Device = "cpu") -> None:
        self.a = np.asarray(data)
        self.device = str(device)

    def __repr__(self) -> str:
        return f"Tensor({self.a!r}, device={self.device!r})"

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.a.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.a.dtype

    def _new(self, a: Any) -> Tensor:
        return Tensor(a, self.device)

    def to(self, device: str | Device) -> Tensor:
        return Tensor(self.a, device)

    def cpu(self) -> Tensor:
        return Tensor(self.a, "cpu")

    def detach(self) -> Tensor:
        return self

    def float(self) -> Tensor:
        return self._new(self.a.astype(np.float32))

    def div_(self, x: float) -> Tensor:
        self.a = self.a / np.float32(x)
        return self

    def permute(self, *dims: int) -> Tensor:
        return self._new(self.a.transpose(dims))

    def reshape(self, *shape: int) -> Tensor:
        return self._new(self.a.reshape(*shape))

    def numpy(self) -> np.ndarray:
        if self.device != "cpu":
            raise TypeError(f"can't convert {self.device} device type tensor to numpy. "
                            "Use Tensor.cpu() to copy the tensor to host memory first.")
        return self.a

    def __float__(self) -> float:
        return float(self.a)

    def element_size(self) -> int:
        return int(self.a.itemsize)

    def nelement(self) -> int:
        return int(self.a.size)

    def __getitem__(self, index: Any) -> Tensor:
        return self._new(self.a[index.a if isinstance(index, Tensor) else index])

    def __gt__(self, other: Any) -> Tensor:
        return self._new(self.a > (other.a if isinstance(other, Tensor) else other))

    def __mul__(self, other: Any) -> Tensor:
        return self._new(self.a * (other.a if isinstance(other, Tensor) else other))

    __rmul__ = __mul__


def _module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def make_torch(mps_available: bool = False, cuda_available: bool = False) -> types.ModuleType:
    """A fresh fake ``torch``; ``torch.calls`` records the device-level calls in order."""
    calls: list[tuple[Any, ...]] = []
    state = {"inference_mode": False}
    drawn = {"from": np.random.default_rng(0)}

    def manual_seed(seed: int) -> None:
        drawn["from"] = np.random.default_rng(seed)

    @contextmanager
    def inference_mode() -> Iterator[None]:
        state["inference_mode"] = True
        try:
            yield
        finally:
            state["inference_mode"] = False

    @contextmanager
    def no_grad() -> Iterator[None]:
        yield

    def rand(*shape: int, device: str | Device = "cpu") -> Tensor:
        return Tensor(drawn["from"].random(shape, dtype=np.float32), device)

    def tensor(data: Any, device: str | Device = "cpu") -> Tensor:
        return Tensor(np.asarray(data), device)

    def normalize(t: Tensor, dim: int = -1) -> Tensor:
        return t._new(t.a / np.linalg.norm(t.a, axis=dim, keepdims=True))

    def cat(tensors: list[Tensor], dim: int = 0) -> Tensor:
        return tensors[0]._new(np.concatenate([t.a for t in tensors], dim))

    # the MPS memory in bytes the allocator reports; ``empty_cache`` brings what is in use down to
    # ``freed_to`` when it is set (what a failed job's tensors held)
    memory: dict[str, Any] = {"allocated": 0, "driver": 0, "recommended": 16 << 30,
                              "freed_to": None}

    def empty_cache() -> None:
        calls.append(("empty_cache",))
        if memory["freed_to"] is not None:
            memory["allocated"] = memory["driver"] = memory["freed_to"]

    mps = _module("torch.mps",
                  empty_cache=empty_cache,
                  set_per_process_memory_fraction=lambda f: calls.append(("memory_fraction", f)),
                  current_allocated_memory=lambda: memory["allocated"],
                  driver_allocated_memory=lambda: memory["driver"],
                  recommended_max_memory=lambda: memory["recommended"])
    backends = _module("torch.backends",
                       mps=_module("torch.backends.mps", is_available=lambda: mps_available))
    functional = _module("torch.nn.functional", normalize=normalize)
    return _module("torch", Tensor=Tensor, device=Device, from_numpy=lambda a: Tensor(a),
                   tensor=tensor, rand=rand, manual_seed=manual_seed, cat=cat,
                   inference_mode=inference_mode, no_grad=no_grad, mps=mps,
                   backends=backends, nn=_module("torch.nn", functional=functional),
                   cuda=_module("torch.cuda", is_available=lambda: cuda_available),
                   calls=calls, state=state, memory=memory)


def libraries(contents: dict[str, dict[str, Any]]) -> dict[str, types.ModuleType]:
    """Fake modules as ``sys.modules`` entries: ``{"moge.model.v2": {"MoGeModel": cls}}`` gives
    ``moge.model.v2`` holding ``MoGeModel``, with each parent package (``moge``, ``moge.model``),
    every module an attribute of its parent."""
    mods: dict[str, types.ModuleType] = {}
    for dotted, attrs in contents.items():
        parts = dotted.split(".")
        for i in range(len(parts)):
            name = ".".join(parts[:i + 1])
            if name not in mods:
                mods[name] = _module(name)
                if i:
                    setattr(mods[".".join(parts[:i])], parts[i], mods[name])
        mods[dotted].__dict__.update(attrs)
    return mods


@contextmanager
def installed(modules: dict[str, types.ModuleType]) -> Iterator[None]:
    """Put ``modules`` into ``sys.modules`` for the block, then restore whatever was there."""
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
