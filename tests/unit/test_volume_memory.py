"""The occupancy volume's memory (``navgrid``): read a few rows at a time, grown in memory that
goes back at once, dropped with a version that is no longer the latest — the answers unchanged."""

from __future__ import annotations

import mmap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import navgrid
from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.service.backend import InternalMap
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.store import Store


def _volume(seed: int, dz: bool = True) -> navgrid.Volume:
    """A noisy room: a floor, walls, a pit and free space, with every kind of column."""
    rng = np.random.default_rng(seed)
    Z, Y, X = 60, 41, 37
    v = navgrid.Volume(np.array([-0.4, 0.3, -1.03]))
    v.free = (rng.integers(0, 4, (Z, Y, X)) * (rng.random((Z, Y, X)) < 0.3)).astype(np.uint16)
    v.hit = (rng.integers(0, 5, (Z, Y, X)) * (rng.random((Z, Y, X)) < 0.02)).astype(np.uint16)
    v.hit[20, :, :25] = 6  # the floor
    v.hit[5, 8:20, 27:36] = 6  # a lower one past an edge
    v.hit[:, :, 25:27] = 0
    v.hit[:, :3] = v.free[:, :3] = 0  # never seen
    v.flat = np.minimum(v.hit, 2).astype(np.uint16)
    v.obs = rng.integers(0, 9, (Y, X)).astype(np.uint16)
    v.hit_dz = (v.hit * rng.uniform(-0.024, 0.024, v.hit.shape)).astype(np.float32) if dz else None
    return v


@pytest.mark.parametrize("dz", [True, False])
def test_layers_are_the_same_whatever_rows_are_taken_at_a_time(
        monkeypatch: pytest.MonkeyPatch, dz: bool) -> None:
    v = _volume(3, dz)
    got = []
    for n in (1, 5 * 60 * 37, 10 ** 9):  # one row, five rows, all
        monkeypatch.setattr(navgrid, "LAYER_VOXELS", n)
        got.append(navgrid.layers(v, 0.0, 0.05, 1.2))
    assert set(np.unique(got[-1].state)) == {0, 1, 2}
    assert (got[-1].floor_observed == navgrid.FLOOR_DROP).any()
    for g in got[:-1]:
        for name in ("state", "observations", "height", "floor_observed", "top"):
            np.testing.assert_array_equal(getattr(g, name), getattr(got[-1], name), name)


def test_a_grown_volume_is_a_padded_one_in_memory_of_its_own(
        monkeypatch: pytest.MonkeyPatch) -> None:
    def base(a: Any) -> Any:
        while isinstance(a, np.ndarray):
            a = a.base
        return a.obj if isinstance(a, memoryview) else a

    a = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    pad = ((1, 0), (0, 2), (3, 1))
    for least, mapped in ((1, True), (1 << 30, False)):
        monkeypatch.setattr(navgrid, "MAPPED_BYTES", least)
        got = navgrid._grown(a, pad)
        np.testing.assert_array_equal(got, np.pad(a, pad))
        assert got.dtype == a.dtype and got.flags.writeable
        assert isinstance(base(got), mmap.mmap) is mapped


def test_a_version_that_is_no_longer_the_latest_keeps_no_volume(tmp_path: Path) -> None:
    s = Store(tmp_path / "data")
    s.create()
    d = Derived(s, lambda p: InternalMap([], None, None, lambda name: None))
    rec = {"engine": "anchored", "frames": [], "sim3": Sim3().to_dict(), "floor_z_m": 0.0}
    s.add_cameras("m", {}, {})
    s.commit("m", rec, None)
    first = d.get("m", 1)
    was = first.volume()
    assert first._volume is was  # kept while it is the latest
    s.commit("m", rec, None)
    d.get("m", 2)
    assert first._volume is None and d.get("m", 1) is first
    np.testing.assert_array_equal(first.volume().free, was.free)  # and loaded when asked
