"""Keyframe poses without a read of them (tools/replay_eval/rpl_keyframes.py; specs/evaluation.md
"Camera poses")."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import rpl_keyframes as rk


def pose(x: float) -> list[list[float]]:
    T = np.eye(4)
    T[0, 3] = x
    return T.tolist()


def job(at: str, names: list[str], **kw: Any) -> dict[str, Any]:
    return {"updated_at": at, "scale_source": "camera_height", "scale_sigma_rel": 0.01, "quality": None,
            "inputs": [{"name": n, "camera_id": "cam-" + n, "status": "registered",
                        "T_map_cam": pose(0.0)} for n in names]
            + [{"name": "no", "camera_id": "cam", "status": "rejected", "T_map_cam": None}], **kw}


class Map:
    """Locates every image but ``lost`` at x = ``x``, which a test moves with each update."""

    def __init__(self, lost: tuple[str, ...] = ()) -> None:
        self.lost, self.x = lost, 0.0
        self.asked: list[tuple[float, list[str]]] = []

    def __call__(self, names: list[str]) -> list[dict[str, Any]]:
        self.asked.append((self.x, names))
        return [{"name": n, "status": "rejected" if n in self.lost else "located",
                 "T_map_cam": None if n in self.lost else pose(self.x)} for n in names]


def test_a_pose_is_the_adding_jobs_for_every_later_state() -> None:
    m = Map()
    led = rk.Ledger(m)
    one = led.commit(job("t1", ["a", "b"]))
    assert one == {"updated_at": "t1", "scale_source": "camera_height", "scale_sigma_rel": 0.01,
                   "frames": [{"name": n, "camera_id": "cam-" + n, "T_map_cam": pose(0.0)}
                              for n in ("a", "b")]}
    m.x = 2.0
    two = led.commit(job("t2", ["c"]))
    assert rk.held(one) == ["a", "b"] and rk.held(two) == ["a", "b", "c"]
    assert two["frames"][:2] == one["frames"] and led.latest == "t2" and not m.asked


def test_without_locate_nothing_is_shifted() -> None:
    led = rk.Ledger(None)
    led.commit(job("t1", ["a"]))
    led.before_update()
    led.commit(job("t2", ["b"]))
    assert led.shift() is None


def test_shift_over_an_update() -> None:
    m = Map(lost=("a1",))
    led = rk.Ledger(m)
    led.before_update()
    led.commit(job("t1", ["a0", "a1", "a2"]))
    assert led.shift() is None and m.asked == []  # the first update: nothing before it
    led.before_update()
    m.x = 1.0
    led.commit(job("t2", ["b0"], quality={
        "gauge_shift": {"translation_m": 0.25, "rotation_deg": 0.0}}))
    # images of earlier updates only (never b0), located both times, beyond the gauge shift
    assert led.shift() == {"updated_at": "t2", "images": 3, "left_out": 1,
                           "samples": [(pytest.approx(0.75), 0.0)] * 2}
    assert m.asked == [(0.0, ["a0", "a1", "a2"]), (1.0, ["a0", "a2"])]


def test_images_are_batched() -> None:
    m = Map()
    names = [str(i) for i in range(rk.LOCATE_BATCH + 1)]
    assert list(rk.located(m, names)) == names
    assert [len(n) for _, n in m.asked] == [rk.LOCATE_BATCH, 1]


def test_images_are_spread_over_the_updates() -> None:
    assert rk.spread([["a"], [], ["b", "c"]], 5) == ["a", "b", "c"]  # fewer than asked: all
    assert rk.spread([list("abcdefghi")], 5) == ["a", "c", "e", "g", "i"]
    assert rk.spread([["a"], list("bcdefgh")], 5) == ["a", "b", "d", "f", "h"]
    assert rk.spread([[str(i)] for i in range(9)], 5) == ["0", "2", "4", "6", "8"]
