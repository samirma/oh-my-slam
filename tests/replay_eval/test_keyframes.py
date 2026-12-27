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


def job(at: str, names: list[str], kept: tuple[str, ...] = (), **kw: Any) -> dict[str, Any]:
    quality = {k: kw.pop(k) for k in ("reregistered", "replaced", "rebuilt", "gauge_shift")
               if k in kw}
    return {"updated_at": at, "scale_sigma_rel": 0.01,
            "quality": quality or None, "inputs": [
                {"name": n, "status": "kept_at_prior" if n in kept else "registered",
                 "T_map_cam": pose(0.0)} for n in names]
            + [{"name": "no", "status": "rejected", "T_map_cam": None}], **kw}


class Map:
    """Locates every image but ``lost`` at x = ``x``, which a test moves with each update."""

    def __init__(self, lost: tuple[str, ...] = ()) -> None:
        self.lost, self.x = lost, 0.0
        self.asked: list[tuple[float, list[str]]] = []

    def __call__(self, names: list[str]) -> list[dict[str, Any]]:
        self.asked.append((self.x, names))
        return [{"name": n, "status": "rejected" if n in self.lost else "located",
                 "T_map_cam": None if n in self.lost else pose(self.x)} for n in names]


def xs(body: dict[str, Any]) -> dict[str, float]:
    return {r["name"]: r["T_map_cam"][0][3] for r in body["frames"]}


def test_a_pose_is_the_adding_jobs_until_a_later_job_may_have_moved_it() -> None:
    m = Map(lost=("c",))
    led = rk.Ledger(m)
    one = led.commit(job("t1", ["a", "b", "c", "k"], kept=("k",)), lambda n: "cam-" + n)
    led.place(one)
    assert one["scale_sigma_rel"] == 0.01 and one["unplaced"] == [] and not m.asked
    assert [(r["name"], r["camera_id"], r["pose_state"]) for r in one["frames"]] == [
        ("a", "cam-a", "fused"), ("b", "cam-b", "fused"), ("c", "cam-c", "fused"),
        ("k", "cam-k", "kept_at_prior")]
    # b and c were re-placed, k confirmed by its images: located in the map; c is left out.
    # "own" is the job's own frame, whose input is its committed pose
    two = led.commit(job("t2", ["own"], reregistered=[{"name": "k"}],
                         replaced=[{"name": n} for n in ("b", "c", "own")]), lambda _: "cam")
    # located only once a metric measures the map
    assert xs(two) == {"a": 0.0, "own": 0.0} and not m.asked
    m.x = 2.0
    led.place(two)
    led.place(two)
    assert xs(two) == {"a": 0.0, "b": 2.0, "k": 2.0, "own": 0.0}
    assert two["unplaced"] == [{"name": "c", "camera_id": "cam-c", "pose_state": "fused"}]
    assert {r["name"]: r["pose_state"] for r in two["frames"]}["k"] == "fused"
    assert m.asked == [(2, ["b", "c", "k"])] and rk.held(two) == ["a", "b", "k", "own", "c"]
    # they stay moved after later jobs; a rebuilt map moves every earlier keyframe
    three = led.commit(job("t3", ["d"], rebuilt=True), lambda _: "cam")
    m.x = 3.0
    led.place(three)
    assert xs(three) == {"a": 3.0, "b": 3.0, "k": 3.0, "own": 3.0, "d": 0.0}
    assert led.latest == "t3"


def test_without_locate_a_moved_keyframe_has_no_pose_and_nothing_is_shifted() -> None:
    led = rk.Ledger(None)
    led.commit(job("t1", ["a"]), lambda _: "cam")
    led.before_update()
    body = led.commit(job("t2", ["b"], rebuilt=True), lambda _: "cam")
    led.place(body)
    assert xs(body) == {"b": 0.0} and rk.held(body) == ["b", "a"] and led.shift() is None


def test_shift_over_an_update() -> None:
    m = Map(lost=("a1",))
    led = rk.Ledger(m)
    led.before_update()
    led.commit(job("t1", ["a0", "a1", "a2"]), lambda _: "cam")
    assert led.shift() is None and m.asked == []  # the first update: nothing before it
    led.before_update()
    m.x = 1.0
    led.commit(job("t2", ["b0"], gauge_shift={"translation_m": 0.25, "rotation_deg": 0.0}),
               lambda _: "cam")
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
    # image-confirmed keyframes first, when there are enough of them
    led = rk.Ledger(Map())
    led.commit(job("t1", ["k", *"abcde"], kept=("k",)), lambda _: "cam")
    assert led.shift_images(led.updates) == list("abcde")
    led = rk.Ledger(Map())
    led.commit(job("t1", ["k", "a"], kept=("k",)), lambda _: "cam")
    assert led.shift_images(led.updates) == ["k", "a"]
