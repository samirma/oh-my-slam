"""Keyframe poses without a read of them (tools/replay_eval/rpl_keyframes.py; specs/evaluation.md
"Keyframe poses")."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import rpl_keyframes as rk
from rpl_api import ApiError


def pose(x: float) -> list[list[float]]:
    T = np.eye(4)
    T[0, 3] = x
    return T.tolist()


def job(version: int, names: list[str], kept: tuple[str, ...] = (), **kw: Any) -> dict[str, Any]:
    quality = {k: kw.pop(k) for k in ("reregistered", "replaced", "rebuilt", "gauge_shift")
               if k in kw}
    return {"result_version": version, "provisional_version": None, "scale_sigma_rel": 0.01,
            "quality": quality or None, "inputs": [
                {"name": n, "status": "kept_at_prior" if n in kept else "registered",
                 "T_map_cam": pose(0.0)} for n in names]
            + [{"name": "no", "status": "rejected", "T_map_cam": None}], **kw}


class Map:
    """Locates every image but ``lost`` at x = version, in the versions it still keeps."""

    def __init__(self, lost: tuple[str, ...] = (), gone: tuple[int, ...] = ()) -> None:
        self.lost, self.gone = lost, gone
        self.asked: list[tuple[int, list[str]]] = []

    def __call__(self, names: list[str], version: int) -> list[dict[str, Any]]:
        self.asked.append((version, names))
        if version in self.gone:
            raise ApiError(410, "version_gone", "gone", False)
        return [{"name": n, "status": "rejected" if n in self.lost else "located",
                 "T_map_cam": None if n in self.lost else pose(float(version))} for n in names]


def xs(body: dict[str, Any]) -> dict[str, float]:
    return {r["name"]: r["T_map_cam"][0][3] for r in body["frames"]}


def test_a_pose_is_the_adding_jobs_until_a_later_job_may_have_moved_it() -> None:
    m = Map(lost=("c",))
    led = rk.Ledger(m)
    one = led.commit(job(1, ["a", "b", "c", "k"], kept=("k",)), lambda n: "cam-" + n)
    led.place(one)
    assert one["scale_sigma_rel"] == 0.01 and one["unplaced"] == [] and not m.asked
    assert [(r["name"], r["camera_id"], r["pose_state"]) for r in one["frames"]] == [
        ("a", "cam-a", "fused"), ("b", "cam-b", "fused"), ("c", "cam-c", "fused"),
        ("k", "cam-k", "kept_at_prior")]
    # b and c were re-placed, k confirmed by its images: located in the version; c is left out.
    # "own" is the job's own frame, whose input is its committed pose
    two = led.commit(job(2, ["own"], reregistered=[{"name": "k"}],
                         replaced=[{"name": n} for n in ("b", "c", "own")]), lambda _: "cam")
    # located only once a metric measures the version
    assert xs(two) == {"a": 0.0, "own": 0.0} and not m.asked
    led.place(two)
    led.place(two)
    assert xs(two) == {"a": 0.0, "b": 2.0, "k": 2.0, "own": 0.0}
    assert two["unplaced"] == [{"name": "c", "camera_id": "cam-c", "pose_state": "fused"}]
    assert {r["name"]: r["pose_state"] for r in two["frames"]}["k"] == "fused"
    assert m.asked == [(2, ["b", "c", "k"])] and rk.held(two) == ["a", "b", "k", "own", "c"]
    # they stay moved in later versions; a rebuilt map moves every earlier keyframe
    three = led.commit(job(3, ["d"], rebuilt=True), lambda _: "cam")
    led.place(three)
    assert xs(three) == {"a": 3.0, "b": 3.0, "k": 3.0, "own": 3.0, "d": 0.0}
    assert (led.before, led.latest) == (2, 3)


def test_without_locate_a_moved_keyframe_has_no_pose_and_nothing_is_shifted() -> None:
    led = rk.Ledger(None)
    led.commit(job(1, ["a"]), lambda _: "cam")
    two = job(2, ["b"], rebuilt=True)
    body = led.commit(two, lambda _: "cam")
    led.place(body)
    assert xs(body) == {"b": 0.0} and rk.held(body) == ["b", "a"] and led.shifts(two) == []


def test_shift_between_consecutive_versions() -> None:
    m = Map(lost=("a1",))
    led = rk.Ledger(m)
    first = job(1, ["a0", "a1", "a2"])
    led.commit(first, lambda _: "cam")
    assert led.shifts(first) == []  # no version before it
    second = job(2, ["b0"], gauge_shift={"translation_m": 0.25, "rotation_deg": 0.0})
    led.commit(second, lambda _: "cam")
    (pair,) = led.shifts(second)
    # images of earlier updates only (never b0), located in both versions, beyond the gauge shift
    assert m.asked == [(1, ["a0", "a1", "a2"]), (2, ["a0", "a2"])]
    assert pair == {"from": 1, "to": 2, "images": 3, "left_out": 1,
                    "samples": [(pytest.approx(0.75), 0.0)] * 2}
    # O3: the provisional version is one of the consecutive versions
    third = job(4, ["c0"], provisional_version=3)
    led.commit(third, lambda _: "cam")
    assert [(p["from"], p["to"], p["images"]) for p in led.shifts(third)] == [(2, 3, 4), (3, 4, 5)]


def test_images_are_batched_and_a_version_gone_locates_none() -> None:
    m = Map(gone=(7,))
    names = [str(i) for i in range(rk.LOCATE_BATCH + 1)]
    assert list(rk.located(m, names, 1)) == names
    assert [len(n) for _, n in m.asked] == [rk.LOCATE_BATCH, 1]
    assert rk.located(m, names, 7) == {}

    def broken(names: list[str], version: int) -> list[dict[str, Any]]:
        raise ApiError(500, "internal", "boom", False)

    with pytest.raises(ApiError, match="boom"):
        rk.located(broken, names, 1)


def test_images_are_spread_over_the_updates() -> None:
    assert rk.spread([["a"], [], ["b", "c"]], 5) == ["a", "b", "c"]  # fewer than asked: all
    assert rk.spread([list("abcdefghi")], 5) == ["a", "c", "e", "g", "i"]
    assert rk.spread([["a"], list("bcdefgh")], 5) == ["a", "b", "d", "f", "h"]
    assert rk.spread([[str(i)] for i in range(9)], 5) == ["0", "2", "4", "6", "8"]
    # image-confirmed keyframes first, when there are enough of them
    led = rk.Ledger(Map())
    led.commit(job(1, ["k", *"abcde"], kept=("k",)), lambda _: "cam")
    assert led.shift_images(led.updates) == list("abcde")
    led = rk.Ledger(Map())
    led.commit(job(1, ["k", "a"], kept=("k",)), lambda _: "cam")
    assert led.shift_images(led.updates) == ["k", "a"]


def test_version_read_is_of_the_objects_or_the_birdseye_metadata() -> None:
    class Stub:
        def call(self, method: str, path: str, route: str, schema: str, **kw: Any) -> Any:
            return {"map_version": 4, "path": path, "asked": kw["params"]}, 0.0

    api: Any = Stub()
    v, d = rk.version_read(api, "/m", {"O8"})
    assert v == 4 and d != rk.version_read(api, "/m", {"O1"})[1]
    assert rk.version_read(api, "/m", {"O8"}, 4)[1] == rk.version_read(api, "/m", {"O8"}, 4)[1]
