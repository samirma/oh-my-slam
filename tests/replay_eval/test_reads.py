"""reads.atomic and the contracts on updated_at (tools/replay_eval/rpl_reads.py;
specs/evaluation.md "Atomic reads", "Contracts")."""

from __future__ import annotations

import io
from typing import Any

import pytest
import rpl_reads as rr
from PIL import Image, PngImagePlugin
from rpl_api import ApiError

CAPS = {"O1", "O6", "O8"}


def png(at: str) -> bytes:
    text, out = PngImagePlugin.PngInfo(), io.BytesIO()
    text.add_text("map", "m")
    text.add_text("updated_at", at)
    Image.new("RGB", (2, 2)).save(out, "PNG", pnginfo=text)
    return out.getvalue()


class Service:
    """Answers every read from the state ``at``, but those of ``odd`` (path tail -> body)."""

    def __init__(self) -> None:
        self.at, self.n = "t1", 0
        self.odd: dict[str, Any] = {}
        self.asked: list[tuple[str, Any]] = []

    def call(self, method: str, path: str, route: str, schema: str | None = None,
             params: Any = None) -> tuple[Any, float]:
        tail = path.removeprefix("/m")
        self.asked.append((tail, params))
        self.n += 1
        if tail in self.odd:
            got = self.odd[tail]
            if isinstance(got, Exception):
                raise got
            return got, 0.0
        if tail.endswith(".png"):
            return png(self.at), 0.0
        body: dict[str, Any] = {"updated_at": self.at, "what": tail}
        if not tail:
            body.update(bounds_m={"min": [0, 0, 0], "max": [1, 1, 1]}, running_job=self.n)
        return body, 0.0


def test_reads_before_and_after_a_commit_answer_from_one_state() -> None:
    api: Any = Service()
    reads = rr.AtomicReads(api, "/m", CAPS)
    api.asked.clear()
    reads.round(api)
    assert [t for t, _ in api.asked] == ["", "/objects", "/grid", "/points", "/birdseye",
                                         "/birdseye.png"]
    assert api.asked[3][1] == {"min": "0.0000,0.0000,0.0000", "max": "1.0000,1.0000,1.0000",
                               "voxel_m": 0.1, "max_points": 20_000}
    api.at = "t2"  # committed, and read before the job says so
    reads.round(api)
    reads.reported(None)
    assert reads.results() == [True] * 6 + [False] * 6  # no job reported t2
    reads.reported("t2")
    reads.round(api)
    assert reads.results() == [True] * 18  # the summary's running_job apart
    assert [k[0] for k in rr.AtomicReads(api, "/m", {"O5"}).kinds] == [""]


def test_the_job_is_asked_about_a_commit_it_has_not_reported() -> None:
    api: Any = Service()
    reads = rr.AtomicReads(api, "/m", {"O8"})
    api.odd["/api/jobs/j"] = {"updated_at": "t2"}
    api.asked.clear()
    reads.round(api, "j")
    assert [t for t, _ in api.asked] == ["", "/objects"]
    api.at = "t2"
    reads.round(api, "j")  # asked once: then t2 is known, also after a later commit hides it
    assert [t for t, _ in api.asked][2:] == ["", "/api/jobs/j", "/objects"]
    api.at = "t3"
    reads.reported("t3")
    reads.round(api, "j")
    assert reads.results() == [True] * 6


def test_an_image_without_its_updated_at_is_an_error() -> None:
    out = io.BytesIO()
    Image.new("RGB", (2, 2)).save(out, "PNG")
    with pytest.raises(ValueError, match="no updated_at"):
        rr.updated_at(out.getvalue())


def test_an_older_state_and_a_mixture_are_not_atomic() -> None:
    api: Any = Service()
    reads = rr.AtomicReads(api, "/m", {"O8"})
    reads.reported("t2")
    api.odd["/objects"] = {"updated_at": "t2", "what": "a mixture"}
    reads.round(api)  # the summary still answers t1 after a job reported t2
    assert reads.results() == [False, True]
    api.at, api.odd = "t2", {}
    reads.round(api)  # the same objects read of t2, with another body
    assert reads.results() == [False, False, True, False]


def test_the_contracts_of_a_commit_and_of_none() -> None:
    api: Any = Service()
    before = rr.content(api, "/m", {"O8"})
    assert before is not None and before[0] == "t1"
    assert rr.content(api, "/m", set()) != before  # the summary's
    unchanged, increases = "contract.unchanged_without_commit", "contract.updated_at_increases"
    assert rr.commits({"updated_at": None}, before, before) == {unchanged: True}
    assert rr.commits({}, before, ("t1", "other")) == {unchanged: False}
    assert rr.commits({}, None, None) == {unchanged: True}
    assert rr.commits({"updated_at": "t2"}, before, ("t2", "x")) == {increases: True}
    assert rr.commits({"updated_at": "t1"}, None, ("t1", "x")) == {increases: True}
    for job_at, after in (("t1", ("t1", "x")), ("t2", ("t3", "x")), ("t2", None)):
        assert rr.commits({"updated_at": job_at}, before, after) == {increases: False}
    api.odd["/objects"] = ApiError(404, "map_not_found", "none", False)
    assert rr.content(api, "/m", {"O8"}) is None
    api.odd["/objects"] = ApiError(500, "internal", "boom", False)
    with pytest.raises(ApiError, match="boom"):
        rr.content(api, "/m", {"O8"})


def test_one_entry_for_each_image_with_a_pose_when_not_rejected() -> None:
    placed = {"name": "a", "status": "located", "T_map_cam": []}
    out = {"name": "b", "status": "rejected", "T_map_cam": None}
    assert rr.one_entry_each(["a", "b"], [placed, out])
    assert not rr.one_entry_each(["b", "a"], [placed, out])
    assert not rr.one_entry_each(["a"], [{**placed, "T_map_cam": None}])
