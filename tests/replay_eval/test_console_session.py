"""The console session the evaluators replay (tools/replay_eval/rpl_console.py): the reference
session of specs/ui.md §9 at its stated periods, against a fake clock and a fake client, and
two sessions on their own threads against the fake service."""

from __future__ import annotations

import time
from typing import Any

import pytest
import rpl_console as rc
from rpl_api import Api, ApiError, Log
from rpl_validate import Validator

from .fake_server import Config, Fake

ALL = {"O1", "O2", "O5", "O6", "O8", "O11"}


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


class FakeApi:
    """Answers the session's reads; ``latest`` is the map's latest version."""

    def __init__(self) -> None:
        self.latest = 1
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.fail: set[str] = set()

    def call(self, method: str, path: str, route: str, schema: str | None = None, *,
             params: dict[str, Any] | None = None, **kw: Any) -> tuple[Any, float]:
        assert not kw  # no body, no parts: a GET
        self.calls.append((method, path, params))
        if route in self.fail:
            raise ApiError(404, "no_pose", "none", False)
        if route == "GET map":
            return {"latest_version": self.latest,
                    "bounds_m": {"min": [0, 0, 0], "max": [10, 4, 2.5]}}, 0.0
        if route == "GET frames":
            return {"frames": [{"name": "a.jpg"}, {"name": "b.jpg"}]}, 0.0
        return {}, 0.0

    def routes(self) -> list[str]:
        return [p.rsplit("/", 1)[-1] for _, p, _ in self.calls]


def session(caps: set[str] = ALL) -> tuple[rc.ConsoleSession, FakeApi, Clock]:
    api, clock = FakeApi(), Clock()
    return rc.ConsoleSession(api, "house", caps, clock=clock), api, clock  # type: ignore[arg-type]


def test_overview_voxel_follows_the_console() -> None:
    assert rc.overview_voxel({"min": [0, 0, 0], "max": [10, 4, 2.5]}) == 0.04
    assert rc.overview_voxel({"min": [0, 0, 0], "max": [1, 1, 1]}) == 0.01
    assert rc.overview_voxel({"min": [0, 0, 0], "max": [100, 1, 1]}) == 0.10
    assert rc.vec([1, -2.5, 0]) == "1.0000,-2.5000,0.0000"


def test_the_reference_session_at_its_periods() -> None:
    s, api, clock = session()
    wake = s.step()
    # every 2 s: health, the map list, the summary, the job list (limit 50), the last pose;
    # then the new version's heavy reads one after another, the points and one frame image
    assert api.routes() == ["health", "maps", "house", "jobs", "pose", "versions", "frames",
                            "objects", "grid", "birdseye", "birdseye.png", "points", "image"]
    assert all(m == "GET" for m, _, _ in api.calls)
    assert all("wait_s" not in (q or {}) for _, _, q in api.calls)
    versioned = [q for _, p, q in api.calls if p.rsplit("/", 1)[-1] in (
        "frames", "objects", "grid", "birdseye", "birdseye.png", "points", "image")]
    assert all(q["version"] == 1 for q in versioned)
    jobs = next(q for _, p, q in api.calls if p == "/api/jobs")
    assert jobs == {"limit": 50}
    points = next(q for _, p, q in api.calls if p.endswith("/points"))
    assert points["max_points"] == 200_000 and points["voxel_m"] == 0.04
    assert points["min"] == "0.0000,0.0000,0.0000" and points["max"].startswith("10.0000")
    assert next(q for _, p, q in api.calls if p.endswith("/image"))["frame"] == "a.jpg"
    assert wake == 102.0
    # 2 s later: the light reads only, the version is unchanged
    api.calls.clear()
    clock.t = wake
    assert s.step() == 104.0
    assert api.routes() == ["health", "maps", "house", "jobs", "pose"]
    # a new version 1 s after the heavy reads: they wait for their 5 s spacing, points 30 s
    api.calls.clear()
    api.latest = 2
    clock.t = 104.0
    assert s.step() == 105.0  # the heavy reads' spacing ends before the next light poll
    assert api.routes() == ["health", "maps", "house", "jobs", "pose"]
    api.calls.clear()
    clock.t = 105.0
    s.step()
    assert api.routes() == ["versions", "frames", "objects", "grid", "birdseye", "birdseye.png"]
    assert all(q is None or q.get("version", 2) == 2 for _, _, q in api.calls)
    # 10 s after the first: the next frame image, of the version shown, in turn
    api.calls.clear()
    clock.t = 110.0
    s.step()
    assert api.routes() == ["health", "maps", "house", "jobs", "pose", "image"]
    assert api.calls[-1][2] == {"version": 2, "frame": "b.jpg"}
    # 30 s after the first points read: the points of the new version
    api.calls.clear()
    clock.t = 130.0
    s.step()
    assert "points" in api.routes() and api.calls[-2][2]["version"] == 2


def test_missing_groups_are_not_read_and_errors_are_counted() -> None:
    s, api, _ = session(caps={"O5"})
    api.fail = {"GET frames", "GET pose"}
    s.step()
    assert api.routes() == ["health", "maps", "house", "jobs", "pose", "frames"]
    assert s.errors == {"no_pose": 2}
    assert s.keyframes == [] and s.image_turn == 0
    s.image(1)  # no keyframe known: nothing to ask
    assert api.routes()[-1] == "frames"


def test_two_sessions_on_their_own_threads(tmp_path: Any) -> None:
    import numpy as np

    with Fake(Config(truth={"a.jpg": np.eye(4)})) as fake:
        api = Api(fake.url, Validator(), Log())
        with rc.Consoles(api, "nomap", {"O5", "O11"}) as c:
            deadline = time.monotonic() + 5
            while any(not s.requests for s in c.sessions) and time.monotonic() < deadline:
                time.sleep(0.01)
        assert len(c.sessions) == 2 and all(s._thread is None for s in c.sessions)
        assert all(s.errors.get("map_not_found") for s in c.sessions)
        assert all(s.latest is None for s in c.sessions)
    assert {p for m, p in fake.requests} >= {"/api/health", "/api/maps", "/api/jobs"}
    assert {m for m, _ in fake.requests} == {"GET"}


def test_stop_without_start_is_harmless() -> None:
    s, _, _ = session()
    s.stop()
    assert s._thread is None


@pytest.mark.parametrize("caps", [{"O11"}, {"O6"}])
def test_points_and_images_need_their_groups(caps: set[str]) -> None:
    s, api, _ = session(caps)
    s.step()
    assert ("points" in api.routes()) == ("O6" in caps)
    assert ("image" in api.routes()) == ("O11" in caps)


def test_session_parameters_are_measurement_parameters() -> None:
    """evaluation.md: the sessions are a parameter of the measurement, like the gate
    parameters: the reference session of ui.md section 9 by default, overridable."""
    assert rc.parameters() == rc.PARAMETERS
    assert rc.PARAMETERS == {"sessions": 2, "light_period_s": 2.0, "heavy_spacing_s": 5.0,
                             "points_spacing_s": 30.0, "image_period_s": 10.0,
                             "job_limit": 50, "max_points": 200_000}
    assert rc.parameters({"job_limit": 10})["job_limit"] == 10
    for bad in ({"x": 1}, {"sessions": 0}, {"sessions": True}, {"job_limit": "5"}):
        with pytest.raises(ValueError):
            rc.parameters(bad)
    api, clock = FakeApi(), Clock()
    s = rc.ConsoleSession(api, "house", ALL, clock=clock,  # type: ignore[arg-type]
                          params={"light_period_s": 1.0, "job_limit": 7, "max_points": 5})
    s.step()
    assert next(q for _, p, q in api.calls if p == "/api/jobs") == {"limit": 7}
    assert next(q for _, p, q in api.calls if p.endswith("/points"))["max_points"] == 5
    assert s.next_light == 101.0
    with Fake(Config(truth={})) as fake:
        c = rc.Consoles(Api(fake.url, Validator(), Log()), "nomap", set(), {"sessions": 3})
        assert len(c.sessions) == 3
