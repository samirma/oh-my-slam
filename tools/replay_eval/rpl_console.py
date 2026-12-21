"""A console session (specs/evaluation.md "Console sessions"): the reference session of
specs/ui.md §9, the most one operator console page may ask, replayed request by request at its
stated periods with no browser, following the latest version of one map.

* every 2 s: health, the map list, the map summary, the job list with ``limit=50`` and the last
  pose;
* at each new version, at most every 5 s, one after another: versions, frames, objects, the
  default grid, the bird's-eye metadata and its PNG;
* at each new version, at most every 30 s: points over the summary's bounds, ``max_points``
  200 000, at the console's overview voxel;
* every 10 s: one frame image (the keyframes of the version shown, in turn).

Every request is a ``GET`` and none sends ``wait_s``. A part whose capability group the service
does not list is not read, as the console disables it (ui.md §2). An error answer is counted and
the session goes on, as a page does; the sessions run beside the measured client to load the
service (``operator.console_load``)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from rpl_api import Api, ApiError

LIGHT_PERIOD_S = 2.0
HEAVY_SPACING_S = 5.0
POINTS_SPACING_S = 30.0
IMAGE_PERIOD_S = 10.0
JOB_LIMIT = 50
MAX_POINTS = 200_000
SESSIONS = 2  # operator.console_load: the sessions that run at once
# the console sessions as a parameter of the measurement (evaluation.md "Console sessions"),
# like the gate parameters: recorded with each result, never targets
PARAMETERS: dict[str, float] = {
    "sessions": SESSIONS, "light_period_s": LIGHT_PERIOD_S, "heavy_spacing_s": HEAVY_SPACING_S,
    "points_spacing_s": POINTS_SPACING_S, "image_period_s": IMAGE_PERIOD_S,
    "job_limit": JOB_LIMIT, "max_points": MAX_POINTS}


def parameters(override: dict[str, Any] | None = None) -> dict[str, float]:
    """PARAMETERS with ``override``'s known keys (numbers) put over them; an unknown key or a
    value that is not a positive number is a ValueError."""
    out = dict(PARAMETERS)
    for k, v in (override or {}).items():
        if k not in PARAMETERS:
            raise ValueError(f"console session parameter '{k}' is not one of "
                             f"{', '.join(PARAMETERS)}")
        if isinstance(v, bool) or not isinstance(v, int | float) or v <= 0:
            raise ValueError(f"console session parameter '{k}' must be a positive number")
        out[k] = v
    return out


def overview_voxel(bounds: dict[str, Any]) -> float:
    """The 3-D overview's ``voxel_m`` (ui.md §5): the bounds' longest side over 250, rounded to
    the centimetre, within 0.01-0.10 m (as the console's ``geom.overviewVoxel``)."""
    side = max(float(b) - float(a) for a, b in zip(bounds["min"], bounds["max"], strict=True))
    return min(0.10, max(0.01, round(side / 250, 2)))


def vec(v: Any) -> str:
    return ",".join(f"{float(x):.4f}" for x in v)


class ConsoleSession:
    """One console page on map ``name``, following its latest version. ``step`` sends what is
    due at a clock instant; ``start``/``stop`` run it on its own thread and client."""

    def __init__(self, api: Api, name: str, caps: set[str],
                 clock: Callable[[], float] = time.monotonic,
                 params: dict[str, float] | None = None) -> None:
        self.api, self.name, self.caps, self.clock = api, name, caps, clock
        self.p = parameters(params)
        self.path = f"/api/maps/{name}"
        self.next_light = self.next_heavy = self.next_points = self.next_image = 0.0
        self.latest: int | None = None  # the latest version the map summary gave
        self.bounds: dict[str, Any] = {}  # its bounds_m
        self.heavy_version: int | None = None  # the version the heavy reads were sent for
        self.points_version: int | None = None
        self.keyframes: list[str] = []  # of the version shown, for the frame image
        self.image_turn = 0
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.errors: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- one request --------------------------------------------------------------------------
    def get(self, path: str, route: str, schema: str | None,
            params: dict[str, Any] | None = None) -> Any:
        """One ``GET``; None after an error answer, which is counted by code."""
        self.requests.append(("GET", path, params))
        try:
            body, _ = self.api.call("GET", path, route, schema, params=params)
        except ApiError as e:
            self.errors[e.code] = self.errors.get(e.code, 0) + 1
            return None
        return body

    # ---- the reference session ----------------------------------------------------------------
    def light(self) -> None:
        self.get("/api/health", "GET health", "Health")
        self.get("/api/maps", "GET maps", "Maps")
        summary = self.get(self.path, "GET map", "MapSummary")
        self.get("/api/jobs", "GET jobs", "Jobs", {"limit": int(self.p["job_limit"])})
        if "O5" in self.caps:
            self.get(self.path + "/pose", "GET pose", "Pose")
        if summary is not None:
            self.latest = int(summary["latest_version"])
            self.bounds = summary["bounds_m"]

    def heavy(self, v: int) -> None:
        """The open part's reads of version ``v``, one after another."""
        q = {"version": v}
        if "O2" in self.caps:
            self.get(self.path + "/versions", "GET versions", "Versions")
        frames = self.get(self.path + "/frames", "GET frames", "Frames", q)
        if frames is not None:
            self.keyframes = [str(f["name"]) for f in frames["frames"]]
        if "O8" in self.caps:
            self.get(self.path + "/objects", "GET objects", "Objects", q)
        if "O6" in self.caps:
            self.get(self.path + "/grid", "GET grid", "Grid", q)
        if "O1" in self.caps:
            self.get(self.path + "/birdseye", "GET birdseye", "Birdseye", q)
            self.get(self.path + "/birdseye.png", "GET birdseye.png", None, q)

    def points(self, v: int) -> None:
        b = self.bounds
        self.get(self.path + "/points", "GET points", "Points", {
            "version": v, "min": vec(b["min"]), "max": vec(b["max"]),
            "voxel_m": overview_voxel(b), "max_points": int(self.p["max_points"])})

    def image(self, v: int) -> None:
        if not self.keyframes:
            return
        frame = self.keyframes[self.image_turn % len(self.keyframes)]
        self.image_turn += 1
        self.get(self.path + "/frames/image", "GET frame image", None,
                 {"version": v, "frame": frame})

    def step(self) -> float:
        """Send what is due now; the clock instant of the next due request."""
        now = self.clock()
        if now >= self.next_light:
            self.light()
            self.next_light = now + self.p["light_period_s"]
        v = self.latest
        if v is not None and v != self.heavy_version and now >= self.next_heavy:
            self.heavy(v)
            self.heavy_version, self.next_heavy = v, now + self.p["heavy_spacing_s"]
        if v is not None and "O6" in self.caps and v != self.points_version \
                and now >= self.next_points:
            self.points(v)
            self.points_version, self.next_points = v, now + self.p["points_spacing_s"]
        if self.heavy_version is not None and "O11" in self.caps and now >= self.next_image:
            self.image(self.heavy_version)
            self.next_image = now + self.p["image_period_s"]
        due = [self.next_light, self.next_image]
        if v is not None and v != self.heavy_version:
            due.append(self.next_heavy)
        if v is not None and "O6" in self.caps and v != self.points_version:
            due.append(self.next_points)
        return min(due)

    # ---- its own thread -----------------------------------------------------------------------
    def run(self) -> None:
        while not self._stop.is_set():
            wake = self.step()
            self._stop.wait(max(0.0, wake - self.clock()))

    def start(self) -> ConsoleSession:
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, name=f"console-{self.name}",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None


class Consoles:
    """The console sessions of ``params`` (``sessions`` of them, by default 2) on one map, each
    with its own client (a context manager)."""

    def __init__(self, api: Api, name: str, caps: set[str],
                 params: dict[str, float] | None = None) -> None:
        p = parameters(params)
        self.sessions = [ConsoleSession(api.clone(), name, caps, params=p)
                         for _ in range(int(p["sessions"]))]

    def __enter__(self) -> Consoles:
        for s in self.sessions:
            s.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        for s in self.sessions:
            s.stop()
            s.api.session.close()
