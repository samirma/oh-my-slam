"""The operator console in a browser (specs/ui.md §11 "In a browser"), against the service with
its offline mapper double: every view draws with no script error and no refused load; a map with
neither an input image nor a last camera shows no camera in the plan, in 3-D or in a list; two
images located without the option show their cameras in both views and leave the map's ``updated_at``
as it was; with the option their job is in the jobs view and after the commit both poses drawn are
the job's, with a last camera at the place of their camera's newest one; a rejected image shows its
reason and no camera; after another client's update of twelve images of two cameras two frustums are
drawn in both views, each at its camera's newest placed image and selectable, a second update
replaces both, and their switch takes them from both, also after a reload; whatever the pan, zoom and orbit a frustum stays on the map points of its camera, and one
behind a wall is seen through it, fainter; a frame name that holds markup is shown as
text; a link restores its selection; on the ``image`` base layer an object's overlay lies on the
footprint the bird's-eye image draws, within 2 px; an object label that holds markup is shown as
text; a viewing session's requests are all ``GET`` of the console's files and of the reads of ui.md
§9, within its reference session; every control is reached with the keyboard; a link to a map of
500 keyframes has its plan view drawn with objects within 3 s of the navigation's start (ui.md §10
"Time to first view"); and the operator's writes (ui.md §12): a map created from files, extended
and deleted, a queued job cancelled, the dialogs' focus.

Through Playwright (Edge, else Chrome, else its own Chromium); skipped when it or a browser is
missing. The server listens on an ephemeral port of the loopback (never a fixed one)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import re
import shutil
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.backend import Cloud
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import (
    CAMERA,
    FakeBackend,
    FakeInference,
    multipart,
    placed_at_priors,
    pose,
    textured,
)

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")

MARKUP = "<b>bold</b>&<i>x</i>"  # a frame name a client may send: shown as text, never markup
# the reads a console page may send (ui.md §9, api.md §2 and §10), and its own files
ALLOWED = re.compile(r"^/($|favicon\.ico$|ui/.*|api/(health|maps|jobs|jobs/[^/]+|maps/[^/]+(/("
                     r"objects|grid|points|birdseye|birdseye\.png))?))$")
POSES = [pose(0, 0, 0), pose(20, 0.3, 0.1), pose(40, 0.6, 0.3), pose(60, 0.8, 0.6)]
LABEL = "<b>cup</b><i>x</i>"  # an object label that holds markup: shown as text
SELECT_RGB = (0x5A, 0xD1, 0xFF)  # the plan view's selection colour (plan.mjs PALETTE.select)
IMAGE_RGB = (0x00, 0xFF, 0x00)  # the input image's colour, no other mark's (plan.mjs PALETTE.image)
LAST_RGB = (0x22, 0xD3, 0xEE)  # a last camera's (PALETTE.last)


def objects(backend: FakeBackend) -> None:
    """One object (id 3, labelled ``LABEL``) on a grey floor: its points carry its id, so the
    service lists it with a colour and the bird's-eye image draws its footprint."""
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(-2, 4, 4000), rng.uniform(-2, 4, 4000), np.zeros(4000)])
    box = np.column_stack([rng.uniform(-0.1, 2.1, 300), rng.uniform(0.3, 1.7, 300),
                           rng.uniform(0.2, 0.8, 300)])
    backend.cloud = Cloud(
        np.vstack([floor, box]).astype(np.float32),
        np.vstack([np.full((4000, 3), 90), np.full((300, 3), [200, 40, 40])]).astype(np.uint8),
        np.concatenate([np.zeros(4000), np.full(300, 3)]).astype(np.uint32))
    backend.objects = [{"id": 3, "label": LABEL, "center": [1.0, 1.0, 0.5],
                        "size": [2.4, 1.6, 0.8], "score": 0.8}]


def listed_objects(mp: pytest.MonkeyPatch, backend: FakeBackend) -> None:
    """Every commit lists ``backend.objects``: the images show none to detect."""
    from oh_my_slam.mapping.anchored_objects import ObjectMap

    def records(self: ObjectMap) -> dict[str, Any]:
        return {"surfaces": [], "objects": [
            {"id": o["id"], "label": o["label"], "detected_as": [], "score": o["score"],
             "centre_m": o["center"], "size_m": o["size"], "yaw_deg": 0.0, "sigma_centre_m": 0.02,
             "extent_seen": 1.0, "mean_rgb": [200, 40, 40], "detection_votes": [],
             "state": "confirmed", "moved_from_m": None, "supported_by": None, "inside_of": None, "seen_from": []}
            for o in backend.objects]}

    mp.setattr(ObjectMap, "records", records)


class Site:
    def __init__(self, http: TestClient, backend: FakeBackend, store: Store, url: str,
                 jobs: Jobs) -> None:
        self.http = http
        self.jobs = jobs
        self.backend = backend
        self.store = store
        self.url = url
        self.n = 0
        self.shots: dict[tuple[str, str], bytes] = {}  # (map, frame name) -> the image committed

    def commit(self, name: str, names: list[str], poses: list[Any] | None = None,
               cameras: list[str] | None = None, timeout: float = 30) -> dict[str, Any]:
        """One update of map ``name`` with frames named ``names`` (at ``poses``, else the four
        of ``POSES`` in turn) sent as metric priors, each by its one of ``cameras``, else all by
        one, waited for."""
        by = cameras or ["cam"] * len(names)
        frames: list[dict[str, Any]] = []
        files: dict[str, bytes] = {}
        for k, frame in enumerate(names):
            i = self.n
            self.n += 1
            T = POSES[i % 4] if poses is None else poses[k]
            files[f"img{i}"] = self.shots[name, frame] = self.backend.add(textured(i), T)
            frames.append({"name": frame, "image": f"img{i}", "camera_id": by[k],
                           "prior": {"trust": "metric", "T_map_cam": T.tolist()}})
        data, ctype = multipart({"cameras": dict.fromkeys(by, CAMERA), "frames": frames}, files)
        r = self.http.post(f"/api/maps/{name}/updates", content=data,
                           headers={"content-type": ctype})
        assert r.status_code == 202, r.text
        job_id = r.json()["job_id"]
        deadline = time.monotonic() + timeout
        while True:
            doc = dict(self.http.get(f"/api/jobs/{job_id}?wait_s=5").json())
            if doc["state"] not in ("queued", "registering", "fusing"):
                assert doc["state"] == "committed", doc
                return doc
            assert time.monotonic() < deadline, doc

    def updated_at(self, name: str) -> str:
        """The instant of the map's last commit."""
        return str(self.http.get(f"/api/maps/{name}").json()["updated_at"])

    def frames(self, name: str) -> list[dict[str, Any]]:
        """The map's keyframes as the store holds them."""
        with self.store.reading(name) as state:
            return list(state.record["frames"])

    def forget_jobs(self, name: str) -> None:
        """The map's jobs are no longer kept (24 h after their end, api.md §4)."""
        for job in [j for j in self.jobs._jobs.values() if j.map == name]:
            del self.jobs._jobs[job.id]


@contextlib.contextmanager
def serve(data: Path, backend: FakeBackend, build: Callable[[Site], None]
          ) -> Iterator[Site]:
    """The service on ``data`` with the mapper double ``backend``, ``build`` run through its
    API before it listens on an ephemeral port of the loopback (never a fixed one)."""
    import uvicorn

    store = Store(data)
    store.create()
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run, derived=derived)
    app = create_app(service)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))  # an ephemeral port
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    with pytest.MonkeyPatch.context() as mp, TestClient(app) as http:
        placed_at_priors(mp)  # these random textures share no feature
        listed_objects(mp, backend)
        s = Site(http, backend, store, f"http://127.0.0.1:{port}", jobs)
        build(s)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        yield s
        server.should_exit = True
        thread.join(timeout=10)
    jobs.stop(timeout=10)
    derived.stop()


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Site]:
    def build(s: Site) -> None:
        s.commit("house", ["f0", MARKUP, "f2"])
        s.commit("house", ["f3", "f4"])
        s.commit("lab", ["g0", "g1", "g2"])
        s.commit("shop", ["k0", "k1", "k2"])
        s.commit("attic", ["a0", "a1", "a2"])
        s.commit("yard", ["y0", "y1", "y2"])
        s.commit("den", ["den-a", "den-b", "den-c"])
        s.forget_jobs("den")
        s.commit("loft", ["loft-a", "loft-b", "loft-c"])

    backend = FakeBackend()
    objects(backend)
    with serve(Path(tmp_path_factory.mktemp("console")) / "data", backend, build) as s:
        yield s


HOUSE_KEYFRAMES = 500  # evaluation.md's house-sized map: the first view of ui.md §10 on it
HOUSE_OBJECTS = 24


@pytest.fixture(scope="module")
def big_house(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Site]:
    """A synthetic house-sized map: ``HOUSE_KEYFRAMES`` keyframes on a 12 m square, 0.5 m apart
    and turning, and ``HOUSE_OBJECTS`` objects spread over it. The first four are an update's;
    the state the page opens is committed with the others added as copies of their rows at
    places of their own (the engine takes minutes for 500 frames)."""
    side = 24
    poses = [pose((i * 37) % 360, (i % side) * 0.5, (i // side) * 0.5) for i in range(HOUSE_KEYFRAMES)]
    rng = np.random.default_rng(1)
    floor = np.column_stack([rng.uniform(-1, 12.5, 20000), rng.uniform(-1, 12.5, 20000),
                             np.zeros(20000)])
    parts, ids, found = [floor], [np.zeros(len(floor))], []
    for k in range(HOUSE_OBJECTS):
        c = np.array([0.5 + (k % 6) * 2.0, 0.5 + (k // 6) * 3.0, 0.4])
        parts.append(c + rng.uniform(-0.3, 0.3, (200, 3)))
        ids.append(np.full(200, k + 1))
        found.append({"id": k + 1, "label": f"thing{k}", "center": c.tolist(),
                      "size": [0.6, 0.6, 0.6], "score": 0.8})
    xyz = np.vstack(parts).astype(np.float32)
    backend = FakeBackend()
    backend.cloud = Cloud(xyz, np.full((len(xyz), 3), 120, np.uint8),
                          np.concatenate(ids).astype(np.uint32))
    backend.objects = found

    def build(s: Site) -> None:
        s.commit("big", [f"k{i:03d}" for i in range(4)], poses[:4])
        mapper = s.store.work / "house"
        with s.store.reading("big") as state:
            rec, objs = state.record, state.objects()
            shutil.copytree(state.mapper, mapper)
        rows = [{**rec["frames"][i % 4], "name": f"k{i:03d}", "T_map_cam": T.tolist()}
                for i, T in enumerate(poses)]
        s.store.commit("big", {**rec, "frames": rows}, mapper, objs)

    with serve(Path(tmp_path_factory.mktemp("big")) / "data", backend, build) as s:
        yield s


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with sync_api.sync_playwright() as p:
        for kw in ({"channel": "msedge"}, {"channel": "chrome"}, {}):
            try:
                b = p.chromium.launch(**kw)
            except Exception:  # that browser is not installed
                continue
            yield b
            b.close()
            return
        pytest.skip("no browser for Playwright")


class Page:
    """A page with what it did: script errors, refused loads and every request."""

    def __init__(self, browser: Any) -> None:
        self.ctx = browser.new_context(viewport={"width": 1400, "height": 900})
        self.page = self.ctx.new_page()
        self.errors: list[str] = []
        self.requests: list[tuple[str, str]] = []
        self.page.on("pageerror", lambda e: self.errors.append(f"pageerror: {e}"))
        self.page.on("console", self._console)
        self.page.on("request", lambda r: self.requests.append((r.method, r.url)))
        # each request's span on the browser's clock (ms since the epoch): url, start, end
        self.spans: list[tuple[str, float, float]] = []
        self.page.on("requestfinished", self._finished)
        self.page.on("requestfailed", lambda r: self.spans.append(
            (r.url, self._start(r), time.time() * 1000)))

    @staticmethod
    def _start(r: Any) -> float:
        t = r.timing
        return float(t["startTime"]) if t and t.get("startTime", -1) > 0 else time.time() * 1000

    def _finished(self, r: Any) -> None:
        start = self._start(r)
        end = float(r.timing.get("responseEnd", -1))
        self.spans.append((r.url, start, start + end if end >= 0 else time.time() * 1000))

    def _console(self, msg: Any) -> None:
        text = msg.text
        if msg.type == "error" and ("Refused" in text or "Content Security Policy" in text):
            self.errors.append(f"refused: {text}")

    def open(self, url: str) -> Any:
        self.page.goto(url)
        return self.page

    def close(self) -> None:
        self.ctx.close()


@pytest.fixture
def page(browser: Any) -> Iterator[Page]:
    p = Page(browser)
    yield p
    p.close()


def frag(**kw: Any) -> str:
    return "#" + "&".join(f"{k}={quote(str(v), safe='')}" for k, v in kw.items())


def until(pg: Any, expression: str, timeout: float = 10) -> None:
    """Wait until ``expression`` holds in the page. Playwright's ``wait_for_function`` evaluates
    a string inside the page, which the console's CSP refuses (no ``unsafe-eval``); an
    ``evaluate`` from outside is not subject to it."""
    deadline = time.monotonic() + timeout
    while not pg.evaluate(f"() => Boolean({expression})"):
        assert time.monotonic() < deadline, f"timed out waiting for {expression}"
        time.sleep(0.1)


def status(pg: Any) -> str:
    return str(pg.locator("#status").inner_text())


def until_at(pg: Any, updated_at: str, timeout: float = 20) -> None:
    """Wait until the page shows the map as of ``updated_at``: its status bar and its objects."""
    until(pg, f"omsConsole.summary && omsConsole.summary.updated_at === {json.dumps(updated_at)} "
              "&& omsConsole.reads.held('objects').at === omsConsole.summary.updated_at", timeout)


def test_every_view_draws_with_no_script_error_and_viewing_only_gets(site: Site, page: Page) -> None:
    pg = page.open(f"{site.url}/")
    assert urlsplit(pg.url).path == "/ui/"
    pg.select_option("#map-picker", "house")
    until(pg, "document.getElementById('status').innerText.includes('scale')")
    assert re.search(r"scale \S+ ± [\d.]+ %", status(pg))  # the scale and its sigma in sight
    for view in ("plan", "3d", "jobs", "service"):
        pg.click(f"#tabs button[data-view='{view}']")
        until(pg, f"location.hash.includes('view={view}')")
        pg.wait_for_timeout(500)
        assert pg.locator("#view").inner_text() or pg.locator("#view canvas").count()
    pg.wait_for_timeout(2500)  # one poll period more
    assert page.errors == []
    for method, url in page.requests:
        u = urlsplit(url)
        if u.scheme in ("blob", "data"):
            continue  # an image the page made from an answer it already has
        assert method == "GET", url
        assert u.netloc == urlsplit(site.url).netloc, url  # nothing of another origin
        assert ALLOWED.match(u.path), url
        assert "wait_s" not in u.query, url


def test_a_frame_name_with_markup_is_shown_as_text(site: Site, page: Page) -> None:
    """In a job's inputs, and as the input image's name in its panel and in the notice."""
    job = next(j["job_id"] for j in site.http.get("/api/jobs").json()["jobs"] if j["map"] == "house"
               and any(i["name"] == MARKUP for i in
                       site.http.get(f"/api/jobs/{j['job_id']}").json()["inputs"]))
    pg = page.open(f"{site.url}/ui/" + frag(map="house", view="jobs", job=job))
    side = pg.locator("#side")
    side.get_by_role("cell", name=MARKUP, exact=True).wait_for()
    assert side.locator("b, i").count() == 0  # never inserted as markup
    locate_image(pg, site.shots["house", MARKUP], name=MARKUP)
    panel = pg.locator("#side .image-panel")
    panel.get_by_text(f"Input image: {MARKUP}").wait_for()
    pg.locator("#notice").get_by_text(f"{MARKUP} was located in the map").wait_for()
    assert pg.locator("#side b, #side i, #notice b, #notice i").count() == 0
    assert page.errors == []


def test_a_link_restores_its_selection(site: Site, page: Page) -> None:
    """Also one made when maps had versions: its ``version`` is ignored."""
    for old in ({}, {"version": 1}):
        page.page.goto("about:blank")
        pg = page.open(f"{site.url}/ui/" + frag(map="house", **old, view="3d", select="object:3"))
        pg.locator("#side").get_by_text("Object #3").wait_for()
        assert pg.locator("#map-picker").input_value() == "house"
        assert pg.locator("canvas[data-key='3d-canvas']").count() == 1
        until(pg, "!location.hash.includes('version')")
    assert page.errors == []


# a control's name, the same for the list of controls and for the focused element; the console
# re-renders its panels at each poll, so a name never relies on the element's identity
CONTROL_NAME = ("(a) => a.id || a.dataset.key || a.dataset.view || "
                "(a.tagName.toLowerCase() + ':' + (a.getAttribute('aria-label') "
                "|| a.textContent.trim()))")
# every control a pointer can use in the page as drawn: enabled and shown (a canvas with tabindex 0
# is one; the content of a closed <details> is not shown). A control taken out of the tab order
# (a negative tabindex) is still one: it is listed, so the Tab walk below finds it missing.
CONTROLS = ("() => [...document.querySelectorAll('a[href], button, input, select, textarea, "
            "summary, [tabindex]')].filter((e) => !e.matches(':disabled') "
            "&& (e.matches('a[href], button, input, select, textarea, summary') || e.tabIndex >= 0) "
            "&& !e.closest('[inert]') && e.checkVisibility({ visibilityProperty: true }))"
            f".map({CONTROL_NAME})")
# the name of the focused control, '' when none is
FOCUSED = (f"(() => {{ const a = document.activeElement; return a && a !== document.body ? "
           f"({CONTROL_NAME})(a) : ''; }})()")


def tab_to(pg: Any, name: str | Callable[[str], bool], limit: int = 400) -> None:
    """Move the focus with the Tab key alone, from the top of the page, until the control
    ``name`` (or the first whose name matches it) has it."""
    match = name if callable(name) else (lambda n: n == name)
    pg.evaluate("() => document.activeElement && document.activeElement.blur()")
    for _ in range(limit):
        pg.keyboard.press("Tab")
        if match(pg.evaluate(FOCUSED)):
            return
    raise AssertionError(f"{name} is never reached with the Tab key")
# the controls each view must hold, so that an empty list of controls cannot pass
HEADER = ("map-filter", "map-picker", "new-map", "add-images", "locate-image", "delete-map",
          "plan", "3d", "jobs", "service")
IN_VIEW = {
    "plan": ("plan-canvas", "plan-base", "plan-measure", "plan-fit", "plan-last", "plan-last-open",
             "plan-ov-image", "plan-ov-sigma", "grid-cell_m", "grid-blind_disc", "grid-apply",
             "grid-default", "list-objects", "item-object-3", "raw-list-objects", "raw-detail"),
    "3d": ("3d-canvas", "3d-colour", "3d-clip", "3d-fit", "3d-show-image", "3d-last", "3d-last-open",
           "list-objects", "item-object-3", "raw-list-objects", "raw-detail"),
    "jobs": ("jobs-mine", "input-filter", "raw-jobs", "raw-job"),
    "service": ("raw-health",),
}


def test_every_control_is_reached_with_the_keyboard(site: Site, page: Page) -> None:
    """ui.md §11: every control of every view, the side lists' and the selection panel's
    included, takes the focus from the Tab key alone."""
    job = next(j["job_id"] for j in site.http.get("/api/jobs").json()["jobs"]
               if j["map"] == "house")
    for view, expected in IN_VIEW.items():
        # an object selected (its panel beside the plan and 3-D views) and a job (its panel
        # beside the jobs view)
        pg = page.open(f"{site.url}/ui/" + frag(map="house", view=view,
                                                select="object:3", job=job))
        pg.reload()  # a new fragment on the same document is a hash change, not a load
        until(pg, "document.getElementById('map-picker').value === 'house' "
                  "&& document.getElementById('view').childElementCount > 0")
        if view == "plan":
            pg.locator("#side").get_by_text("Object #3").wait_for()
        pg.wait_for_timeout(2000)  # the view's reads answered and drawn
        controls = set(pg.evaluate(CONTROLS))
        for control in HEADER + expected:
            assert control in controls, (view, control, sorted(controls))
        seen: set[str] = set()
        pg.evaluate("() => document.activeElement && document.activeElement.blur()")
        for _ in range(2 * len(controls) + 20):  # the whole tab order, twice
            pg.keyboard.press("Tab")
            seen.add(pg.evaluate(FOCUSED))
            if controls <= seen:
                break
        assert controls <= seen, (view, sorted(controls - seen))
        assert page.errors == []
    # a view tab is used with the keyboard
    pg.focus("#tabs button[data-view='jobs']")
    pg.keyboard.press("Enter")
    until(pg, "location.hash.includes('view=jobs')")


def test_an_object_label_with_markup_is_shown_as_text(site: Site, page: Page) -> None:
    pg = page.open(f"{site.url}/ui/" + frag(map="shop", view="plan",
                                            select="object:3"))
    side = pg.locator("#side")
    side.get_by_text(LABEL).first.wait_for()
    assert side.locator("b, i").count() == 0  # never inserted as markup
    assert page.errors == []


def _near(img: Any, rgb: tuple[int, int, int], tol: float) -> Any:
    return np.linalg.norm(img[..., :3].astype(np.float64) - np.array(rgb), axis=-1) < tol


def _sides(mask: Any) -> tuple[float, float, float, float]:
    """The centre lines (top, bottom, left, right; screen px) of the rectangle outlined in
    ``mask``: the first and last runs of rows (columns) of which at least 40 % is set. A tag,
    a label or a dash gap never reaches that share."""
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    rows = [r for r in range(y0, y1 + 1) if mask[r, x0:x1 + 1].sum() >= 0.4 * (x1 - x0 + 1)]
    cols = [c for c in range(x0, x1 + 1) if mask[y0:y1 + 1, c].sum() >= 0.4 * (y1 - y0 + 1)]

    def ends(idx: list[int]) -> tuple[float, float]:
        groups: list[list[int]] = [[idx[0]]]
        for i in idx[1:]:
            if i == groups[-1][-1] + 1:
                groups[-1].append(i)
            else:
                groups.append([i])
        assert len(groups) >= 2, idx  # two parallel sides
        return float(np.mean(groups[0])), float(np.mean(groups[-1]))

    top, bottom = ends(rows)
    left, right = ends(cols)
    return top, bottom, left, right


def test_on_the_image_base_layer_an_object_overlay_lies_on_its_bird_s_eye_footprint(
        site: Site, page: Page) -> None:
    """The plan view at the image's own size (one image pixel a screen pixel): there the image's
    outline (2 px, Pillow) and the overlay (the selection colour) share their sides within 2 px."""
    from PIL import Image

    colour = tuple(site.http.get("/api/maps/shop/objects").json()["objects"][0]["color"])
    pg = page.open(f"{site.url}/ui/" + frag(  # no last camera: its colour is near the selection's
        map="shop", view="plan", select="object:3", last_camera="off"))
    until(pg, "document.getElementById('status').innerText.includes('scale')")
    canvas = pg.locator("canvas[data-key='plan-canvas']")
    assert pg.locator("select[data-key='plan-base']").input_value() == "image"
    for box in pg.locator("input[data-key^='plan-ov-']").all():
        if box.is_checked() and box.is_enabled():
            box.click()  # every overlay off: the image alone

    def shot() -> Any:
        return np.asarray(Image.open(io.BytesIO(canvas.screenshot())).convert("RGB"))

    metres_per_px = site.http.get("/api/maps/shop/birdseye").json()["pixel_to_map"][0][0]
    pg.evaluate("(s) => { const p = omsConsole.plan; p.view = { ...p.view, scale: s }; p.draw(); }",
                1 / metres_per_px)
    deadline = time.monotonic() + 15
    while _near(base := shot(), colour, 1).sum() < 200:  # the image drawn
        assert time.monotonic() < deadline, "the bird's-eye image is not drawn"
        pg.wait_for_timeout(200)
    assert _near(base, SELECT_RGB, 60).sum() == 0
    pg.locator("input[data-key='plan-ov-objects']").click()
    deadline = time.monotonic() + 5
    while _near(over := shot(), SELECT_RGB, 60).sum() < 200:  # the selected object's outline
        assert time.monotonic() < deadline, "the object overlay is not drawn"
        pg.wait_for_timeout(200)
    drawn = _near(base, colour, 1)
    ys, xs = np.nonzero(drawn)
    window = np.zeros_like(drawn)  # about the image's footprint: the overlay's label kept out
    window[max(ys.min() - 6, 0):ys.max() + 7, max(xs.min() - 6, 0):xs.max() + 7] = True
    image = _sides(drawn)
    overlay = _sides(_near(over, SELECT_RGB, 60) & window)
    assert image[1] - image[0] > 50 and image[3] - image[2] > 50  # a footprint, not a speck
    assert np.max(np.abs(np.subtract(image, overlay))) <= 2, (image, overlay)
    assert page.errors == []


# -- locating an image (ui.md §13) ---------------------------------------------------------------


def locate_image(pg: Any, image: bytes | dict[str, bytes], name: str | None = None,
                 prior: dict[str, Any] | None = None, add: bool = False) -> None:
    """Locate ``image`` (query.jpg, else each by its file name) in the map chosen, through the
    dialog, with ``prior`` by file name; the page has answered on return."""
    images = image if isinstance(image, dict) else {"query.jpg": image}
    until(pg, "window.omsConsole && omsConsole.health "
              "&& !document.getElementById('locate-image').disabled")
    pg.click("#locate-image")
    option = pg.locator("[data-key='form-adding']")
    assert not option.is_checked()  # off by default
    pg.set_input_files("[data-key='form-images']", [
        {"name": n, "mimeType": "image/jpeg", "buffer": b} for n, b in images.items()])
    pg.locator(f"[data-key='form-name-{len(images) - 1}']").wait_for()
    if name is not None:
        pg.fill("[data-key='form-name-0']", name)
    if prior is not None:
        pg.set_input_files("[data-key='form-priors']", {
            "name": "priors.json", "mimeType": "application/json",
            "buffer": json.dumps(prior).encode()})
        pg.locator("[data-key='form-priors-remove']").wait_for()
    if add:
        option.check()
    until(pg, "!document.querySelector('[data-key=\"form-send\"]').disabled")
    pg.click("[data-key='form-send']")
    until(pg, "document.querySelector('dialog') === null")


def marks(pg: Any, key: str, rgb: tuple[int, int, int] = IMAGE_RGB) -> Any:
    """Where the canvas ``key`` shows a camera's colour, the input image's or ``rgb`` (its page
    pixels, labels included)."""
    from PIL import Image

    png = pg.locator(f"canvas[data-key='{key}']").screenshot()
    return _near(np.asarray(Image.open(io.BytesIO(png)).convert("RGB")), rgb, 40)


def frustum(T: Any) -> list[tuple[Any, Any]]:
    """The edges of the frustum of ``CAMERA`` at pose ``T`` in the map, 0.25 m deep (README, ui.md
    §15): computed here, so that what the console draws is checked against the pose alone."""
    T = np.array(T, float)
    w, h = CAMERA["width"], CAMERA["height"]
    rays = [[(u - CAMERA["cx"]) / CAMERA["fx"], (v - CAMERA["cy"]) / CAMERA["fy"], 1.0]
            for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
    corners = [T[:3, :3] @ (0.25 * np.array(r)) + T[:3, 3] for r in rays]
    return [(T[:3, 3], c) for c in corners] + [(corners[k], corners[(k + 1) % 4]) for k in range(4)]


def on_screen(pg: Any, view: str, T: Any) -> Any:
    """Points along the edges of the frustum at ``T``, 41 on each, as pixels of the canvas of
    ``view``: map points through that view's own map to screen."""
    points = np.array([a + t * (b - a) for a, b in frustum(T) for t in np.linspace(0, 1, 41)])
    if view == "plan":
        o, x, y = (np.array(pg.evaluate("([x, y]) => omsConsole.plan.S(x, y)", p))
                   for p in ([0, 0], [1, 0], [0, 1]))
        return o + points[:, :1] * (x - o) + points[:, 1:2] * (y - o)
    vp = np.array(pg.evaluate("() => Array.from(omsConsole.view3d.vp)")).reshape(4, 4).T
    box = pg.locator("canvas[data-key='3d-canvas']").bounding_box()
    clip = np.column_stack([points, np.ones(len(points))]) @ vp.T
    assert (clip[:, 3] > 0).all()
    ndc = clip[:, :2] / clip[:, 3:]
    return np.column_stack([(ndc[:, 0] + 1) / 2 * box["width"], (1 - ndc[:, 1]) / 2 * box["height"]])


def frustums_seen(pg: Any, view: str, poses: list[Any], rgb: tuple[int, int, int] = LAST_RGB,
                  alone: bool = True, timeout: float = 15) -> None:
    """In ``view`` the frustums of the cameras at ``poses`` are drawn along the map points of
    their edges, and with ``alone`` nothing else is in their colour ``rgb``."""
    deadline = time.monotonic() + timeout
    while True:
        seen = marks(pg, f"{view}-canvas", rgb)
        near = np.zeros_like(seen)
        shares = []
        for T in poses:
            at = np.round(on_screen(pg, view, T)).astype(int)
            hits = []
            for x, y in at:
                assert 3 <= x < seen.shape[1] - 3 and 3 <= y < seen.shape[0] - 3, "out of the view"
                hits.append(seen[y - 2:y + 3, x - 2:x + 3].any())
                near[y - 3:y + 4, x - 3:x + 4] = True
            shares.append(float(np.mean(hits)))
        stray = int((seen & ~near).sum()) if alone else 0
        if min(shares) >= 0.8 and stray == 0:
            return
        assert time.monotonic() < deadline, (view, shares, stray)
        pg.wait_for_timeout(200)


def camera_drawn(pg: Any, view: str, last: bool = False, index: int = 0) -> None:
    """The camera of the input image ``index``, or that last camera, is drawn in ``view``: its
    frustum's edges are where its pose puts them."""
    items, rgb = ("lastCameras", LAST_RGB) if last else ("located.items", IMAGE_RGB)
    pg.click(f"#tabs button[data-view='{view}']")
    pg.locator(f"canvas[data-key='{view}-canvas']").wait_for()
    until(pg, "omsConsole.plan.view" if view == "plan" else "omsConsole.view3d && omsConsole.view3d.vp")
    T = pg.evaluate(f"() => omsConsole.{items}[{index}].pose.T")
    frustums_seen(pg, view, [T], rgb, alone=False)


def no_camera_drawn(site: Site, pg: Any, name: str) -> None:
    """No camera in the plan, in 3-D or in a list, once each view has drawn map ``name``."""
    frames = [f["name"] for f in site.frames(name)]
    assert frames
    for view, ready in (("plan", "omsConsole.plan"), ("3d", "omsConsole.view3d")):
        pg.click(f"#tabs button[data-view='{view}']")
        until(pg, f"{ready} && {ready}.d && {ready}.d.objects && {ready}.d.objects.state === 'ok'",
              timeout=20)
        pg.locator("#side [data-key='item-object-3']").wait_for()
        pg.wait_for_timeout(500)  # drawn
        for rgb in (IMAGE_RGB, LAST_RGB):
            assert marks(pg, f"{view}-canvas", rgb).sum() == 0, (view, rgb)
        legend = pg.locator("#view .legend").inner_text()
        assert "input image" not in legend and "last camera" not in legend
        assert "No update was committed in the last 24 hours" in pg.locator(".last-switch").inner_text()
        side = pg.locator("#side").inner_text()
        assert not [f for f in frames if f in side]


def poses_shown(pg: Any) -> dict[str, dict[str, Any]]:
    """The input images' poses as drawn, by name, in the order sent."""
    return dict(pg.evaluate("() => omsConsole.located.items.map((i) => [i.name, i.pose])"))


def last_poses(pg: Any) -> dict[str, Any]:
    """The last cameras' poses as drawn, by the name of the image each is drawn at."""
    return dict(pg.evaluate("() => omsConsole.lastCameras.map((c) => [c.name, c.pose.T])"))


def writes_of(page: Page) -> list[tuple[str, str]]:
    return [(m, urlsplit(u).path) for m, u in page.requests if m != "GET"]


def test_a_map_with_neither_camera_shows_none(site: Site, page: Page) -> None:
    pg = page.open(f"{site.url}/ui/" + frag(map="den", view="plan"))
    until_at(pg, site.updated_at("den"))
    no_camera_drawn(site, pg, "den")
    assert pg.locator(".image-panel").count() == 0
    assert writes_of(page) == [] and page.errors == []


def test_an_image_located_shows_its_camera_and_leaves_the_map_as_it_was(
        site: Site, page: Page) -> None:
    jobs = len(site.http.get("/api/jobs?map=den").json()["jobs"])
    before = site.updated_at("den")
    pg = page.open(f"{site.url}/ui/" + frag(map="den", view="plan"))
    locate_image(pg, site.shots["den", "den-b"])
    panel = pg.locator("#side .image-panel")
    panel.get_by_text("query.jpg was located in the map.").wait_for()
    text = panel.inner_text()
    assert "Camera pose, located in the map of " in text
    for row in ("position x, y, z", "heading", "pitch", "roll"):  # each value with its sigma
        assert re.search(rf"{row}\s+[^\n]*±", text), (row, text)
    shot = poses_shown(pg)["query.jpg"]
    truth = site.backend.truth[hashlib.sha256(site.shots["den", "den-b"]).hexdigest()]
    assert shot["from"] == "locate"
    assert np.allclose(np.array(shot["T"])[:3, 3], truth[:3, 3], atol=0.05)
    camera_drawn(pg, "plan")
    camera_drawn(pg, "3d")
    assert "query" not in urlsplit(pg.url).fragment  # not part of the link (ui.md §13)
    assert writes_of(page) == [("POST", "/api/maps/den/locate")]
    assert site.updated_at("den") == before
    assert len(site.http.get("/api/jobs?map=den").json()["jobs"]) == jobs
    # cleared, with the keyboard: no camera again
    tab_to(pg, "image-clear")
    pg.keyboard.press("Enter")
    panel.wait_for(state="detached")
    no_camera_drawn(site, pg, "den")
    assert page.errors == []


def test_several_images_located_each_show_their_camera_or_their_reason(
        site: Site, page: Page) -> None:
    before = site.updated_at("den")
    pg = page.open(f"{site.url}/ui/" + frag(map="den", view="plan"))
    locate_image(pg, {"q2.jpg": textured(7001), "q10.jpg": site.shots["den", "den-c"],
                      "q1.jpg": site.shots["den", "den-a"]})
    panel = pg.locator("#side .image-panel")
    panel.get_by_text("2 of 3 images were located in the map.").wait_for()
    shown = poses_shown(pg)
    assert list(shown) == ["q1.jpg", "q2.jpg", "q10.jpg"] and shown["q2.jpg"] is None
    for name, shot in (("q1.jpg", "den-a"), ("q10.jpg", "den-c")):
        truth = site.backend.truth[hashlib.sha256(site.shots["den", shot]).hexdigest()]
        assert np.allclose(np.array(shown[name]["T"])[:3, 3], truth[:3, 3], atol=0.05), name
    for view in ("plan", "3d"):
        for index in (0, 2):
            camera_drawn(pg, view, index=index)
    # the first located one's part, then that of the one chosen in the list
    assert "q1.jpg was located in the map." in panel.inner_text()
    panel.locator("[data-key='item-image-q2.jpg']").click()
    panel.get_by_text("Camera pose, located").wait_for(state="detached")
    assert "q2.jpg could not be located in the map." in panel.inner_text()
    assert writes_of(page) == [("POST", "/api/maps/den/locate")]
    assert site.updated_at("den") == before
    pg.click("[data-key='image-clear']")  # all of them
    panel.wait_for(state="detached")
    no_camera_drawn(site, pg, "den")
    assert page.errors == []


def test_images_also_added_show_their_job_and_then_the_poses_the_job_committed(
        site: Site, page: Page, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    infer = site.backend.infer  # the monocular depth its registration waits for

    def slow(*args: Any, **kwargs: Any) -> Any:
        release.wait(60)
        return infer(*args, **kwargs)

    monkeypatch.setattr(site.backend, "infer", slow)
    # the mapper double registers a frame at its prior: a prior 4 cm off tells the job's pose
    # from the located one, which is the image's true pose
    images = {"first.jpg": site.shots["loft", "loft-c"], "query.jpg": site.shots["loft", "loft-b"]}
    priors = {}
    for n, image in images.items():
        T = site.backend.truth[hashlib.sha256(image).hexdigest()].copy()
        T[0, 3] += 0.04
        priors[n] = {"trust": "metric", "T_map_cam": T.tolist(), "sigma_pos_m": 0.05,
                     "sigma_rot_deg": 2}
    before = site.updated_at("loft")
    pg = page.open(f"{site.url}/ui/" + frag(map="loft", view="plan"))
    try:
        locate_image(pg, images, add=True, prior=priors)
        panel = pg.locator("#side .image-panel")
        panel.get_by_text("The image is also being added to the map").wait_for()
        located = poses_shown(pg)
        assert [(p["from"], p["at"]) for p in located.values()] == [("locate", before)] * 2
        camera_drawn(pg, "plan")
        job = pg.evaluate("() => omsConsole.located.job.job_id")
        pg.click("[data-key='image-job']")  # its job, in the jobs view
        until(pg, "location.hash.includes('view=jobs')")
        pg.locator(f"#view [data-key='job-{job}']").wait_for()
        pg.locator("#side").get_by_text(f"Job {job}").first.wait_for()
    finally:
        release.set()
    pg.locator("#notice").get_by_text("2 of 2 images were added to the map.").wait_for()
    doc = site.http.get(f"/api/jobs/{job}").json()
    assert doc["state"] == "committed" and doc["updated_at"] == site.updated_at("loft") > before
    committed = {i["name"]: i for i in doc["inputs"]}
    pg.click("#tabs button[data-view='plan']")
    until_at(pg, doc["updated_at"])
    for view in ("plan", "3d"):
        for index in (0, 1):
            camera_drawn(pg, view, index=index)
    panel.get_by_text("Camera pose, as added to the map of ").wait_for()
    drawn = poses_shown(pg)
    assert list(drawn) == list(committed) == list(images)
    for n, p in drawn.items():
        assert (p["from"], p["at"]) == ("job", doc["updated_at"])
        assert p["T"] == committed[n]["T_map_cam"] != located[n]["T"]
        assert p["sigmaPos"] == committed[n]["sigma_pos_m"]
    # their job is the last update: a last camera is at the place of their camera's newest one, the
    # panels of all within reach
    assert len({i["camera_id"] for i in doc["inputs"]}) == 1
    until(pg, "omsConsole.lastCameras.some((c) => c.name === 'query.jpg' && !c.stale)")
    assert last_poses(pg) == {"query.jpg": drawn["query.jpg"]["T"]}
    pg.click("#tabs button[data-view='plan']")
    legend = pg.locator("#view .legend")
    legend.get_by_text("input image: the frustum of its camera").wait_for()
    assert "last camera" in legend.inner_text()
    pg.click("[data-key='plan-last-open']")
    last = pg.locator("#side .last-panel")
    last.get_by_text("Last cameras").wait_for()
    assert [b.inner_text().split(" · ")[0] for b in last.locator("[data-key^='item-last-']").all()
            ] == list(images)
    assert pg.locator("#side .image-panel").count() == 1
    assert writes_of(page) == [("POST", "/api/maps/loft/locate")]
    assert page.errors == []


def test_an_image_that_is_not_located_shows_its_reason_and_no_camera(
        site: Site, page: Page) -> None:
    before = site.updated_at("den")
    pg = page.open(f"{site.url}/ui/" + frag(map="den", view="plan"))
    locate_image(pg, textured(7000))  # it shows nothing the map holds
    panel = pg.locator("#side .image-panel")
    panel.get_by_text("query.jpg could not be located in the map.").wait_for()
    assert "The image shows too little of what the map holds" in panel.inner_text()
    assert "Camera pose" not in panel.inner_text()
    assert pg.evaluate("() => omsConsole.located.items[0].pose") is None
    no_camera_drawn(site, pg, "den")
    assert site.updated_at("den") == before
    assert page.errors == []


# -- the last cameras and their frustums (ui.md §14, §15) -----------------------------------------


# apart from each other, and from the map's origin, whose axes are drawn over a camera: tilted,
# straight down, level
THREE = [pose(80, 1.2, 2.4, tilt_deg=30), pose(-100, 2.4, 2.6, tilt_deg=90), pose(150, 3.4, 2.2)]
# two cameras, each turning on the spot, their images alternating
TURN = [T for i in range(6)
        for T in (pose(30 + 60 * i, 0.8, 2.4), pose(150 + 60 * i, 3.2, 1.8, tilt_deg=30))]


def drawn_last(pg: Any, view: str, names: list[str], poses: list[Any]) -> None:
    """The last cameras are at the images ``names``, at ``poses``: one frustum each, no other."""
    pg.click(f"#tabs button[data-view='{view}']")
    pg.locator(f"canvas[data-key='{view}-canvas']").wait_for()
    until(pg, "omsConsole.plan.view" if view == "plan" else "omsConsole.view3d && omsConsole.view3d.vp")
    assert list(last_poses(pg)) == names
    frustums_seen(pg, view, poses)


def test_the_cameras_of_another_client_s_update_are_drawn_and_replaced_until_switched_off(
        site: Site, page: Page) -> None:
    pg = page.open(f"{site.url}/ui/" + frag(map="attic", view="plan"))
    until(pg, "omsConsole.lastCameras.map((c) => c.name).join() === 'a2'")  # three of one camera
    twelve = [f"b{i:02d}" for i in range(12)]
    # with no action of the operator
    doc = site.commit("attic", twelve, TURN, ["left", "right"] * 6)
    until(pg, "omsConsole.lastCameras.length === 2 && !omsConsole.lastCameras[0].stale", timeout=20)
    until_at(pg, doc["updated_at"])
    assert [i["status"] == "rejected" for i in doc["inputs"]] == [False] * 12
    newest, poses = twelve[-2:], [i["T_map_cam"] for i in doc["inputs"][-2:]]
    assert last_poses(pg) == dict(zip(newest, poses, strict=True))
    for view in ("plan", "3d"):
        if view == "3d":  # from above at a slant, its boxes and names off: each frustum by itself
            pg.click("#tabs button[data-view='3d']")
            until(pg, "omsConsole.view3d && omsConsole.view3d.orbit")
            pg.evaluate("() => { const v = omsConsole.view3d; v.setShown('boxes', false); "
                        "v.setShown('labels', false); "
                        "v.orbit = { target: [2, 1.5, 1], yaw: -90, pitch: 60, distance: 6 }; v.draw(); }")
        drawn_last(pg, view, newest, poses)
        assert pg.locator(".last-switch").inner_text().split("\n")[-1].startswith(
            "2 cameras, 12 images, ")
        assert ("last camera, at its newest placed image of the map's last update: its frustum"
                in pg.locator("#view .legend").inner_text())
        # each selected by a click inside its frustum as drawn; then the panel shows its image
        canvas = pg.locator(f"canvas[data-key='{view}-canvas']")
        panel = pg.locator("#side .last-panel")
        for name, T in zip(newest, poses, strict=True):
            x, y = on_screen(pg, view, T).mean(axis=0)
            canvas.click(position={"x": float(x), "y": float(y)})
            panel.get_by_role("heading", name=name).wait_for()
            assert re.search(r"position x, y, z\s+[^\n]*±", panel.inner_text())
            assert panel.locator("[aria-pressed='true']").inner_text().startswith(name)
        # the panel lists the twelve; one that is not drawn shows its part, and nothing more is drawn
        rows = panel.locator("[data-key^='item-last-']")
        texts = rows.all_inner_texts()
        assert [t.split(" · ")[0] for t in texts] == twelve
        assert [t.split(" · ")[0] for t in texts if t.endswith(" · drawn")] == newest
        rows.nth(2).click()
        panel.get_by_text("This image is not drawn: b10, a newer image of its camera, is.").wait_for()
        assert re.search(r"position x, y, z\s+[^\n]*±", panel.inner_text())
        drawn_last(pg, view, newest, poses)
        assert "last_camera" not in pg.url and "select" not in urlsplit(pg.url).fragment
        pg.click(f"[data-key='{view}-last-open']")  # chosen again: closed
        panel.wait_for(state="detached")

    # a second update, the newest image of one camera rejected: they replace the two, that camera at
    # the image before
    more = [pose(100, 0.4, 2.2), pose(0, 3.0, -0.6), pose(45, 2.2, 2.6, tilt_deg=45), pose(200, 3.4, 1.0)]
    doc = site.commit("attic", ["c0", "d0", "c1", "c1"], more, ["left", "right"] * 2)
    assert [i["status"] == "rejected" for i in doc["inputs"]] == [False, False, False, True]
    until(pg, "omsConsole.lastCameras.map((c) => c.name).join() === 'c1,d0' "
              "&& !omsConsole.lastCameras[0].stale", timeout=20)
    until_at(pg, doc["updated_at"])
    for view in ("3d", "plan"):
        drawn_last(pg, view, ["c1", "d0"], [doc["inputs"][i]["T_map_cam"] for i in (2, 1)])
        assert "2 cameras, 4 images, " in pg.locator(".last-switch").inner_text()
    pg.click("[data-key='plan-last-open']")
    rows = pg.locator("#side .last-panel [data-key^='item-last-']")
    rows.nth(3).wait_for()
    texts = rows.all_inner_texts()
    assert [t.split(" · ")[0] for t in texts] == ["c0", "d0", "c1", "c1"]
    assert [t.endswith(" · drawn") for t in texts] == [False, True, True, False]
    assert "rejected" in texts[3]
    rows.nth(1).click()
    pg.locator("#side .last-panel").get_by_text("Newer images of this camera were rejected").wait_for()
    pg.click("[data-key='plan-last-open']")

    def gone() -> None:
        for view in ("plan", "3d"):
            pg.click(f"#tabs button[data-view='{view}']")
            pg.locator(f"canvas[data-key='{view}-canvas']").wait_for()
            pg.wait_for_timeout(500)
            assert not pg.locator(f"[data-key='{view}-last']").is_checked()
            assert marks(pg, f"{view}-canvas", LAST_RGB).sum() == 0, view
            assert "last camera" not in pg.locator("#view .legend").inner_text()

    pg.click("#tabs button[data-view='3d']")
    pg.click("[data-key='3d-last']")  # off in one view: gone from both
    gone()
    assert "last_camera=off" in urlsplit(pg.url).fragment
    page.requests.clear()
    pg.reload()
    until(pg, "window.omsConsole && omsConsole.summary")
    gone()
    pg.wait_for_timeout(2500)
    assert not [u for _, u in page.requests if urlsplit(u).path.startswith("/api/jobs")]
    pg.click("[data-key='3d-last']")
    until(pg, "omsConsole.lastCameras.length === 2")
    for view in ("3d", "plan"):
        for index in (0, 1):
            camera_drawn(pg, view, last=True, index=index)
    assert "last_camera" not in pg.url
    assert writes_of(page) == [] and page.errors == []


def test_moving_turning_and_zooming_a_view_leaves_each_frustum_on_its_map_points(
        site: Site, page: Page) -> None:
    """The defect this guards against: a mark whose place, direction or size in the map follows
    the point of view. Where a frustum is expected is computed here from the pose of the job."""
    doc = site.commit("lab", ["m0", "m1", "m2"], THREE, ["cam", "left", "right"])
    poses = [i["T_map_cam"] for i in doc["inputs"]]
    pg = page.open(f"{site.url}/ui/" + frag(map="lab", view="plan"))
    until_at(pg, doc["updated_at"])
    until(pg, "omsConsole.lastCameras.length === 3")

    def drag(canvas: Any, dx: float, dy: float, shift: bool = False) -> None:
        box = canvas.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        if shift:
            pg.keyboard.down("Shift")
        pg.mouse.move(x, y)
        pg.mouse.down()
        pg.mouse.move(x + dx, y + dy, steps=4)
        pg.mouse.up()
        if shift:
            pg.keyboard.up("Shift")
        pg.mouse.move(box["x"] + 5, box["y"] + 5)  # off every camera

    def size() -> float:
        """The drawn length of the first one's edges, pixels."""
        at = on_screen(pg, view, poses[0]).reshape(8, 41, 2)
        return float(np.linalg.norm(at[:, -1] - at[:, 0], axis=1).sum())

    view = "plan"
    canvas = pg.locator("canvas[data-key='plan-canvas']")
    frustums_seen(pg, view, poses)
    first, scale = size(), pg.evaluate("() => omsConsole.plan.view.scale")
    drag(canvas, -60, 25)
    frustums_seen(pg, view, poses)
    assert abs(size() - first) < 1e-6
    for wheel in (-240, 700):  # nearer, then farther than at first
        pg.mouse.wheel(0, wheel)
        pg.wait_for_timeout(200)
        frustums_seen(pg, view, poses)
        now = pg.evaluate("() => omsConsole.plan.view.scale")
        assert now != scale
        assert abs(size() / first - now / scale) < 1e-6

    view = "3d"
    pg.click("#tabs button[data-view='3d']")
    until(pg, "omsConsole.view3d && omsConsole.view3d.vp")
    canvas = pg.locator("canvas[data-key='3d-canvas']")
    canvas.scroll_into_view_if_needed()
    pg.evaluate("() => { const v = omsConsole.view3d; v.setShown('boxes', false); "
                "v.setShown('labels', false); "
                "v.orbit = { target: [2, 1.8, 1], yaw: -60, pitch: 50, distance: 5 }; v.draw(); }")
    frustums_seen(pg, view, poses)
    seen = [size()]
    for move in (lambda: drag(canvas, 150, 40), lambda: drag(canvas, -400, -60),
                 lambda: drag(canvas, 40, 30, shift=True), lambda: pg.mouse.wheel(0, 500),
                 lambda: pg.mouse.wheel(0, -400)):
        before = pg.evaluate("() => omsConsole.view3d.orbit")
        move()
        pg.wait_for_timeout(200)
        assert pg.evaluate("() => omsConsole.view3d.orbit") != before
        frustums_seen(pg, view, poses)
        seen.append(size())
    assert seen[4] < 0.75 * seen[3] and seen[5] > 1.4 * seen[4]  # farther: smaller; nearer: larger
    assert page.errors == []


@pytest.fixture(scope="module")
def walled(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Site]:
    """A map of one dense grey wall, x = 1 m, with a camera on its far side."""
    x, y, z = (a.ravel() for a in np.meshgrid([0.98, 1.0], np.arange(-1.2, 1.2, 0.01),
                                              np.arange(0, 2, 0.01)))
    backend = FakeBackend()
    backend.cloud = Cloud(np.column_stack([x, y, z]).astype(np.float32),
                          np.full((len(y), 3), 90, np.uint8), np.zeros(len(y), np.uint32))
    backend.objects = []

    def build(s: Site) -> None:
        s.commit("wall", ["other way"], [pose(-90, 1.0, 0.1)])  # the map's bounds hold the wall
        s.commit("wall", ["behind"], [pose(90, 1.6, -0.1, 1.0)])

    with serve(Path(tmp_path_factory.mktemp("walled")) / "data", backend, build) as s:
        yield s


def test_in_3d_a_camera_behind_a_wall_is_seen_through_it_fainter(walled: Site, page: Page) -> None:
    from PIL import Image

    pg = page.open(f"{walled.url}/ui/" + frag(map="wall", view="3d"))
    until(pg, "omsConsole.lastCameras.length === 1 && omsConsole.view3d && omsConsole.view3d.vp")
    T = pg.evaluate("() => omsConsole.lastCameras[0].pose.T")
    until(pg, "/[1-9]\\d* points/.test(document.getElementById('view').innerText)")

    def along(yaw: float) -> Any:
        """The colours along its edges, seen from the side ``yaw`` of the map's x axis."""
        pg.evaluate("(yaw) => { const v = omsConsole.view3d; v.setPointSize(8); "
                    "v.orbit = { target: [1.3, 0, 1], yaw, pitch: 5, distance: 3.5 }; v.draw(); }", yaw)
        pg.wait_for_timeout(300)
        shot = np.asarray(Image.open(io.BytesIO(pg.locator(
            "canvas[data-key='3d-canvas']").screenshot())).convert("RGB")).astype(int)
        at = np.round(on_screen(pg, "3d", T)).astype(int)
        # of each point's neighbours, the one most of the camera's hue
        near = [shot[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3) for x, y in at]
        return np.array([n[np.argmax(n[:, 2] - n[:, 0])] for n in near])

    strong = {yaw: _near(along(yaw)[None], LAST_RGB, 40)[0].mean() for yaw in (0, 180)}
    clear, hidden = max(strong, key=strong.__getitem__), min(strong, key=strong.__getitem__)
    assert strong[clear] > 0.8 and strong[hidden] < 0.1, strong
    seen = along(hidden)
    # behind the grey wall: its hue is seen, fainter than on the other side
    assert np.mean(seen[:, 2] - seen[:, 0] > 40) > 0.8
    assert np.median(seen[:, 2]) < 0.8 * LAST_RGB[2]
    assert along(clear)[:, 2].mean() > np.mean(seen[:, 2]) + 40
    assert page.errors == []


LIGHT = {"health", "maps", "summary", "jobs"}  # polled (ui.md §9)
HEAVY = {"objects", "grid", "birdseye", "birdseye.png", "points"}


def _kind(path: str) -> str | None:
    """The read of ui.md §9 an API path is, or None for the console's own files."""
    m = re.match(r"^/api/(health|maps|jobs)(/[^/]+)?(/.+)?$", path)
    if not m:
        return None
    if m.group(1) != "maps":
        return m.group(1) if not m.group(2) else "job"
    if not m.group(2):
        return "maps"
    return m.group(3)[1:] if m.group(3) else "summary"


def test_a_session_stays_within_the_reference_session(site: Site, page: Page) -> None:
    pg = page.open(f"{site.url}/ui/" + frag(map="yard", view="plan"))
    until_at(pg, site.updated_at("yard"))
    until(pg, "omsConsole.lastCameras.map((c) => c.name).join() === 'y2'")
    before = site.http.get("/api/jobs?map=yard").json()["jobs"][0]["job_id"]
    pg.wait_for_timeout(1000)
    made = site.commit("yard", ["y3"])  # a commit of another client while the page shows the map
    until_at(pg, made["updated_at"])
    until(pg, "omsConsole.lastCameras.map((c) => c.name).join() === 'y3'")
    pg.click("#tabs button[data-view='3d']")
    pg.wait_for_timeout(5000)
    assert page.errors == []
    spans = sorted((s for s in page.spans if urlsplit(s[0]).path.startswith("/api/")),
                   key=lambda s: s[1])
    assert spans
    for url, _, _ in spans:
        parts = urlsplit(url)
        assert "wait_s" not in parts.query, url
        kind = _kind(parts.path)
        assert kind in LIGHT | HEAVY | {"job"}, url
        if kind == "jobs":
            assert parse_qs(parts.query)["limit"] == ["50"], url
            assert parse_qs(parts.query)["map"] == ["yard"], url  # the last cameras' (ui.md §14)
        if kind == "job":  # the last cameras', and the map's job while it runs (ui.md §9)
            assert parts.path.rsplit("/", 1)[1] in (before, made["job_id"]), url
        if kind in ("grid", "summary"):  # the default grid: no parameter
            assert parts.query == "", url
    # every request of the session is a GET, the console's own files included
    for method, url in page.requests:
        if urlsplit(url).scheme not in ("blob", "data"):  # made in the page from an answer
            assert method == "GET", (method, url)
    # light reads, the job list and the watched job among them: each at most once every 2 s
    for url in {u for u, _, _ in spans if _kind(urlsplit(u).path) in LIGHT | {"job"}}:
        gaps = np.diff([s for u, s, _ in spans if u == url])
        assert (gaps >= 1900).all(), (url, gaps)
    assert sum(urlsplit(u).path.endswith(before) for u, _, _ in spans) == 1  # ended: read once
    # heavy reads: one at a time, each once per state of the map (two were shown)
    heavy = [(u, s, e) for u, s, e in spans if _kind(urlsplit(u).path) in HEAVY]
    for (_, _, e0), (u1, s1, _) in itertools.pairwise(heavy):
        assert s1 >= e0 - 5, f"{u1} sent while another heavy read was in flight"
    for url in {u for u, _, _ in heavy}:
        starts = [s for u, s, _ in heavy if u == url]
        assert len(starts) <= 2, url
        # after a commit no sooner than 5 s after the read before, points 30 s
        gap = 29900 if _kind(urlsplit(url).path) == "points" else 4900
        assert (np.diff(starts) >= gap).all(), (url, np.diff(starts))
    for u, _, _ in heavy:
        if _kind(urlsplit(u).path) == "points":
            assert int(parse_qs(urlsplit(u).query)["max_points"][0]) <= 200000, u
    # at most 4 requests in flight
    events = sorted([(s, 1) for _, s, _ in spans] + [(e, -1) for _, _, e in spans])
    level = peak = 0
    for _, step in events:
        level += step
        peak = max(peak, level)
    assert peak <= 4, peak


def test_the_first_view_of_a_house_sized_map_is_drawn_within_3_s(
        big_house: Site, page: Page) -> None:
    """ui.md §10 "Time to first view" (§11 "In a browser"): from the navigation's start to the
    plan view drawn with its objects, on a link to a map of 500 keyframes. The time
    is the page's own clock (``performance.now()``, from the navigation's start) when the plan
    has drawn them; the poll that reads it can only make it later."""
    assert big_house.http.get("/api/maps/big").json()["frames"] >= HOUSE_KEYFRAMES
    n_objects = len(big_house.http.get("/api/maps/big/objects").json()["objects"])
    assert n_objects == HOUSE_OBJECTS
    pg = page.open(f"{big_house.url}/ui/" + frag(map="big", view="plan"))
    drawn = """(() => {
      const p = window.omsConsole && window.omsConsole.plan;
      const d = p && p.d;
      const ok = (r, k) => r && r.state === 'ok' && r.body && Array.isArray(r.body[k]) ? r.body[k].length : -1;
      if (!d || !p.view || !p.canvas.width || !p.overlays.objects) return null;
      return [performance.now(), ok(d.objects, 'objects')];
    })()"""
    deadline = time.monotonic() + 30
    while True:
        got = pg.evaluate(f"() => {drawn}")
        if got and got[1] >= n_objects:
            break
        assert time.monotonic() < deadline, ("the plan view is not drawn", got)
        time.sleep(0.02)
    assert got[0] <= 3000, f"first view after {got[0]:.0f} ms"
    assert page.errors == []


# -- changing maps (ui.md §12) -------------------------------------------------------------------


def dialog_holds_the_focus(pg: Any) -> bool:
    """Whether the focus never reaches the page under the open dialog in a full turn of Tab."""
    for _ in range(40):
        pg.keyboard.press("Tab")
        if pg.evaluate("() => { const a = document.activeElement; return a !== document.body "
                       "&& a.closest('dialog') === null; }"):
            return False
    return True


def test_a_map_is_created_extended_and_deleted_from_the_page(
        site: Site, page: Page, tmp_path: Path) -> None:
    files = []
    for k in range(3):
        p = tmp_path / f"shot{k + 1}.jpg"
        # side by side before the flat 2 m the depth model sees: MapAnything's poses are confirmed
        T = pose(0, 0, 0.2 * k)
        image = site.backend.add(textured(5000 + k), T)
        site.backend.mv_add(image, T)
        p.write_bytes(image)
        files.append(str(p))
    pg = page.open(f"{site.url}/ui/")
    # enabled in the page's HTML too, before the script listens to it
    until(pg, "window.omsConsole && omsConsole.health && !document.getElementById('new-map').disabled")
    pg.focus("#new-map")
    pg.keyboard.press("Enter")
    pg.locator("dialog").wait_for()
    assert dialog_holds_the_focus(pg)
    pg.keyboard.press("Escape")
    until(pg, "document.querySelector('dialog') === null")
    assert pg.evaluate("() => document.activeElement.id") == "new-map"
    assert all(m == "GET" for m, _ in page.requests)  # opening and closing sends nothing
    pg.click("#new-map")
    pg.fill("[data-key='form-name']", "created")
    pg.set_input_files("[data-key='form-images']", files[:2])
    until(pg, "!document.querySelector('[data-key=\"form-check\"]').disabled")
    pg.click("[data-key='form-check']")
    pg.locator("#form-status").get_by_text("would be accepted").wait_for()
    pg.click("[data-key='form-send']")
    until(pg, "document.getElementById('map-picker').value === 'created'", timeout=30)
    pg.get_by_text("Map created created.").wait_for()
    pg.click("#add-images")
    pg.set_input_files("[data-key='form-images']", files[2:])
    until(pg, "!document.querySelector('[data-key=\"form-send\"]').disabled")
    pg.click("[data-key='form-send']")
    pg.get_by_text("Images added to created: ").wait_for()
    frames = site.frames("created")
    assert [f["name"] for f in frames] == ["shot1.jpg", "shot2.jpg", "shot3.jpg"]
    assert len({f["camera_id"] for f in frames}) == 1  # the map's camera, used again
    pg.click("#delete-map")
    assert pg.locator("[data-key='delete-go']").is_disabled()
    pg.fill("[data-key='delete-name']", "created")
    until(pg, "!document.querySelector('[data-key=\"delete-go\"]').disabled")
    pg.click("[data-key='delete-go']")
    pg.get_by_text("Map created was deleted.").wait_for()
    assert pg.evaluate("() => document.getElementById('map-picker').value") == ""
    assert site.http.get("/api/maps/created").status_code == 404
    assert page.errors == []
    assert [m for m, _ in page.requests if m != "GET"] == ["POST", "POST", "POST", "DELETE"]


def test_a_running_job_is_cancelled_from_the_page(site: Site, page: Page,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    infer = site.backend.infer  # the monocular depth its registration waits for

    def slow(*args: Any, **kwargs: Any) -> Any:
        release.wait(30)
        return infer(*args, **kwargs)

    monkeypatch.setattr(site.backend, "infer", slow)
    data, ctype = multipart({"cameras": {"cam": CAMERA}, "frames": [
        {"name": "z0", "image": "z", "camera_id": "cam"}]},
        {"z": site.backend.add(textured(6000), POSES[0])})
    job = site.http.post("/api/maps/stopped/updates", content=data,
                         headers={"content-type": ctype}).json()["job_id"]
    try:
        pg = page.open(f"{site.url}/ui/" + frag(view="jobs", job=job))
        pg.click("[data-key='job-cancel']")
        assert all(m == "GET" for m, _ in page.requests)  # not before it is confirmed
        pg.click("[data-key='cancel-go']")
        pg.get_by_text("Cancel asked").wait_for()
    finally:
        release.set()
    pg.get_by_text("No map was created").wait_for()
    assert site.http.get(f"/api/jobs/{job}").json()["state"] == "cancelled"
    assert page.errors == []
