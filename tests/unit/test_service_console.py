"""The operator console and its reads (O11, specs/ui.md; api.md §10): the files served at /ui/
with their headers, the redirect and the typed errors; what the files may and may not do (one
GET function and one for the operator's writes, no other origin, no form, no wait_s, the size, the texts); the map list, the job
list and the frame image; and the console's own logic through Node's test runner (tests/ui/)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.service import console, schema
from oh_my_slam.service.app import CAPABILITIES, Service, create_app
from oh_my_slam.service.backend import stored_image
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import JOB_KEEP_S, Job, Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import CAMERA, FakeBackend, FakeInference, multipart, pose, textured

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "src" / "oh_my_slam" / "service" / "ui"
CSP = ("default-src 'self'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'")


def _node() -> bool:
    """Whether Node's built-in test runner is here: ``node`` 20 or later (ui.md §11)."""
    if shutil.which("node") is None:
        return False
    out = subprocess.run(["node", "--version"], capture_output=True, text=True, timeout=30)
    m = re.match(r"v(\d+)\.", out.stdout.strip())
    return bool(m) and int(m.group(1)) >= 20


NODE = _node()
NO_NODE = "node 20 or later is not installed"


class Console:
    def __init__(self, http: TestClient, backend: FakeBackend, service: Service) -> None:
        self.http = http
        self.backend = backend
        self.service = service

    def get(self, path: str, name: str | None = None, status: int = 200) -> Any:
        r = self.http.get(path)
        assert r.status_code == status, r.text
        doc = r.json()
        assert schema.problems(name or "ErrorBody", doc) == [], doc
        return doc

    def update(self, name: str, n: int, start: int = 0) -> dict[str, Any]:
        frames, files = [], {}
        for i in range(start, start + n):
            img = self.backend.add(textured(i), [pose(0, 0, 0), pose(20, 0.3, 0.1),
                                                 pose(40, 0.6, 0.3), pose(60, 0.8, 0.6)][i % 4])
            files[f"img{i}"] = img
            frames.append({"name": f"f{i}", "image": f"img{i}", "camera_id": "cam"})
        data, ctype = multipart({"cameras": {"cam": CAMERA}, "frames": frames}, files)
        r = self.http.post(f"/api/maps/{name}/updates", content=data,
                           headers={"content-type": ctype})
        assert r.status_code == 202, r.text
        return self.ended(r.json()["job_id"])

    def ended(self, job_id: str) -> dict[str, Any]:
        """The job once it has ended (``wait_s`` answers at any change of its state)."""
        deadline = time.monotonic() + 30
        while True:
            doc = self.http.get(f"/api/jobs/{job_id}?wait_s=5").json()
            if doc["state"] not in ("queued", "registering", "fusing") or \
                    time.monotonic() > deadline:
                return dict(doc)


@pytest.fixture
def ui(tmp_path: Path) -> Iterator[Console]:
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    timings = Timings()
    jobs = Jobs(store.jobs, Updater(store, backend, timings, prior_first=False),
                timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", derived=derived)
    with TestClient(create_app(service)) as http:
        yield Console(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


# -- serving (ui.md §2) ----------------------------------------------------------------------


def test_the_page_and_its_files_are_served_with_their_headers(ui: Console) -> None:
    r = ui.http.get("/ui/")
    assert r.status_code == 200 and r.headers["content-type"] == "text/html; charset=utf-8"
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["cache-control"] == "no-cache" and r.headers["etag"].startswith('"')
    assert r.content == (UI / "index.html").read_bytes()
    assert "schema" not in r.text[:20]  # a file, not an API body
    again = ui.http.get("/ui/", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304 and again.content == b""
    assert again.headers["etag"] == r.headers["etag"] and again.headers["content-security-policy"]
    for path, media in [("/ui/js/main.mjs", "text/javascript; charset=utf-8"),
                        ("/ui/style.css", "text/css; charset=utf-8"),
                        ("/ui/texts.json", "application/json"),
                        ("/ui/index.html", "text/html; charset=utf-8")]:
        r = ui.http.get(path)
        assert r.status_code == 200 and r.headers["content-type"] == media, path
        assert r.headers["content-security-policy"] == CSP and "server-timing" in r.headers


def test_slash_redirects_to_the_console(ui: Console) -> None:
    for path in ("/", "/ui"):
        r = ui.http.get(path, follow_redirects=False)
        assert r.status_code == 307 and r.headers["location"] == "/ui/"


def test_unknown_files_escaping_paths_and_other_methods_are_typed_errors(ui: Console) -> None:
    for path in ("/ui/nothing.js", "/ui/js/", "/ui/%2e%2e/console.py", "/ui/..%2fconsole.py",
                 "/ui/.hidden", "/ui/js/..%5cmain.mjs"):
        r = ui.http.get(path)
        assert r.status_code == 404, path
        doc = r.json()
        assert schema.problems("ErrorBody", doc) == [] and doc["error"]["code"] == "invalid_request"
        assert r.headers["content-security-policy"] == CSP, path  # every /ui/ answer (ui.md §2)
        assert r.headers["cache-control"] == "no-cache", path
        assert r.headers["etag"] == console.etag_of(r.content), path
    r = ui.http.post("/ui/")
    assert r.status_code == 405 and r.json()["error"]["code"] == "invalid_request"
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["etag"] == console.etag_of(r.content)
    r = ui.http.delete("/ui/index.html")
    assert r.status_code == 405 and r.headers["content-security-policy"] == CSP
    r = ui.http.post("/ui")
    assert r.status_code == 405 and r.headers["content-security-policy"] == CSP
    r = ui.http.post("/")  # not a console path: an API error, without the console's policy
    assert r.status_code == 405 and "content-security-policy" not in r.headers
    assert "etag" not in r.headers and "cache-control" not in r.headers
    assert "content-security-policy" not in ui.http.get("/api/nothing").headers
    assert not console.under_ui("/uix") and console.under_ui("/ui")


def test_a_path_resolves_only_inside_the_console_folder(tmp_path: Path) -> None:
    root = tmp_path / "ui"
    (root / "sub").mkdir(parents=True)
    (root / "index.html").write_text("page")
    (root / "sub" / "a.bin").write_bytes(b"x")
    (tmp_path / "secret.txt").write_text("no")
    (root / "out.txt").symlink_to(tmp_path / "secret.txt")
    assert console.resolve("", root) == root / "index.html"
    assert console.resolve("sub/a.bin", root) == root / "sub" / "a.bin"
    assert console.resolve("sub", root) is None  # a folder without a page
    assert console.resolve("out.txt", root) is None  # a link that leaves the folder
    assert console.resolve("../secret.txt", root) is None
    assert console.resolve("missing", root) is None
    assert console.resolve("index.html") == console.UI_DIR / "index.html"


def test_an_unknown_suffix_is_served_as_bytes(ui: Console, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "x.bin").write_bytes(b"\x00\x01")
    monkeypatch.setattr(console, "UI_DIR", tmp_path)
    r = ui.http.get("/ui/x.bin")
    assert r.status_code == 200 and r.headers["content-type"] == "application/octet-stream"


# -- what the files may do (ui.md §1, §2, §9, §11) -------------------------------------------


def _files() -> list[Path]:
    return sorted(p for p in UI.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def _text(p: Path) -> str:
    return p.read_text("utf-8")


VENDOR = UI / "vendor"


def test_no_file_names_another_origin() -> None:
    scheme = re.compile(r"""(?:src|href)\s*=\s*["']?\s*(?:[a-z][a-z0-9+.-]*:|//)|url\(\s*["']?"""
                        r"""\s*(?:[a-z][a-z0-9+.-]*:|//)|\b(?:https?|wss?|ftp):|["'`]//""", re.I)
    for p in _files():
        if VENDOR in p.parents or p.suffix in (".png", ".ico"):
            continue
        text = _text(p)
        # XML namespace names are names, not addresses
        text = re.sub(r'xmlns(?::\w+)?="http://www\.w3\.org/[^"]*"', "", text)
        hits = scheme.findall(text)
        assert not hits, f"{p.relative_to(UI)} names another origin: {hits}"


def test_two_functions_of_one_module_send_requests_a_get_and_the_operator_s_writes() -> None:
    network = re.compile(r"\bfetch\b|XMLHttpRequest|WebSocket|EventSource|sendBeacon")
    senders = [p.relative_to(UI).as_posix() for p in _files()
               if p.suffix in (".mjs", ".js", ".html") and network.search(_text(p))]
    assert senders == ["js/api.mjs"]
    api = _text(UI / "js" / "api.mjs")
    assert api.count("fetcher(") == 1 and "method: 'GET'" in api
    assert not re.search(r"WebSocket|EventSource|sendBeacon", api)
    # the writes (ui.md §12): one XMLHttpRequest, opened after the check against WRITES
    assert api.count("new XMLHttpRequest(") == 1 and api.count("x.open(method, path)") == 1
    assert api.index("if (!isWrite(method, path))") < api.index("x.open(method, path)")
    # sent by the page's App alone, from the methods its dialogs call
    users = {p.name: re.findall(r"\.send\(\.\.\.writes\.(\w+)\(", _text(p))
             for p in _files() if p.suffix == ".mjs" and ("writes." in _text(p))}
    assert {k: sorted(v) for k, v in users.items()} == {
        "main.mjs": ["cancelJob", "check", "deleteMap", "update"]}
    for p in _files():
        if p.suffix in (".mjs", ".js", ".html", ".css"):
            text = _text(p)
            assert "wait_s" not in text, p
            assert "<form" not in text.lower() and "'form'" not in text, p
            assert "innerHTML" not in text and "insertAdjacentHTML" not in text, p
            assert "eval(" not in text and "new Function" not in text, p


def _sample(path: str) -> str:
    """An endpoint's path with its parameters filled in."""
    return path.replace("{name}", "m").replace("{id}", "j1")


@pytest.mark.skipif(not NODE, reason=NO_NODE)
def test_the_console_reads_by_get_and_writes_only_what_section_12_names() -> None:
    """ui.md §1, §9, §12 and D2, D10. Reads: the console's routes (paths.mjs ROUTES, which every
    path it reads must match, tests/ui/load.test.mjs) match the path of no endpoint but a GET one.
    Writes: WRITES holds an update, its dry run, and the deletes of a map and of a job; no locate,
    frame analysis, revert or any other write of the API, and no script but paths.mjs names one."""
    from oh_my_slam.service.routes import ENDPOINTS

    src = (UI / "js" / "paths.mjs").as_uri()
    r = subprocess.run(["node", "--input-type=module", "-e",
                        f"import {{ ROUTES, WRITES, writes }} from '{src}';"
                        "console.log(JSON.stringify([ROUTES.map((r) => r.source),"
                        "WRITES.map(([m, r]) => [m, r.source]),"
                        "[writes.update('m'), writes.check('m'), writes.deleteMap('m'),"
                        "writes.cancelJob('j1')]]))"],
                       capture_output=True, text=True, timeout=60, check=True)
    reads, allowed, sent = json.loads(r.stdout)
    routes = [re.compile(s.replace("\\/", "/")) for s in reads]
    patterns = [(m, re.compile(s.replace("\\/", "/"))) for m, s in allowed]
    gets = {_sample(e.path) for e in ENDPOINTS if e.method == "GET"}
    for route in routes:
        assert any(route.match(p) for p in gets), route.pattern  # each names a GET read
    writes = [e for e in ENDPOINTS if e.method != "GET"]
    assert {e.handler for e in writes} >= {"post_update", "post_revert", "post_locate",
                                           "delete_map", "post_analyse"}
    for e in writes:
        p = _sample(e.path)
        # DELETE /api/maps/{name} and /api/jobs/{id} share their paths with reads
        assert p in gets or not any(route.match(p) for route in routes), (e.method, e.path)
        may = any(m == e.method and w.match(p) for m, w in patterns)
        assert may == (e.handler in ("post_update", "delete_map", "delete_job")), e.handler
    assert sent == [["POST", "/api/maps/m/updates"], ["POST", "/api/maps/m/updates?dry_run=1"],
                    ["DELETE", "/api/maps/m"], ["DELETE", "/api/jobs/j1"]]
    for m, path in sent:
        assert any(m == verb and w.match(path) for verb, w in patterns), path
    write_words = re.compile(r"/(updates|revert|locate|analyse|cancel)\b|dry_run|"
                             r"""\bmethod\s*:\s*['"](?!GET)|['"](POST|PUT|PATCH|DELETE)['"]""")
    for p in _files():
        if p.suffix in (".mjs", ".js", ".html") and p.name != "paths.mjs":
            hits = write_words.findall(_text(p))
            assert not hits, f"{p.relative_to(UI)} names a write: {hits}"


def test_every_read_of_the_page_goes_through_the_loader_with_the_limits_of_section_9() -> None:
    """ui.md §9 and D10: the page sends the API's reads through its one Loader (4 in flight, heavy
    reads one at a time and kept per version) and polls through one PollSet of Pollers (2 s, backing
    off to 30 s, the spacing kept per name across a stop),
    both with the limits tests/ui/load.test.mjs checks; only the texts file is read around them."""
    main = _text(UI / "js" / "main.mjs")
    # the one Loader sends through `get` with the default limits and clock; it is told only
    # when the page is hidden (a polled read waits then)
    loaders = re.findall(r"new Loader\(([^;]*)\);", main)
    assert len(loaders) == 1 and loaders[0].split(",")[0] == "get", loaders
    assert "limits" not in loaders[0] and "clock" not in loaders[0], loaders
    assert "document.hidden" in loaders[0], loaders
    pollers = re.findall(r"new (?:Poller|PollSet)\(([^;]*)\);", main)
    assert pollers and not any("limits" in p for p in pollers), pollers
    assert "new Poller(" not in main  # every poll through the one PollSet (its spacing per name)
    direct = re.findall(r"(?<![\w.])get\(\s*([^),]*)", main)
    assert direct == ["'texts.json'"], direct
    others = [p.name for p in _files() if p.suffix == ".mjs" and p.name not in (
        "main.mjs", "api.mjs", "load.mjs") and re.search(r"(?<![\w.])get\(", _text(p))]
    assert others == [], others


def test_the_bird_s_eye_reads_have_no_layers_option_and_the_console_sends_none() -> None:
    """ui.md D8: no bird's-eye option; the console draws its overlays on the image as it is (their
    coincidence with what it draws: tests/ui/geom.test.mjs)."""
    from oh_my_slam.service.routes import ENDPOINTS

    reads = [e for e in ENDPOINTS if e.path.startswith("/api/maps/{name}/birdseye")]
    assert len(reads) == 2
    for e in reads:
        assert {p.name for p in e.params} <= {"name", "version"}, e.path
    paths = _text(UI / "js" / "paths.mjs")
    for line in paths.splitlines():
        if "birdseye" in line:
            assert "layers" not in line and "&" not in line, line


def test_the_console_has_no_build_step() -> None:
    """ui.md §2 and D7: the files served are the files of the repository. Nothing of a
    toolchain (package manifest, lock, modules folder, bundler or compiler configuration, a
    language that needs compiling), and every module import, script and stylesheet is a relative
    path to a file of the folder: no bare specifier a package manager would resolve."""
    names = {p.name for p in UI.rglob("*")}
    toolchain = {"package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
                 "node_modules", "tsconfig.json", "jsconfig.json", ".babelrc", "babel.config.js",
                 "webpack.config.js", "vite.config.js", "rollup.config.js", "esbuild.config.js"}
    assert not names & toolchain, names & toolchain
    built = {".ts", ".tsx", ".jsx", ".scss", ".sass", ".less", ".vue", ".svelte", ".map"}
    assert not [p for p in _files() if p.suffix in built]
    specifier = re.compile(r"""^\s*(?:import|export)\b[^'"`;]*?\bfrom\s*['"]([^'"]+)['"]|"""
                           r"""^\s*import\s*['"]([^'"]+)['"]|\bimport\(\s*['"]([^'"]+)['"]""",
                           re.M)
    seen = 0
    for p in _files():
        if p.suffix != ".mjs":
            continue
        for groups in specifier.findall(_text(p)):
            spec = next(s for s in groups if s)
            seen += 1
            assert spec.startswith(("./", "../")), f"{p.relative_to(UI)} imports {spec!r}"
            target = (p.parent / spec).resolve()
            assert target.is_file() and target.is_relative_to(UI.resolve()), (p, spec)
    assert seen
    page = _text(UI / "index.html")
    refs = re.findall(r"""\b(?:src|href)\s*=\s*["']([^"']+)["']""", page)
    assert refs
    for ref in refs:
        assert console.resolve(ref) is not None, ref


def test_the_controls_are_keyboard_controls_with_a_visible_focus() -> None:
    """ui.md §10 Keyboard: what reacts to a click is a control the keyboard reaches and uses
    (a button, a link with an address, a select, an input, a summary), or one of the two views'
    canvases, which take the focus and their keys (planKey, orbitKey; tests/ui/keys.test.mjs);
    the focused control has a ring (its contrast: tests/ui/theme.test.mjs)."""
    clickable = re.compile(r"""h\(\s*['"](\w+)['"]\s*,\s*\{([^{}]*)\bon(?:click|pointerdown|"""
                           r"""pointerup|mousedown)\b""")
    for p in _files():
        if p.suffix == ".mjs":
            for tag, props in clickable.findall(_text(p)):
                assert tag == "button" or (tag == "a" and "href" in props), (p.name, tag)
    for name in ("plan.mjs", "view3d.mjs"):
        text = _text(UI / "js" / name)
        assert re.search(r"h\('canvas', \{[^}]*tabindex: '0'", text), name
        assert "addEventListener('keydown'" in text, name
        assert re.search(r"g\.planKey|orbitKey\(", text), name
    css = _text(UI / "style.css")
    assert re.search(r":focus-visible\s*\{[^}]*outline:\s*2px solid var\(--focus\)", css)
    assert not re.search(r"outline:\s*(none|0)\b", css)


def test_the_page_has_no_inline_script_or_style() -> None:
    page = _text(UI / "index.html")
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", page)
    assert "<style" not in page and " style=" not in page and "javascript:" not in page
    assert re.search(r"\son[a-z]+\s*=", page) is None


def test_the_console_fits_its_budget_and_vendors_nothing_unlisted() -> None:
    total = sum(p.stat().st_size for p in _files())
    assert total <= 2 * 1024 * 1024, total
    licences = (ROOT / "THIRD_PARTY_LICENSES.md").read_text("utf-8")
    for p in (VENDOR.rglob("*") if VENDOR.exists() else []):
        if p.is_file():
            assert p.name in licences, f"vendored {p.name} is not in THIRD_PARTY_LICENSES.md"


def _enum(node: Any) -> list[str]:
    """The string values an enum (or a oneOf of one) of the schema lists."""
    if "enum" in node:
        return [v for v in node["enum"] if isinstance(v, str)]
    return [v for alt in node.get("oneOf", []) for v in _enum(alt)]


def test_the_texts_have_an_entry_for_every_value_the_schema_lists() -> None:
    texts = json.loads(_text(UI / "texts.json"))
    d = schema.defs()
    want = {
        "job_state": _enum(d["Job"]["properties"]["state"]),
        "status": _enum(d["InputStatus"]["properties"]["status"]),
        "reason": _enum(d["RejectReason"]),
        "detail": _enum(d["InputStatus"]["properties"]["detail"]),
        "failed_checks": _enum(d["Quality"]["properties"]["failed_checks"]["items"]),
        "body_link_state": _enum(d["BodyLink"]["properties"]["state"]),
        "body_link_reason": _enum(d["BodyLink"]["properties"]["reason"]),
        "pose_state": _enum(d["FrameRecord"]["properties"]["pose_state"]),
        "object_state": _enum(d["MapObject"]["properties"]["state"]),
        "predicted": _enum(d["DryRunFrame"]["properties"]["predicted_status"]),
        "predicted_reason": _enum(d["RejectReason"]),
        "passage_kind": _enum(d["Passage"]["properties"]["kind"]),
    }
    for field, values in want.items():
        assert values, field
        missing = set(values) - set(texts[field])
        assert not missing, f"texts.json {field} lacks {sorted(missing)}"
        assert all(isinstance(v, str) and v for v in texts[field].values())


def test_a_rotation_failure_speaks_of_the_committed_rotations() -> None:
    """map.md §4 "Rotation consistency": the check runs on updates without priors only."""
    said = json.loads(_text(UI / "texts.json"))["failed_checks"]["rotation_inconsistent"]
    assert "committed rotations" in said and "prior" not in said


def test_o11_is_claimed_and_the_operator_reads_are_described(ui: Console) -> None:
    assert "O11" in CAPABILITIES
    assert "O11" in ui.get("/api/health", "Health")["capabilities"]
    paths = ui.http.get("/api/openapi.json").json()["paths"]
    for p in ("/api/maps", "/api/jobs", "/api/maps/{name}/frames/image"):
        assert set(paths[p]) == {"get"}
    image = paths["/api/maps/{name}/frames/image"]["get"]
    assert set(image["responses"]["200"]["content"]) == {"image/jpeg", "image/png"}
    assert "404" in image["responses"] and "410" in image["responses"]
    assert not any(p.startswith("/ui") or p == "/" for p in paths)


# -- the console's logic, by Node's test runner (ui.md §11) ------------------------------------

# the modules that compute from a body: no page element, so Node's runner tests them as they are
LOGIC = ("api.mjs", "compose.mjs", "fields.mjs", "format.mjs", "fragment.mjs", "geom.mjs",
         "images.mjs", "load.mjs", "mat.mjs", "paths.mjs")


def test_the_logic_lives_in_modules_that_touch_no_page_element() -> None:
    page = re.compile(r"\b(document|window|navigator|location|HTMLElement|Element|"
                      r"querySelector\w*|getElementById|createElement|addEventListener)\b")
    imports = re.compile(r"""\bfrom\s*['"]\./([^'"]+)['"]""")
    for name in LOGIC:
        text = _text(UI / "js" / name)
        assert not page.findall(text), (name, page.findall(text))
        assert set(imports.findall(text)) <= set(LOGIC), name  # nor through what it imports
    tests = " ".join(_text(p) for p in (ROOT / "tests" / "ui").glob("*.test.mjs"))
    for name in LOGIC:
        assert f"service/ui/js/{name}" in tests, f"{name} has no logic test"



@pytest.mark.skipif(not NODE, reason=NO_NODE)
def test_the_console_logic_passes_node_s_test_runner() -> None:
    files = sorted(str(p) for p in (ROOT / "tests" / "ui").glob("*.test.mjs"))
    assert files
    r = subprocess.run(["node", "--test", *files], capture_output=True, text=True, timeout=120,
                       cwd=ROOT)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


# -- changing maps (ui.md §12) -------------------------------------------------------------------


def test_the_limits_the_form_applies_are_the_service_s() -> None:
    from oh_my_slam.service.app import ROTATION_TOLERANCE, UPLOAD_CAP_BYTES
    from oh_my_slam.service.store import NAME

    text = _text(UI / "js" / "compose.mjs")
    cap = re.search(r"UPLOAD_CAP_BYTES = ([\d* ]+);", text)
    assert cap and np.prod([int(n) for n in cap.group(1).split("*")]) == UPLOAD_CAP_BYTES
    name = re.search(r"MAP_NAME = /(.+)/;", text)
    assert name and name.group(1).strip("^$") == NAME.pattern.strip("^$")
    near = re.search(r"const near = .* <= ([\de.-]+);", text)
    assert near and float(near.group(1)) == ROTATION_TOLERANCE


def test_every_text_the_writes_use_exists_and_none_is_unused() -> None:
    texts = json.loads(_text(UI / "texts.json"))
    code = " ".join(_text(p) for p in _files() if p.suffix == ".mjs")
    for section in ("write", "advice"):
        unused = [k for k in texts[section] if f"'{k}'" not in code]
        assert unused == [], (section, unused)
    used = re.findall(r"\b(?:say\((?:app\.|this\.app\.|this\.)?texts, |this\.t\(|\bt\(|"
                      r"line\('\w+', )'(\w+)'", code)
    assert len(used) > 60
    assert [k for k in used if k not in texts["write"]] == []
    for name in re.findall(r"image_problem', '(\w+)'|problem: [^\n]*'(not_\w+)'", code):
        assert "".join(name) in texts["image_problem"]


@pytest.mark.skipif(not NODE, reason=NO_NODE)
def test_the_request_the_form_builds_is_valid_and_accepted(ui: Console) -> None:
    """The console's own multipart body, a new camera, a height, priors and labels, commits a map;
    a second request naming that camera without its values adds to it."""
    src = (UI / "js").as_uri()
    prior = {"trust": "drifting", "T_map_cam": pose(0, 0, 0).tolist(), "sigma_pos_m": 0.1,
             "sigma_rot_deg": 2.0}
    script = f"""
      import {{ cameraGroups, proposeCamera }} from '{src}/images.mjs';
      import {{ chooseCameras, updateRequest }} from '{src}/compose.mjs';
      const groups = cameraGroups([{{ width: 320, height: 240, focal35: 26 }}]);
      const choose = (known) => chooseCameras(groups, new Map([[groups[0].key,
        proposeCamera(groups[0], known)]]));
      const first = choose({{}});
      const id = first.ids.get(groups[0].key);
      const again = choose(first.cameras);
      console.log(JSON.stringify([
        updateRequest([{{ name: 'a', cameraId: id, prior: {json.dumps(prior)} }},
          {{ name: 'b', cameraId: id, prior: null }}],
          {{ cameras: first.cameras, labels: ['mug'], height: 1, sigma: 0.05 }}),
        updateRequest([{{ name: 'c', cameraId: again.ids.get(groups[0].key), prior: null }}],
          {{ cameras: again.cameras }})]));"""
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True,
                       text=True, timeout=60, check=True)
    first, second = json.loads(r.stdout)
    n = 0
    for doc in (first, second):
        assert schema.problems("UpdateRequest", doc) == [], doc
        files = {}
        for f in doc["frames"]:
            files[f["image"]] = ui.backend.add(textured(900 + n), pose(10 * n, 0.4 * n, 0))
            n += 1
        data, ctype = multipart(doc, files)
        r2 = ui.http.post("/api/maps/made/updates", content=data, headers={"content-type": ctype})
        assert r2.status_code == 202, r2.text
        job = ui.ended(r2.json()["job_id"])
        assert job["state"] == "committed", job
    assert "cameras" not in second  # the map knows it


# -- the map list (api.md §10) -----------------------------------------------------------------


def test_the_map_list_is_empty_then_lists_committed_maps(ui: Console) -> None:
    assert ui.get("/api/maps", "Maps") == {"schema": schema.SCHEMA_VERSION, "maps": []}
    job = ui.update("b-map", 3)
    assert job["state"] == "committed"
    ui.update("a-map", 2)
    ui.update("a-map", 2, start=2)
    doc = ui.get("/api/maps", "Maps")
    assert [m["name"] for m in doc["maps"]] == ["a-map", "b-map"]
    a = doc["maps"][0]
    versions = ui.get("/api/maps/a-map/versions", "Versions")["versions"]
    assert a["latest_version"] == 2 and a["kept_versions"] == len(versions) == 2
    assert a["frames"] == versions[-1]["frames"] and a["objects"] == versions[-1]["objects"]
    assert a["updated_at"] == versions[-1]["created_at"]
    summary = ui.get("/api/maps/a-map", "MapSummary")
    assert a["created_at"] == summary["created_at"]
    assert a["running_job"] is None and a["active_jobs"] == 0


def test_the_map_list_names_active_jobs(ui: Console, monkeypatch: pytest.MonkeyPatch) -> None:
    ui.update("m", 2)
    jobs = ui.service.jobs
    fake = Job("j1", "m", time.time(), state="registering")
    monkeypatch.setattr(jobs, "active_for", lambda name: fake)
    monkeypatch.setattr(jobs, "active_jobs", lambda name: [fake, fake])
    entry = ui.get("/api/maps", "Maps")["maps"][0]
    assert entry["running_job"] == "j1" and entry["active_jobs"] == 2


def test_the_map_list_reads_only_the_index_and_skips_what_is_not_a_map(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    store.create()
    (store.maps / ".scratch").mkdir()  # not a map name
    (store.maps / "file.txt").write_text("x")  # not a folder
    (store.maps / "empty").mkdir()  # no map.json
    (store.maps / "pending").mkdir()
    (store.maps / "pending" / "map.json").write_text(json.dumps({"latest_version": None}))
    old = store.maps / "old"  # committed before the index was kept
    (old / "versions").mkdir(parents=True)
    (old / "map.json").write_text(json.dumps({"latest_version": 1, "created_at": None,
                                              "cameras": {}}))
    (old / "versions" / "1.json").write_text(json.dumps({
        "version": 1, "created_at": "2026-01-01T00:00:00Z", "frames": [{"name": "a"}],
        "objects": 2, "scale_source": "metric_priors", "scale_sigma_rel": 0.01}))
    gone = store.maps / "gone"  # its latest version file is missing
    gone.mkdir()
    (gone / "map.json").write_text(json.dumps({"latest_version": 3, "created_at": "x"}))
    listed = [{
        "name": "old", "latest_version": 1, "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z", "frames": 1, "objects": 2, "kept_versions": 1}]
    before = (old / "map.json").read_text()
    assert store.map_list() == listed
    # a read: it wrote nothing (the service's start fills an index, ``index_versions``)
    assert (old / "map.json").read_text() == before
    (old / "versions" / "1.json").write_text("not json")  # unreadable: left out
    assert store.map_list() == []
    (old / "versions" / "1.json").write_text(json.dumps({
        "version": 1, "created_at": "2026-01-01T00:00:00Z", "frames": [{"name": "a"}],
        "objects": 2}))
    store.index_versions("old")  # once indexed, no version's content is read
    (old / "versions" / "1.json").write_text("not read")
    assert store.map_list() == listed


def test_the_service_start_indexes_versions_committed_before_the_index(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    assert store.index_versions() == {}  # no maps folder yet
    store.create()
    (store.maps / "file.txt").write_text("x")  # not a map
    (store.maps / "pending").mkdir()
    (store.maps / "pending" / "map.json").write_text(json.dumps({"latest_version": None}))
    old = store.maps / "old"
    (old / "versions").mkdir(parents=True)
    (old / "map.json").write_text(json.dumps({
        "latest_version": 3, "created_at": "2026-01-01T00:00:00Z", "cameras": {},
        "index": {"3": {"version": 3, "created_at": "2026-01-03T00:00:00Z", "kind": "update",
                        "job_id": "j3", "reverted_to": None, "frames": 5, "objects": 0}}}))
    for n in (1, 2, 3):
        (old / "versions" / f"{n}.json").write_text(json.dumps({
            "version": n, "created_at": f"2026-01-0{n}T00:00:00Z", "frames": [{"name": "a"}],
            "job_id": f"j{n}"}))
    (old / "versions" / "2.json").write_text("{broken")  # unreadable: never indexed
    store.index_versions()
    index = json.loads((old / "map.json").read_text())["index"]
    assert sorted(index) == ["1", "3"] and index["1"]["job_id"] == "j1"
    assert index["3"]["frames"] == 5  # an indexed version is not read again
    before = (old / "map.json").stat().st_mtime_ns
    assert store.index_versions("old") == index  # nothing new: map.json is not rewritten
    assert (old / "map.json").stat().st_mtime_ns == before
    assert store.index_versions("pending") == {}


# -- the job list (api.md §10) -----------------------------------------------------------------


def test_the_job_list_is_newest_first_without_inputs(ui: Console) -> None:
    first = ui.update("m", 2)
    second = ui.update("n", 2)
    doc = ui.get("/api/jobs", "Jobs")
    assert [j["job_id"] for j in doc["jobs"]] == [second["job_id"], first["job_id"]]
    assert doc["truncated"] is False
    e = doc["jobs"][1]
    assert "inputs" not in e and "quality" not in e and "timings_s" not in e
    assert e["frames"] == 2 and e["statuses"] == {"registered": 2, "provisional": 0,
                                                   "kept_at_prior": 0, "rejected": 0}
    assert e["accepted"] is True and e["failed_checks"] == [] and e["error_code"] is None
    assert e["result_version"] == first["result_version"] and e["state"] == "committed"
    only = ui.get("/api/jobs?map=m", "Jobs")["jobs"]
    assert [j["job_id"] for j in only] == [first["job_id"]]
    assert ui.get("/api/jobs?map=nowhere", "Jobs") == {"schema": schema.SCHEMA_VERSION,
                                                       "jobs": [], "truncated": False}
    cut = ui.get("/api/jobs?limit=1", "Jobs")
    assert len(cut["jobs"]) == 1 and cut["truncated"] is True


def test_the_jobs_of_a_deleted_map_stay_listed(ui: Console) -> None:
    job = ui.update("m", 2)
    assert ui.http.delete("/api/maps/m").status_code == 204
    assert ui.get("/api/maps", "Maps")["maps"] == []
    listed = ui.get("/api/jobs?map=m", "Jobs")["jobs"]
    assert [j["job_id"] for j in listed] == [job["job_id"]]
    assert listed[0]["state"] == "committed"
    assert ui.get(f"/api/jobs/{job['job_id']}", "Job")["job_id"] == job["job_id"]


@pytest.mark.parametrize("query, field", [("map=..bad", "map"), ("limit=0", "limit"),
                                          ("limit=501", "limit"), ("limit=x", "limit")])
def test_job_list_parameters_are_checked(ui: Console, query: str, field: str) -> None:
    doc = ui.get(f"/api/jobs?{query}", status=400)
    assert doc["error"]["code"] == "invalid_request" and doc["error"]["details"]["field"] == field


def test_job_entries_of_every_state(tmp_path: Path) -> None:
    jobs = Jobs(tmp_path, lambda job, changed: None)
    now = time.time()
    queued = Job("q", "m", now, frames=3)
    failed = Job("f", "m", now - 10, state="failed", ended=now - 5, frames=1,
                 inputs=[{"status": "rejected"}], quality=None,
                 error={"code": "internal", "message": "x", "retryable": False, "details": {}})
    rejected = Job("r", "m", now - 20, state="rejected", ended=now - 15, frames=2,
                   inputs=[{"status": "kept_at_prior"}, {"status": "rejected"}],
                   quality={"accepted": False, "failed_checks": ["max_rejected_share"]})
    expired = Job("x", "m", now - 2 * JOB_KEEP_S, state="committed",
                  ended=now - 1.5 * JOB_KEEP_S)
    for j in (queued, failed, rejected, expired):
        jobs._jobs[j.id] = j
    entries, cut = jobs.entries(None, 50)
    assert [e["job_id"] for e in entries] == ["q", "f", "r"] and not cut
    for e in entries:
        assert schema.problems("JobEntry", e) == [], e
    q, f, r = entries
    assert q["statuses"] is None and q["frames"] == 3 and q["accepted"] is None
    assert q["failed_checks"] == [] and q["error_code"] is None and q["ended_at"] is None
    assert f["error_code"] == "internal" and f["statuses"]["rejected"] == 1
    assert r["accepted"] is False and r["failed_checks"] == ["max_rejected_share"]
    assert r["statuses"] == {"registered": 0, "provisional": 0, "kept_at_prior": 1, "rejected": 1}
    assert "x" in jobs._jobs  # reading deletes nothing
    assert jobs.entries("other", 50) == ([], False)


# -- the frame image (api.md §10) -------------------------------------------------------------


def test_a_keyframe_s_stored_image_is_answered_with_an_etag(ui: Console) -> None:
    ui.update("m", 3)
    frames = ui.get("/api/maps/m/frames", "Frames")["frames"]
    r = ui.http.get("/api/maps/m/frames/image?frame=f1&version=1")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    v = ui.service.store.version("m", 1)
    internal = next(f["internal"] for f in v["frames"] if f["name"] == "f1")
    mapper = ui.service.store.mapper_for("m", 1)
    assert mapper is not None
    assert r.content == (mapper / "images" / f"{internal}.jpg").read_bytes()
    etag = r.headers["etag"]
    assert ui.http.get("/api/maps/m/frames/image?frame=f1",
                       headers={"If-None-Match": etag}).status_code == 304
    assert ui.http.get("/api/maps/m/frames/image?frame=f0").headers["etag"] != etag
    assert {f["name"] for f in frames} == {"f0", "f1", "f2"}
    # /api/openapi.json describes the whole API: the conditional read and its 304 too
    op = ui.http.get("/api/openapi.json").json()["paths"]["/api/maps/{name}/frames/image"]["get"]
    assert "content" not in op["responses"]["304"] and "ETag" in op["responses"]["304"]["headers"]
    assert "ETag" in op["responses"]["200"]["headers"]
    assert set(op["responses"]["200"]["content"]) == {"image/jpeg", "image/png"}
    assert {"name": "If-None-Match", "in": "header"}.items() <= next(
        p for p in op["parameters"] if p["name"] == "If-None-Match").items()


def test_a_stored_png_is_answered_as_png(ui: Console) -> None:
    ui.update("m", 2)
    v = ui.service.store.version("m", 1)
    mapper = ui.service.store.mapper_for("m", 1)
    assert mapper is not None
    internal = v["frames"][0]["internal"]
    (mapper / "images" / f"{internal}.jpg").write_bytes(b"\x89PNG\r\n\x1a\nrest")
    r = ui.http.get(f"/api/maps/m/frames/image?frame={v['frames'][0]['name']}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_frame_image_errors(ui: Console, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ui.get("/api/maps/none/frames/image?frame=a", status=404)["error"]["code"] == \
        "map_not_found"
    ui.update("m", 2)
    doc = ui.get("/api/maps/m/frames/image", status=400)
    assert doc["error"]["details"]["field"] == "frame"
    doc = ui.get("/api/maps/m/frames/image?frame=nope", status=404)
    assert doc["error"]["code"] == "frame_not_found" and doc["error"]["retryable"] is False
    assert doc["error"]["details"]["frame"] == "nope"
    store = ui.service.store
    # the stored file is gone
    internal = store.version("m", 1)["frames"][0]["internal"]
    mapper = store.mapper_for("m", 1)
    assert mapper is not None
    (mapper / "images" / f"{internal}.jpg").unlink()
    assert ui.get("/api/maps/m/frames/image?frame=f0", status=410)["error"]["code"] == \
        "version_gone"
    # a version without a mapper map
    monkeypatch.setattr(store, "mapper_for", lambda name, n: None)
    assert ui.get("/api/maps/m/frames/image?frame=f1", status=410)["error"]["code"] == \
        "version_gone"


def test_a_record_without_an_internal_name_has_no_image(ui: Console,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    ui.update("m", 2)
    store = ui.service.store
    real = store.version

    def version(name: str, n: int | None = None) -> dict[str, Any]:
        v = real(name, n)
        for f in v["frames"]:
            f.pop("internal", None)
        return v

    monkeypatch.setattr(store, "version", version)
    assert ui.get("/api/maps/m/frames/image?frame=f0", status=410)["error"]["code"] == \
        "version_gone"


def test_a_prior_first_map_s_image_is_found_without_reading_the_map(tmp_path: Path) -> None:
    from oh_my_slam.mapping.anchored import KF_DIR, STATE_JSON

    (tmp_path / KF_DIR).mkdir()
    (tmp_path / STATE_JSON).write_text("{}")
    (tmp_path / KF_DIR / "k7.jpg").write_bytes(b"\xff\xd8\xff")

    def never(path: Path) -> Any:
        raise AssertionError("the map is not read")

    assert stored_image(tmp_path, "k7", never) == tmp_path / KF_DIR / "k7.jpg"
    assert stored_image(tmp_path, "k8", never) is None
