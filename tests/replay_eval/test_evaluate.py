"""The reference evaluator (tools/evaluate/evaluate.py) against the fake service: the captures,
splits, metrics, contracts, baseline, recorded request sets and the local service start."""

from __future__ import annotations

import io
import json
import stat
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import cv2
import evaluate as ev
import numpy as np
import pytest
import rpl_targets as rt
from PIL import Image
from rpl_api import Api, Log
from rpl_validate import Validator

from .fake_server import Config, Fake, birdseye_png

NAMES = [f"2026_{i:02d}.jpg" for i in range(6)]


def pose(i: int) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # looking along +x
    T[:3, 3] = [1.0 + 0.3 * i, 2.0, 1.0]
    return T


def jpeg(w: int = 64, h: int = 48) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))
    assert ok
    return bytes(buf)


def exif_jpeg(f35: int, big_endian: bool = False) -> bytes:
    """A JPEG with an APP1 Exif segment holding FocalLengthIn35mmFilm."""
    e = ">" if big_endian else "<"
    head = (b"MM" if big_endian else b"II") + struct.pack(e + "HI", 42, 8)
    ifd0 = struct.pack(e + "H", 1) + struct.pack(e + "HHII", 0x8769, 4, 1, 26) + \
        struct.pack(e + "I", 0)
    exif = struct.pack(e + "H", 1) + struct.pack(e + "HHI", 0xA405, 3, 1) + \
        struct.pack(e + "HH", f35, 0) + struct.pack(e + "I", 0)
    tiff = head + ifd0 + exif
    seg = b"Exif\x00\x00" + tiff
    data = jpeg()
    return data[:2] + b"\xff\xe1" + struct.pack(">H", len(seg) + 2) + seg + data[2:]


@pytest.fixture(autouse=True)
def private_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never read or write the machine's ~/oh-my-slam-data/evaluations."""
    monkeypatch.setattr(ev, "DEFAULT_OUT", tmp_path / "evals")


@pytest.fixture
def examples(tmp_path: Path) -> Path:
    root = tmp_path / "examples"
    (root / "office_sequence").mkdir(parents=True)
    for n in NAMES:
        (root / "office_sequence" / n).write_bytes(jpeg())
    (root / "office_sequence" / ".DS_Store").write_bytes(b"x")
    (root / "ground_truth").mkdir()
    (root / "ground_truth" / "office_sequence.json").write_text(json.dumps(
        {"kind": "map_update", "absent": [{"label": "cup"}], "splits": [[3, 3]]}))
    (root / "ainex-captures").mkdir()
    (root / "ainex-captures" / "001_bootstrap_level.jpg").write_bytes(b"not an image")
    return root


def config(**kw: Any) -> Config:
    return Config(truth={n: pose(i) for i, n in enumerate(NAMES)}, **kw)


def test_reference_run_metrics_contracts_and_baseline(examples: Path, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    out, base = tmp_path / "out", tmp_path / "baseline.json"
    # the lists counts evaluation.md asks (50 maps, 100 jobs), scaled down for the fake
    monkeypatch.setattr(ev, "LISTS_MIN_MAPS", 8)
    monkeypatch.setattr(ev, "LISTS_MIN_JOBS", 40)
    with Fake(config(eta=0.1)) as fake:
        code = ev.main(["--url", fake.url, "--out", str(out), "--examples", str(examples),
                        "--captures", "office_sequence,ainex-captures,missing",
                        "--splits", "single,halves,truth,per_frame,interleaved",
                        "--baseline", str(base), "--set-baseline", "--wait-s", "0.01",
                        "--console-warmup-s", "0.05", "--lists-maps", "8",
                        "--lists-jobs", "40"])
        leftover = set(fake.maps)
    res = json.loads((out / "result.json").read_text())
    assert (out / "summary.md").read_text().startswith("# Reference evaluation")
    assert code == 1  # the fake keeps the cup: update.later_wins fails; ainex is unreadable
    m = res["metrics"]
    assert set(m) == set(rt.Targets.load().metrics)
    assert m["update.later_wins"]["value"]["cup_struck"] == 0.0
    assert m["update.later_wins"]["value"]["ids_kept"] == 1.0
    assert m["update.later_wins"]["status"] == "fail"
    assert m["locate.recall"]["value"] == 1.0 and m["locate.recall"]["basis"]
    for mid in ("update.readable_latency", "fusion.time_per_frame", "reads.latency",
                "locate.latency_idle", "frame.shift", "grid.id_stability", "reads.atomic",
                "objects.id_stability", "objects.label_agreement", "objects.centre_error",
                "features.region_set", "grid.camera_cells_free", "jobs.eta_accuracy",
                "interactive.latency_under_load", "operator.console_load",
                "operator.lists_latency"):
        assert m[mid]["status"] != "not_measured", (mid, m[mid])
    # the lists were timed on a data folder topped up to 8 maps and 40 kept jobs, the fillers
    # deleted with the runs' maps afterwards
    # a filler job that ends before its cancel arrives commits, and its one map is listed too
    assert res["operator_lists"]["jobs"] == 40 and res["operator_lists"]["maps"] in (8, 9)
    assert res["operator_lists"]["filler_maps"] >= 3
    assert m["operator.lists_latency"]["n"] == 10 and m["operator.lists_latency"]["basis"]
    # the run's largest map stands for the house-sized one: named, with its keyframes
    lists = res["operator_lists"]
    assert lists["house_map"].startswith("eval-") and "-lists-" not in lists["house_map"]
    assert lists["house_map_keyframes"] == len(NAMES) and lists["not_measured"] is None
    assert lists["timed"] == 10 and lists["max_s"] == pytest.approx(
        m["operator.lists_latency"]["value"], abs=1e-4)
    assert leftover == set()
    assert m["grid.id_stability"]["value"] == 1.0
    assert m["objects.label_agreement"]["value"] == 1.0
    assert m["locate.median_pos_error"]["status"] == "not_measured"
    assert "replay_eval" in m["locate.median_pos_error"]["reason"]
    assert m["fusion.intermediate_interval"]["reason"].startswith("needs O3")
    c = res["contracts"]
    assert c["contract.schema_valid"]["violations"] == 0
    assert c["contract.server_timing"]["violations"] == 0
    assert c["contract.job_survives_disconnect"]["violations"] == 0
    assert c["contract.birdseye_footprints"]["violations"] == 0
    assert c["contract.reads_atomic"]["violations"] == 0
    for k in ("contract.updated_at_increases", "contract.unchanged_without_commit",
              "contract.one_entry_per_image",
              "contract.o11_console_page", "contract.o11_maps_listed",
              "contract.o11_jobs_answered"):
        assert c[k]["checked"] and c[k]["violations"] == 0, (k, c[k])
    load = m["operator.console_load"]
    assert set(load["value"]) == {"ratio", "locate_s", "reads_s"} and load["basis"]
    assert all(v is not None for v in load["value"].values()), load
    # evaluation.md "Console load": on a map of several updates, its keyframes stated, at least
    # 5 timings on each side; the one-update run is not measured
    splits = res["runs"]["office_sequence"]["splits"]
    stated = splits["halves"]["console_load"]
    assert stated["keyframes"] >= 1 and stated["timings"] >= 5 and stated["warmup_s"] == 0.05
    assert splits["single"]["console_load"] is None
    # evaluation.md "While an update runs": the update beside the sessions gives its own
    # interactive.latency_under_load ratio, the one-update run none
    assert splits["single"]["update_beside_sessions"] is None
    # evaluation.md "Camera poses": the images located before and after each update,
    # stated
    pairs = splits["per_frame"]["frame_shift"]
    assert [p["images"] for p in pairs] == [1, 2, 3, 4, 5]
    assert all(p["left_out"] == 0 for p in pairs)
    assert [p["updated_at"] for p in pairs] == [
        j["updated_at"] for j in splits["per_frame"]["jobs"]][1:]
    assert m["frame.shift"]["value"]["pos_m"] == pytest.approx(0.0, abs=1e-9)
    beside = splits["halves"]["update_beside_sessions"]
    assert beside["locates"] >= 1 and beside["ratio"] > 0
    # the console sessions sent GET requests only, none with wait_s, ui.md section 9's reads
    console = {p for meth, p in fake.requests if p.endswith(("/points", ".png"))
               or p in ("/api/maps", "/api/jobs")}
    assert {p.rsplit("/", 1)[-1] for p in console} >= {"points", "birdseye.png", "maps", "jobs"}
    assert not any(p.endswith(("/pose", "/frames", "/image")) for _, p in fake.requests)
    assert any(e.startswith("ainex-captures") for e in res["errors"])
    assert set(res["runs"]["office_sequence"]["splits"]) == {
        "single", "halves", "truth", "per_frame", "interleaved"}
    assert json.loads(base.read_text())["metrics"] == m
    # a second run compares with the stored baseline
    with Fake(config(eta=0.1)) as fake:
        ev.main(["--url", fake.url, "--out", str(out), "--examples", str(examples),
                 "--captures", "office_sequence", "--splits", "single,halves",
                 "--baseline", str(base), "--keep", "--console-warmup-s", "0",
                 "--lists-maps", "0", "--lists-jobs", "0"])
        assert len(fake.maps) == 2  # --keep: the runs' maps stay
    res = json.loads((out / "result.json").read_text())
    assert res["baseline"] == str(base)
    assert res["metrics"]["operator.lists_latency"]["reason"] == \
        "switched off (--lists-maps 0 --lists-jobs 0)"
    assert res["metrics"]["update.readable_latency"]["baseline"]["regressed"] in (True, False)
    assert "Baseline" in (out / "summary.md").read_text()
    assert res["machine"] == {"label": "serving", "serving": True, "device": "mps"}
    assert "the serving machine, where targets" in (out / "summary.md").read_text()
    # another machine's numbers are reported separately: labelled, and never compared with the
    # serving machine's baseline; its own baseline file by default
    with Fake(config(eta=0.1)) as fake:
        ev.main(["--url", fake.url, "--out", str(out), "--examples", str(examples),
                 "--captures", "office_sequence", "--splits", "single",
                 "--baseline", str(base), "--machine", "m4max", "--console-warmup-s", "0",
                 "--lists-maps", "0", "--lists-jobs", "0",
                 "--console-session", '{"light_period_s": 1, "sessions": 3}'])
        for bad in ('{"nope": 1}', '{"sessions": 0}', "[1]", "x"):
            with pytest.raises(SystemExit, match="--console-session"):
                ev.main(["--url", fake.url, "--console-session", bad, "--captures", ""])
    res = json.loads((out / "result.json").read_text())
    assert res["machine"]["label"] == "m4max" and res["machine"]["serving"] is False
    assert "baseline" not in res and "baseline" not in res["metrics"]["locate.recall"]
    assert any("measured on machine 'serving', not 'm4max'" in e for e in res["errors"])
    assert "not the serving machine" in (out / "summary.md").read_text()
    assert res["console_sessions"]["light_period_s"] == 1
    assert res["console_sessions"]["sessions"] == 3 and res["console_sessions"]["max_points"]
    assert ev.baseline_name("serving") == "baseline_reference.json"
    assert ev.baseline_name("m4max") == "baseline_reference-m4max.json"


def test_reference_run_without_capabilities(examples: Path, tmp_path: Path) -> None:
    with Fake(config(capabilities=["O1", "O4"], eta=None)) as fake:
        with pytest.raises(SystemExit, match="unknown split bogus"):
            ev.main(["--url", fake.url, "--examples", str(examples), "--splits", "single,bogus"])
        ev.main(["--url", fake.url, "--out", str(tmp_path / "o"), "--examples", str(examples),
                 "--captures", "office_sequence", "--splits", "single"])
    res = json.loads((tmp_path / "o" / "result.json").read_text())
    m = res["metrics"]
    assert m["locate.recall"]["status"] == "not_measured"
    assert "no samples" in m["locate.recall"]["reason"]
    assert m["update.readable_latency"]["status"] != "not_measured"


def test_a_run_whose_last_job_is_rejected_and_a_commit_without_inputs_fail(
        examples: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluation.md: update.later_wins fails when the update that shows the cup gone does not
    commit; a committed job without its images' entries breaks its contract."""
    out, job, body = tmp_path / "out", ev.Runner.job, Fake.job_body

    def rejected(self: Any, paths: list[Path], **kw: Any) -> dict[str, Any]:
        got = job(self, paths, **kw)
        return {**got, "state": "rejected"} if paths[-1].name == NAMES[-1] else got

    def run() -> dict[str, Any]:
        with Fake(config()) as fake:
            ev.main(["--url", fake.url, "--out", str(out), "--examples", str(examples),
                     "--captures", "office_sequence", "--splits", "halves", "--wait-s", "0.01",
                     "--console-warmup-s", "0", "--lists-maps", "0", "--lists-jobs", "0"])
        got: dict[str, Any] = json.loads((out / "result.json").read_text())
        return got

    with monkeypatch.context() as m:
        m.setattr(ev.Runner, "job", rejected)
        res = run()
    assert res["metrics"]["update.later_wins"]["value"]["cup_struck"] == 0.0
    assert res["metrics"]["update.later_wins"]["status"] == "fail"
    assert res["contracts"]["contract.one_entry_per_image"]["violations"] == 0
    monkeypatch.setattr(Fake, "job_body", lambda self, j: {
        **(b := body(self, j)), "inputs": [] if b["state"] == "committed" else b["inputs"]})
    assert run()["contracts"]["contract.one_entry_per_image"]["violations"] == 2


def test_operator_lists_short_and_failing(examples: Path, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """Fillers the service rejects leave the lists short of their counts: the metric is not
    measured, with the counts as its reason (evaluation.md Lists); a list the service fails is
    an error, and the maps made are still deleted."""

    class Gated(ev.Runner):  # its updates carry accept_if: the fake's gate rejects NAMES[0]
        def body(self, paths: list[Path]) -> tuple[dict[str, Any], list[Any]]:
            body, parts = super().body(paths)
            return {**body, "accept_if": {}}, parts

    cap = ev.Capture("office_sequence", examples / "office_sequence")
    cam = {"fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0, "width": 64, "height": 48}
    opt = ev.Options(wait_s=0.01, lists_maps=3, lists_jobs=4)
    with Fake(config(gate_reject={NAMES[0]})) as fake:
        api = Api(fake.url, Validator(), Log())
        ran: list[ev.Runner] = []
        s = ev.Samples()
        got = ev.operator_lists(api, Gated(api, set(), cap, cam, "single", "x", opt), "fill-",
                                s, ran)
        assert {k: got[k] for k in ("maps", "jobs", "filler_maps", "house_map", "timed")} == {
            "maps": 0, "jobs": 4, "filler_maps": 4, "house_map": None, "timed": 10}
        assert got["house_map_keyframes"] is None
        assert got["not_measured"].startswith("the lists held 0 maps and 4 jobs, fewer than 50")
        assert "operator.lists_latency" not in s.values  # short lists give no samples
        assert {x.name for x in ran} == {"fill-0", "fill-1", "fill-2", "fill-cancelled"}
        assert sorted(j.state for j in fake.jobs.values()) == ["cancelled"] + ["rejected"] * 3
    out = tmp_path / "o"
    with Fake(config(fail_route="/api/maps")) as fake:
        ev.main(["--url", fake.url, "--out", str(out), "--examples", str(examples),
                 "--captures", "office_sequence", "--splits", "single", "--wait-s", "0.01",
                 "--lists-maps", "2", "--lists-jobs", "2"])
        assert set(fake.maps) == set()
    res = json.loads((out / "result.json").read_text())
    assert any(e.startswith("operator.lists_latency: ") for e in res["errors"]), res["errors"]
    assert res["metrics"]["operator.lists_latency"]["status"] == "not_measured"
    with Fake(config()) as fake:  # lists below 50 maps and 100 jobs: not measured, why stated
        ev.main(["--url", fake.url, "--out", str(out), "--examples", str(examples),
                 "--captures", "office_sequence", "--splits", "single", "--wait-s", "0.01",
                 "--lists-maps", "2", "--lists-jobs", "2", "--console-warmup-s", "0"])
    res = json.loads((out / "result.json").read_text())
    lists = res["metrics"]["operator.lists_latency"]
    assert lists["status"] == "not_measured" and lists["n"] == 0
    assert lists["reason"].startswith("the lists held 2 maps and 2 jobs, fewer than 50 and 100")
    assert res["operator_lists"]["filler_maps"] == 1 and res["operator_lists"]["max_s"] > 0
    assert not any(e.startswith("operator.lists_latency") for e in res["errors"])


def test_request_sets_recorded_and_replayed(tmp_path: Path) -> None:
    rec = tmp_path / "sets" / "e041-metric"
    cam = {"fx": 50.0, "fy": 50.0, "cx": 32.0, "cy": 24.0, "width": 64, "height": 48}
    body = {"cameras": {"cam": cam}, "frames": [
        {"name": n, "image": f"f{i}", "camera_id": "cam", "prior": {"trust": "none"}}
        for i, n in enumerate(NAMES[:2])]}
    parts = [(f"f{i}", n, jpeg(), "image/jpeg") for i, n in enumerate(NAMES[:2])]
    with Fake(config()) as fake:
        api = Api(fake.url, Validator(), Log(record_dir=rec))
        job, _ = api.call("POST", "/api/maps/m/updates", "POST updates", "Job", body=body,
                          parts=parts, ok=(202,))
        while job["state"] not in ev.TERMINAL:
            job, _ = api.call("GET", f"/api/jobs/{job['job_id']}", "GET job", "Job",
                              params={"wait_s": 1})
        api.call("POST", "/api/maps/m/locate", "POST locate", "Locate",
                 body=body, parts=parts)
        lines = (rec / "requests.jsonl").read_text().splitlines()
        assert len(lines) >= 3 and (rec / "files").is_dir()
        with (rec / "requests.jsonl").open("a") as fh:
            fh.write(json.dumps({"method": "GET", "path": "/api/maps/gone", "route": "GET map",
                                 "schema": "MapSummary", "params": None, "body": None,
                                 "parts": None, "ok": [200]}) + "\n")
        out = tmp_path / "o"
        ev.main(["--url", fake.url, "--out", str(out), "--captures", "",
                 "--requests", str(tmp_path / "sets")])
        res = json.loads((out / "result.json").read_text())
        (r,) = res["requests"]
        assert r["set"] == "e041-metric" and r["requests"] == len(lines) + 1
        assert set(r["routes"]) == {"POST updates", "POST locate"}
        assert r["errors"] and "map_not_found" in r["errors"][0]
        assert res["metrics"]["update.readable_latency"]["n"] >= 1
        assert res["metrics"]["locate.latency_idle"]["n"] == 1
        ev.main(["--url", fake.url, "--out", str(out), "--captures", "", "--requests", str(rec)])
        assert json.loads((out / "result.json").read_text())["requests"][0]["requests"] == \
            len(lines) + 1


def test_local_service_on_a_free_port(tmp_path: Path) -> None:
    script = tmp_path / "server.sh"
    script.write_text(f"""#!/bin/sh
if [ "$1" = "--stop" ]; then echo stopped >> "{tmp_path}/stops"; exit 0; fi
exec "{sys.executable}" -c '
import http.server, json, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.end_headers(); self.wfile.write(b"{{}}")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
' "$@"
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    with ev.local_service(script, timeout_s=30) as url:
        assert url.startswith("http://127.0.0.1:")
        assert ":9091" not in url
    assert (tmp_path / "stops").read_text().strip() == "stopped"
    dead = tmp_path / "dead.sh"
    dead.write_text("#!/bin/sh\nexit 3\n")
    dead.chmod(dead.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(SystemExit, match="exited with 3"), ev.local_service(dead, timeout_s=30):
        pass
    slow = tmp_path / "slow.sh"
    slow.write_text("#!/bin/sh\nexec sleep 30\n")
    slow.chmod(slow.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(SystemExit, match="no service"), ev.local_service(slow, timeout_s=0.5):
        pass


def test_main_starts_a_local_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                     examples: Path) -> None:
    with Fake(config()) as fake:
        import contextlib

        @contextlib.contextmanager
        def svc(_: Path) -> Any:
            yield fake.url

        monkeypatch.setattr(ev, "local_service", svc)
        (tmp_path / "evals").mkdir()
        (tmp_path / "evals" / ev.BASELINE).write_text("[]")  # not a result: not compared
        assert ev.main(["--examples", str(examples), "--captures", "office_sequence",
                        "--splits", "single"]) in (0, 1)
    (run,) = [p for p in (tmp_path / "evals").iterdir() if p.is_dir()]
    res = json.loads((run / "result.json").read_text())
    assert any("not a result.json" in e for e in res["errors"])


def test_images_cameras_and_splits(examples: Path) -> None:
    assert ev.jpeg_info(jpeg(64, 48)) == (64, 48, None)
    assert ev.jpeg_info(exif_jpeg(28)) == (64, 48, 28.0)
    assert ev.jpeg_info(exif_jpeg(26, big_endian=True))[2] == 26.0
    _, png = cv2.imencode(".png", np.zeros((5, 7, 3), np.uint8))
    assert ev.jpeg_info(bytes(png)) == (7, 5, None)
    for bad in (b"GIF89a", b"\xff\xd8\x00\x00", b"\xff\xd8\xff\xd9\x00\x02"):
        with pytest.raises(ValueError):
            ev.jpeg_info(bad)
    assert ev.exif_focal35(b"xx") is None
    assert ev.exif_focal35(b"II" + struct.pack("<HI", 42, 8) + struct.pack("<H", 0)) is None
    assert ev.exif_focal35(b"II" + struct.pack("<HI", 42, 100)) is None
    caps = {c.key: c for c in ev.default_captures(examples)}
    office = caps["office_sequence"]
    assert office.absent == ["cup"] and office.splits_from_truth == [[3, 3]]
    assert [p.name for p in office.frames()] == NAMES
    cam = ev.camera_of(office, exif_jpeg(28), {})
    assert cam["fx"] == pytest.approx(28 / 36 * 64)
    assert ev.camera_of(caps["ainex-captures"], jpeg(640, 480), {})["fx"] == 430.0
    assert "distortion" not in cam
    # camera/ is the one capture through a distorting lens (high_level_spec.md §11): its camera
    # carries the lens's OpenCV distortion, a valid Camera that reproduces the recorded fit
    # (focal 1392 px, division coefficient -0.524) out to the image's corners
    wide = ev.camera_of(caps["camera"], jpeg(1920, 1080), {})
    assert wide["fx"] == wide["fy"] == 1392.0 and (wide["cx"], wide["cy"]) == (960.0, 540.0)
    assert wide["distortion"] == {"model": "opencv", "coefficients": ev.CAMERA_LENS_OPENCV}
    assert Validator().errors("Camera", wide) == []
    uv = np.array([[0.0, 0.0], [1920.0, 1080.0], [1920.0, 540.0], [960.0, 0.0], [480.0, 270.0],
                   [960.0, 540.0]])
    d = (uv - [960.0, 540.0]) / 1392.0
    rays = d / (1.0 - 0.524 * np.sum(d * d, axis=1, keepdims=True))
    K = np.array([[1392.0, 0.0, 960.0], [0.0, 1392.0, 540.0], [0.0, 0.0, 1.0]])
    seen = cv2.projectPoints(np.c_[rays, np.ones(len(rays))].reshape(-1, 1, 3), np.zeros(3),
                             np.zeros(3), K, np.array(ev.CAMERA_LENS_OPENCV))[0].reshape(-1, 2)
    assert np.abs(seen - uv).max() < 0.01
    # a capture without EXIF, fx or lens is a pinhole of its field of view
    plain = ev.camera_of(ev.Capture("plain", examples, hfov_deg=90.0), jpeg(1920, 1080), {})
    assert plain["fx"] == pytest.approx(960.0) and "distortion" not in plain
    assert ev.camera_of(office, b"", {"office_sequence": {"fx": 1}}) == {"fx": 1}
    assert ev.default_captures(examples / "none")[0].absent == []
    assert ev.split(5, "single") == [[0, 1, 2, 3, 4]]
    assert ev.split(5, "halves") == [[0, 1], [2, 3, 4]] and ev.split(1, "halves") == [[0]]
    assert ev.split(3, "per_frame") == [[0], [1], [2]]
    assert ev.split(5, "interleaved") == [[0, 3], [1, 4], [2]]
    assert ev.split(2, "interleaved") == [[0], [1]]
    assert ev.split(6, "truth", [4, 4]) == [[0, 1, 2, 3], [4, 5]]
    with pytest.raises(ValueError):
        ev.split(3, "bogus")


def test_the_birdseye_image_must_show_each_footprint_where_its_metadata_says() -> None:
    """evaluation.md "Contracts": ``pixel_to_map`` agrees with the objects' footprints. A mirrored,
    turned or shifted one that keeps every object inside the image is still wrong."""
    s = 0.05
    meta = {"width": 200, "height": 160, "pixel_to_map": [[s, 0, -5.0], [0, -s, 4.0]]}
    a = {"id": 1, "label": "desk", "centre_m": [2.0, 1.5, 0.4], "size_m": [1.6, 0.6, 0.8],
         "yaw_deg": 30.0, "color": [200, 40, 40], "state": "confirmed"}
    b = {**a, "id": 2, "centre_m": [-3.0, -2.0, 0.4], "yaw_deg": 0.0, "color": [40, 200, 40]}
    objs = {"objects": [a, b, {**b, "id": 3, "centre_m": [90, 0, 0], "state": "struck"}]}
    png = birdseye_png(meta, objs, "2026-01-01T00:00:00.000Z")
    assert ev.birdseye_agrees(meta, objs, png)
    for wrong in ([[-s, 0, 5.0], [0, -s, 4.0]], [[s, 0, -5.0], [0, s, -4.0]],
                  [[s, 0, -4.5], [0, -s, 4.0]], [[0, 0, 0], [0, 0, 0]]):
        assert not ev.birdseye_agrees({**meta, "pixel_to_map": wrong}, objs, png), wrong
    assert not ev.birdseye_agrees(meta, {"objects": [{**a, "yaw_deg": 120.0}, b]}, png)
    assert not ev.birdseye_agrees(meta, {"objects": [{**a, "centre_m": [50, 0, 0]}]}, png)
    assert not ev.birdseye_agrees({**meta, "width": 199}, objs, png)
    assert not ev.birdseye_agrees(meta, objs, png[:200])  # no image is no agreement


def test_a_png_is_read_without_pillow() -> None:
    """The evaluator needs only numpy: every row filter of the format, against Pillow's reading."""
    rng = np.random.default_rng(0)
    h, w = 15, 11
    rows = b"".join(bytes([r % 5]) + rng.integers(0, 256, 3 * w, np.uint8).tobytes()
                    for r in range(h))

    def png(form: tuple[int, ...], body: bytes) -> bytes:
        def chunk(kind: bytes, b: bytes) -> bytes:
            return struct.pack(">I", len(b)) + kind + b + struct.pack(">I", zlib.crc32(kind + b))

        z = zlib.compress(body)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, *form)) \
            + chunk(b"IDAT", z[:50]) + chunk(b"IDAT", z[50:]) + chunk(b"IEND", b"")

    good = png((8, 2, 0, 0, 0), rows)
    with Image.open(io.BytesIO(good)) as img:
        assert np.array_equal(ev.png_pixels(good), np.asarray(img))
    for bad in (b"GIF89a", good[:60], png((8, 2, 0, 0, 1), rows), png((8, 2, 0, 0, 0), rows[1:]),
                png((8, 2, 0, 0, 0), b"\x05" + rows[1:])):
        with pytest.raises(ValueError):
            ev.png_pixels(bad)


def test_measures() -> None:
    s = ev.Samples()
    obj = {"id": 1, "label": "cup", "centre_m": [0, 0, 0], "state": "confirmed", "region": None}
    ev.object_ids({"objects": [obj]}, {"objects": [{**obj, "id": 2}]}, s)
    ev.object_ids({"objects": [obj]}, {"objects": [{**obj, "centre_m": [5, 0, 0]}]}, s)
    assert s.values["objects.id_stability"] == [0.0]
    # update.later_wins: the cup's box holds 4 of its points and one of the sill, then one of any
    obj = {**obj, "size_m": [0.1, 0.1, 0.2], "yaw_deg": 90.0}
    other = {**obj, "id": 3, "label": "book"}
    moved = {"objects": [{**other, "centre_m": [0.1, 0, 0]}]}
    xyz = np.array([[0, 0, z] for z in (0.0, 0.03, 0.06, 0.09, -0.09, 0.3)])
    ids = np.array([1, 1, 1, 1, 1, 0])
    clouds = [{}, {1: (xyz, ids)}, {1: (xyz[3:], np.zeros(3))}]
    ev.later_wins([{"objects": [other]}, {"objects": [obj, other]}, moved], clouds, ["cup"], s)
    assert s.values["update.later_wins#cup_struck"] == [1.0]
    assert s.values["update.later_wins#cup_points_left"] == [0.25]
    assert s.values["update.later_wins#box_centre_delta_m"] == [pytest.approx(0.1)]
    ev.later_wins([moved, moved], [{}, {}], ["cup"], s)  # the cup was never listed: failed
    # nor does a run pass whose last update did not commit, or that has one read
    ev.later_wins([{"objects": [obj]}, moved], clouds[1:], ["cup"], s, ended=False)
    ev.later_wins([{"objects": [obj]}], [{}], ["cup"], s)
    assert s.values["update.later_wins#cup_struck"] == [1.0, 0.0, 0.0, 0.0]
    renamed = {"objects": [{**obj, "label": "mug"}]}
    ev.later_wins([{"objects": [obj]}, renamed], [clouds[1], clouds[1]], ["cup"], s)
    assert s.values["update.later_wins#cup_struck"][-1] == 0.0
    placed = {"name": "a", "status": "located", "T_map_cam": []}
    out = {"name": "b", "status": "rejected", "T_map_cam": None}
    assert ev.one_entry_each(["a", "b"], [placed, out])
    assert not ev.one_entry_each(["b", "a"], [placed, out])
    assert not ev.one_entry_each(["a"], [{**placed, "T_map_cam": None}])
    few = {"frames": [{"name": n, "T_map_cam": np.eye(4).tolist()} for n in "ab"]}
    assert ev.align(few, few) is None
    line = {"frames": [{"name": str(i), "T_map_cam": np.eye(4).tolist()} for i in range(3)]}
    assert ev.align(line, line) is None  # degenerate: every centre at one point
    ev.compare_runs({"frames": few, "objects": None}, {"frames": few, "objects": None}, s)
    tri = {"frames": [{"name": str(i), "T_map_cam": t.tolist()} for i, t in
                      enumerate([pose(0), pose(1), np.eye(4)])]}
    ev.compare_runs({"frames": tri, "objects": {"objects": []}},
                    {"frames": tri, "objects": {"objects": [obj]}}, s)
    assert "objects.label_agreement" not in s.values
    grid = {"cell_m": 1.0, "regions": [{"polygon_m": [[0, 0], [2, 0], [2, 2]]}],
            "frontiers": [{"centre_m": [1, 1], "region": None}]}
    ev.region_set(grid, None, s)
    assert s.values["features.region_set"] == [0.0]
    assert ev.fmt(None) == "-" and ev.fmt({"a": 1.0}) == "a 1"


def test_targets_file_and_rules(tmp_path: Path) -> None:
    t = rt.Targets.load()
    appendix = {
        "locate.recall", "locate.median_pos_error", "locate.ambiguity_flagged",
        "locate.sigma_right_median", "locate.sigma_containment",
        "locate.sigma_tightness", "locate.sigma_tightness_bound", "update.sigma_tightness",
        "update.sigma_tightness_bound", "update.sigma_containment",
        "update.sigma_containment_kept", "scale.error_metric",
        "scale.error_camera_height", "scale.error_by_direction", "frame.shift", "update.readable_latency",
        "fusion.time_per_frame", "reads.atomic", "jobs.eta_accuracy",
        "fusion.intermediate_interval", "inputs.reason_agreement",
        "gate.warping_rejected", "gate.others_accepted", "grid.floor_plan_agreement",
        "passages.door_recall", "passages.geometry", "grid.floor_observed",
        "grid.camera_cells_free", "grid.floor_false_obstacles", "grid.unconfirmed_occupancy",
        "grid.drops", "grid.id_stability",
        "features.region_set", "grid.band_occupied", "grid.floor_height", "reads.latency",
        "objects.support_height", "objects.relations", "objects.centre_error",
        "objects.label_agreement", "objects.id_stability", "analysis.range_scan_error",
        "analysis.label_match",
        "interactive.latency_under_load", "locate.latency_idle", "update.later_wins",
        "operator.lists_latency", "operator.console_load"}
    assert set(t.metrics) == appendix  # exactly the appendix ids, no gate parameters
    assert t.param("passages.geometry", "centre_tolerance_m", 0) == 0.10
    assert t.param("nothing", "x", 7.0) == 7.0
    for bad in ([], {"parts": {}}, {"parts": {"a": {"parts": {}}}}, {"op": "==", "value": 1},
                {"op": "<=", "value": "x"}, {"op": "between", "value": 1},
                {"op": "between", "value": [2, 1]}, {"op": "between", "value": [0, "x"]}):
        with pytest.raises(ValueError):
            rt.Targets({"m": bad})  # type: ignore[dict-item]
    assert rt.reduce([1, 2], "sum") == 3 and rt.reduce([1, 3], "median") == 2
    assert rt.meets(1, "<", 2) and rt.meets(3, ">", 2) and not rt.meets(3, "<=", 2)
    parts = {"parts": {"a": {"op": "<=", "value": 1}, "b": {"op": ">=", "value": 1}}}
    assert rt.judge(None, None) == "no_samples" and rt.judge(1.0, None) == "no_target"
    assert rt.judge(None, {"info": True}) == "no_samples"
    assert rt.judge({"a": 0.5, "b": None}, parts) == "no_samples"
    assert rt.judge(1.0, parts) == "no_samples"
    assert rt.judge({"a": 0.5}, {"op": "<=", "value": 1}) == "no_samples"
    tg = rt.Targets({"lat": {"op": "<=", "value": 2, "tolerance_abs": 0.5},
                     "share": {"op": ">=", "value": 0.9}, "c": parts},
                    {"tolerance_rel": 0.1})
    res = {"lat": {"value": 2.0}, "share": {"value": 0.5}, "c": {"value": {"a": 2.0, "b": 2.0}},
           "x": {"value": 1.0}, "mixed": {"value": {"a": 1}}}
    base = {"lat": {"value": 1.0}, "share": {"value": 0.9}, "c": {"value": {"a": 0.5, "b": 2.0}},
            "mixed": {"value": 1.0}}
    cmp = rt.compare(res, base, tg)
    assert cmp["lat"]["regressed"] and cmp["share"]["regressed"] and cmp["c"]["regressed"]
    assert not cmp["mixed"]["regressed"] and "x" not in cmp
    assert not rt.worse("lat", float("nan"), 1.0, tg.get("lat"))
    band = {"op": "between", "value": [0.3, 1.5]}
    assert rt.meets(0.3, "between", [0.3, 1.5]) and not rt.meets(1.6, "between", [0.3, 1.5])
    assert rt.judge(1.0, band) == "pass" and rt.judge(0.2, band) == "fail"
    assert rt.worse("b", 2.0, 1.6, band) and not rt.worse("b", 1.0, 1.6, band)
    assert rt.worse("b", 0.1, 0.2, band)


def test_console_load_defaults_time_from_the_sessions_start_at_least_5_times() -> None:
    """evaluation.md "Console load": at least 5 timings on each side, and the with-sessions
    timings start when the sessions start (no warm-up by default)."""
    assert ev.Options().console_repeats >= 5 and ev.Options().console_warmup_s == 0.0
    assert ev.parse_args([]).console_warmup_s == 0.0


def test_update_beside_sessions_gives_its_own_under_load_ratio() -> None:
    """evaluation.md "While an update runs": the locates of the update beside the console
    sessions give that update's own ratio sample, not pooled with the other updates'."""
    r = ev.Runner.__new__(ev.Runner)
    r.s = ev.Samples()
    r.idle_locate, r.busy_locate, r.session_locate = [1.0, 1.0, 1.0], [1.0] * 9, [3.0, 3.0]
    r.idle_dry, r.busy_dry = [], []
    assert r.under_load_ratios() == {"locates": 2, "ratio": 3.0, "median_s": 3.0, "p90_s": 3.0}
    # pooled, the slow update would have hidden behind the median of the others (1.0)
    assert r.s.values["interactive.latency_under_load#ratio"] == [1.0, 3.0]
    assert r.s.values["interactive.latency_under_load#abs_s@beside_sessions"] == [3.0]
    r.s, r.session_locate = ev.Samples(), []
    assert r.under_load_ratios() is None
    assert r.s.values == {"interactive.latency_under_load#ratio": [1.0]}
    r.s, r.idle_locate = ev.Samples(), []
    assert r.under_load_ratios() is None and not r.s.values
    # without idle locates the update beside the sessions still gives its own abs_s
    r.session_locate = [2.0]
    assert r.under_load_ratios() == {"locates": 1, "ratio": None, "median_s": 2.0, "p90_s": 2.0}
    assert r.s.values == {"interactive.latency_under_load#abs_s@beside_sessions": [2.0]}
    # O10 (high_level_spec.md §12): the dry runs during updates give their own ratio sample
    r.s, r.session_locate, r.idle_dry, r.busy_dry = ev.Samples(), [], [0.5, 0.5], [1.5]
    assert r.under_load_ratios() is None
    assert r.s.values == {"interactive.latency_under_load#ratio": [3.0]}


def test_under_load_abs_s_is_judged_per_group() -> None:
    """evaluation.md "While an update runs" (R1571): abs_s is the p90 over the updates without
    sessions and, on its own, over each update beside them; the larger is judged."""
    t = ev.Targets({"interactive.latency_under_load": {"parts": {
        "ratio": {"op": "<=", "value": 3.0}, "abs_s": {"op": "<=", "value": 2.0}}}})
    key, beside = "interactive.latency_under_load#abs_s", ev.GROUPED[
        "interactive.latency_under_load#abs_s"]

    def judged(s: ev.Samples) -> dict:
        return ev.metrics(s, t, {"O5"})["interactive.latency_under_load"]

    s = ev.Samples()
    s.add("interactive.latency_under_load#ratio", 1.0)
    for x in [0.5] * 40:  # many fast locates of the updates without sessions
        s.add(key, x)
    s.add(beside, 2.5)  # the update beside the sessions, alone: slow
    m = judged(s)
    assert m["value"]["abs_s"] == 2.5 and m["status"] == "fail" and m["n"] == 42
    # both groups' values are stated beside the judged one
    assert m["groups"] == {"abs_s": {"without_sessions": 0.5, "beside_sessions": [2.5]}}
    assert "groups" not in ev.metrics(s, ev.Targets({"frame.shift": {"parts": {
        "pos_m": {"op": "<=", "value": 1.0}}}}), {"O5"})["frame.shift"]
    # pooled, its few slow locates would have vanished in the p90 of all
    assert ev.reduce([0.5] * 40 + [2.5] * 3, "p90") < 2.0
    s.values[beside] = [0.1]  # the pooled group is the worse one
    assert judged(s)["value"]["abs_s"] == 0.5
    s.values.pop(key)  # only the update beside the sessions timed locates
    assert judged(s)["value"]["abs_s"] == 0.1
    assert ev.grouped(ev.Samples(), key, "p90") is None
    assert ev.grouped(s, "frame.shift#pos_m", "median") is None  # not a grouped part


def facing(h_deg: float, z_rot_deg: float = 0.0) -> np.ndarray:
    """A camera at (1, 2, 1) looking level at heading ``h_deg`` (to the left of +x), turned on
    its optical axis by ``z_rot_deg`` (a tilt-free disturbance that keeps the heading)."""
    h = np.radians(h_deg)
    fwd = np.array([np.cos(h), np.sin(h), 0.0])
    right = np.array([np.sin(h), -np.cos(h), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    a = np.radians(z_rot_deg)
    T = np.eye(4)
    T[:3, :3] = np.c_[np.cos(a) * right + np.sin(a) * down,
                      -np.sin(a) * right + np.cos(a) * down, fwd]
    T[:3, 3] = [1.0, 2.0, 1.0]
    return T


def test_ainex_headings_from_file_names() -> None:
    """evaluation.md "Reference captures": ainex-captures measures turning in place with the
    headings its file names encode (README "The ainex-captures file names")."""
    h = ev.ainex_heading
    assert h("001_bootstrap_level.jpg") == 0.0
    assert h("002_bootstrap_side1_level.jpg") == h("003_bootstrap_side2_level.jpg") == 0.0
    assert h("005_bootstrap_left015_up.jpg") == 15.0
    assert h("008_bootstrap_left030_side_level.jpg") == 30.0
    assert h("026_left_210_down.jpg") == 210.0
    assert h("029_right_to_200_level.jpg") == 200.0
    assert h("053_right_to_000_level.jpg") == 0.0
    assert h("078_right_150_level.jpg") == -150.0
    for bad in ("001_bootstrap.jpg", "01_left_060_level.jpg", "011_left_60_level.jpg",
                "011_up_060_level.jpg", "011_left_060_side.jpg", "011_left_060_level.png"):
        with pytest.raises(ValueError, match="not an ainex-captures name"):
            h(bad)
    # every name of the repository's capture follows the grammar; the same-heading pairs agree
    real = ev.default_captures()[1]
    assert real.key == "ainex-captures" and real.heading is h
    names = {p.name[:3]: p.name for p in real.frames()}
    assert len(names) == 79
    for a, b in real.same_heading:
        assert ev.wrap_deg(h(names[a]) - h(names[b])) == 0.0
    # the measurement: map yaws against the commanded headings, up to one offset
    rows = [{"name": "001_bootstrap_level.jpg", "T_map_cam": facing(40.0).tolist()},
            {"name": "026_left_210_level.jpg", "T_map_cam": facing(250.0, 20.0).tolist()},
            {"name": "053_right_to_000_level.jpg", "T_map_cam": facing(43.0).tolist()},
            {"name": "063_right_060_level.jpg", "T_map_cam": facing(-20.0).tolist()}]
    got = ev.headings({"frames": rows}, h, ev.AINEX_SAME_HEADING)
    assert got is not None and got["keyframes"] == 4
    assert got["max_error_deg"] == pytest.approx(2.25, abs=1e-3)
    assert got["median_error_deg"] == pytest.approx(0.75, abs=1e-3)
    assert got["same_heading"] == {"001/053": 3.0, "026/078": None}
    assert ev.headings({"frames": []}, h, []) is None
    assert ev.map_yaw_deg(facing(-170.0)) == pytest.approx(-170.0)
    assert ev.wrap_deg(190.0) == -170.0 and ev.wrap_deg(-180.0) == -180.0


def test_camera_names_follow_their_grammar(examples: Path, tmp_path: Path) -> None:
    """README "The camera file names": img_NNN_pPP_<tilt>.jpg; every name of the repository's
    capture follows it, and a name off it ends the capture's part with an error."""
    n = ev.camera_name
    assert n("img_009_p03_floor.jpg") == (9, 3, "floor")
    assert n("img_044_p11_high.jpg") == (44, 11, "high")
    for bad in ("img_09_p03_floor.jpg", "img_009_p3_floor.jpg", "img_009_p03_top.jpg",
                "img_009_p03_mid.png", "009_p03_mid.jpg", "img_009_03_mid.jpg"):
        with pytest.raises(ValueError, match="not a camera name"):
            n(bad)
    real = ev.default_captures()[2]
    assert real.key == "camera" and real.parse is n and real.heading is None
    assert len([n(p.name) for p in real.frames()]) == 36
    assert ev.default_captures()[1].parse is ev.ainex_heading
    folder = examples / "camera"
    folder.mkdir()
    (folder / "img_009_p03_floor.jpg").write_bytes(jpeg(1920, 1080))
    (folder / "img_010_p03.jpg").write_bytes(jpeg(1920, 1080))
    with Fake(Config(truth={}, capabilities=["O1", "O4"], eta=None)) as fake:
        ev.main(["--url", fake.url, "--out", str(tmp_path / "bad"), "--examples",
                 str(examples), "--captures", "camera", "--splits", "single"])
    bad = json.loads((tmp_path / "bad" / "result.json").read_text())
    assert bad["runs"] == {}
    assert any("img_010_p03.jpg: not a camera name" in e for e in bad["errors"])


def test_reference_run_measures_turning_in_place(examples: Path, tmp_path: Path) -> None:
    """The ainex-captures run reports its keyframes' heading errors against the file names (in
    result.json and summary.md); a name off the grammar ends the capture's part with an
    error."""
    folder = examples / "ainex-captures"
    (folder / "001_bootstrap_level.jpg").unlink()
    heads = {"001_bootstrap_level.jpg": 0.0, "011_left_060_level.jpg": 60.0,
             "023_left_180_up.jpg": 180.0, "053_right_to_000_level.jpg": 0.0,
             "063_right_060_down.jpg": -60.0}
    for n in heads:
        (folder / n).write_bytes(jpeg(640, 480))
    truth = {n: facing(v) for n, v in heads.items()}
    with Fake(Config(truth=truth, capabilities=["O1", "O4"], eta=None)) as fake:
        ev.main(["--url", fake.url, "--out", str(tmp_path / "o"), "--examples", str(examples),
                 "--captures", "ainex-captures", "--splits", "single"])
        (folder / "099_spin_level.jpg").write_bytes(jpeg(640, 480))
        ev.main(["--url", fake.url, "--out", str(tmp_path / "bad"), "--examples",
                 str(examples), "--captures", "ainex-captures", "--splits", "single"])
    res = json.loads((tmp_path / "o" / "result.json").read_text())
    turned = res["runs"]["ainex-captures"]["splits"]["single"]["headings"]
    assert turned["keyframes"] == len(heads)
    assert turned["median_error_deg"] == pytest.approx(0.0, abs=1e-3)
    assert turned["max_error_deg"] == pytest.approx(0.0, abs=1e-3)
    assert turned["same_heading"] == {"001/053": 0.0, "026/078": None}
    assert not res["errors"]
    assert "| ainex-captures | single | 5 |" in (tmp_path / "o" / "summary.md").read_text()
    bad = json.loads((tmp_path / "bad" / "result.json").read_text())
    assert bad["runs"] == {}
    assert any("099_spin_level.jpg: not an ainex-captures name" in e for e in bad["errors"])
