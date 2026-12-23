"""The external multi-view engines (README "External multi-view engines"), with an engine made up
here: the pinned checkout's verification, the server's slot around the engine's process (a real
one: ``server/runners/launch.py`` in this interpreter), the client's typed failure, and the
registration of camera-only frames through it, with MapAnything behind it."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import runpy
import subprocess
import sys
import threading
import time
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from oh_my_slam.client import protocol as p
from oh_my_slam.core import multiview_engines as me
from oh_my_slam.core.errors import MultiviewEngineError, ServerUnavailableError
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import register_ma
from oh_my_slam.reconstruction.multiview import run_joint
from oh_my_slam.server import models
from oh_my_slam.server.app import ServerState, create_app
from oh_my_slam.server.gpu_worker import BULK, INTERACTIVE, CpuFinish, GpuWorker, WorkerStoppedError
from oh_my_slam.server.models import multiview_external as mx
from oh_my_slam.server.runners import launch
from oh_my_slam.service import backend as be
from oh_my_slam.service import focal_check, prior_first
from oh_my_slam.service.errors import ApiError
from tests.fakes.fake_torch import installed, make_torch
from tests.fakes.service import FakeBackend
from tests.synth.room import base_pose
from tests.unit.test_cov_client import served
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import CAM, dry
from tests.unit.test_service_prior_first import client as _client  # noqa: F401
from tests.unit.test_service_register_ma import _stored, ma_frames

K = Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240)
NAME = "test-joint"
RUNNER = '''
import time
import numpy as np
import fakejoint

def load(weights, device):
    assert open(weights[0]).read() == "weights" and device == "cpu"
    return fakejoint.MODEL

def run(model, images, device):
    if model == "slow" or "slow" in images[0].rsplit("/", 1)[-1]:
        time.sleep(60)
    if "bad" in images[0].rsplit("/", 1)[-1]:
        raise ValueError("a bad view")
    if "crash" in images[0].rsplit("/", 1)[-1]:
        print("some last words", flush=True)
        import os
        os._exit(7)
    n = len(images)
    d = np.full((12, 16), 2.0)
    d[0, 0], d[0, 1] = np.nan, -1.0
    focals = [9.0, np.nan, 0.0, 9.0, 9.0, 9.0][:n]
    return [np.eye(4)] * n, [d] * n, [(20.0, 20.0, 0.0, 10.0)] * n, focals
'''


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> me.Engine:
    """``test-joint``: its manifest, runner, checkout, environment and weights."""
    home, hub, manifests, runners = (tmp_path / x for x in ("home", "hub", "engines", "runners"))
    pkg = home / "tj" / "repo" / "fakejoint"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("MODEL = 'model'\n")
    git = ["git", "-C", str(pkg.parent), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    py = home / "tj" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    # this environment's interpreter: a link would leave the environment (no NumPy)
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    hub.mkdir()
    (hub / "w.bin").write_text("weights")
    manifests.mkdir()
    (manifests / f"{NAME}.json").write_text(json.dumps({
        "title": "Test Joint", "licence": "none", "folder": "tj", "repo": "repo",
        "package": "fakejoint", "commit": head, "source_sha256": me.source_digest(pkg),
        "weights": [{"path": "w.bin", "sha256": hashlib.sha256(b"weights").hexdigest()}],
        "max_views": 6, "overlap": 3, "timeout_s": 30}))
    runners.mkdir()
    (runners / "launch.py").symlink_to(launch.__file__)
    (runners / "run_test_joint.py").write_text(RUNNER)
    monkeypatch.setattr(me, "MANIFESTS", manifests)
    monkeypatch.setattr(mx, "RUNNERS", runners)
    monkeypatch.setenv(me.HOME_ENV, str(home))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv(me.NONE_ENGINE_ENV, NAME)
    e = me.selected()
    assert e is not None
    return e


# -- the manifest ------------------------------------------------------------------------------


def test_every_manifest_pins_its_engine_and_has_a_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", "/hf")
    monkeypatch.delenv(me.HOME_ENV, raising=False)
    assert me.names()
    for name in me.names():
        e = me.load(name)
        assert len(e.commit) == 40 and len(e.source_sha256) == 64
        assert e.weights and all(len(w.sha256) == 64 for w in e.weights)
        assert all(f.is_relative_to("/hf/hub") for f in e.weight_files())
        assert e.home == Path(me.DEFAULT_HOME).expanduser() / e.folder
        assert 0 < e.overlap < e.max_views and e.timeout_s < 900  # the client's timeout
        assert (mx.RUNNERS / f"run_{name.replace('-', '_')}.py").is_file()
        assert (me.MANIFESTS / f"{name}.txt").is_file()  # its environment's versions
    monkeypatch.setenv(me.NONE_ENGINE_ENV, "mapanything")
    assert me.selected() is None and me.preferred() is None


def test_the_default_engine_is_used_where_it_is_installed(
        engine: me.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """``DEFAULT_NONE_ENGINE`` is the one switch: an external engine where it is installed, else
    MapAnything; a name in the environment is taken as it is."""
    monkeypatch.delenv(me.NONE_ENGINE_ENV)
    monkeypatch.setattr(me, "DEFAULT_NONE_ENGINE", me.MAPANYTHING)  # every engine opt-in
    assert me.none_engine() == me.MAPANYTHING and me.selected() is me.preferred() is None
    monkeypatch.setattr(me, "DEFAULT_NONE_ENGINE", NAME)
    assert me.none_engine() == NAME and me.selected() == me.preferred() == engine
    engine.weight_files()[0].unlink()
    assert me.none_engine() == me.MAPANYTHING and me.selected() is None
    assert me.preferred() == engine  # the server says what is wrong with it
    monkeypatch.setenv(me.NONE_ENGINE_ENV, NAME)
    assert me.none_engine() == NAME and me.selected() == engine
    monkeypatch.setenv(me.NONE_ENGINE_ENV, "geometric")
    assert me.none_engine() == "geometric" and me.selected() is None


def test_an_engine_is_verified_against_its_pins(engine: me.Engine) -> None:
    engine.verify()
    weights = engine.weight_files()[0]
    weights.write_text("other")
    with pytest.raises(me.EngineUnavailableError, match=r"w\.bin has the SHA-256"):
        engine.verify()
    src = engine.checkout / "fakejoint" / "__init__.py"
    src.write_text("MODEL = 'changed'\n")
    with pytest.raises(me.EngineUnavailableError, match="sources of fakejoint"):
        engine.verify()
    git = ["git", "-C", str(engine.checkout), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "commit", "-qam", "y"], check=True)
    with pytest.raises(me.EngineUnavailableError, match="the checkout is at commit"):
        engine.verify()
    weights.unlink()
    with pytest.raises(me.EngineUnavailableError, match=r"w\.bin is missing"):
        engine.verify()


# -- the engine's process ------------------------------------------------------------------------


def test_the_launcher_answers_or_reports_the_error(engine: me.Engine, tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    runner = str(mx.RUNNERS / "run_test_joint.py")
    req, res = tmp_path / "q.json", tmp_path / "r.json"
    ask = {"images": ["a", "b"], "repo": str(engine.checkout), "device": "cpu",
           "weights": [str(w) for w in engine.weight_files()], "out_dir": str(tmp_path)}
    req.write_text(json.dumps(ask))
    assert launch.main([runner, str(req), str(res)]) == 0
    got = json.loads(res.read_text())
    assert len(got["views"]) == 2 and got["views"][1]["grid_to_image"] == [20.0, 20.0, 0.0, 10.0]
    # its own focal length in pixels of the image (20 a sample), when it is one
    assert [v["fx_px"] for v in got["views"]] == [180.0, None]
    d = np.load(got["views"][1]["depth"])
    assert d.dtype == np.float32 and d[0, 0] == d[0, 1] == 0.0 and d[1, 1] == 2.0
    req.write_text(json.dumps({**ask, "images": ["bad"]}))
    monkeypatch.setattr(sys, "argv", ["launch.py", runner, str(req), str(res)])
    with pytest.raises(SystemExit) as done:  # as the server starts it
        runpy.run_path(launch.__file__, run_name="__main__")
    assert done.value.code == 1
    assert json.loads(res.read_text()) == {"error": "ValueError: a bad view"}


def test_the_engine_s_metal_queue_is_kept_short() -> None:
    """The launcher waits for the device after each heavy operation on MPS, so little of the
    engine's work goes on once its process is suspended; elsewhere it does nothing."""
    torch = make_torch(mps_available=True)
    torch.mps.synchronize = lambda: torch.calls.append(("synchronize",))
    overrides = types.ModuleType("torch.overrides")

    class Mode:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> None:
            pass

    overrides.TorchFunctionMode = Mode  # type: ignore[attr-defined]
    with installed({"torch": torch, "torch.overrides": overrides}):
        with launch.short_queue("cpu"):
            pass
        with launch.short_queue("mps") as mode:
            def linear(x: int, by: int = 1) -> int:
                return x * by

            assert mode.__torch_function__(linear, (), (3,), {"by": 2}) == 6
            assert torch.calls == [("synchronize",)]
            assert mode.__torch_function__(abs, (), (-3,)) == 3
            assert len(torch.calls) == 1


def test_the_launcher_ends_with_its_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch, "PARENT_CHECK_S", 0.0)
    parents = iter([5, 5, 1])
    ended: list[int] = []
    monkeypatch.setattr(os, "getppid", lambda: next(parents))
    monkeypatch.setattr(os, "_exit", ended.append)
    launch.watch_parent(5)
    assert ended == [1]


# -- the server's slot ---------------------------------------------------------------------------


class _MapAnything:
    name = "MapAnything (test)"
    loads: list[str] = []  # noqa: RUF012

    def load(self, device: str) -> None:
        _MapAnything.loads.append(device)

    def run(self, req: p.MultiviewRequest) -> dict[str, Any]:
        return {"views": [], "timings": {}}


@pytest.fixture
def slot(engine: me.Engine, monkeypatch: pytest.MonkeyPatch) -> mx.ExternalMultiview:
    monkeypatch.setattr(mx, "MapAnythingMultiview", _MapAnything)
    _MapAnything.loads = []
    a = models.build_registry().adapters["multiview"]
    assert isinstance(a, mx.ExternalMultiview)
    a.load("cpu")
    a.warmup()
    return a


def _ask(tmp_path: Path, names: list[str], **kw: Any) -> p.MultiviewRequest:
    for n in names:
        (tmp_path / n).touch()
    return p.MultiviewRequest(**{"engine": NAME, "image_paths": [str(tmp_path / n) for n in names], "out_dir": str(tmp_path / "o"),
                                 "intrinsics": [K.K().tolist()] * len(names), **kw})


def _joint(slot: mx.ExternalMultiview, req: p.MultiviewRequest) -> dict[str, Any]:
    part = slot.run(req)
    assert isinstance(part, CpuFinish)  # the device thread does not wait for the process
    return part.finish()


def test_the_slot_runs_the_engine_in_its_own_process(slot: mx.ExternalMultiview, tmp_path: Path
                                                     ) -> None:
    assert slot.detail is not None and "on demand" in slot.detail
    got = p.MultiviewResponse.model_validate(_joint(slot, _ask(tmp_path, ["a", "b"])))
    assert got.engine == NAME and len(got.views) == 2 and _MapAnything.loads == []
    v = got.views[0]
    # our intrinsics on the depth's grid (20 px a sample, 10 rows cropped), never the engine's
    assert v.intrinsics == [[8.0, 0.0, 8.0], [0.0, 8.0, 5.5], [0.0, 0.0, 1.0]]
    assert (v.width, v.height) == (16, 12) and v.fx_px == 180.0


def test_mapanything_alone_is_loaded_on_demand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                               ) -> None:
    monkeypatch.setenv("OH_MY_SLAM_NONE_ENGINE", "mapanything")
    monkeypatch.setattr(mx, "MapAnythingMultiview", _MapAnything)
    _MapAnything.loads = []
    a = models.build_registry().adapters["multiview"]
    a.load("cpu")
    assert (a.name, a.detail, _MapAnything.loads) == ("MapAnything (test)", "on demand", [])
    a.run(_ask(tmp_path, ["a"], engine=p.MAPANYTHING))
    assert _MapAnything.loads == ["cpu"]
    with pytest.raises(mx.EngineFailedError, match="runs mapanything, not loopmap"):
        a.run(_ask(tmp_path, ["a"], engine="loopmap"))


def test_mapanything_is_loaded_on_demand_and_released(slot: mx.ExternalMultiview, tmp_path: Path
                                                      ) -> None:
    ma = _ask(tmp_path, ["a"], engine=p.MAPANYTHING)
    slot.run(ma)
    slot.run(ma)
    assert _MapAnything.loads == ["cpu"] and slot.fallback_loaded
    slot.device = "mps"
    torch = make_torch(mps_available=True)
    with installed({"torch": torch}):
        slot.run(_ask(tmp_path, ["a"]))
    assert torch.calls == [("empty_cache",)] and not slot.fallback_loaded
    slot.run(ma)
    assert _MapAnything.loads == ["cpu", "mps"]


def test_every_failure_of_the_engine_is_typed(slot: mx.ExternalMultiview, tmp_path: Path) -> None:
    for names, why in ((["bad"], "a bad view"), (["crash"], "code 7: some last words"),
                       (["a"] * 7, "takes 6 at most")):
        with pytest.raises(mx.EngineFailedError, match=why):
            _joint(slot, _ask(tmp_path, names))
    with pytest.raises(mx.EngineFailedError, match="needs every view's intrinsics"):
        _joint(slot, _ask(tmp_path, ["a"], intrinsics=None))
    with pytest.raises(mx.EngineFailedError, match="runs test-joint, not other"):
        slot.run(_ask(tmp_path, ["a"], engine="other"))
    slot.engine = me.Engine(**{**slot.engine.__dict__, "timeout_s": 0.3})
    with pytest.raises(mx.EngineFailedError, match="no answer after"):
        _joint(slot, _ask(tmp_path, ["slow"]))


@pytest.mark.parametrize("broken", ["environment", "answer", "depth", "view", "image"])
def test_an_engine_that_cannot_start_or_be_read_fails_and_a_missing_image_does_not(
        slot: mx.ExternalMultiview, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        broken: str) -> None:
    """The environment removed after the server started, an answer cut short, without its depth
    or without a field: the engine's failure (``MULTIVIEW_ENGINE``, so MapAnything takes over),
    never a bad request. An image that does not exist is one."""
    req = _ask(tmp_path, ["a"])
    worker = GpuWorker()
    worker.start()
    state, http = _serving(slot, worker)
    # verified by the server's start; then it breaks
    if broken == "environment":
        slot.engine.python.unlink()
    elif broken == "image":
        (tmp_path / "a").unlink()
    else:
        real = mx.subprocess.Popen

        def popen(cmd: list[str], **kw: Any) -> Any:
            proc = real(cmd, **kw)
            proc.wait()
            got = Path(cmd[-1])
            if broken == "answer":
                got.write_text(got.read_text()[:20])
            elif broken == "depth":
                Path(json.loads(got.read_text())["views"][0]["depth"]).unlink()
            else:
                got.write_text(json.dumps({"views": [{}], "load_s": 0.0, "wall_s": 0.0}))
            return proc

        monkeypatch.setattr(mx.subprocess, "Popen", popen)
    try:
        r = http.post(p.ROUTE_MULTIVIEW, json=req.model_dump())
    finally:
        worker.stop()
        state.cpu_pool.shutdown()
    want = (400, "FileNotFoundError") if broken == "image" else (500, p.MULTIVIEW_ENGINE)
    assert (r.status_code, r.json()["error"]) == want, r.json()
    assert not slot._one.locked()


def test_a_cancel_and_a_stopping_server_end_the_process(slot: mx.ExternalMultiview,
                                                        tmp_path: Path) -> None:
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / p.CANCEL_FILE).touch()
    with pytest.raises(mx.EngineFailedError, match="cancelled"):
        _joint(slot, _ask(tmp_path, ["slow"]))
    (tmp_path / "o" / p.CANCEL_FILE).unlink()
    reg = models.Registry()
    reg.add(slot)
    reg.add(type("Plain", (), {"key": "plain"})())
    threading.Timer(0.5, reg.close).start()
    t = time.monotonic()
    with pytest.raises(WorkerStoppedError):  # no failure of the engine: nothing takes over
        _joint(slot, _ask(tmp_path, ["slow"]))
    assert time.monotonic() - t < 20
    slot._proc = None
    slot.close()  # nothing runs


def _serving(slot: mx.ExternalMultiview, worker: GpuWorker) -> tuple[ServerState, TestClient]:
    reg = models.Registry()
    reg.add(slot)
    worker.submit(reg.load_all, "cpu").result(timeout=10)
    state = ServerState(registry=reg, worker=worker, loading=False)
    return state, TestClient(create_app(state))


def _wait_for(done: Any) -> None:
    end = time.monotonic() + 20
    while not done():
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.mark.parametrize("queued", ["device", "threads", "process"])
@pytest.mark.parametrize("stop", [False, True])
def test_a_queued_call_ends_within_a_second_of_its_cancel_or_the_stop(
        slot: mx.ExternalMultiview, tmp_path: Path, queued: str, stop: bool) -> None:
    """inference.md: cancellation is checked at least once per second, including while queued:
    behind another request of the device thread, of the CPU threads, of the engine's process."""
    worker = GpuWorker()
    worker.start()
    state, http = _serving(slot, worker)
    hold = threading.Event()
    if queued == "device":
        worker.submit(hold.wait)
    elif queued == "threads":
        for _ in range(2):
            state.cpu_pool.submit(hold.wait)
    else:
        slot._one.acquire()
    got: list[httpx.Response] = []
    call = threading.Thread(target=lambda: got.append(
        http.post(p.ROUTE_MULTIVIEW, json=_ask(tmp_path, ["a"]).model_dump())))
    try:
        call.start()
        time.sleep(0.7)  # it waits, whatever is polled
        assert not got
        t = time.monotonic()
        if stop:
            state.stopping = True
            state.registry.close()
        else:
            (tmp_path / "o").mkdir(exist_ok=True)
            (tmp_path / "o" / p.CANCEL_FILE).touch()
        call.join(10)
        assert time.monotonic() - t < 2 and slot._proc is None  # never started
        assert (got[0].status_code, got[0].json()["error"]) == (
            (503, "server stopping") if stop else (500, p.MULTIVIEW_ENGINE))
    finally:
        hold.set()
        if queued == "process":
            slot._one.release()
        worker.stop()
        state.cpu_pool.shutdown()


def test_a_cancelled_or_killed_process_is_reaped(slot: mx.ExternalMultiview, tmp_path: Path
                                                 ) -> None:
    """The process ends with the cancel, within a second; one killed from outside is a failure
    of the engine."""
    worker = GpuWorker()
    worker.start()
    state, http = _serving(slot, worker)
    try:
        for kill in (True, False):
            slot._proc = None
            got: list[httpx.Response] = []
            call = threading.Thread(target=lambda got=got: got.append(
                http.post(p.ROUTE_MULTIVIEW, json=_ask(tmp_path, ["slow"]).model_dump())))
            call.start()
            _wait_for(lambda: slot._proc is not None)
            proc = slot._proc
            assert proc is not None
            if kill:
                proc.kill()
            else:
                (tmp_path / "o" / p.CANCEL_FILE).touch()
            call.join(5)
            assert proc.returncode is not None and got[0].status_code == 500
            assert ("ended with code -9" if kill else "cancelled") in got[0].json()["detail"]
    finally:
        worker.stop()
        state.cpu_pool.shutdown()


def _suspended(pid: int) -> bool:
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                          check=False).stdout.startswith("T")


@pytest.mark.parametrize("end", ["cancel", "stop", "timeout", "none"])
def test_a_suspended_process_ends_with_its_call(slot: mx.ExternalMultiview, tmp_path: Path,
                                                end: str) -> None:
    """An interactive request suspends the engine's process (server/turns.py); a cancel, the
    server's stop and the timeout end it all the same, and its time suspended is not the
    engine's: a call whose limit it outlasts still answers."""
    limit = 1.0 if end == "timeout" else 5.0
    slot.engine = me.Engine(**{**slot.engine.__dict__, "timeout_s": limit})
    worker = GpuWorker()
    worker.start()
    state, http = _serving(slot, worker)
    got: list[httpx.Response] = []
    names = ["a"] if end == "none" else ["slow"]
    call = threading.Thread(target=lambda: got.append(
        http.post(p.ROUTE_MULTIVIEW, json=_ask(tmp_path, names).model_dump())))
    try:
        with state.turn(INTERACTIVE), state.turn(BULK):
            call.start()
            _wait_for(lambda: slot._proc is not None and _suspended(slot._proc.pid))
            proc = slot._proc
            assert proc is not None
            t = time.monotonic()
            if end == "cancel":
                (tmp_path / "o" / p.CANCEL_FILE).touch()
            elif end == "stop":
                state.stopping = True
                state.registry.close()
            if end != "none":
                call.join(20)
                assert time.monotonic() - t < (10 if end == "timeout" else 2)
        call.join(20)
        assert proc.returncode is not None
        assert got[0].status_code == {"none": 200, "stop": 503}.get(end, 500)
        if end == "timeout":
            assert "no answer after 1 s" in got[0].json()["detail"]
            assert slot.turns.paused_s >= 1.0
    finally:
        worker.stop()
        state.cpu_pool.shutdown()


def test_the_client_gives_focal_lengths_of_the_original_image_and_stops_waiting(
        tmp_path: Path) -> None:
    from PIL import Image

    sock, big, small = tmp_path / "s.sock", tmp_path / "big.jpg", tmp_path / "small.jpg"
    sock.touch()
    Image.new("RGB", (4000, 3000)).save(big)
    Image.new("RGB", (320, 240)).save(small)
    sizes: list[int] = []

    def answer(r: httpx.Request) -> httpx.Response:
        paths = json.loads(r.content)["image_paths"]
        for i in paths:
            with Image.open(i) as im:
                sizes.append(im.width)
        v = {"pose": np.eye(4).tolist(), "intrinsics": np.eye(3).tolist(), "width": 4, "height": 3}
        return httpx.Response(200, json={"engine": NAME, "views": [
            {**v, "fx_px": 0.7 * sizes[0]}, {**v, "fx_px": 200.0}, v]})

    got = run_joint(NAME, [big, small, big], tmp_path, [K] * 3, served(sock, answer))
    assert sizes[0] < 4000 and sizes[1] == 320
    assert got[0].fx_px == pytest.approx(2800.0) and got[1].fx_px == 200.0
    assert got[2].fx_px is None
    (tmp_path / p.CANCEL_FILE).touch()
    with pytest.raises(MultiviewEngineError, match="cancelled while the server was busy"):
        run_joint(NAME, [small], tmp_path, [K], served(sock, lambda _: httpx.Response(
            503, json={"error": "busy"})))


def test_a_missing_engine_leaves_the_server_ready_and_answers_typed(
        engine: me.Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the server and the client: the typed error, the health's detail, and a server
    without the engine (it answers with MapAnything: found out, not taken for the engine's)."""
    engine.weight_files()[0].unlink()
    monkeypatch.setattr(mx, "MapAnythingMultiview", _MapAnything)
    _MapAnything.loads = []
    reg = models.Registry()
    reg.add(mx.ExternalMultiview(engine))
    worker = GpuWorker()
    worker.start()
    try:
        worker.submit(reg.load_all, "cpu").result(timeout=10)
        http = TestClient(create_app(ServerState(registry=reg, worker=worker, loading=False)))
        h = http.get(p.ROUTE_HEALTH).json()
        assert h["status"] == "ready" and "missing" in h["models"]["multiview"]["detail"]
        assert h["models"]["multiview"]["detail"].startswith("MapAnything (test) answers")
        assert _MapAnything.loads == []  # by the first request that needs it
        r = http.post(p.ROUTE_MULTIVIEW, json=_ask(tmp_path, ["a"]).model_dump())
        assert r.status_code == 500 and r.json()["error"] == p.MULTIVIEW_ENGINE
    finally:
        worker.stop()
    sock = tmp_path / "s.sock"
    sock.touch()
    img = tmp_path / "a.jpg"
    from PIL import Image

    Image.new("RGB", (32, 24)).save(img)
    with pytest.raises(MultiviewEngineError, match=r"w\.bin is missing"):
        run_joint(NAME, [img], tmp_path, [K], served(sock, lambda _: httpx.Response(
            500, json=r.json())))
    assert run_joint(NAME, [img], tmp_path, [K], served(sock, lambda _: httpx.Response(
        200, json={"views": [], "engine": NAME}))) == []
    with pytest.raises(MultiviewEngineError, match="answered with mapanything"):
        run_joint(NAME, [img], tmp_path, [K], served(sock, lambda _: httpx.Response(
            200, json={"views": []})))


# -- the service's backend -----------------------------------------------------------------------


def test_joint_views_types_its_errors_and_passes_a_cancel_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.reconstruction import api as rec
    from oh_my_slam.reconstruction import multiview as mv

    monkeypatch.setattr(be, "CANCEL_POLL_S", 0.01)
    monkeypatch.setattr(rec, "connect_server", lambda: type(
        "C", (), {"clone": lambda s, pr: s, "close": lambda s: None})())
    d = tmp_path / "d.npy"
    np.save(d, np.full((3, 4), 2.0))

    def views(engine: str, images: list[Path], out: Path, Ks: Any, client: Any) -> Any:
        view = p.MultiviewView(pose=np.eye(4).tolist(), intrinsics=np.eye(3).tolist(), width=4,
                               height=3, depth_path=str(d))
        return mv._results(p.MultiviewResponse(views=[view], engine=engine))

    monkeypatch.setattr(mv, "run_joint", views)
    b = be.InferenceBackend()
    got = b.joint_views(NAME, [tmp_path / "a"], [K], tmp_path / "o")
    assert got[0].depth.dtype == np.float32 and got[0].pose.shape == (4, 4)

    def slow(engine: str, images: list[Path], out: Path, Ks: Any, client: Any) -> Any:
        time.sleep(0.1)  # polled meanwhile, not cancelled
        return views(engine, images, out, Ks, client)

    monkeypatch.setattr(mv, "run_joint", slow)
    assert len(b.joint_views(NAME, [tmp_path / "a"], [K], tmp_path / "o")) == 1
    assert not (tmp_path / "o" / p.CANCEL_FILE).exists()

    def cancelled(engine: str, images: list[Path], out: Path, Ks: Any, client: Any) -> Any:
        while not (out / p.CANCEL_FILE).exists():
            time.sleep(0.01)
        raise MultiviewEngineError("cancelled")

    monkeypatch.setattr(mv, "run_joint", cancelled)
    with pytest.raises(register_ma.JointFailedError, match="cancelled"):
        b.joint_views(NAME, [tmp_path / "a"], [K], tmp_path / "o", lambda: True)

    def down(*a: Any) -> Any:
        raise ServerUnavailableError("gone")

    monkeypatch.setattr(mv, "run_joint", down)
    with pytest.raises(ApiError) as err:
        b.joint_views(NAME, [tmp_path / "a"], [K], tmp_path / "o2")
    assert err.value.code == "inference_unavailable"
    monkeypatch.setattr(mv, "run_joint", cancelled)  # the service stops: no other engine either
    threading.Timer(0.05, b.terminate).start()
    with pytest.raises(ApiError, match="the service stopped"):
        b.joint_views(NAME, [tmp_path / "a"], [K], tmp_path / "o3")


# -- registration --------------------------------------------------------------------------------


@pytest.fixture
def client(_client: Client, engine: me.Engine) -> Iterator[Client]:  # noqa: F811
    os.environ[me.NONE_ENGINE_ENV] = NAME  # (the module's own fixture set ``geometric``)
    yield _client


def test_the_engine_takes_the_place_of_mapanything(client: Client) -> None:
    """A new camera-only map: joint calls of up to 6 views in capture order, the later ones
    overlapping the map through 3 anchors; the frames say which engine placed them."""
    assert prior_first.none_engine() == NAME and prior_first.multiview_none()
    client.backend.mv_scale = 0.4  # its unit is its own
    poses = [base_pose(4.0 * k, 0.15 * k - 0.6) for k in range(9)]
    fr, files = ma_frames(client, poses, trust=None, depth=False)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed", job
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 9
    assert [len(c) for c in client.backend.joint_calls] == [6, 6] and not client.backend.mv_calls
    T0 = np.array(job["inputs"][0]["T_map_cam"])
    for i, T in zip(job["inputs"], poses, strict=True):
        rel, true = np.linalg.inv(T0) @ np.array(i["T_map_cam"]), np.linalg.inv(poses[0]) @ T
        assert np.linalg.norm(rel[:3, 3] - true[:3, 3]) < 0.05
    rows = client.service.store.version("m")["frames"]
    assert {f["method"] for f in rows[1:]} == {NAME}
    state = json.loads((client.service.store.mapper_dir("m") / "state.json").read_text())
    # their depth is fused as a multi-view engine's (README "Fusion range"), the first view's not
    assert [k["multi_view"] for k in state["keyframes"]] == [False] + [True] * 8
    assert "multiview_test-joint" in job["timings_s"]
    assert "multiview_mapanything" not in job["timings_s"]
    # a dry run calls no joint engine and says that its answer for such a frame is a guess
    nf, nfiles = ma_frames(client, [base_pose(4.0, 0.0)], tag="n", trust=None, depth=False)
    out = dry(client, "m", nf, nfiles)
    assert out["frames"][0]["prediction_uncertain"] and len(client.backend.joint_calls) == 2


def test_the_sky_of_an_engine_s_view_has_no_depth(client: Client,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine gives the sky a depth as it does everything; the monocular model does not see a
    surface there. A new map also takes every image's gravity, a stored one is never levelled."""
    asked: list[bool] = []
    infer = client.backend.infer

    def under_the_sky(image: Path, K: Intrinsics, gravity: bool = False,
                      ignore: np.ndarray | None = None) -> be.Mono:
        got = infer(image, K, gravity, ignore)
        asked.append(gravity)
        got.depth[:got.depth.shape[0] // 4] = 0.0
        return got

    monkeypatch.setattr(client.backend, "infer", under_the_sky)
    for tag, x, first in (("a", 0.0, True), ("b", 0.3, False)):
        fr, files = ma_frames(client, [base_pose(2.0 * k, x + 0.1 * k) for k in range(3)],
                              tag=tag, trust=None, depth=False)
        job = client.update("m", fr, files, cameras={"cam": CAM})
        assert job["state"] == "committed", job
        assert asked == [first] * 3  # one inference a photo, the origin's among them
        asked.clear()
    root = client.service.store.mapper_dir("m")
    kfs = json.loads((root / "state.json").read_text())["keyframes"]
    assert len(kfs) == 6
    for k in kfs:
        d = np.load(root / "kf" / f"{k['id']}.depth.npy")
        assert not d[:d.shape[0] // 4 - 1].any() and (d[d.shape[0] // 4 + 1:] > 0).any()


def test_a_post_before_the_lens_is_no_part_of_the_wall() -> None:
    """The engine painted a post on the wall behind it; the monocular depth, on its own scale and
    grid, sees it at a tenth of the distance. A chair at half the distance stays."""
    wall = np.full((40, 80), 3.0, np.float32)
    mono = np.full((20, 40), 1.5, np.float32)
    mono[:, 30:], mono[12:, :10], mono[:2] = 0.15, 0.75, 0.0
    out = prior_first.no_surface(wall, mono)
    assert out[:, 60:].all() and out[:4].all() and not out[4:, :60].any()
    assert prior_first.no_surface(wall, np.zeros((20, 40), np.float32)).all()


def test_mapanything_takes_over_from_a_failed_engine(client: Client,
                                                     caplog: pytest.LogCaptureFixture) -> None:
    client.backend.joint_error = register_ma.JointFailedError("missing (test)")
    fr, files = ma_frames(client, [base_pose(0, 0.2 * k - 0.4) for k in range(4)], trust=None,
                          depth=False)
    with caplog.at_level("WARNING"):
        job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and client.backend.mv_calls
    rows = client.service.store.version("m")["frames"]
    assert {f["method"] for f in rows[1:]} == {register_ma.MAPANYTHING}
    assert "multiview_mapanything" in job["timings_s"]  # it took over
    assert "test-joint failed (missing (test)): MapAnything" in caplog.text


def test_focal_warnings_say_when_the_engine_disagrees_with_the_calibration(
        client: Client) -> None:
    """api.md §4 (oms/2.23): one warning per camera, on the job, its record and a rejected job,
    never in the job list; nothing else changes."""
    from oh_my_slam.service.jobs import Job

    fx = CAM["fx"]
    client.backend.joint_fx = 1.1 * fx
    engine = me.selected()
    assert engine is not None
    text = json.loads((me.MANIFESTS / f"{NAME}.json").read_text())
    (me.MANIFESTS / f"{NAME}.json").write_text(json.dumps({**text, "max_views": 12}))
    poses = [base_pose(4.0 * k, 0.15 * k - 0.6) for k in range(9)]
    fr, files = ma_frames(client, poses, trust=None, depth=False)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed"
    (w,) = job["focal_warnings"]
    assert (w["camera_id"], w["views"]) == ("cam", 9)
    assert w["estimated_fx_px"] / w["stated_fx_px"] == pytest.approx(1.1)
    kept = client.service.jobs.get(job["job_id"])
    assert Job.from_record(kept.record()).focal_warnings == [w]
    entries, _ = client.service.jobs.entries("m", 5)
    assert "focal_warnings" not in entries[0]
    client.backend.joint_fx = 1.05 * fx
    job = client.update("m2", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and "focal_warnings" not in job
    # nothing registers: rejected, and the reason to look at is still there
    client.backend.joint_fx = 0.8 * fx
    client.backend.mv_pose = {k: base_pose(180.0 * (i % 2), 40.0 * i) for i, k in enumerate(
        client.backend.mv_pose)}
    job = client.update("m3", fr, files, cameras={"cam": CAM},
                        accept_if={"max_rejected_share": 0.5})
    assert job["state"] == "rejected" and job["focal_warnings"][0]["views"] >= 8


def test_the_rule_of_the_focal_warnings() -> None:
    small = Intrinsics(80.0, 80.0, 80.0, 60.0, 160, 120)  # the same camera's stored half
    base = [("c", K, 180.0)] * 7
    assert focal_check.of_call([*base, ("c", K, None), ("c", K, float("nan")), ("c", K, 0.0),
                                ("d", K, 180.0)]) == []  # 7 estimates
    (w,) = focal_check.of_call([("c", small, 90.0), *base])
    assert w == {"camera_id": "c", "stated_fx_px": 160.0, "estimated_fx_px": 180.0, "views": 8}
    assert focal_check.of_call([("c", K, 172.7)] * 8) == []  # under 8 %
    spread = [("c", K, 180.0 * (1 + s * 0.031)) for s in (-1, 1)] * 4
    assert focal_check.of_call(spread) == []  # deviates more than 3 % of the median
    low = {**w, "estimated_fx_px": 120.0}
    tie = {**w, "estimated_fx_px": 140.0}
    assert focal_check.merged([], [w]) == [w]
    assert focal_check.merged([w], [tie]) == [w]
    assert focal_check.merged([w], [low, {**w, "camera_id": "d"}]) == [
        low, {**w, "camera_id": "d"}]


def test_failed_calls_and_retries_count_in_the_job_s_seconds(client: Client,
                                                             monkeypatch: pytest.MonkeyPatch
                                                             ) -> None:
    def oom(*a: Any) -> Any:
        time.sleep(0.05)
        raise ApiError("out_of_memory", "no room (test)")

    monkeypatch.setattr(client.backend, "joint_views", oom)
    monkeypatch.setattr(client.backend, "geometry_views", oom)
    text = json.loads((me.MANIFESTS / f"{NAME}.json").read_text())
    (me.MANIFESTS / f"{NAME}.json").write_text(json.dumps({**text, "max_views": 12}))
    fr, files = ma_frames(client, [base_pose(0, 0.1 * k - 0.5) for k in range(10)], trust=None,
                          depth=False)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "failed" and job["error"]["code"] == "out_of_memory"
    assert job["timings_s"]["multiview_test-joint"] >= 0.1  # halved, called again
    assert job["timings_s"]["multiview_mapanything"] >= 0.05


def _registration(tmp_path: Path, n: int, joint: Any, max_views: int = 12
                  ) -> tuple[register_ma.Registration, list[Any]]:
    fb = FakeBackend()
    stored = _stored(tmp_path, [base_pose(0, -0.6), base_pose(0, 0.6)])
    new = [register_ma.New(i, s.image, K) for i, s in enumerate(
        _stored(tmp_path, [base_pose(0, 0.05 * i) for i in range(n)]))]
    ma: list[Any] = []

    def mapanything(images: list[Path], Ks: Any, poses: Any) -> Any:
        ma.append(images)
        return fb.geometry_views(images, Ks, poses, tmp_path)

    return register_ma.Registration(mapanything, new, stored, None, register_ma.Joint(
        NAME, max_views, 3, joint)), ma


def test_out_of_memory_halves_a_joint_call_then_mapanything_takes_over(tmp_path: Path) -> None:
    sizes: list[int] = []

    def oom(images: list[Path], Ks: Any) -> Any:
        sizes.append(len(images))
        raise ApiError("out_of_memory", "no room (test)")

    reg, ma = _registration(tmp_path, 10, oom)
    reg.run()
    assert sizes == [12, 7] and reg.notes["fallback"]["engine"] == NAME and ma
    assert {c["engine"] for c in reg.notes["calls"]} == {register_ma.MAPANYTHING}

    def down(images: list[Path], Ks: Any) -> Any:
        raise ApiError("inference_unavailable", "down (test)")

    reg, ma = _registration(tmp_path, 1, down)
    with pytest.raises(ApiError):  # not the engine's fault: MapAnything would not answer either
        reg.run()
    assert not ma


def test_the_licence_notice_says_when_loopmap_is_used() -> None:
    notice = (Path(me.__file__).parents[3] / "THIRD_PARTY_LICENSES.md").read_text("utf-8")
    part = notice.split("### External multi-view engines")[1].split("\n## ")[0]
    assert me.DEFAULT_NONE_ENGINE == "loopmap" and "opt-in" not in part
    assert "the default where it is installed" in part and f"{me.NONE_ENGINE_ENV}=mapanything" in part


def test_a_cancelled_job_starts_no_other_engine(client: Client, monkeypatch: pytest.MonkeyPatch
                                                ) -> None:
    """map.md §3: the cancel ends the engine's call, and the job at that checkpoint."""
    jobs = client.service.jobs

    def cancel(engine: str, images: Any, Ks: Any, out: Path, stop: Any = None) -> Any:
        jobs.cancel(jobs.running)
        assert stop()
        raise register_ma.JointFailedError("cancelled")

    monkeypatch.setattr(client.backend, "joint_views", cancel)
    fr, files = ma_frames(client, [base_pose(0, 0.0), base_pose(0, 0.3)], trust=None, depth=False)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "cancelled" and not client.backend.mv_calls


def test_a_cancelled_job_starts_no_further_mapanything_call(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """api.md §4: a cancel during a call ends the job at that call's end."""
    monkeypatch.setenv(me.NONE_ENGINE_ENV, "mapanything")
    monkeypatch.setattr(register_ma, "MAX_VIEWS", register_ma.MAX_ANCHORS + 1)  # one frame a call
    jobs, real = client.service.jobs, client.backend.geometry_views
    calls: list[str] = []

    def geometry(images: Any, Ks: Any, poses: Any, out: Path) -> Any:
        calls.append(jobs.running)
        got = real(images, Ks, poses, out)
        jobs.cancel(jobs.running)
        return got

    monkeypatch.setattr(client.backend, "geometry_views", geometry)
    fr, files = ma_frames(client, [base_pose(0, 0.3 * k) for k in range(4)], trust=None,
                          depth=False)
    assert client.update("m", fr, files, cameras={"cam": CAM})["state"] == "cancelled"
    assert len(calls) == 1


def _linked(tmp_path: Path, n_stored: int, table: dict[tuple[int, int], int], n: int,
            overlap: int = 3) -> list[str]:
    """The anchors a joint call of ``n`` new frames takes among ``n_stored`` stored views, with
    ``table``: matches of (stored view, new frame), or of (stored, -stored - 1) among them."""
    def links(pairs: list[tuple[str, str]]) -> list[int]:
        return [table.get((int(a[1:]), int(b[3:]) if b.startswith("new") else -int(b[1:]) - 1), 0)
                for a, b in pairs]

    tmp_path.mkdir()
    stored = _stored(tmp_path, [base_pose(0, 0.1 * i) for i in range(n_stored)])
    keyed = [dataclasses.replace(s, name=f"s{i}") for i, s in enumerate(stored)]
    new = [register_ma.New(i, stored[0].image, K) for i in range(n)]
    reg = register_ma.Registration(lambda *a: [], new, keyed, None, register_ma.Joint(
        NAME, 12, overlap, lambda *a: []), links)
    got = reg._linked(sorted(reg.pool, key=lambda v: -v.order), new, overlap)
    return [v.key for v in got]


def test_a_joint_call_s_anchors_share_matches_with_its_frames(tmp_path: Path) -> None:
    """README "Windows": thumbnails chose views of other places, which the engine placed metres
    off; the views with verified matches are taken, in map order, a loop's other end with them."""
    walk = {(3, 0): 20, (4, 0): 50, (5, 0): 200, (5, 1): 60}
    assert _linked(tmp_path / "a", 6, walk, 4) == ["s3", "s4", "s5"]
    # frames 2 and 3 meet the map again at view 0: it is worth more than a third neighbour
    assert _linked(tmp_path / "b", 6, {**walk, (0, 2): 40, (0, 3): 40}, 4) == ["s0", "s4", "s5"]


def test_one_linked_view_brings_its_neighbours(tmp_path: Path) -> None:
    """One view alone leaves the call no baseline to be scaled on."""
    table = {(5, 0): 200, (4, -6): 90, (3, -6): 70, (2, -6): 30}
    assert _linked(tmp_path / "a", 6, table, 2) == ["s3", "s4", "s5"]
    assert _linked(tmp_path / "b", 6, {(5, 0): 200}, 2) == ["s5"]
    assert _linked(tmp_path / "c", 6, {}, 2) == []  # the thumbnails choose


def test_what_one_photo_shows_before_the_lens_is_taken_out_of_the_next() -> None:
    """Two photos from one place, a dark post 20 cm before the lens: the monocular model sees it
    in the first and paints it on the wall in the second, as the engine does in both. A light
    stripe at that place is no post."""
    K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]])
    wall, seen = np.full((96, 128), 3.0, np.float32), np.full((96, 128), 3.0, np.float32)
    seen[:, 40:80] = 0.2
    photo = np.full((96, 128, 3), 220, np.uint8)
    photo[:, 40:80] = 40
    clean = np.full((96, 128, 3), 220, np.uint8)
    behind = np.eye(4)
    behind[2, 3] = 0.5  # this one stands past the post
    first, second, light, past = prior_first.shared_front([
        (np.eye(4), K, wall, seen, photo), (np.eye(4), K, wall, wall, photo),
        (np.eye(4), K, wall, wall, clean), (behind, K, wall, wall, photo)])
    assert first[:, 40:80].all() and not first[:, 85:].any()
    assert second[10:86, 50:70].all() and not second[:, :38].any() and not second[:, 82:].any()
    assert not light.any() and not past.any()


def test_a_wall_of_a_post_s_colour_stays() -> None:
    """The first photo's monocular model takes a strip of the white wall beside a dark post for
    the post's. A photo from the side, which sees that wall past the post, shows what it is: the
    strip was cut out of the wall in every photo from that place."""
    K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]])
    wall, seen = np.full((96, 128), 3.0, np.float32), np.full((96, 128), 3.0, np.float32)
    seen[:, 20:80] = 0.2  # the post is the columns 20-49
    photo = np.full((96, 128, 3), 220, np.uint8)
    photo[:, 20:50] = 40
    white = np.full((96, 128, 3), 220, np.uint8)
    side = np.eye(4)
    side[0, 3] = 0.5  # the post is out of its view
    views = [(np.eye(4), K, wall, seen, photo), (np.eye(4), K, wall, wall, photo),
             (side, K, wall, wall, white)]
    own, second, third = prior_first.shared_front(views)
    assert own[:, 20:50].all()  # a photo's own reading is not in question here
    assert second[10:86, 30:42].all() and not second[:, 56:].any()
    assert not third.any()
    # the second photo has the post on its wall: that is no witness for the first one's wall
    near = np.eye(4)
    near[0, 3] = 0.036  # 18 px for the post, 1 for the wall
    shifted = np.full((96, 128, 3), 220, np.uint8)
    shifted[:, 2:32] = 40
    post = np.where(np.arange(128) < 50, seen, 3.0).astype(np.float32)
    assert prior_first.shared_front([(np.eye(4), K, wall, post, photo),
                                     (near, K, wall, wall, shifted)])[1][10:86, 10:24].all()
    # a third photo has a piece of it painted there too, and speaks for that piece of the
    # second one's wall: beside what is taken, in its colour, the piece goes with it
    piece = np.full((96, 128, 3), 220, np.uint8)
    piece[36:54, 0:30] = 40
    notched = prior_first.shared_front([(np.eye(4), K, wall, post, photo),
                                        (near, K, wall, wall, shifted),
                                        (near, K, wall, wall, piece)])[1]
    assert notched[10:86, 10:24].all() and not notched[:, 40:].any()
    # nobody else sees the wall there: the one reading there is counts
    assert prior_first.shared_front(views[:2])[1][10:86, 56:70].all()
