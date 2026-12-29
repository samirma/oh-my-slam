"""LoopMap behind the inference server (``server/models/multiview_loopmap.py``) and its process
(``run_loopmap.py``): a real one, in this interpreter, around a double of its package."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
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
from oh_my_slam.core.errors import InferenceError
from oh_my_slam.server.app import ServerState, create_app
from oh_my_slam.server.gpu_worker import BULK, INTERACTIVE, GpuWorker
from oh_my_slam.server.models import Registry, run_loopmap
from oh_my_slam.server.models import multiview_loopmap as lm
from tests.fakes.fake_torch import installed, libraries, make_torch
from tests.unit.test_cov_client import served

# the double: the name of the first image says what happens
LOOPMAP = '''
import os, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

class LoopMap:
    def load_state_dict(self, state, strict, assign):
        assert state == {"w": "weights"}

def load_image_sequence(paths, long_side, resize_policy):
    print("a library that prints")
    return SimpleNamespace(images=np.zeros((len(paths), 3, 12, 16)), what=Path(paths[0]).name)

class LoopMapper:
    def __init__(self, model, device):
        told = Path(__file__).parent / "load"
        exec(told.read_text() if told.exists() else "")

    def loop(self, images, max_steps, adaptive_stopping, decode_steps):
        n = len(images)
        def decoded(step):
            T = np.tile(np.eye(4), (n, 1, 1))
            T[:, 0, 3] = step * np.arange(n)
            return SimpleNamespace(to_numpy=lambda: {
                "camera_to_world": T, "depth": np.full((n, 12, 16), step, np.float32),
                "intrinsics": np.tile(np.diag([9.0, 9.5, 1.0]), (n, 1, 1))})
        return SimpleNamespace(reconstructions={k: decoded(k) for k in decode_steps})
'''
ACTS = '''
_load = load_image_sequence
def load_image_sequence(paths, **kw):
    what = Path(paths[0]).name
    if (Path(paths[0]).parent / "load").exists():  # what the next process does as it loads
        (Path(__file__).parent / "load").write_text((Path(paths[0]).parent / "load").read_text())
    if what == "slow":
        time.sleep(60)
    if what == "bad":
        raise ValueError("a bad view")
    if what == "big":
        raise RuntimeError("MPS backend out of memory")
    if what == "crash":
        os._exit(7)
    return _load(paths, **kw)
'''


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """LoopMap's folder with its checkout, environment and weights, pinned as they are."""
    home = tmp_path / "home"
    for name, text in {
            "loopmap/__init__.py": LOOPMAP + ACTS, "torch/__init__.py": "", "torch/nn/__init__.py": "",
            "torch/nn/init.py": "", "safetensors/__init__.py": "",
            "safetensors/torch.py": "def load_file(path, device):\n"
                                    "    return {'w': open(path).read()}\n"}.items():
        f = home / "repo" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    git = ["git", "-C", str(home / "repo"), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    python = home / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    # this interpreter: a link would leave its environment (no NumPy)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    weights = tmp_path / "model.safetensors"
    weights.write_text("weights")
    monkeypatch.setenv(lm.HOME_ENV, str(home))
    monkeypatch.setattr(lm, "cached_file",
                        lambda *a: str(weights) if weights.exists() else None)
    monkeypatch.setattr(lm, "PINS", {
        "commit": head.stdout.strip(), "sources": lm.source_digest(home / "repo" / "loopmap"),
        "weights": hashlib.sha256(b"weights").hexdigest()})
    return home


class Server:
    """The inference server's app with LoopMap alone."""

    def __init__(self) -> None:
        self.slot, self.worker, reg = lm.LoopMapMultiview(), GpuWorker(), Registry()
        self.worker.start()
        reg.add(self.slot)
        self.worker.submit(reg.load_all, "cpu").result(timeout=10)
        self.state = ServerState(registry=reg, worker=self.worker, loading=False)
        self.http = TestClient(create_app(self.state))

    def ask(self, tmp_path: Path, *names: str) -> httpx.Response:
        for n in names:
            (tmp_path / n).touch()
        return self.http.post(p.ROUTE_MULTIVIEW, json=p.MultiviewRequest(
            image_paths=[str(tmp_path / n) for n in names],
            out_dir=str(tmp_path / "o")).model_dump())

    def begin(self, tmp_path: Path, *names: str) -> tuple[threading.Thread, list[httpx.Response]]:
        got: list[httpx.Response] = []
        call = threading.Thread(target=lambda: got.append(self.ask(tmp_path, *names)))
        call.start()
        return call, got

    def cancel(self, tmp_path: Path) -> None:
        (tmp_path / "o").mkdir(exist_ok=True)
        (tmp_path / "o" / p.CANCEL_FILE).touch()

    def stop(self) -> None:
        self.state.stopping = True
        self.state.registry.close()


@pytest.fixture
def server(home: Path) -> Iterator[Server]:
    s = Server()
    yield s
    s.stop()
    s.worker.stop()
    s.slot._calls.submit(s.slot._end).result(timeout=10)


def _wait_for(done: Any) -> None:
    end = time.monotonic() + 20
    while not done():
        assert time.monotonic() < end
        time.sleep(0.01)


def _stat(pid: int) -> str:
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                          check=False).stdout.strip()


# -- the process ---------------------------------------------------------------------------------


def test_the_checkpoint_s_tensors_are_taken_without_random_weights() -> None:
    def random(*_: Any, **__: Any) -> None:
        raise AssertionError("a weight was drawn")

    tensors = {"fusion.weight": object(), "dense_head.proj_conf.weight": object()}
    calls: list[Any] = []

    class Model:
        def __init__(self) -> None:
            nn = sys.modules["torch.nn.init"]
            assert nn.kaiming_uniform_("w", a=5) == "w" and nn.trunc_normal_("w", std=0.02) == "w"

        def load_state_dict(self, state: Any, **kw: Any) -> None:
            calls.append((state, kw))

    def load_file(path: str, device: str) -> Any:
        calls.append((path, device))
        return tensors

    with installed(libraries({
            "loopmap": {"LoopMap": Model, "LoopMapper": lambda model, device: (model, device)},
            "torch.nn.init": {"kaiming_uniform_": random, "trunc_normal_": random},
            "safetensors.torch": {"load_file": load_file}})):
        model, device = run_loopmap.load("w.safetensors", "mps")
    assert isinstance(model, Model) and device == "mps"
    assert calls == [("w.safetensors", "cpu"), ({"fusion.weight": tensors["fusion.weight"]},
                                                {"strict": True, "assign": True})]


def test_a_call_runs_four_passes_and_gives_the_last_two(tmp_path: Path) -> None:
    calls: list[Any] = []

    class Mapper:
        def loop(self, images: Any, **kw: Any) -> Any:
            calls.append(kw)
            return types.SimpleNamespace(reconstructions={k: types.SimpleNamespace(
                to_numpy=lambda k=k: {
                    "camera_to_world": np.stack([np.eye(4) * k] * 2),
                    "depth": np.full((2, 288, 384), k / 2, np.float32),
                    "intrinsics": np.stack([np.diag([f, 1.0, 1.0]) for f in (300.0, 310.0)])})
                for k in kw["decode_steps"]})

    def sequence(paths: list[str], **kw: Any) -> Any:
        calls.append((paths, kw))
        return types.SimpleNamespace(images=np.zeros((2, 3, 288, 384)))

    with installed(libraries({"loopmap": {"load_image_sequence": sequence}})):
        got = p.MultiviewResponse.model_validate(run_loopmap.run(Mapper(), ["a", "b"],
                                                                 str(tmp_path)))
    assert calls == [(["a", "b"], {"long_side": 384, "resize_policy": "stretch"}),
                     {"max_steps": 4, "adaptive_stopping": False, "decode_steps": [3, 4]}]
    assert (got.width, got.height) == (384, 288) and [v.fx_px for v in got.views] == [300.0, 310.0]
    for v in got.views:
        assert v.pose_before[0][0] == 3.0 and v.pose[0][0] == 4.0
        d = np.load(v.depth_path)
        assert d.dtype == np.float32 and d.shape == (288, 384) and (d == 2.0).all()


def test_its_metal_queue_is_kept_short() -> None:
    """It waits for the device after each heavy operation on MPS, so little of its work goes on
    once it is suspended; elsewhere it does nothing."""
    torch = make_torch(mps_available=True)
    torch.mps.synchronize = lambda: torch.calls.append(("synchronize",))

    class Mode:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> None:
            pass

    overrides = types.ModuleType("torch.overrides")
    overrides.TorchFunctionMode = Mode  # type: ignore[attr-defined]
    with installed({"torch": torch, "torch.overrides": overrides}):
        with run_loopmap.short_queue("cpu"):
            pass
        with run_loopmap.short_queue("mps") as mode:
            def linear(x: int, by: int = 1) -> int:
                return x * by

            assert mode.__torch_function__(linear, (), (3,), {"by": 2}) == 6
            assert torch.calls == [("synchronize",)]
            assert mode.__torch_function__(abs, (), (-3,)) == 3
            assert len(torch.calls) == 1


def _main(home: Path, lines: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """What the process writes to its standard output, run in this interpreter (coverage does not
    see a script run by its path); the doubles of its packages come from its checkout."""
    monkeypatch.setattr(sys, "argv", lm.command("cpu")[2:])
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(sys, "stdin", io.StringIO(lines))
    names = ("loopmap", "torch", "torch.nn", "torch.nn.init", "safetensors", "safetensors.torch")
    stdout = os.dup(1)
    with installed({n: types.ModuleType(n) for n in names}), tempfile.TemporaryFile("w+") as out:
        for n in names:
            del sys.modules[n]
        os.dup2(out.fileno(), 1)
        try:
            runpy.run_path(str(lm.RUNNER), run_name="__main__")
        finally:
            os.dup2(stdout, 1)
            os.close(stdout)
        out.seek(0)
        return out.read()


@pytest.mark.parametrize(("firsts", "views"), [(("a", "b"), [1, 1]), (("bad", "a"), [])])
def test_the_process_answers_line_by_line_until_its_input_or_an_error_ends_it(
        home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, firsts: tuple[str, ...],
        views: list[int]) -> None:
    lines = "".join(json.dumps({"images": [f], "out_dir": str(tmp_path)}) + "\n" for f in firsts)
    loaded, *answers = [json.loads(a) for a in _main(home, lines, monkeypatch).splitlines()]
    assert loaded == {}
    assert [len(a["views"]) for a in answers if "views" in a] == views
    assert views or answers == [{"error": "ValueError: a bad view"}]


# -- the pins ------------------------------------------------------------------------------------


def test_the_checkout_and_the_weights_are_verified(home: Path, tmp_path: Path) -> None:
    assert lm.command("mps")[-1] == "mps"
    weights, src = tmp_path / "model.safetensors", home / "repo" / "loopmap" / "__init__.py"
    for changed, text in ((weights, "other"), (src, "x = 1\n")):
        before = changed.read_text()
        changed.write_text(text)
        with pytest.raises(RuntimeError, match="is not the pinned one"):
            lm.command("cpu")
        changed.write_text(before)
    weights.unlink()
    with pytest.raises(RuntimeError, match="not installed"):
        lm.command("cpu")


def test_a_server_without_loopmap_says_so(home: Path, monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    monkeypatch.setenv(lm.HOME_ENV, str(tmp_path / "none"))
    s = Server()
    h = p.Health.model_validate(s.http.get(p.ROUTE_HEALTH).json())
    assert h.status == "error" and "LoopMap or its weights are not installed" in h.failures()
    s.stop()
    s.worker.stop()


# -- the server's side ---------------------------------------------------------------------------


def test_the_process_is_loaded_with_the_server_and_stays(server: Server, tmp_path: Path) -> None:
    first = server.slot._proc
    assert first is not None and server.slot._loaded  # no call waits for the model
    got = p.MultiviewResponse.model_validate(server.ask(tmp_path, "a", "b").json())
    assert (got.width, got.height, len(got.views)) == (16, 12, 2)
    v = got.views[1]
    assert (v.pose_before[0][3], v.pose[0][3], v.fx_px) == (3.0, 4.0, 9.0)
    assert (np.load(v.depth_path) == 4.0).all()
    assert server.ask(tmp_path, "a").status_code == 200
    assert server.slot._proc is first and first.poll() is None


def test_a_model_that_does_not_load_is_the_server_s_error(home: Path) -> None:
    (home / "repo" / "torch" / "nn" / "init.py").unlink()
    (home / "repo" / "torch" / "nn" / "__init__.py").write_text("raise RuntimeError('no torch')")
    s = Server()
    h = p.Health.model_validate(s.http.get(p.ROUTE_HEALTH).json())
    assert h.status == "error" and "LoopMap: RuntimeError: no torch" in h.failures()
    assert s.slot._proc is None
    s.stop()
    s.worker.stop()


def test_the_device_s_cache_is_given_back_before_a_call(server: Server, tmp_path: Path) -> None:
    server.slot.device = "mps"
    torch = make_torch(mps_available=True)
    with installed({"torch": torch}):
        assert server.ask(tmp_path, "a").status_code == 200
    assert torch.calls == [("empty_cache",)]


@pytest.mark.parametrize(("name", "error", "detail"), [
    ("bad", "RuntimeError", "LoopMap: ValueError: a bad view"),
    ("big", p.OUT_OF_MEMORY, "LoopMap: RuntimeError: MPS backend out of memory"),
    ("crash", "RuntimeError", "LoopMap: its process crashed (exit code 7;"),
])
def test_a_call_without_an_answer_ends_the_process_and_another_loads_at_once(
        server: Server, tmp_path: Path, name: str, error: str, detail: str) -> None:
    first = server.slot._proc
    r = server.ask(tmp_path, name)
    assert r.status_code == 500 and r.json()["error"] == error
    assert r.json()["detail"].startswith(detail)
    assert first is not None and _stat(first.pid) == ""  # reaped
    assert server.slot._proc is not None and server.slot._proc is not first
    assert server.ask(tmp_path, "a").status_code == 200


def _health(server: Server) -> p.Health:
    return p.Health.model_validate(server.http.get(p.ROUTE_HEALTH).json())


def test_the_server_is_degraded_until_loopmap_has_loaded_again(server: Server, tmp_path: Path
                                                               ) -> None:
    """Without a call: a new process loads by itself (inference.md, No start-up wait)."""
    assert _health(server).status == "ready"
    go = tmp_path / "go"
    (tmp_path / "load").write_text(
        f"while not Path({str(go)!r}).exists():\n    time.sleep(0.01)")
    assert server.ask(tmp_path, "big").status_code == 500
    h = _health(server)
    assert h.status == "degraded" and not h.models["multiview"].loaded
    oom = "RuntimeError: LoopMap: RuntimeError: MPS backend out of memory"
    assert h.last_oom == oom and h.why_degraded() == f"LoopMap is not loaded; last error: {oom}"
    go.touch()
    _wait_for(lambda: _health(server).status == "ready")


def test_a_call_already_waiting_loads_the_new_process_itself(server: Server, tmp_path: Path
                                                             ) -> None:
    hold = threading.Event()
    server.slot._calls.submit(hold.wait)
    calls = []
    for i, n in enumerate(("bad", "a"), 1):
        calls.append(server.begin(tmp_path, n))
        _wait_for(lambda i=i: server.slot._calls._work_queue.qsize() == i)
    hold.set()
    for call, _ in calls:
        call.join(20)
    assert [got[0].status_code for _, got in calls] == [500, 200]
    server.slot._calls.submit(lambda: None).result(timeout=10)
    assert _health(server).status == "ready" and server.ask(tmp_path, "a").status_code == 200


@pytest.mark.parametrize("stop", [False, True])
def test_a_process_that_does_not_load_again_is_logged(
        server: Server, tmp_path: Path, stop: bool, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "load").write_text("time.sleep(60)" if stop else "raise RuntimeError('no room')")
    assert server.ask(tmp_path, "bad").status_code == 500
    if stop:
        server.stop()
    _wait_for(lambda: server.slot._proc is None)
    server.slot._calls.submit(lambda: None).result(timeout=10)
    assert _health(server).status == ("stopping" if stop else "degraded")
    assert ("LoopMap did not load again" in caplog.text) == (not stop)


def test_a_process_that_died_between_calls_is_replaced(server: Server, tmp_path: Path) -> None:
    assert server.ask(tmp_path, "a").status_code == 200
    dead = server.slot._proc
    assert dead is not None
    dead.kill()
    dead.wait()
    assert server.ask(tmp_path, "a").status_code == 200 and server.slot._proc is not dead


def test_a_process_that_dies_with_a_request_unread_is_reaped(
        server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its pipe breaks while the request is written, and again when it is closed."""
    first = server.slot._proc
    assert first is not None
    first.kill()
    first.wait()
    monkeypatch.setattr(first, "poll", lambda: None)  # it dies once it was found running
    r = server.ask(tmp_path, "a")
    assert r.status_code == 500 and r.json()["error"] == "BrokenPipeError"
    assert server.ask(tmp_path, "a").status_code == 200


def test_an_image_that_is_not_there_is_the_caller_s_error(server: Server, tmp_path: Path) -> None:
    r = server.http.post(p.ROUTE_MULTIVIEW, json=p.MultiviewRequest(
        image_paths=[str(tmp_path / "none")], out_dir=str(tmp_path)).model_dump())
    assert r.status_code == 400 and server.ask(tmp_path, "a").status_code == 200


@pytest.mark.parametrize("queued", ["device", "process"])
@pytest.mark.parametrize("stop", [False, True])
def test_a_queued_call_ends_within_a_second_of_its_cancel_or_the_stop(
        server: Server, tmp_path: Path, queued: str, stop: bool) -> None:
    hold, first = threading.Event(), server.slot._proc
    if queued == "device":
        server.worker.submit(hold.wait)
    else:
        server.slot._calls.submit(hold.wait)
    call, got = server.begin(tmp_path, "a")
    try:
        time.sleep(0.7)  # it waits, whatever is polled
        assert not got
        t = time.monotonic()
        server.stop() if stop else server.cancel(tmp_path)
        call.join(10)
        assert time.monotonic() - t < 2 and server.slot._proc is first  # it never got the call
        assert (got[0].status_code, got[0].json()["error"]) == (
            (503, "server stopping") if stop else (500, "RuntimeError"))
    finally:
        hold.set()


@pytest.mark.parametrize("suspended", [False, True])
@pytest.mark.parametrize("end", ["cancel", "stop", "timeout"])
def test_a_running_call_ends_with_its_process(server: Server, tmp_path: Path, end: str,
                                              suspended: bool, monkeypatch: pytest.MonkeyPatch
                                              ) -> None:
    """A cancel, the server's stop and the timeout, also while an interactive request suspends
    the process, whose time suspended does not count for the timeout."""
    if end == "timeout":
        monkeypatch.setattr(lm, "TIMEOUT_S", 1.0)
        # the time suspended is read below: a new process, waited for, would count its own
        monkeypatch.setattr(server.slot, "_load", lambda: None)
    proc = server.slot._proc
    assert proc is not None
    call, got = server.begin(tmp_path, "slow")
    with server.state.turn("geometry", INTERACTIVE if suspended else BULK):
        _wait_for(lambda: server.slot.turns._proc is proc
                  and _stat(proc.pid).startswith("T" if suspended else ("S", "R")))
        t = time.monotonic()
        if end == "cancel":
            server.cancel(tmp_path)
        elif end == "stop":
            server.stop()
        call.join(20)
        assert time.monotonic() - t < (10 if end == "timeout" else 2)
    _wait_for(lambda: proc.returncode is not None)
    assert got[0].status_code == (503 if end == "stop" else 500)
    if end == "timeout":
        assert "no answer after 1 s" in got[0].json()["detail"]
        assert (server.slot.turns.paused_s >= 1.0) == suspended


def test_a_suspended_call_answers_and_the_next_one_too(server: Server, tmp_path: Path) -> None:
    with server.state.turn("geometry", INTERACTIVE):
        call, got = server.begin(tmp_path, "a")
        _wait_for(lambda: server.slot._proc is not None
                  and _stat(server.slot._proc.pid).startswith("T"))
        with server.state.turn("multiview", INTERACTIVE):  # LoopMap's own does not suspend it
            assert server.slot.turns._asking == 1
    call.join(20)
    assert got[0].status_code == 200 and server.ask(tmp_path, "a").status_code == 200


# -- the client ----------------------------------------------------------------------------------


def test_the_client_sends_the_originals_and_stops_waiting(tmp_path: Path) -> None:
    sock, asked = tmp_path / "s.sock", []
    sock.touch()
    req = p.MultiviewRequest(image_paths=["/big.jpg"], out_dir=str(tmp_path))

    def answer(r: httpx.Request) -> httpx.Response:
        asked.append(json.loads(r.content))
        return httpx.Response(200, json={"width": 4, "height": 3, "views": []})

    assert served(sock, answer).multiview(req).width == 4
    assert asked == [{"image_paths": ["/big.jpg"], "out_dir": str(tmp_path)}]
    (tmp_path / p.CANCEL_FILE).touch()
    with pytest.raises(InferenceError, match="cancelled while the server was busy"):
        served(sock, lambda _: httpx.Response(503, json={"error": "busy"})).multiview(req)
