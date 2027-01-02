"""LoopMap behind the inference server (``server/models/multiview_loopmap.py``) and its process
(``run_loopmap.py``): a real one, in this interpreter, around a double of its package."""

from __future__ import annotations

import hashlib
import io
import json
import math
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
from numpy.typing import NDArray
from PIL import Image

from oh_my_slam.client import protocol as p
from oh_my_slam.core.errors import InferenceError
from oh_my_slam.core.types import Intrinsics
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


def picture(path: Path) -> str:
    Image.new("RGB", (16, 12)).save(path, "PNG")
    return str(path)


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
            picture(tmp_path / n)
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


class Mapper:
    """LoopMap's double: every pass sees the images ``sequence`` was given; the depth of a pixel is
    what the image shows there, and the focal lengths of pass 4 are 400, 401, ..."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def sequence(self, paths: list[str], **kw: Any) -> Any:
        """As LoopMap's own (``inference_size_hw``): each image, whatever its shape, on one grid, the
        first one's, its sides rounded half up to whole patches."""
        self.calls.append((paths, kw))
        pictures = [Image.open(x).convert("RGB") for x in paths]
        by = 384 / max(pictures[0].size)
        w, h = (max(16, math.floor(n * by / 16 + 0.5) * 16) for n in pictures[0].size)
        return types.SimpleNamespace(images=np.stack(
            [np.asarray(x.resize((w, h), Image.Resampling.BICUBIC)) for x in pictures]
        ).transpose(0, 3, 1, 2))

    def loop(self, images: Any, **kw: Any) -> Any:
        self.given = images
        self.calls.append(kw)
        n = len(images)
        return types.SimpleNamespace(reconstructions={k: types.SimpleNamespace(
            to_numpy=lambda k=k: {
                "camera_to_world": np.stack([np.eye(4) * k] * n),
                "depth": images[:, 0].astype(np.float32),
                "intrinsics": np.stack([np.diag([100.0 * k + i, 1.0, 1.0]) for i in range(n)])})
            for k in kw["decode_steps"]})


def _call(folder: Path, pictures: list[NDArray[np.uint8]]) -> tuple[Mapper, list[str], list[Any]]:
    """A call on these pictures: the double, their files and the views of the answer."""
    folder.mkdir()
    mapper, paths = Mapper(), [str(folder / f"{i}.png") for i in range(len(pictures))]
    for path, rgb in zip(paths, pictures, strict=True):
        Image.fromarray(rgb).save(path)
    with installed(libraries({"loopmap": {"load_image_sequence": mapper.sequence}})):
        got = p.MultiviewResponse.model_validate(run_loopmap.run(mapper, paths, str(folder)))
    return mapper, paths, got.views


def _noise(sizes: list[tuple[int, int]]) -> list[NDArray[np.uint8]]:
    """A picture of each size (width, height), no two alike."""
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (h, w, 3), np.uint8) for w, h in sizes]


def test_a_call_runs_four_passes_and_gives_the_last_two(tmp_path: Path) -> None:
    mapper, paths, views = _call(tmp_path / "a", _noise([(64, 48), (64, 48)]))
    assert mapper.calls == [(paths, {"long_side": 384, "resize_policy": "stretch"}),
                            {"max_steps": 4, "adaptive_stopping": False, "decode_steps": [3, 4]}]
    assert [v.fx_px for v in views] == [400.0, 401.0]
    for v, seen in zip(views, mapper.given, strict=True):
        assert v.pose_before[0][0] == 3.0 and v.pose[0][0] == 4.0
        d = np.load(v.depth_path)
        assert d.dtype == np.float32 and (d == seen[0]).all()


@pytest.mark.parametrize("sizes", [[(64, 36)] * 3, [(64, 48), (128, 96)], [(36, 64), (36, 64)],
                                   [(64, 36)]])
def test_images_of_one_shape_reach_the_model_as_they_are(tmp_path: Path,
                                                         sizes: list[tuple[int, int]]) -> None:
    """The tensor bit for bit that LoopMap's own loader makes of the files, and all its depth."""
    mapper, paths, views = _call(tmp_path / "a", _noise(sizes))
    own = Mapper().sequence(paths).images
    assert mapper.given.tobytes() == own.tobytes() and mapper.given.shape == own.shape
    assert [np.load(v.depth_path).shape for v in views] == [own.shape[2:]] * len(sizes)
    assert not list((tmp_path / "a").glob("framed*"))


WIDE, LESS_WIDE, UPRIGHT = (640, 360), (640, 480), (360, 640)


@pytest.mark.parametrize(("sizes", "grid", "seen"), [  # sizes: width, height; the others: rows, columns
    ([WIDE, LESS_WIDE], (288, 384), [(216, 384), (288, 384)]),
    ([LESS_WIDE, WIDE], (288, 384), [(288, 384), (216, 384)]),
    ([(320, 240), (1280, 720)], (288, 384), [(288, 384), (216, 384)]),
    ([WIDE, (640, 361)], (224, 384), [(216, 384), (217, 384)]),  # 216.6 rows, an odd margin
    ([(640, 390), (640, 400)], (240, 384), [(234, 384), (240, 384)]),  # an odd number of patches
    ([(640, 350), (640, 352)], (224, 384), [(210, 384), (211, 384)]),  # just over whole patches
    ([(361, 640), (480, 640)], (384, 288), [(384, 217), (384, 288)]),
    ([WIDE, UPRIGHT, WIDE], (384, 384), [(216, 384), (384, 216), (216, 384)]),
    ([(1000, 1), (1, 1000)], (384, 384), [(1, 384), (384, 1)]),
])
def test_images_of_several_shapes_keep_their_proportions(
        tmp_path: Path, sizes: list[tuple[int, int]], grid: tuple[int, int],
        seen: list[tuple[int, int]]) -> None:
    """Each lies whole in the middle of the smallest grid of whole patches, resized once, and
    exactly its own pixels are in its depth."""
    mapper, paths, views = _call(tmp_path / "a", _noise(sizes))
    assert mapper.given.shape == (len(sizes), 3, *grid)
    assert [v.fx_px for v in views] == [400.0 + i for i in range(len(sizes))]
    for v, (h, w), path, given in zip(views, seen, paths, mapper.given, strict=True):
        with Image.open(path) as im:
            alone = np.asarray(im.resize((w, h), Image.Resampling.BICUBIC)).transpose(2, 0, 1)
        whole = np.full((3, *grid), 127, np.uint8)
        y, x = (grid[0] - h) // 2, (grid[1] - w) // 2
        whole[:, y:y + h, x:x + w] = alone
        assert (given == whole).all()
        depth = np.load(v.depth_path)
        assert depth.shape == (h, w) and (depth == alone[0]).all()


@pytest.mark.parametrize("size", [WIDE, (640, 361), (361, 640)])
def test_the_stated_lens_goes_with_the_rounded_side(tmp_path: Path, size: tuple[int, int]) -> None:
    """A picture that brightens evenly along its shorter side, beside one of another shape: the
    ray of each depth pixel (``Intrinsics.resized``) meets the brightness that the pixel shows."""
    w, h = size
    K = Intrinsics(500.0, 500.0, w / 2, h / 2, w, h, "given")
    n = min(size)
    ramp = np.round((np.arange(n) + 0.5) / n * 255).astype(np.uint8)
    rgb = np.broadcast_to((ramp[:, None] if h < w else ramp)[..., None], (h, w, 3))
    _, _, [v, _] = _call(tmp_path / "a", [rgb, *_noise([LESS_WIDE])])
    depth = np.load(v.depth_path)
    rows, cols = depth.shape
    G = K.resized(cols, rows)
    if h < w:
        at = K.cy + K.fy * (np.arange(rows) + 0.5 - G.cy) / G.fy
        shown = depth.mean(1)
    else:
        at = K.cx + K.fx * (np.arange(cols) + 0.5 - G.cx) / G.fx
        shown = depth.mean(0)
    off = shown / 255 * n - at  # in pixels of the picture, which shows 255 levels over n
    assert np.abs(off).max() < 1.6 and abs(off.mean()) < 0.1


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
    lines = "".join(json.dumps({"images": [picture(tmp_path / f)], "out_dir": str(tmp_path)}) + "\n"
                    for f in firsts)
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
    _, v = got.views
    assert (v.pose_before[0][3], v.pose[0][3], v.fx_px) == (3.0, 4.0, 9.0)
    d = np.load(v.depth_path)
    assert d.shape == (12, 16) and (d == 4.0).all()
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
        return httpx.Response(200, json={"views": []})

    assert served(sock, answer).multiview(req).views == []
    assert asked == [{"image_paths": ["/big.jpg"], "out_dir": str(tmp_path)}]
    (tmp_path / p.CANCEL_FILE).touch()
    with pytest.raises(InferenceError, match="cancelled while the server was busy"):
        served(sock, lambda _: httpx.Response(503, json={"error": "busy"})).multiview(req)
