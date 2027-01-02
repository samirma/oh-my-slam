"""The service's real backend (``backend.InferenceBackend``) and its view of the inference server
(``inference``), without a model: the inference client and the reconstruction API are doubles."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from oh_my_slam.client import protocol as p
from oh_my_slam.core.errors import DeviceMemoryError, InferenceError, ServerUnavailableError
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.service import backend as be
from oh_my_slam.service import inference as inf
from oh_my_slam.service.errors import ApiError

K = Intrinsics(300.0, 300.0, 160.0, 120.0, 320, 240, "given")


# -- the depth model -----------------------------------------------------------------------------


class _Client:
    priorities: ClassVar[list[str | None]] = []  # of the clones asked for

    def close(self) -> None:
        pass

    def clone(self, priority: str | None = None) -> _Client:
        _Client.priorities.append(priority)
        return _Client()


def test_an_interactive_backend_asks_ahead_of_fusion(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.reconstruction import api as rec

    monkeypatch.setattr(rec, "connect_server", lambda: _Client())
    monkeypatch.setattr(rec, "reconstruct_image", lambda path, **kw: type(
        "F", (), {"depth": np.ones((2, 2), np.float32), "valid": np.ones((2, 2), bool),
                  "K_grid": K, "gravity": None,
                  "image_gravity": None})())
    _Client.priorities = []
    fast = be.InferenceBackend().interactive()
    assert fast.priority == "interactive"
    fast.infer(tmp_path / "a.jpg", K)
    be.InferenceBackend().infer(tmp_path / "a.jpg", K)
    assert _Client.priorities == ["interactive", None]


def test_infer_returns_the_monocular_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                           ) -> None:
    from oh_my_slam.reconstruction import api as rec

    seen: dict[str, Any] = {}
    refined, raw = (type("G", (), {"up_cam": up})() for up in ((0.0, -1.0, 0.0),
                                                               (0.0, -0.8, 0.6)))

    def reconstruct(path: Path, **kw: Any) -> Any:
        seen.update(kw)
        return type("F", (), {"depth": np.array([[1.0, 3.0]], np.float32),
                              "valid": np.array([[True, False]]), "K_grid": K,
                              "gravity": refined if kw["want_gravity"] else None,
                              "image_gravity": raw if kw["want_gravity"] else None})()

    monkeypatch.setattr(rec, "connect_server", lambda: _Client())
    monkeypatch.setattr(rec, "reconstruct_image", reconstruct)
    ignore = np.ones((2, 2), bool)
    m = be.InferenceBackend().infer(tmp_path / "a.jpg", K, gravity=True, ignore=ignore)
    assert seen["ignore"] is ignore
    assert m.depth.tolist() == [[1.0, 0.0]]
    assert m.up_cam is not None and m.up_cam.tolist() == [0.0, -1.0, 0.0]
    assert m.image_up_cam is not None and m.image_up_cam.tolist() == [0.0, -0.8, 0.6]
    assert seen["max_side"] == be.MONO_GRID_SIDE
    plain = be.InferenceBackend().infer(tmp_path / "a.jpg", K)
    assert plain.up_cam is None and plain.K_grid == K

    def boom() -> Any:
        raise ServerUnavailableError("down")

    monkeypatch.setattr(rec, "connect_server", boom)
    with pytest.raises(ApiError) as err:
        be.InferenceBackend().infer(tmp_path / "a.jpg", K)
    assert err.value.code == "inference_unavailable"


class _Views(_Client):
    """Answers ``multiview`` with depths of 2 and 3 units, or waits for its cancel."""

    hangs = False

    def clone(self, priority: str | None = None) -> _Views:
        return self

    def multiview(self, req: p.MultiviewRequest) -> p.MultiviewResponse:
        folder = Path(req.out_dir)
        if self.hangs:
            for _ in range(1000):
                if (folder / p.CANCEL_FILE).exists():
                    raise InferenceError("cancelled")
                time.sleep(0.01)
        out = []
        for i in range(len(req.image_paths)):
            np.save(folder / f"d{i}.npy", np.full((3, 4), 2.0 + i))
            pose = np.eye(4)
            pose[0, 3] = i
            out.append(p.MultiviewView(pose_before=np.eye(4).tolist(), pose=pose.tolist(),
                                       fx_px=5.0, depth_path=str(folder / f"d{i}.npy")))
        return p.MultiviewResponse(views=out, width=4, height=3)


def test_views_asks_the_multi_view_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.reconstruction import api as rec

    client = _Views()
    monkeypatch.setattr(rec, "connect_server", lambda: client)
    monkeypatch.setattr(be, "CANCEL_POLL_S", 0.01)
    b = be.InferenceBackend()
    images = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    got = b.views(images, tmp_path / "one")
    assert [float(a.depth.mean()) for a in got] == [2.0, 3.0] and got[0].depth.dtype == np.float32
    assert [a.T[0, 3] for a in got] == [0.0, 1.0] and got[1].before[0, 3] == 0.0
    assert got[0].fx == 5.0
    # a cancel ends a call that runs, and so does a stop of the service
    client.hangs = True
    with pytest.raises(ApiError) as err:
        asked = iter([False, False])
        b.views(images, tmp_path / "two", lambda: next(asked, True))
    assert err.value.code == "internal" and "cancelled" in str(err.value)
    b.terminate()
    with pytest.raises(ApiError) as err:
        b.views(images, tmp_path / "three")
    assert err.value.details["stage"] == "service_stop"

    def boom() -> Any:
        raise DeviceMemoryError("oom")

    monkeypatch.setattr(rec, "connect_server", boom)
    with pytest.raises(ApiError) as err:
        be.InferenceBackend().views(images, tmp_path / "four")
    assert err.value.code == "out_of_memory"


# -- the inference server ------------------------------------------------------------------------


def health(status: str, memory: bool = True, error: str | None = None) -> p.Health:
    return p.Health(status=status, device="mps",
                    memory=p.DeviceMemory(allocated_gib=2.0, driver_gib=3.0, limit_gib=10.0)
                    if memory else None,
                    models={"depth": p.ModelStatus(name="depth", loaded=error is None,
                                                    error=error)})


def test_inference_ready_and_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers: list[Any] = []

    def ask(self: Any, timeout: float = 1.0) -> p.Health:
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(inf.InferenceClient, "health", ask)
    answers[:] = [health("ready")]
    inf.inference_ready()
    for a, state in ((ServerUnavailableError("no socket"), "down"), (health("loading"), "starting")):
        answers[:] = [a]
        with pytest.raises(ApiError) as e:
            inf.inference_ready()
        assert e.value.code == "inference_unavailable" and e.value.details["state"] == state
    answers[:] = [health("ready")]
    be.InferenceBackend().require_inference()
    i = inf.Inference()
    answers[:] = [health("ready"), health("degraded"), health("error", False, "no weights"),
                  health("error", False), ServerUnavailableError("no socket")]
    s = i.state()
    assert s == {"state": "ready", "device": "mps", "memory_used_gb": 2.147,
                 "memory_cap_gb": 10.737, "error": None}
    assert i.state()["error"].startswith("2.00 of 10.00 GiB")
    assert i.state()["error"] == "depth: no weights"
    assert i.state() == {"state": "down", "device": "mps", "memory_used_gb": None,
                         "memory_cap_gb": None, "error": "models failed to load"}
    assert i.state()["state"] == "down" and not i.started


def test_the_service_starts_and_stops_the_inference_server(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flag = tmp_path / "ran"
    monkeypatch.setenv("OH_MY_SLAM_INFERENCE_CMD",
                       f"{sys.executable} -c \"import sys, time; open('{flag}', 'a')"
                       f".write(' '.join(sys.argv[1:]) + ';'); time.sleep(1)\"")
    monkeypatch.setattr(inf.ServerLock, "is_held", staticmethod(lambda path=None: False))
    i = inf.Inference()
    i.ensure_started()
    assert i.started and i.state()["state"] == "starting"
    i.launcher.wait(10)  # type: ignore[union-attr]
    assert i.state()["state"] == "down"
    assert flag.read_text() == ";"
    monkeypatch.delenv("OH_MY_SLAM_INFERENCE_CMD")
    assert inf.inference_cmd()[1:] == ["-m", "oh_my_slam.server.main"]
    # already answering, or starting (its process holds the lock): nothing is launched
    j = inf.Inference()
    monkeypatch.setattr(inf.InferenceClient, "health", lambda self, timeout=1.0: health("ready"))
    j.ensure_started()
    assert not j.started

    def down(self: Any, timeout: float = 1.0) -> p.Health:
        raise ServerUnavailableError("no socket")

    monkeypatch.setattr(inf.InferenceClient, "health", down)
    monkeypatch.setattr(inf.ServerLock, "is_held", staticmethod(lambda path=None: True))
    j.ensure_started()
    assert not j.started and j.state()["state"] == "starting"


def _holder(script: str) -> subprocess.Popen[str]:
    """A process holding the inference server's lock as ``script`` does, once it prints."""
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert child.stdout is not None and child.stdout.readline() == "held\n"
    return child


HOLD = ("import signal, time\n"
        "from oh_my_slam.server.lifecycle import ServerLock\n"
        "{extra}"
        "ServerLock().acquire()\n"
        "print('held', flush=True)\n"
        "time.sleep(60)\n")


def test_stop_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    from oh_my_slam.core import paths

    assert inf.stop_inference() == "the inference server was not running"
    child = _holder(HOLD.format(extra=""))
    assert inf.stop_inference() == f"stopped the inference server (pid {child.pid})"
    assert child.wait(10) == -signal.SIGTERM
    monkeypatch.setattr(inf, "STOP_TIMEOUT_S", 0.3)
    child = _holder(HOLD.format(extra="signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"))
    assert inf.stop_inference() == f"stopped the inference server (pid {child.pid}, killed)"
    assert child.wait(10) == -signal.SIGKILL
    child = _holder("import fcntl, os, time\n"
                    f"fd = os.open({str(paths.lock_file())!r}, os.O_RDWR | os.O_CREAT)\n"
                    "os.ftruncate(fd, 0)\n"
                    "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                    "print('held', flush=True)\n"
                    "time.sleep(60)\n")
    try:
        assert "without its pid" in inf.stop_inference()
    finally:
        child.kill()
        child.wait(10)


def test_read_of_a_map_without_points(tmp_path: Path) -> None:
    from oh_my_slam.mapping.fused_map import FusedMap

    fm = FusedMap(tmp_path)
    fm.save()
    m = be.InferenceBackend().read(tmp_path)
    assert m.cloud() is None and m.depth("k000000") is None


def test_detect_asks_the_detector_on_a_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                            ) -> None:
    from oh_my_slam.reconstruction import api as rec
    from oh_my_slam.segmentation import api as seg

    seen: dict[str, Any] = {}

    def detect_on_grid(path: Path, grid: tuple[int, int], client: Any, **kw: Any) -> list[Any]:
        seen["grid"] = grid
        seen.update(kw)
        return ["d"]

    monkeypatch.setattr(rec, "connect_server", lambda: _Client())
    monkeypatch.setattr(seg, "detect_on_grid", detect_on_grid)
    assert be.InferenceBackend().detect(tmp_path / "a.jpg", (64, 48)) == ["d"]
    assert seen["grid"] == (64, 48) and seen["min_score"] == be.MAP_MIN_SCORE
    assert seen["defaults"] is True and seen["labels"] == ()
    # frame analysis: its own threshold, and the labels alone with labels_only (api.md §7)
    assert be.InferenceBackend().detect(tmp_path / "a.jpg", (64, 48), ["cup", "egg"], 0.5, False,
                                        ["egg"]) == ["d"]
    assert (seen["labels"], seen["min_score"], seen["defaults"], seen["scored"]) == (
        ["cup", "egg"], 0.5, False, ["egg"])

    def boom() -> Any:
        raise ServerUnavailableError("down")

    monkeypatch.setattr(rec, "connect_server", boom)
    with pytest.raises(ApiError) as err:
        be.InferenceBackend().detect(tmp_path / "a.jpg", (64, 48))
    assert err.value.code == "inference_unavailable"


def test_look_closer_asks_the_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.reconstruction import api as rec
    from oh_my_slam.segmentation import api as seg

    seen: list[Any] = []

    def look_closer(path: Path, regions: Any, dets: Any, grid: Any, client: Any,
                    min_score: float, labels: Any = ()) -> list[Any]:
        seen.append((regions, dets, grid, min_score))
        return ["d", "e"]

    monkeypatch.setattr(rec, "connect_server", lambda: _Client())
    monkeypatch.setattr(seg, "look_closer", look_closer)
    assert be.InferenceBackend().look_closer(tmp_path / "a.jpg", ["r"], ["d"], (64, 48)) == ["d", "e"]
    assert seen == [(["r"], ["d"], (64, 48), be.MAP_MIN_SCORE)]

    def boom() -> Any:
        raise ServerUnavailableError("down")

    monkeypatch.setattr(rec, "connect_server", boom)
    with pytest.raises(ApiError) as err:
        be.InferenceBackend().look_closer(tmp_path / "a.jpg", [], [], (64, 48))
    assert err.value.code == "inference_unavailable"


def test_any_other_pipeline_error_is_internal() -> None:
    from oh_my_slam.core.errors import OhMySlamError

    got = be.api_error(OhMySlamError("odd"))
    assert got.code == "internal" and "odd" in str(got)
