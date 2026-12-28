"""The service's real backend (``backend.InferenceBackend``) and its view of the inference server
(``inference``), without a model: the inference client and the reconstruction API are doubles."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from oh_my_slam.client import protocol as p
from oh_my_slam.core.errors import DeviceMemoryError, ServerUnavailableError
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
                  "K_grid": K, "descriptor": None, "gravity": None,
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
                              "descriptor": np.ones(4) if kw["want_gravity"] else None,
                              "gravity": refined if kw["want_gravity"] else None,
                              "image_gravity": raw if kw["want_gravity"] else None})()

    monkeypatch.setattr(rec, "connect_server", lambda: _Client())
    monkeypatch.setattr(rec, "reconstruct_image", reconstruct)
    ignore = np.ones((2, 2), bool)
    m = be.InferenceBackend().infer(tmp_path / "a.jpg", K, gravity=True, ignore=ignore)
    assert seen["ignore"] is ignore
    assert m.depth.tolist() == [[1.0, 0.0]] and m.descriptor is not None
    assert m.up_cam is not None and m.up_cam.tolist() == [0.0, -1.0, 0.0]
    assert m.image_up_cam is not None and m.image_up_cam.tolist() == [0.0, -0.8, 0.6]
    assert seen["max_side"] == be.MONO_GRID_SIDE and seen["want_descriptor"]
    d, Kg, desc, up = be.InferenceBackend().infer(tmp_path / "a.jpg", K).as_tuple()
    assert desc is None and up is None and Kg == K

    def boom() -> Any:
        raise ServerUnavailableError("down")

    monkeypatch.setattr(rec, "connect_server", boom)
    with pytest.raises(ApiError) as err:
        be.InferenceBackend().infer(tmp_path / "a.jpg", K)
    assert err.value.code == "inference_unavailable"


def test_geometry_views_runs_mapanything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                         ) -> None:
    from oh_my_slam.reconstruction import api as rec
    from oh_my_slam.reconstruction import multiview as mv

    class Client(_Client):
        def clone(self, priority: str | None = None) -> Client:
            return Client()

        def multiview(self, req: p.MultiviewRequest) -> p.MultiviewResponse:
            assert req.poses == [np.eye(4).tolist(), None] and req.want_depth
            assert req.intrinsics is not None and req.intrinsics[0] == K.K().tolist()
            out = []
            for i in range(2):
                path = Path(req.out_dir) / f"d{i}.npy"
                np.save(path, np.full((3, 4), 2.0 + i))
                out.append(p.MultiviewView(pose=np.eye(4).tolist(), intrinsics=np.eye(3).tolist(),
                                           width=4, height=3, depth_path=str(path)))
            return p.MultiviewResponse(views=out)

    monkeypatch.setattr(rec, "connect_server", lambda: Client())
    b = be.InferenceBackend()
    views = b.geometry_views([tmp_path / "a.jpg", tmp_path / "b.jpg"], [K, K],
                             [np.eye(4), None], tmp_path / "mv")
    assert [float(v.depth.mean()) for v in views] == [2.0, 3.0]
    assert views[0].depth.dtype == np.float32 and views[1].pose.shape == (4, 4)
    assert mv.DEFAULT_RESOLUTION == 518

    def boom() -> Any:
        raise DeviceMemoryError("oom")

    monkeypatch.setattr(rec, "connect_server", boom)
    with pytest.raises(ApiError) as err:
        b.geometry_views([tmp_path / "a.jpg"], [K], [None], tmp_path / "mv")
    assert err.value.code == "out_of_memory"


# -- the inference server ------------------------------------------------------------------------


def health(status: str, memory: bool = True, error: str | None = None) -> p.Health:
    return p.Health(status=status, device="mps",
                    memory=p.DeviceMemory(allocated_gib=2.0, driver_gib=3.0, limit_gib=10.0)
                    if memory else None,
                    models={"depth": p.ModelStatus(name="depth", error=error)})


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


def test_read_of_an_anchored_map_without_cloud(tmp_path: Path) -> None:
    from oh_my_slam.mapping.anchored import AnchoredMap

    am = AnchoredMap(tmp_path / "mapper")
    am.root.mkdir()
    am.save()
    m = be.InferenceBackend().read(am.root)
    assert m.frames == [] and m.cloud() is None and m.bounds is None
    assert m.depth("k000000") is None and m.image("k000000") is None and m.objects() == []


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
    assert be.InferenceBackend().detect(tmp_path / "a.jpg", (64, 48), ["cup"], 0.5, False) == ["d"]
    assert (seen["labels"], seen["min_score"], seen["defaults"]) == (["cup"], 0.5, False)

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
