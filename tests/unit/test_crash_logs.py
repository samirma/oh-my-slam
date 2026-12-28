"""A crash is logged so that its cause can be found, and nothing starts the inference server again
(inference.md, Crash): real processes, killed or crashed."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from oh_my_slam.client import protocol as p
from oh_my_slam.client.client import InferenceClient
from oh_my_slam.core import paths
from oh_my_slam.core.errors import InputError
from oh_my_slam.server import main as server_main
from oh_my_slam.server.lifecycle import ServerLock, ending
from oh_my_slam.service import main as service_main
from oh_my_slam.service.inference import Inference, stop_inference
from oh_my_slam.service.store import Store
from tests.fakes.stub_server import SERVER_CMD, start_stub_server, stub_env
from tests.unit.test_service_main import REPO, env, sh


def wait(condition: Callable[[], Any], timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.02)


def test_how_a_process_ended() -> None:
    assert ending(-9) == "SIGKILL" and ending(3) == "exit code 3"


def test_a_crashed_inference_server_stays_down_and_its_log_tells_why(
        monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("OH_MY_SLAM_INFERENCE_CMD", " ".join(SERVER_CMD))
    monkeypatch.setenv("PYTHONPATH", stub_env()["PYTHONPATH"])
    inference = Inference()
    inference.ensure_started()
    assert inference.launcher is not None
    try:
        wait(lambda: inference.state()["state"] == "ready")
        with pytest.raises(InputError):
            InferenceClient().gravity(p.GravityRequest(image_path="no-such-image.jpg"))
        os.kill(inference.launcher.pid, signal.SIGSEGV)
        wait(lambda: "crashed (SIGSEGV)" in caplog.text)
        health = inference.state()
        assert health["state"] == "down"
        assert health["error"] == "the inference server crashed (SIGSEGV): see its log, server.log"
        assert not ServerLock.is_held()  # nothing started it again
        text = paths.server_log().read_text()
        assert "no-such-image.jpg" in text  # the work in hand
        assert "Fatal Python error: Segmentation fault" in text and "Current thread" in text
        # a service that did not start it knows the crash from what the server left
        assert "ended without being stopped" in Inference().state()["error"]
        start_stub_server()
        assert "the server before this one" in paths.server_log().read_text()
    finally:
        stop_inference()
    assert "crashed" not in Inference().state()["error"]


def test_an_error_that_ends_the_inference_server_is_logged_with_its_stack(
        caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_main.faulthandler, "enable", lambda: None)
    monkeypatch.chdir(".")

    def broken() -> Any:
        raise RuntimeError("no models here")

    with pytest.raises(RuntimeError):
        server_main.serve(broken)
    record = next(r for r in caplog.records if r.getMessage() == "the server crashed")
    assert record.exc_info is not None and "no models here" in caplog.text


def test_a_crash_of_the_service_is_logged(tmp_path: Path) -> None:
    def start() -> tuple[subprocess.Popen[str], str]:
        proc = subprocess.Popen([str(REPO / "server.sh"), "--data", str(tmp_path / "data"),
                                 "--host", "127.0.0.1", "--port", "0"], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, env=env(tmp_path))
        assert proc.stderr is not None
        return proc, proc.stderr.readline().split()[-1]

    log = tmp_path / "data" / "oms" / "service.log"
    proc, url = start()
    assert httpx.get(f"{url}api/health", timeout=10).status_code == 200
    proc.send_signal(signal.SIGSEGV)
    assert proc.wait(30) == -signal.SIGSEGV
    assert "Fatal Python error: Segmentation fault" in log.read_text()
    assert "the service before this one" not in log.read_text()
    proc, _ = start()
    assert "the service before this one crashed or was killed" in log.read_text()
    sh(tmp_path, "--stop")
    proc.wait(30)


def test_an_error_that_ends_the_service_is_logged_with_its_stack(tmp_path: Path) -> None:
    code = ("from oh_my_slam.service import main as m, jobs\n"
            "def broken(*a): raise RuntimeError('no jobs here')\n"
            "jobs.Jobs.load = broken\n"
            f"m.main(['--data', {str(tmp_path / 'data')!r}, '--port', '0', '--host', '127.0.0.1'])")
    assert subprocess.run([sys.executable, "-c", code], env=env(tmp_path), capture_output=True,
                          timeout=60).returncode == 1
    text = (tmp_path / "data" / "oms" / "service.log").read_text()
    assert "the service crashed" in text and "RuntimeError: no jobs here" in text
    assert logging.getLogger(service_main.__name__) is service_main.log
    assert not ServerLock.is_held(Store(tmp_path / "data").root / service_main.LOCK)
