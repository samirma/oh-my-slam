"""A service over ``FakeBackend`` whose images are rendered from a textured room
(``tests.synth.room``): the ``client`` fixture, its camera and its frames."""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import FakeBackend, FakeInference
from tests.synth.room import Room, jpeg, render
from tests.unit.test_service_api import Client

CAM = {"fx": 160.0, "fy": 160.0, "cx": 160.0, "cy": 120.0, "width": 320, "height": 240}


@functools.lru_cache(maxsize=128)
def _shot(key: tuple[float, ...]) -> tuple[bytes, np.ndarray]:
    rgb, z = render(Room(), np.array(key).reshape(4, 4),
                    Intrinsics(160.0, 160.0, 160.0, 120.0, 320, 240), supersample=1)
    return jpeg(rgb), z


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend(focal=0.5)
    timings = Timings()
    updater = Updater(store, backend, timings)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    derived.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run, derived=derived, backend=backend)
    with TestClient(create_app(service)) as http:
        yield Client(http, backend, service)
    jobs.stop(timeout=10)
    derived.stop()


def frames_for(c: Client, poses: list[np.ndarray], tag: str
               ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """The room's images from ``poses`` (room frame), named ``<tag><index>``."""
    files = {}
    for i, T in enumerate(poses):
        img, z = _shot(tuple(np.round(T, 9).ravel().tolist()))
        files[f"{tag}{i}"] = c.backend.add(img, T)
        c.backend.mono_depth[hashlib.sha256(img).hexdigest()] = z
    return [{"name": n, "image": n, "camera_id": "cam"} for n in files], files
