"""map.md §5 "Movement and removal on every engine": the older mapper's objects are ``moved``
and ``struck`` from its own ``_moves`` and ``_absence`` records against the base version's
committed records (``service.objects._tracked``), never a hard-coded ``confirmed``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from starlette.testclient import TestClient

from oh_my_slam.mapping.anchor import Sim3
from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.backend import Cloud
from oh_my_slam.service.derived import Derived
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.objects import _tracked
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import CAMERA, FakeBackend, FakeInference, pose, textured
from tests.unit.test_service_api import Client

REC = {"score": 0.8, "label_votes": {"door": 1.6}, "observations": 4, "created_update": 1}


def _world(backend: FakeBackend, door: list[float], seen: int, lamp: bool) -> None:
    """The mapper's objects: a door leaf at ``door`` last seen in update ``seen``, and a lamp
    (both with points in the cloud) unless ``lamp`` is false."""
    backend.objects_world = [{"id": 3, "label": "door", "center": door,
                              "size": [0.9, 0.05, 2.0], **REC, "last_seen_update": seen}]
    xyz = [door, [door[0] + 0.1, door[1], door[2]]]
    ids = [3, 3]
    if lamp:
        backend.objects_world.append({"id": 8, "label": "lamp", "center": [2.0, 1.0, 0.5],
                                      "size": [0.2, 0.2, 0.4], **REC,
                                      "label_votes": {"lamp": 1.6}, "last_seen_update": 1})
        xyz += [[2.0, 1.0, 0.5], [2.0, 1.1, 0.5]]
        ids += [8, 8]
    backend.cloud_world = Cloud(np.array(xyz, np.float32),
                                np.array([[200, 40, 40]] * len(xyz), np.uint8),
                                np.array(ids, np.uint32))


def test_the_older_mapper_reports_moved_and_struck_objects(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend(gauge=Sim3())
    timings = Timings()
    updater = Updater(store, backend, timings, prior_first=False)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    derived = Derived(store, backend.read)
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", derived=derived)

    def objects(c: Client, version: int | None = None) -> dict[int, dict[str, Any]]:
        q = "" if version is None else f"?version={version}"
        doc = c.get(f"/api/maps/m/objects{q}", "Objects")
        return {o["id"]: o for o in doc["objects"]}

    def update(c: Client, k0: int) -> None:
        imgs = {f"i{k}": backend.add(textured(k), pose(10.0 * k, 0.1 * k, 0.0))
                for k in range(k0, k0 + 3)}
        job = c.update("m", [{"name": n, "image": n, "camera_id": "c"} for n in imgs], imgs,
                       cameras={"c": CAMERA})
        assert job["state"] == "committed", job

    with TestClient(create_app(service)) as http:
        c = Client(http, backend, service)
        _world(backend, [1.0, 0.0, 1.0], 1, lamp=True)
        update(c, 0)
        v1 = objects(c)
        assert {o["state"] for o in v1.values()} == {"confirmed"} and set(v1) == {3, 8}
        # version 2: the door moved (its id survives at the new place), the lamp seen gone
        backend.object_changes = {"moved": [3], "removed": [8]}
        _world(backend, [1.0, 2.0, 1.0], 2, lamp=False)
        update(c, 3)
        v2 = objects(c)
        assert v2[3]["state"] == "moved" and v2[3]["moved_from_m"] == v1[3]["centre_m"]
        assert v2[8]["state"] == "struck" and v2[8]["moved_from_m"] is None
        # the committed record's real fields, its last sighting not advanced by absence
        assert v2[8]["mean_rgb"] == v1[8]["mean_rgb"] and v2[8]["centre_m"] == v1[8]["centre_m"]
        assert v2[8]["last_seen_version"] == 1
        # version 3, not seeing the door again: still moved; the struck lamp is omitted
        backend.object_changes = {}
        update(c, 6)
        v3 = objects(c)
        assert set(v3) == {3} and v3[3]["state"] == "moved"
        assert v3[3]["moved_from_m"] == v1[3]["centre_m"]
        # version 4 sees it in place: confirmed again
        _world(backend, [1.0, 2.0, 1.0], 4, lamp=False)
        update(c, 9)
        v4 = objects(c)
        assert v4[3]["state"] == "confirmed" and v4[3]["moved_from_m"] is None
        # an older version reads as it was committed
        assert objects(c, 2)[8]["state"] == "struck"
        # a base version that cannot be read (gone): the records stay as the mapper gives them
        real = derived.get

        def gone(name: str, n: int) -> Any:
            if n == 4:
                raise ApiError("version_gone", "gone", {})
            return real(name, n)

        derived.get = gone  # type: ignore[method-assign]
        backend.object_changes = {"moved": [3]}
        update(c, 12)
        assert objects(c)[3]["state"] == "confirmed"
        derived.get = real  # type: ignore[method-assign]
    jobs.stop(timeout=10)


def test_tracking_needs_a_readable_base() -> None:
    """Without a base version (a first version, a record from before, or one gone) the records
    stay as the mapper gives them; a base record that was struck is never carried."""
    rec = {"id": 1, "state": "confirmed", "moved_from_m": None, "last_seen_version": 2,
           "centre_m": [0.0, 0.0, 0.0]}
    first = SimpleNamespace(version=1, record={})
    assert _tracked(first, [dict(rec)], lambda n: None) == [rec]  # type: ignore[arg-type]
    gone = SimpleNamespace(version=2, record={"objects_base": 1,
                                              "object_changes": {"struck": [5]}})
    assert _tracked(gone, [dict(rec)], lambda n: None) == [rec]  # type: ignore[arg-type]
    assert _tracked(gone, [dict(rec)], None) == [rec]  # type: ignore[arg-type]
    base = {"objects": [{**rec, "id": 5, "state": "struck"}, {**rec, "id": 6}]}
    got = _tracked(gone, [dict(rec)], lambda n: base)  # type: ignore[arg-type]
    assert got == [rec]  # 5 was struck in its base: not again; 6 is not removed
