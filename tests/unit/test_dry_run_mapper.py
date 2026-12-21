"""The dry run and the height gate of a map the older mapper builds (``Updater(prior_first=
False)``): the dry run predicts statuses without a registration (README "Dry run"), and a
registered frame whose camera height disagrees with the one sent gives no content (map.md §2)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

from oh_my_slam.service.app import Service, create_app
from oh_my_slam.service.jobs import Jobs
from oh_my_slam.service.store import Store
from oh_my_slam.service.timings import Timings
from oh_my_slam.service.update import Updater
from tests.fakes.service import CAMERA, FakeBackend, FakeInference, plain, png16, pose, textured
from tests.synth.room import jpeg as jpeg_of
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import dry


@pytest.fixture
def client(tmp_path: Path) -> Iterator[Client]:
    """The older mapper's path for every map, with dry runs."""
    store = Store(tmp_path / "data")
    store.create()
    backend = FakeBackend()
    timings = Timings()
    updater = Updater(store, backend, timings, prior_first=False)
    jobs = Jobs(store.jobs, updater, timings.predict_update)
    jobs.start()
    service = Service(store, jobs, FakeInference(), backend.require_inference, timings=timings,
                      version="test", dry_run=updater.dry_run)
    with TestClient(create_app(service)) as http:
        yield Client(http, backend, service)
    jobs.stop(timeout=10)


def _metric(T: np.ndarray) -> dict[str, Any]:
    return {"trust": "metric", "T_map_cam": T.tolist(), "sigma_pos_m": 0.02,
            "sigma_rot_deg": 1.0}


def _suspicious() -> bytes:
    img = np.full((240, 320, 3), 128, np.uint8)
    cv2.rectangle(img, (40, 40), (280, 200), (30, 30, 30), 3)
    return jpeg_of(img)


def test_a_dry_run_on_the_older_mapper(client: Client) -> None:
    T0, T1 = pose(0, 0.0, 0.0), pose(30, 0.2, 0.0)
    files = {"a": client.backend.add(textured(1), T0), "b": textured(1), "p": plain(),
             "n": textured(9), "c": client.backend.add(textured(2), T1),
             "cd": png16(np.full((240, 320), 200)), "q": textured(1), "s": _suspicious()}
    frames = [
        {"name": "a", "image": "a", "camera_id": "cam", "prior": _metric(T0)},
        # no prior, linked to a, 0.2 m away: rejected too_close
        {"name": "q", "image": "q", "camera_id": "cam", "depth": "cd"},
        {"name": "b", "image": "b", "camera_id": "cam", "prior": _metric(T0)},  # duplicate
        {"name": "p", "image": "p", "camera_id": "cam", "prior": _metric(T1)},  # plain: kept
        {"name": "n", "image": "n", "camera_id": "cam"},  # no prior, no link: no_overlap
        {"name": "c", "image": "c", "camera_id": "cam", "prior": _metric(T1),
         "depth": "cd"},  # 0.2 m away: kept too_close
        {"name": "s", "image": "s", "camera_id": "cam"},  # suspicious, measured: too_close
    ]
    client.backend.mono = 0.2
    out = dry(client, "m", frames, files, cameras={"cam": CAMERA})
    rows = {r["name"]: (r["predicted_status"], r["predicted_reason"]) for r in out["frames"]}
    assert rows == {"a": ("registered", None), "b": ("rejected", "duplicate"),
                    "p": ("kept_at_prior", "plain"), "n": ("rejected", "no_overlap"),
                    "c": ("kept_at_prior", "too_close"), "q": ("rejected", "too_close"),
                    "s": ("rejected", "too_close")}
    by = {r["name"]: r for r in out["frames"]}
    assert by["b"]["duplicate_of"] == "a" and by["c"]["scene_distance_m"] == 0.2
    assert all(r["map_inliers"] is None for r in out["frames"])
    assert out["quality"]["height_inconsistent"] == []


def test_the_height_gate_on_the_older_mapper(client: Client) -> None:
    turn = [pose(a, 0.0, 0.0, 1.2) for a in (0, 30, 60, 90)]
    frames, files = [], {}
    for i, T in enumerate(turn):
        files[f"t{i}"] = client.backend.add(textured(700 + i), T)
        frames.append({"name": f"t{i}", "image": f"t{i}", "camera_id": "cam",
                       "prior": _metric(T), "height_above_floor_m": 1.2,
                       "height_sigma_m": 0.01})
    frames[2]["height_above_floor_m"] = 0.5
    job = client.update("m", frames, files, {"cam": CAMERA})
    assert [i["status"] for i in job["inputs"]] == ["registered"] * 4
    assert job["quality"]["height_inconsistent"] == ["t2"]
    rows = {r["name"]: r for r in client.service.store.version("m")["frames"]}
    assert rows["t2"]["height_inconsistent"] and "height_inconsistent" not in rows["t1"]


def _drifting(T: np.ndarray, epoch: int = 0) -> dict[str, Any]:
    return {**_metric(T), "trust": "drifting", "odometry_epoch": epoch}


def test_a_dry_run_predicts_duplicates_of_stored_frames(client: Client) -> None:
    """api.md §4 "Dry run" (R0368): on a later update of the older mapper's map, a pose
    duplicate of a stored image-confirmed frame is predicted from a metric prior as sent and a
    drifting one as placed through the previous version's estimate, when the images agree; the
    job then gives the same statuses. No registration runs."""
    T = [pose(30.0 * k, 0.5 * k, 0.0) for k in range(3)]
    img = {f"m{k}": client.backend.add(textured(k), T[k]) for k in range(3)}
    client.update("m", [{"name": n, "image": n, "camera_id": "cam", "prior": _metric(t)}
                        for n, t in zip(img, T, strict=True)], img, {"cam": CAMERA})
    drift = np.eye(4)
    drift[0, 3] = 1.0  # the odometry's frame: 1 m along x
    D = [pose(25.0 * k, 0.4 * k, 0.3) for k in range(3)]
    dimg = {f"d{k}": client.backend.add(textured(20 + k), D[k]) for k in range(3)}
    client.update("m", [{"name": n, "image": n, "camera_id": "cam",
                         "prior": _drifting(drift @ t)}
                        for n, t in zip(dimg, D, strict=True)], dimg)
    # a kept frame, no duplicate of which is predicted
    k_img = plain()
    client.update("m", [{"name": "kept", "image": "k", "camera_id": "cam",
                         "prior": _metric(pose(200.0, 0.0, 2.0))}], {"k": k_img})
    calls = len(client.backend.calls)
    near = pose(200.0, 0.0, 2.0)
    files = {"a": img["m0"], "b": dimg["d1"],
             "c": client.backend.add(textured(90), T[1]),  # m1's place, its image changed
             "n": client.backend.add(textured(91), near)}
    frames = [
        {"name": "a", "image": "a", "camera_id": "cam", "prior": _metric(T[0])},
        {"name": "b", "image": "b", "camera_id": "cam", "prior": _drifting(drift @ D[1])},
        {"name": "c", "image": "c", "camera_id": "cam", "prior": _metric(T[1])},
        {"name": "n", "image": "n", "camera_id": "cam", "prior": _metric(near)},
    ]
    out = dry(client, "m", frames, files)
    assert len(client.backend.calls) == calls  # nothing registered
    rows = [(r["predicted_status"], r["predicted_reason"], r.get("duplicate_of"))
            for r in out["frames"]]
    assert rows == [("rejected", "duplicate", "m0"), ("rejected", "duplicate", "d1"),
                    ("registered", None, None), ("registered", None, None)]
    job = client.update("m", frames, files)
    assert [(i["status"], i["reason"], i.get("duplicate_of")) for i in job["inputs"]] == rows


def test_a_dry_run_places_drifting_priors_by_the_epoch_rules() -> None:
    """The pose a duplicate is predicted at: a metric prior as sent; a drifting one through the
    previous estimate, as sent without one or when of another epoch than the estimate's; none
    without a prior."""
    from types import SimpleNamespace

    from oh_my_slam.mapping.anchor import Sim3
    from oh_my_slam.service.dry_run import _predicted_pose

    def at(p: dict[str, Any] | None, sim: Sim3 | None, epoch: int = 0) -> Any:
        work = SimpleNamespace(prior=p, trust="none" if p is None else p["trust"])
        return _predicted_pose(SimpleNamespace(work=work), None, False,  # type: ignore[arg-type]
                               sim, epoch)

    P = pose(30, 1.0, 2.0)
    sim = Sim3(1.0, np.eye(3), np.array([0.5, 0.0, 0.0]))
    np.testing.assert_allclose(at(_metric(P), sim), P)
    np.testing.assert_allclose(at(_drifting(P), None), P)
    np.testing.assert_allclose(at(_drifting(P), sim)[:3, 3], P[:3, 3] - [0.5, 0.0, 0.0])
    np.testing.assert_allclose(at(_drifting(P), sim, 1), P)
    assert at(None, sim) is None and at({"trust": "none"}, sim) is None


def test_a_dry_run_measures_every_suspicious_frame(client: Client) -> None:
    """The input checks are the job's: the monocular depth of every suspicious frame is
    measured (``too_close``), however many the request holds."""
    img = _suspicious()
    client.backend.mono = 0.2
    out = dry(client, "m", [{"name": f"s{i}", "image": "s", "camera_id": "cam"}
                            for i in range(6)], {"s": img}, cameras={"cam": CAMERA})
    assert [r["predicted_reason"] for r in out["frames"]] == ["too_close"] * 6
