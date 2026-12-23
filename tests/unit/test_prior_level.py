"""map.md §1 "Level priors" (oms/2.24): a new map whose priors are tilted against the gravity its
photos show is refused, in a job and in its dry run; a weak estimate refuses nothing and is
reported, and the map summary keeps what the first update found."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from oh_my_slam.service import prior_level
from tests.unit.test_service_prior_first import (
    CAM,
    Client,
    base_pose,
    client,  # noqa: F401 (the fixture)
    dry,
    frames_for,
)

UP = np.array([0.0, 0.0, 1.0])


def rot(axis: str, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], float)


def level_camera(yaw: float) -> np.ndarray:
    """A level camera's pose looking along ``yaw``."""
    T = np.eye(4)
    T[:3, :3] = rot("z", yaw) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    return T


def fake(name: str, T: np.ndarray, **kw: Any) -> Any:
    """A frame as the check sees it, its prior ``T``."""
    work = SimpleNamespace(name=name, camera_id="cam", index=int(name[1:]),
                           trust=kw.pop("trust", "metric"), prior={"T_map_cam": T.tolist()})
    return SimpleNamespace(**{"work": work, "reason": None, "unconfirmed": None, "path": Path(name),
                              **kw})


def judged(true: list[np.ndarray], priors: list[np.ndarray],
           off: dict[int, np.ndarray] | None = None) -> dict[str, Any]:
    """The check of ``priors`` for cameras truly at ``true``, whose photos show gravity right,
    but turned by ``off`` for some."""
    ups = {f"f{i}": T[:3, :3].T @ (off or {}).get(i, np.eye(3)) @ UP for i, T in enumerate(true)}
    frames = [fake(f"f{i}", T) for i, T in enumerate(priors)]
    out = prior_level.measure(prior_level.sample(frames, None),
                              lambda fr: SimpleNamespace(up_cam=ups[fr.work.name]))  # type: ignore[arg-type, return-value]
    assert out is not None
    return out


def turned(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:3, :3] = R @ T[:3, :3]
    return out


def test_level_priors_pass_and_a_tilted_frame_or_mount_does_not() -> None:
    true = [level_camera(45.0 * k) for k in range(8)]
    ok = judged(true, true)
    assert (ok["state"], ok["angle_deg"], ok["tilt_of"], ok["frames"], ok["agreeing"]) == (
        "level", 0.0, "map", 8, 8)
    assert not prior_level.refuses(ok) and not prior_level.refuses(None)
    # the priors' frame tilted by 45 degrees: ``up`` taken to +z levels every pose
    bad = judged(true, [turned(rot("x", 45), T) for T in true])
    assert (bad["state"], bad["tilt_of"], bad["agreeing"]) == ("tilted", "map", 8)
    assert bad["angle_deg"] == pytest.approx(45.0) and prior_level.refuses(bad)
    assert np.allclose(rot("x", -45) @ bad["up"], UP, atol=1e-4)
    # each camera points 15 degrees lower than its prior says: no common up in the priors' frame,
    # one in each camera's heading frame (x its viewing direction)
    mount = judged([turned(rot("z", 45.0 * k) @ rot("y", 15) @ rot("z", -45.0 * k), T)
                    for k, T in enumerate(true)], true)
    assert (mount["state"], mount["tilt_of"], mount["agreeing"]) == ("tilted", "camera", 8)
    assert mount["angle_deg"] == pytest.approx(15.0)
    assert np.allclose(rot("y", 15) @ mount["up"], UP, atol=1e-4)


def test_the_limit() -> None:
    true = [level_camera(45.0 * k) for k in range(8)]
    for deg, state in ((9.9, "level"), (10.1, "tilted")):
        assert judged(true, [turned(rot("x", deg), T) for T in true])["state"] == state


def test_a_weak_estimate_refuses_nothing() -> None:
    true = [level_camera(45.0 * k) for k in range(8)]
    tilted = [turned(rot("x", 20), T) for T in true]
    # too few photos, whatever they say
    few = judged(true[:3], tilted[:3])
    assert (few["state"], few["frames"], few["agreeing"]) == ("weak", 3, 3)
    assert few["angle_deg"] == pytest.approx(20.0) and not prior_level.refuses(few)
    # four of eight agree: no majority
    off = {i: rot("z", 90.0 * i) @ rot("y", 40) for i in range(4)}
    assert judged(true, tilted, off)["state"] == "weak"
    # one more, and they decide
    del off[0]
    out = judged(true, tilted, off)
    assert (out["state"], out["agreeing"]) == ("tilted", 5)
    # estimates that scatter by more than 6 degrees tell a tilt far beyond the limit, no other
    loose = {i: rot("z", 45.0 * i) @ rot("y", 9) for i in range(8)}
    for deg, state in ((20, "weak"), (50, "tilted")):
        assert judged(true, [turned(rot("x", deg), T) for T in true], loose)["state"] == state


def test_the_photos_asked() -> None:
    """At most eight, those that passed the checks, in canonical order then the farthest view."""
    look = [level_camera(10.0 * k) for k in range(20)]
    frames = [fake(f"f{i}", T) for i, T in reversed(list(enumerate(look)))]
    names = [fr.work.name for fr in prior_level.sample(frames, None)]
    assert names[:3] in (["f0", "f18", "f9"], ["f0", "f19", "f9"], ["f0", "f19", "f10"])
    assert len(set(names)) == len(names) == prior_level.SAMPLE
    out = [fake("f1", look[1], reason="unusable_image"), fake("f2", look[2], unconfirmed="blur"),
           fake("f3", look[3], trust="none"), fake("f4", look[4], path=None)]
    assert prior_level.sample(out, None) == []
    assert prior_level.sample(frames, {"version": 1}) == []  # an existing map: its rules
    assert prior_level.measure([], lambda fr: SimpleNamespace(up_cam=None)) is None  # type: ignore[arg-type, return-value]


def tilted_frames(c: Client, deg: float, n: int = 6, at: float = 0.0, **kw: Any
                  ) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    """A sweep whose photos show gravity right and whose priors' frame is tilted by ``deg``."""
    poses = [base_pose(at + 30.0 * k) for k in range(n)]
    A = np.eye(4)
    A[:3, :3] = rot("x", deg)
    fr, files = frames_for(c, poses, priors=[A @ T for T in poses], **kw)
    for i, T in enumerate(poses):
        c.backend.ups[hashlib.sha256(files[fr[i]["image"]]).hexdigest()] = T[:3, :3].T @ UP
    return fr, files


@pytest.mark.parametrize("depth", [True, False])
def test_a_new_map_with_tilted_priors_is_refused_as_its_dry_run_says(client: Client,  # noqa: F811
                                                                    depth: bool) -> None:
    fr, files = tilted_frames(client, 45.0, depth=depth)
    told = dry(client, "m", fr, files, cameras={"cam": CAM})["quality"]
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "rejected" and job["result_version"] is None and job["error"] is None
    q = job["quality"]
    assert "priors_not_level" in q["failed_checks"] and not q["accepted"]
    assert q["prior_gravity_deg"] == pytest.approx(45.0, abs=0.1)
    assert q["prior_gravity"]["limit_deg"] == prior_level.LIMIT_DEG
    assert q["prior_gravity"]["state"] == "tilted" and q["prior_gravity"]["tilt_of"] == "map"
    assert told["prior_gravity"] == q["prior_gravity"]
    assert "priors_not_level" in told["failed_checks"]
    client.get("/api/maps/m", status=404)  # no map was created


def test_level_priors_make_the_map_and_later_updates_are_not_checked(client: Client,  # noqa: F811
                                                                     ) -> None:
    fr, files = tilted_frames(client, 0.0)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["quality"]["prior_gravity"]["state"] == "level"
    summary = client.get("/api/maps/m", "MapSummary")
    assert summary["prior_gravity"] == job["quality"]["prior_gravity"]
    fr, files = tilted_frames(client, 0.0, tag="g", at=15.0)
    client.backend.up = (0.0, 0.0, -1.0)  # photos that would read as tilted
    job = client.update("m", fr, files)
    assert job["state"] == "committed"
    assert job["quality"]["prior_gravity"] is None and job["quality"]["prior_gravity_deg"] is None
    assert client.get("/api/maps/m", "MapSummary")["prior_gravity"] == summary["prior_gravity"]


def test_a_weak_estimate_is_reported_with_the_map(client: Client) -> None:  # noqa: F811
    fr, files = tilted_frames(client, 45.0, n=2)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["quality"]["failed_checks"] == []
    level = client.get("/api/maps/m", "MapSummary")["prior_gravity"]
    assert level["state"] == "weak" and level["angle_deg"] == pytest.approx(45.0, abs=0.1)


def test_a_map_made_before_the_check_shows_the_angle_its_first_job_reported(
        client: Client) -> None:  # noqa: F811
    fr, files = tilted_frames(client, 0.0, n=1)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    store = client.service.store
    path = store.dir("m") / "map.json"
    meta = json.loads(path.read_text())
    del meta["prior_gravity"]
    path.write_text(json.dumps(meta))
    kept = client.service.jobs.get(job["job_id"])
    kept.quality = {**kept.quality, "prior_gravity_deg": 44.981}
    assert client.get("/api/maps/m", "MapSummary")["prior_gravity"] == {
        "angle_deg": 44.981, "limit_deg": prior_level.LIMIT_DEG, "state": "unchecked"}
    kept.quality = None  # no angle known: no field
    assert "prior_gravity" not in client.get("/api/maps/m", "MapSummary")


def test_no_gravity_no_check(client: Client) -> None:  # noqa: F811
    fr, files = tilted_frames(client, 45.0)
    real = client.backend.infer
    client.backend.infer = lambda *a, **k: dataclasses.replace(  # type: ignore[method-assign]
        real(*a, **k), up_cam=None)
    job = client.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed" and job["quality"]["prior_gravity"] is None
    assert "prior_gravity" not in client.get("/api/maps/m", "MapSummary")
