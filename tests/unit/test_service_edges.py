"""The API at its edges: names that differ only in case, JSON that is not JSON, parameters out of
range, many long polls, and what the OpenAPI document says of them."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import navgrid
from oh_my_slam.service import app, nav, routes, schema
from oh_my_slam.service.backend import Cloud
from oh_my_slam.service.errors import ApiError
from tests.fakes.service import CAMERA, multipart, textured
from tests.synth import rooms
from tests.unit.test_service_api import Client, client, frames_of, one  # noqa: F401
from tests.unit.test_service_nav import CAM320, Nav, _png, scene_frames
from tests.unit.test_service_nav import nav as nav_client  # noqa: F401


def refused(doc: dict[str, Any], field: str, code: str = "invalid_request") -> None:
    assert doc["error"]["code"] == code, doc
    assert doc["error"]["details"].get("field") == field, doc


# -- map names -------------------------------------------------------------------------------------


def test_a_map_is_only_found_under_its_own_spelling(client: Client) -> None:  # noqa: F811
    frames, files, _ = frames_of(client, 3)
    assert client.update("home", frames, files, {"cam": CAMERA})["state"] == "committed"
    for path in ("", "/versions", "/frames", "/pose"):
        assert client.get(f"/api/maps/HOME{path}", status=404)["error"]["code"] == "map_not_found"
    r = client.http.delete("/api/maps/HOME")
    assert r.status_code == 404 and client.check(r, None)["error"]["code"] == "map_not_found"
    r = client.http.post("/api/maps/HOME/revert", json={"to_version": 1})
    assert r.status_code == 404
    for query in ("", "?dry_run=1"):
        refused(client.post_update("Home", one(), {"a": textured(1)}, 400, query), "name")
    assert client.get("/api/maps/home", "MapSummary")["latest_version"] == 1
    assert [m["name"] for m in client.get("/api/maps", "Maps")["maps"]] == ["home"]
    assert client.http.delete("/api/maps/home").status_code == 204


def test_a_waiting_job_s_map_name_is_taken_and_never_deleted_in_other_case(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    go, started = threading.Event(), threading.Event()
    real = client.service.jobs.runner

    def slow(job: Any, changed: Any) -> None:
        started.set()
        go.wait(20)
        real(job, changed)

    monkeypatch.setattr(client.service.jobs, "runner", slow)
    frames, files, _ = frames_of(client, 3)
    job = client.post_update("home", {"frames": frames, "cameras": {"cam": CAMERA}}, files)
    try:
        assert started.wait(10)
        refused(client.post_update("HOME", one(), {"a": textured(1)}, 400), "name")
        assert client.http.delete("/api/maps/home").status_code == 409
        assert client.http.delete("/api/maps/HOME").status_code == 404
    finally:
        go.set()
    assert client.wait(job["job_id"])["state"] == "committed"
    assert client.get("/api/maps/home", "MapSummary")["frames"] == 3


def test_a_name_does_not_end_in_a_newline(client: Client) -> None:  # noqa: F811
    refused(client.get("/api/maps/home%0A", status=400), "name")


# -- request JSON ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "field"), [
    ('{"a": [1, {"b": NaN}]}', "a[1].b"), ('{"a": -Infinity}', "a"), ('{"a": 1e999}', "a"),
    ('{"a": 1' + "0" * 400 + "}", "a"), ('{"a": 1' + "0" * 5000 + "}", "request"),
    ("NaN", "request"), ('{"a": "\\ud800"}', "a"), ('{"a": {"\\ud800": 1}}', "a"),
    ('{"\\ud800": 1}', "request"), ("[" * 40 + "]" * 40, "request"),
    ("[" * 200_000 + "]" * 200_000, "request"), ("{nope", "request"),
    ('{"a": NaN, "b": "\\ud800"}', "a"),
])
def test_json_that_no_answer_could_repeat_is_refused(text: str, field: str) -> None:
    with pytest.raises(ApiError) as e:
        schema.parse(text.encode(), "the 'request' part", "request")
    assert e.value.code == "invalid_request" and e.value.details == {"field": field}
    e.value.message.encode()  # the answer can be written


def test_json_as_clients_send_it_is_read_unchanged() -> None:
    doc = {"a": [1, 2.5, -0.0, True, None, "caf\u00e9 \U0001f600"], "b": {"c": {}}, "d": 1e308}
    assert schema.parse(json.dumps(doc).encode(), "the body", "body") == doc


def test_a_camera_or_sigma_that_is_nan_never_reaches_a_map(client: Client) -> None:  # noqa: F811
    frames, files, _ = frames_of(client, 3)
    client.update("m", frames, files, {"cam": CAMERA})
    spare = {**one(), "cameras": {"spare": {**CAMERA, "cx": float("nan")}}}
    refused(client.post_update("m", spare, {"a": textured(1)}, 400), "cameras.spare.cx")
    prior = {**frames[0]["prior"], "sigma_pos_m": float("nan")}
    refused(client.post_update("m", one(prior=prior), {"a": textured(1)}, 400),
            "frames[0].prior.sigma_pos_m")
    refused(client.post_update("m", {**one(), "labels": ["\ud800"]}, {"a": textured(1)}, 400),
            "labels")
    r = client.http.post("/api/maps/m/revert", content=b'{"to_version": NaN}',
                         headers={"content-type": "application/json"})
    refused(client.check(r, None), "to_version")
    assert client.get("/api/maps/m", "MapSummary")["latest_version"] == 1


def test_a_missing_or_unknown_field_is_named_itself(client: Client) -> None:  # noqa: F811
    refused(client.post_update("m", {}, {}, 400), "frames")
    refused(client.post_update("m", {**one(), "labelsx": 1}, {}, 400), "labelsx")
    refused(client.post_update("m", {"frames": [{"name": "a", "camera_id": "c"}]}, {}, 400),
            "frames[0].image")


# -- parameters ------------------------------------------------------------------------------------


def test_whole_numbers() -> None:
    assert [app.whole(s) for s in ("0", "12", "\u00b2", "\u0662", "-1", "1.0", "", "9" * 5000)] == \
        [0, 12, None, None, None, None, None, None]


def test_numbers_that_are_not_ascii_digits_are_refused(client: Client) -> None:  # noqa: F811
    frames, files, _ = frames_of(client, 3)
    client.update("m", frames, files, {"cam": CAMERA})
    for bad in ("%C2%B2", "9" * 5000, "-1", "x"):
        refused(client.get(f"/api/maps/m?version={bad}", status=400), "version")
        refused(client.get(f"/api/jobs?limit={bad}", status=400), "limit")
    for bad in ("2", "-1", "true", "false", ""):
        refused(client.post_update("m", one(), {"a": textured(1)}, 400, f"?dry_run={bad}"),
                "dry_run")
    job = client.post_update("m", one(name="z"), {"a": textured(1)}, query="?dry_run=0")
    assert client.wait(job["job_id"])["state"] in ("committed", "rejected")  # a real update


def test_a_few_points_are_answered_however_the_cloud_lies(
        nav_client: Nav) -> None:  # noqa: F811
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    xyz = np.concatenate([corners * s for s in (0.2, 0.5, 0.9)])  # around the origin
    nav_client.backend.cloud = Cloud(xyz, np.zeros((24, 3), np.uint8), np.zeros(24, np.uint32))
    frames, files = scene_frames(nav_client, rooms.two_rooms(), rooms.tour()[::12])
    nav_client.update("p", frames, files, {"cam": CAM320})
    box = "min=-1,-1,-1&max=1,1,1"
    for cap in (1, 3, 5, 7):
        doc = nav_client.get(f"/api/maps/p/points?{box}&max_points={cap}", "Points")
        assert doc["truncated"] and doc["xyz"]["shape"] == [cap, 3]
    assert not nav_client.get(f"/api/maps/p/points?{box}&max_points=24", "Points")["truncated"]


def _disc_unclipped(lay: Any, xy: np.ndarray, radius: float) -> set[tuple[int, int]]:
    R, C = lay.shape
    me = lay.cell_of(xy)
    return {(r, c) for r in range(R) for c in range(C) if (r, c) == me or np.hypot(
        lay.origin[0] + (c + 0.5) * lay.cell - xy[0],
        lay.origin[1] + (r + 0.5) * lay.cell - xy[1]) <= radius}


@pytest.mark.parametrize("radius", [0.0, 0.07, 0.4, 3.0, 1000.0, 1e308])
def test_a_footprint_of_any_radius_costs_at_most_the_grid(radius: float) -> None:
    z = np.zeros((12, 9), np.uint8)
    lay = navgrid.Layers(np.array([-0.3, 0.2]), 0.1, z, z.astype(np.uint16),
                         z.astype(np.float32), z)
    for xy in ([0.1, 0.8], [-5.0, 0.8], [0.1, 9.0], [-0.31, 0.19], [0.59, 1.39]):
        at = np.array(xy)
        r, c, dist = navgrid._disc(lay, at, radius)
        assert set(zip(r.tolist(), c.tolist(), strict=True)) == _disc_unclipped(lay, at, radius)
        assert len(r) <= 12 * 9 and np.isfinite(dist).all()


# -- locate ----------------------------------------------------------------------------------------


def test_locate_reads_a_whole_version_and_a_camera_s_mask_as_its_value(
        nav_client: Nav) -> None:  # noqa: F811
    frames, files = scene_frames(nav_client, rooms.two_rooms(), rooms.tour()[::12])
    mask, other = np.zeros((240, 320), np.uint8), np.zeros((240, 320), np.uint8)
    mask[-10:] = other[:10] = 255
    cam = {**CAM320, "ignore_mask": "m"}
    nav_client.update("m", frames, {**files, "m": _png(mask)}, {"cam": cam})
    q = {"frames": [{"name": "q", "image": "i0", "camera_id": "cam"}]}
    img = {"i0": files["i0"]}
    assert nav_client.locate("m", {**q, "version": 1.0}, img)["map_version"] == 1
    same = {**q, "cameras": {"cam": cam}}
    assert nav_client.locate("m", same, {**img, "m": _png(mask)})["map_version"] == 1
    doc = nav_client.locate("m", same, {**img, "m": _png(other)}, 409)
    refused(doc, "cameras.cam", "camera_conflict")


# -- long polls ------------------------------------------------------------------------------------


def test_reads_never_wait_for_long_polls(client: Client,  # noqa: F811
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    frames, files, _ = frames_of(client, 3)
    client.update("m", frames, files, {"cam": CAMERA})
    go = threading.Event()
    real = client.service.jobs.runner

    def slow(job: Any, changed: Any) -> None:
        go.wait(20)
        real(job, changed)

    monkeypatch.setattr(client.service.jobs, "runner", slow)
    frames, files, _ = frames_of(client, 2, start=3)
    job = client.post_update("n", {"frames": frames, "cameras": {"cam": CAMERA}}, files)
    path = f"/api/jobs/{job['job_id']}?wait_s=20"
    with ThreadPoolExecutor(60) as pool:
        polls = [pool.submit(client.http.get, path) for _ in range(60)]
        try:
            deadline = time.monotonic() + 10
            while len(client.service.jobs._polls) < 60 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(client.service.jobs._polls) == 60
            t0 = time.monotonic()
            client.get("/api/maps/m/versions", "Versions")  # a read that takes a pool thread
            took = time.monotonic() - t0
        finally:
            go.set()
        states = {p.result().json()["state"] for p in polls}
    assert took < 5 and "queued" not in states  # each woke at the job's next state
    assert client.service.jobs._polls == set()


def test_a_long_poll_ends_after_its_time(client: Client,  # noqa: F811
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    go = threading.Event()
    monkeypatch.setattr(client.service.jobs, "runner", lambda job, changed: go.wait(20))
    job = client.post_update("m", one(), {"a": textured(1)})
    t0 = time.monotonic()
    doc = client.get(f"/api/jobs/{job['job_id']}?wait_s=0.3", "Job")
    assert doc["state"] == "queued" and 0.25 <= time.monotonic() - t0 < 10
    go.set()


# -- routes and their description ------------------------------------------------------------------


def test_unknown_paths_and_methods(client: Client) -> None:  # noqa: F811
    r = client.http.get("/api/health/", follow_redirects=False)
    assert r.status_code == 404
    refused(client.check(r, None), "path")
    r = client.http.put("/api/maps/m")
    assert r.status_code == 405 and r.headers["allow"] == "DELETE, GET, HEAD"
    r = client.http.get("/api/maps/m/updates")
    assert r.status_code == 405 and r.headers["allow"] == "POST"
    r = client.http.head("/api/health")
    assert r.status_code == 200 and not r.content


def test_the_document_states_defaults_bounds_and_statuses(client: Client) -> None:  # noqa: F811
    paths = client.get("/api/openapi.json")["paths"]

    def params(path: str, method: str = "get") -> dict[str, Any]:
        return {p["name"]: p["schema"] for p in paths[path][method]["parameters"]}

    grid, points = params("/api/maps/{name}/grid"), params("/api/maps/{name}/points")
    assert (grid["cell_m"]["default"], grid["z_min"]["default"], grid["z_max"]["default"]) == \
        (nav.DEFAULT_CELL_M, *nav.DEFAULT_Z_BAND)
    assert grid["height_cap_m"]["exclusiveMinimum"] == 0 and "default" not in grid["height_cap_m"]
    assert (points["voxel_m"]["default"], points["max_points"]["default"],
            points["max_points"]["maximum"]) == \
        (nav.DEFAULT_VOXEL_M, nav.DEFAULT_MAX_POINTS, nav.MAX_POINTS)
    jobs = params("/api/jobs")
    assert (jobs["limit"]["default"], jobs["limit"]["maximum"]) == app.JOB_LIST_LIMIT
    assert grid["name"]["pattern"] == jobs["map"]["pattern"] == routes.MAP_NAME
    assert params("/api/maps/{name}/updates", "post")["dry_run"]["default"] == 0
    assert params("/api/jobs/{id}")["wait_s"]["default"] == 0
    assert "413" in paths["/api/maps/{name}/revert"]["post"]["responses"]


def test_a_revert_over_the_cap_is_too_large(client: Client) -> None:  # noqa: F811
    frames, files, _ = frames_of(client, 3)
    client.update("m", frames, files, {"cam": CAMERA})
    client.service.upload_cap = 5
    r = client.http.post("/api/maps/m/revert", json={"to_version": 1})
    assert r.status_code == 413
    assert client.check(r, None)["error"]["code"] == "payload_too_large"


def test_a_part_whose_name_is_not_ascii_is_refused(client: Client) -> None:  # noqa: F811
    data, ctype = multipart(one(), {"a": textured(1), "caf\u00e9": b"x"})
    r = client.http.post("/api/maps/m/updates", content=data, headers={"content-type": ctype})
    assert r.status_code == 400 and client.check(r, None)["error"]["code"] == "invalid_request"
