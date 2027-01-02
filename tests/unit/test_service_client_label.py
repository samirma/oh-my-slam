"""The client's label of an object (O13, specs/api.md §13; map.md §2 "Client labels", §5 "Two
labels"): what a write changes at once and what it leaves, the errors in their order, and that no
label written is lost, whatever the map does meanwhile."""

from __future__ import annotations

import itertools
import json
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from oh_my_slam.service.app import BODY_CAP_BYTES
from tests.fakes.service import listed_objects, state
from tests.synth import rooms
from tests.unit.test_map_objects import EYES
from tests.unit.test_service_api import Client
from tests.unit.test_service_nav import CAM320, Nav, nav, scene_frames  # noqa: F401
from tests.unit.test_service_objects import CAM, client, frames, labels, moved  # noqa: F401


def put(c: Client | Nav, oid: Any, label: Any, status: int = 200, name: str = "t",
        **fields: Any) -> Any:
    at = c.service.store.require("t")["created_at"] if name == "t" else "x"
    r = c.http.put(f"/api/maps/{name}/objects/{oid}/label",
                   json={"map_created_at": at, "label": label, **fields})
    assert r.status_code == status, r.text
    return c.check(r, "ObjectLabels")


def error(doc: Any) -> tuple[str, Any]:
    assert doc["error"]["retryable"] is False
    return doc["error"]["code"], doc["error"]["details"].get("field")


def objects(c: Client) -> dict[str, dict[str, Any]]:
    return labels(c.get("/api/maps/t/objects", "Objects"))


@pytest.fixture
def table(client: Client) -> Client:  # noqa: F811
    """The map ``t`` of a table with a box, a basket and an apple."""
    fr, files = frames(client, "full", EYES[:4], "a")
    job = client.update("t", fr, files, cameras={"cam": CAM}, labels=["Red Mug"])
    assert job["state"] == "committed", job
    return client


def test_a_label_is_a_commit_that_changes_nothing_else(table: Client) -> None:
    before = table.get("/api/maps/t/objects", "Objects")
    summary, jobs = table.get("/api/maps/t", "MapSummary"), table.get("/api/jobs", "Jobs")
    assert all(o["client_label"] is None for o in before["objects"])
    box = labels(before)["box"]["id"]
    table.backend.ready = False  # no model is needed
    doc = put(table, box, "  Grandma's  tin ")
    assert doc["updated_at"] > summary["updated_at"]
    assert {**doc, "updated_at": None} == {
        "schema": summary["schema"], "map": "t", "updated_at": None, "id": box, "label": "box",
        "client_label": "Grandma's  tin"}
    after = table.get("/api/maps/t/objects", "Objects")
    for o in before["objects"]:
        o["client_label"] = "Grandma's  tin" if o["id"] == box else None
    assert after == {**before, "updated_at": doc["updated_at"]}
    # the vocabulary has it at once, and no job was made nor changed
    assert table.get("/api/maps/t", "MapSummary") == {
        **summary, "updated_at": doc["updated_at"], "labels": ["Red Mug", "Grandma's  tin"]}
    assert table.get("/api/jobs", "Jobs") == jobs
    # of two writes the later wins, and the earlier label leaves the vocabulary
    assert put(table, box, "tin")["client_label"] == "tin"
    assert objects(table)["box"]["client_label"] == "tin"
    assert table.get("/api/maps/t", "MapSummary")["labels"] == ["Red Mug", "tin"]


def test_a_label_s_errors_in_their_order(table: Client) -> None:
    before = table.get("/api/maps/t/objects", "Objects")
    box = labels(before)["box"]["id"]
    long = "x" * 65
    assert error(put(table, "x", long, 400, "no map")) == ("invalid_request", "name")
    for bad in ("x", "0", "-1", "1.5", "01", "\u0661"):
        assert error(put(table, bad, long, 400, "nomap")) == ("invalid_request", "id"), bad
    for label in (long, "", "  ", 3, None):
        assert error(put(table, 999, label, 400, "nomap")) == ("invalid_request", "label"), label
    assert error(put(table, 999, "tin", 400, "nomap", colour="red")) == (
        "invalid_request", "colour")
    for body, field in ((b"{", "body"), (b'{"label": "tin"}', "map_created_at")):
        r = table.http.put(f"/api/maps/t/objects/{box}/label", content=body)
        assert r.status_code == 400 and error(table.check(r, None)) == ("invalid_request", field)
    r = table.http.put("/api/maps/nomap/objects/9/label", content=b" " * (BODY_CAP_BYTES + 1))
    assert r.status_code == 413 and error(table.check(r, None))[0] == "payload_too_large"
    assert error(put(table, 999, "tin", 404, "nomap"))[0] == "map_not_found"
    other = "2020-01-01T00:00:00.000Z"
    e = put(table, 999, "tin", 409, map_created_at=other)
    assert error(e)[0] == "map_replaced"
    assert e["error"]["details"] == {"map": "t",
                                     "created_at": table.service.store.require("t")["created_at"]}
    for none in (999, "1" * 19, "1" * 5000):  # of any length
        assert error(put(table, none, "tin", 404))[0] == "object_not_found"
    assert table.get("/api/maps/t/objects", "Objects") == before
    (state(table.service.store, "t").dir / "objects.json").write_text("{")
    assert error(put(table, box, "tin", 410, map_created_at=other))[0] == "map_unreadable"


def test_an_object_keeps_its_client_label_until_it_is_dropped(table: Client) -> None:
    """map.md §5: seen again, moved or gone; the next update asks the detector for it."""
    at = {k: o["id"] for k, o in objects(table).items()}
    put(table, at["apple"], "snack")
    put(table, at["box"], "tin")
    fr, files = frames(table, "taken", moved(EYES[:3]), "b")
    assert table.update("t", fr, files)["state"] == "committed"
    assert table.backend.prompted[-1] == ["Red Mug", "tin", "snack"]
    now = objects(table)
    assert (now["apple"]["state"], now["apple"]["client_label"]) == ("struck", "snack")
    assert (now["box"]["id"], now["box"]["client_label"]) == (at["box"], "tin")
    # a struck record is no object of the map: its label can no longer be written nor asked for
    assert error(put(table, at["apple"], "x", 404))[0] == "object_not_found"
    assert table.get("/api/maps/t", "MapSummary")["labels"] == ["Red Mug", "tin"]
    # its record outlives a label's commit: the next update that commits drops it
    put(table, at["box"], "crate")
    after = objects(table)
    assert after["box"]["client_label"] == "crate" and after["apple"] == now["apple"]
    fr, files = frames(table, "taken", moved(EYES[3:4]), "c")
    assert table.update("t", fr, files)["state"] == "committed"
    assert "apple" not in objects(table)


@pytest.mark.parametrize("given", ["Tin", "crate"])
def test_an_update_knows_an_object_by_its_client_label(table: Client, given: str) -> None:
    """map.md §5 "Two labels": the box, detected elsewhere as a tin, is the same object when a
    client called it that."""
    box = objects(table)["box"]["id"]
    put(table, box, given)
    fr, files = frames(table, "box moved", moved(EYES[:3]), "b")
    assert table.update("t", fr, files)["state"] == "committed"
    now = {o["id"]: o for o in table.get("/api/maps/t/objects", "Objects")["objects"]}
    assert now[box]["client_label"] == given
    assert now[box]["state"] == ("moved" if given == "Tin" else "struck")
    if given == "Tin":  # a moved object keeps it, and the map its label
        assert table.get("/api/maps/t", "MapSummary")["labels"] == ["Red Mug", "Tin"]
        assert put(table, box, "crate")["client_label"] == "crate"  # and can get another
        put(table, box, given)
        fr, files = frames(table, "box moved", moved(EYES[3:4]), "c")
        assert table.update("t", fr, files)["state"] == "committed"
        assert table.backend.prompted[-1] == ["Red Mug", "Tin"]
        now = {o["id"]: o for o in table.get("/api/maps/t/objects", "Objects")["objects"]}
        assert now[box]["client_label"] == "Tin"


def test_a_client_s_label_alone_is_a_vocabulary(client: Client) -> None:  # noqa: F811
    """map.md §5: the map's updates sent no labels, and its objects have ``label_scores`` as soon as
    one has a client's label."""
    fr, files = frames(client, "full", EYES[:3], "a")
    assert client.update("t", fr, files, cameras={"cam": CAM})["state"] == "committed"
    before = objects(client)
    assert before and not any("label_scores" in o for o in before.values())
    put(client, before["box"]["id"], "tin")
    assert client.get("/api/maps/t", "MapSummary")["labels"] == ["tin"]
    assert all("label_scores" in o for o in objects(client).values())


def test_the_answer_s_label_is_the_objects_read_s(table: Client) -> None:
    """api.md §13: by the label choice, not the stored one, which no view votes for here."""
    path = state(table.service.store, "t").dir / "objects.json"
    kept = json.loads(path.read_text())
    (box,) = [o for o in kept["objects"] if o["label"] == "box"]
    box.update(label="cabinet", detection_votes=[{"label": "box", "share": 0.9}])
    path.write_text(json.dumps(kept))
    assert put(table, box["id"], "tin")["label"] == "box"
    assert objects(table)["box"]["id"] == box["id"]


def test_a_vocabulary_label_changes_no_model_label_before_the_next_update(table: Client) -> None:
    """map.md §2: ``label`` waits for the next update, also where the label choice would now
    choose the client's (its share is within the margin of the best)."""
    store = table.service.store
    path = state(store, "t").dir / "objects.json"
    kept = json.loads(path.read_text())
    (box,) = [o for o in kept["objects"] if o["label"] == "box"]
    box["detection_votes"] = [{"label": "box", "share": 0.5}, {"label": "tin", "share": 0.45}]
    path.write_text(json.dumps(kept))
    assert put(table, box["id"], "tin")["label"] == "box"
    o = next(o for o in table.get("/api/maps/t/objects")["objects"] if o["id"] == box["id"])
    assert (o["label"], o["client_label"]) == ("box", "tin")
    # its ``label_choice`` is the vocabulary at that update, the label written since not in it
    assert state(store, "t").record["label_choice"] == ["Red Mug"]
    fr, files = frames(table, "full", moved(EYES[:1]), "b")
    assert table.update("t", fr, files)["state"] == "committed"
    assert state(store, "t").record["label_choice"] == ["Red Mug", "tin"]


def _during(c: Client, monkeypatch: pytest.MonkeyPatch, write: Callable[[], Any]) -> None:
    """Call ``write`` just before the store's next commit takes effect, when the state it replaces
    has been read already."""
    real, calls = c.service.store.commit, itertools.count()

    def commit(*a: Any, **k: Any) -> Any:
        if next(calls) == 0:
            t = threading.Thread(target=write)
            t.start()
            t.join(30)
        return real(*a, **k)

    monkeypatch.setattr(c.service.store, "commit", commit)


def test_a_label_written_while_an_update_runs_is_in_its_state(
        table: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    from oh_my_slam.service import update

    at = {k: o["id"] for k, o in objects(table).items()}
    real = update.fuse_objects

    def fused(*a: Any, **k: Any) -> Any:  # the objects are done, the commit is not
        om = real(*a, **k)
        assert put(table, at["box"], "tin")["client_label"] == "tin"
        # and one written after the commit began, which it then does again on the state with it
        _during(table, monkeypatch, lambda: put(table, at["basket"], "bowl"))
        return om

    monkeypatch.setattr(update, "fuse_objects", fused)
    fr, files = frames(table, "full", moved(EYES[:2]), "b")
    job = table.update("t", fr, files)
    assert job["state"] == "committed", job
    now = objects(table)
    assert (now["box"]["client_label"], now["basket"]["client_label"]) == ("tin", "bowl")
    assert table.get("/api/maps/t", "MapSummary")["frames"] == 6
    assert table.get("/api/maps/t", "MapSummary")["updated_at"] == job["updated_at"]


def test_two_writes_at_once_are_both_kept(table: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    at = {k: o["id"] for k, o in objects(table).items()}
    _during(table, monkeypatch, lambda: put(table, at["box"], "tin"))
    put(table, at["basket"], "bowl")
    now = objects(table)
    assert (now["box"]["client_label"], now["basket"]["client_label"]) == ("tin", "bowl")


def test_a_label_leaves_the_last_job_s_commit_as_it_was(table: Client) -> None:
    """An update that a restart interrupts after its commit is recognised by the instant it
    committed, also when a label was written since."""
    store = table.service.store
    job = table.get("/api/jobs", "Jobs")["jobs"][0]
    put(table, objects(table)["box"]["id"], "tin")
    put(table, objects(table)["box"]["id"], "box of tin")
    assert store.commits() == {job["job_id"]: table.get(
        f"/api/jobs/{job['job_id']}", "Job")["updated_at"]}


@pytest.mark.parametrize("which", ["label", "client_label"])
def test_either_label_makes_a_leaf_of_the_grid_at_once(
        nav: Nav, monkeypatch: pytest.MonkeyPatch, which: str) -> None:  # noqa: F811
    """map.md §5 "Two labels", §6 ``leaves[]``."""
    listed_objects(monkeypatch, nav.backend)
    nav.backend.objects = [{"id": 4, "label": "door" if which == "label" else "board",
                            "center": [4.5, 2.38, 1.0], "R": np.eye(3).tolist(),
                            "size": [0.8, 0.04, 2.0]}]
    fr, files = scene_frames(nav, rooms.two_rooms(leaf=True), rooms.tour())
    nav.update("t", fr, files, {"cam": CAM320})

    def passage() -> tuple[str, list[int]]:
        (p,) = nav.get("/api/maps/t/grid", "Grid")["passages"]
        return p["kind"], [lf["object_id"] for lf in p["leaves"]]

    assert passage() == (("door", [4]) if which == "label" else ("opening", []))
    put(nav, 4, "Door " if which == "client_label" else "board")
    assert passage() == ("door", [4])


@pytest.mark.parametrize(("now", "there"), [("moved", True), ("struck", False)])
def test_a_door_is_a_leaf_while_it_is_in_the_map(
        nav: Nav, monkeypatch: pytest.MonkeyPatch, now: str, there: bool) -> None:  # noqa: F811
    """map.md §5 ``state``, §6 ``leaves[]``: a moved object is in the map, a struck one is not."""
    listed_objects(monkeypatch, nav.backend)
    leaf = {"center": [4.5, 2.38, 1.0], "R": np.eye(3).tolist(), "size": [0.8, 0.04, 2.0]}
    nav.backend.objects = [{**leaf, "id": 4, "label": "door"},
                           {**leaf, "id": 5, "label": "board", "center": [1.0, 1.0, 1.0]}]
    fr, files = scene_frames(nav, rooms.two_rooms(leaf=True), rooms.tour())
    nav.update("t", fr, files, {"cam": CAM320})
    path = state(nav.service.store, "t").dir / "objects.json"
    kept = json.loads(path.read_text())
    kept["objects"][0].update(state=now, moved_from_m=[4.0, 2.0, 1.0] if there else None)
    path.write_text(json.dumps(kept))
    put(nav, 5, "sign")  # a commit: its grid goes by these objects
    (p,) = nav.get("/api/maps/t/grid", "Grid")["passages"]
    assert (p["kind"], [lf["object_id"] for lf in p["leaves"]]) == (
        ("door", [4]) if there else ("opening", []))
