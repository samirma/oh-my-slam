"""The map store (map.md §2 "Map state"): one current state per map, replaced whole by each
commit; ``updated_at`` strictly increasing; a service stopped at any point of a commit restarts
with the old state or the new one; a read keeps the state it started on; jobs, dry runs and
locate hold theirs."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from oh_my_slam.service import store as store_mod
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Job, Jobs
from oh_my_slam.service.store import Store, commit_instant, utc
from oh_my_slam.service.update import Updater
from tests.fakes.service import commit, multipart, recommit, state
from tests.synth.room import base_pose
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import (
    CAM,
    client,  # noqa: F401
    frames_for,
)


def rec(*names: str, job: str | None = None) -> dict[str, Any]:
    return {"engine": "anchored", "job_id": job, "scale_source": "priors",
            "scale_sigma_rel": 0.01, "objects": 0, "frames": [{"name": n} for n in names]}


def names_of(store: Store) -> list[str]:
    return [f["name"] for f in state(store).record["frames"]]


def files_of(store: Store) -> dict[str, bytes]:
    """Every file of the maps and their states."""
    return {str(p.relative_to(store.root)): p.read_bytes()
            for d in (store.maps, store.states) for p in d.rglob("*") if p.is_file()}


@pytest.fixture
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path)
    s.create()
    return s


# -- updated_at ------------------------------------------------------------------------------------


def test_updated_at_increases_when_the_clock_stands_still_or_goes_back(
        store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1_800_000_000.9995]
    monkeypatch.setattr(store_mod.time, "time", lambda: clock[0])
    got = [commit(store, "m", rec())]
    assert got[0] == "2027-01-15T08:00:00.999Z"
    for step in (0.0, 0.0, -3600.0, -86400.0, 0.0):  # still, still, an hour back, a day back
        clock[0] += step
        got.append(commit(store, "m", rec()))
    assert got == sorted(set(got)) and got[-1] == "2027-01-15T08:00:01.004Z"
    clock[0] = 1_800_000_100.0  # ahead again: the clock's
    got.append(commit(store, "m", rec()))
    assert got[-1] == utc(clock[0])
    assert store.require("m")["created_at"] == got[0]
    # each map has its own
    clock[0] = 1_700_000_000.0
    assert commit(store, "n", rec()) == utc(clock[0])
    assert commit_instant(None) == utc(clock[0])


def test_updated_at_goes_on_after_a_restart(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod.time, "time", lambda: 1_800_000_000.0)
    first = commit(store, "m", rec())
    monkeypatch.setattr(store_mod.time, "time", lambda: 1_700_000_000.0)
    assert commit(Store(store.root.parent), "m", rec()) > first


# -- the map list ----------------------------------------------------------------------------------


def test_the_map_list_holds_the_committed_maps(store: Store) -> None:
    assert store.map_list() == [] and Store(store.root / "nowhere").map_list() == []
    b = commit(store, "b", rec("x", "y", job="j1"))
    a = commit(store, "a", {**rec("x"), "objects": 4})
    (store.maps / "empty").mkdir()  # a first commit that did not end
    (store.maps / ".DS_Store").write_text("")
    assert store.map_list() == [
        {"name": "a", "created_at": a, "updated_at": a, "frames": 1, "objects": 4},
        {"name": "b", "created_at": b, "updated_at": b, "frames": 2, "objects": 0}]
    assert store.commits() == {"j1": b, "None": a}


# -- one commit replaces the state whole -----------------------------------------------------------


def test_a_commit_replaces_the_state_and_deletes_the_old_one(store: Store) -> None:
    dropped: list[str] = []
    store.dropped.append(dropped.append)
    mask = ("digest", b"png")
    commit(store, "m", {**rec("a"), "prior_gravity": {"tilt_deg": 1.0}},
           {"cam": {"fx": 1.0}}, {"cam": mask})
    old = state(store)
    assert old.mask("cam") == b"png" and old.mask("other") is None
    second = commit(store, "m", rec("a", "b"), {"cam2": {"fx": 2.0}}, {"cam2": ("d2", b"2")})
    now = state(store)
    assert now.updated_at == second > old.updated_at and names_of(store) == ["a", "b"]
    # the cameras, their masks and what the first update found stay
    assert set(now.cameras) == {"cam", "cam2"}
    assert (now.mask("cam"), now.mask("cam2")) == (b"png", b"2")
    assert now.record["prior_gravity"] == {"tilt_deg": 1.0}
    # on disk: this state only
    assert [p.name for p in store.states.iterdir()] == [now.id]
    assert dropped == [old.id] and not old.dir.exists()
    assert store.is_current(now) and not store.is_current(old)


def test_a_failed_commit_leaves_the_map_as_it_was(store: Store, monkeypatch: pytest.MonkeyPatch
                                                 ) -> None:
    commit(store, "m", rec("a"), {"cam": {}}, {"cam": ("d", b"1")})
    before = files_of(store)
    real = store_mod.atomic_write_json
    for bad in ("objects.json", "state.json", "map.json"):
        def write(path: Path, obj: Any, bad: str = bad) -> None:
            if path.name == bad:
                raise OSError("disk full (test)")
            real(path, obj)

        monkeypatch.setattr(store_mod, "atomic_write_json", write)
        with pytest.raises(OSError, match="disk full"):
            commit(store, "m", rec("a", "b"))
        assert files_of(store) == before, bad
        with pytest.raises(OSError, match="disk full"):
            commit(store, "new", rec("a"))  # a map's first commit: no map
        assert store.names() == {"m"} and files_of(store) == before, bad
    assert store._holds == {}


class Stopped(BaseException):
    """The service stops here."""


@pytest.mark.parametrize("name", ["m", "new"])
@pytest.mark.parametrize("at", ["objects.json", "state.json", "map.json", "after"])
def test_a_stop_in_the_middle_of_a_commit_leaves_the_old_state_or_the_new_one(
        store: Store, monkeypatch: pytest.MonkeyPatch, at: str, name: str) -> None:
    commit(store, "m", rec("a"))
    before = files_of(store)
    real = store_mod.atomic_write_json
    with monkeypatch.context() as stop:
        def write(path: Path, obj: Any) -> None:
            if path.name == at:
                raise Stopped
            real(path, obj)
            if at == "after" and path.name == "map.json":
                raise Stopped

        # a stopped process cleans nothing up
        stop.setattr(store_mod, "atomic_write_json", write)
        stop.setattr(store_mod.shutil, "rmtree", lambda *a, **k: None)
        with pytest.raises(Stopped):
            commit(store, name, rec("a", "b"))
    assert len(list(store.states.iterdir())) == 2
    again = Store(store.root.parent)  # the next start
    again.clean()
    if at != "after":
        assert files_of(again) == before and [m["name"] for m in again.map_list()] == ["m"]
    else:
        assert [f["name"] for f in state(again, name).record["frames"]] == ["a", "b"]
    assert {p.name for p in again.states.iterdir()} == {
        state(again, m["name"]).id for m in again.map_list()}
    # and the map goes on
    commit(again, name, rec("c"))
    assert [f["name"] for f in state(again, name).record["frames"]] == ["c"]


def test_a_first_commit_starts_its_ids_anew(store: Store) -> None:
    (store.maps / "m").mkdir()
    (store.maps / "m" / "ids.json").write_text(json.dumps({"next_regions": 9}))  # of a stopped one
    commit(store, "m", rec("a"))
    assert not (store.maps / "m" / "ids.json").exists()


def test_a_listener_s_failure_never_fails_a_commit(store: Store) -> None:
    for listeners in (store.preparing, store.listeners, store.dropped):
        listeners.append(lambda *a: 1 / 0)
    assert commit(store, "m", rec("a")) < commit(store, "m", rec("b"))
    assert names_of(store) == ["b"]


def test_a_restarted_job_that_had_committed_says_so(store: Store, tmp_path: Path) -> None:
    """A service stopped between a job's commit and the job's end: the job is failed, as every
    one the stop cut, with the ``updated_at`` its commit made."""
    at = commit(store, "m", rec("a", job="done"))
    for jid in ("done", "cut"):
        job = Job(jid, "m", time.time(), "registering")
        (store.jobs / f"{jid}.json").write_text(json.dumps(job.record()))
    jobs = Jobs(store.jobs, lambda job, changed: None)
    jobs.load(store.commits())
    assert [(jobs.get(j).state, jobs.get(j).updated_at) for j in ("done", "cut")] == [
        ("failed", at), ("failed", None)]
    done, cut = (jobs.get(j).error["message"] for j in ("done", "cut"))
    assert "do not send the update again" in done  # its frames are in the map
    assert "; send the update again" in cut


# -- reads -----------------------------------------------------------------------------------------


def test_a_read_keeps_its_state_through_commits_and_a_delete(store: Store) -> None:
    first = commit(store, "m", rec("a"), {"cam": {}}, {"cam": ("d", b"1")})
    with store.reading("m") as one, store.reading("m") as two:
        commit(store, "m", rec("b"))
        with store.reading("m") as other:  # one that arrives after it: the new state
            assert [f["name"] for f in other.record["frames"]] == ["b"]
            commit(store, "m", rec("c"))
            assert store.delete("m") and store.names() == set()
            assert other.objects() == {"objects": [], "surfaces": []}
        assert not other.dir.exists()
        assert one.id == two.id and one.updated_at == first
        assert one.mask("cam") == b"1" and one.mapper.is_dir()
        commit(store, "m", rec("d"))  # made again: another map
    assert not one.dir.exists() and store._holds == {} and store._replaced == set()
    assert names_of(store) == ["d"] and store.require("m")["created_at"] > first


def test_a_read_never_waits_for_a_commit(store: Store) -> None:
    """high_level_spec.md §8: a commit in the middle of its work (here the derivation) holds
    nothing a read needs, and what is read meanwhile is the state before."""
    commit(store, "m", rec("a"))
    busy, go = threading.Event(), threading.Event()

    def preparing(new: Any, base: Any) -> None:
        busy.set()
        go.wait(10)

    store.preparing.append(preparing)
    worker = threading.Thread(target=lambda: commit(store, "m", rec("b")))
    worker.start()
    try:
        assert busy.wait(10)
        t0 = time.monotonic()
        assert names_of(store) == ["a"] and [m["frames"] for m in store.map_list()] == [1]
        assert time.monotonic() - t0 < 1.0
    finally:
        go.set()
        worker.join()
    assert names_of(store) == ["b"]


def test_a_map_that_is_not_there(store: Store) -> None:
    with pytest.raises(ApiError) as e, store.reading("m"):
        pass
    assert e.value.code == "map_not_found"
    with store.reading_if_any("m") as none:
        assert none is None
    assert not store.delete("m")
    at = commit(store, "m", rec())
    assert store.require("m", at)["updated_at"] == at
    with pytest.raises(ApiError) as e:
        store.require("m", "2020-01-01T00:00:00.000Z")  # made again since
    assert e.value.code == "map_not_found"


def test_a_state_in_another_format_is_unreadable(store: Store) -> None:
    commit(store, "m", {**rec("a"), "engine": "colmap"})
    for read in (store.reading, store.reading_if_any):
        with pytest.raises(ApiError) as e, read("m"):
            pass
        assert e.value.code == "map_unreadable" and not e.value.retryable
    assert store._holds == {} and store.delete("m") and list(store.states.iterdir()) == []


# -- through the API -------------------------------------------------------------------------------


def _map(c: Client, n: int = 2) -> dict[str, Any]:
    fr, files = frames_for(c, [base_pose(25.0 * k) for k in range(n)], tag="a")
    job = c.update("m", fr, files, cameras={"cam": CAM})
    assert job["state"] == "committed"
    return job


READS = [("", "MapSummary"), ("/objects", "Objects"), ("/grid", "Grid"),
         ("/birdseye", "Birdseye"), ("/points?min=-3,-3,-1&max=3,3,3", "Points")]


@pytest.mark.parametrize(("path", "name"), READS)
def test_a_read_that_runs_during_a_commit_answers_from_its_own_state(
        client: Client, monkeypatch: pytest.MonkeyPatch, path: str, name: str) -> None:  # noqa: F811
    from oh_my_slam.service.app import Api

    _map(client)
    before = client.get(f"/api/maps/m{path}", name)
    store, held = client.service.store, state(client.service.store)
    real = Api._state

    def replaced_meanwhile(self: Api, request: Any) -> Any:
        got = real(self, request)
        recommit(store, "m", lambda r: r["frames"].pop())
        return got

    monkeypatch.setattr(Api, "_state", replaced_meanwhile)
    during = client.get(f"/api/maps/m{path}", name)
    monkeypatch.undo()
    assert during == before and not held.dir.exists()
    after = client.get(f"/api/maps/m{path}", name)
    assert after["updated_at"] > before["updated_at"]
    assert client.get("/api/maps/m", "MapSummary")["frames"] == 1


def test_jobs_dry_runs_and_locate_hold_the_state_they_start_on(
        client: Client, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from oh_my_slam.service import nav

    _map(client)
    store = client.service.store
    now, seen = state(store), []
    check, locate_frames = Updater._check, nav.locate_frames
    monkeypatch.setattr(Updater, "_check", lambda self, *a: (
        seen.append(dict(store._holds)), check(self, *a))[1])
    monkeypatch.setattr(nav, "locate_frames", lambda *a: (
        seen.append(dict(store._holds)), locate_frames(*a))[1])
    fr, files = frames_for(client, [base_pose(60.0)], tag="e")
    data, ctype = multipart({"frames": fr}, files)
    r = client.http.post("/api/maps/m/updates?dry_run=1", content=data,
                         headers={"content-type": ctype})
    assert r.status_code == 200 and r.json()["updated_at"] == now.updated_at
    one, img = frames_for(client, [base_pose(25.0)], tag="q", depth=False, trust=None)
    data, ctype = multipart({"frames": one}, img)
    r = client.http.post("/api/maps/m/locate", content=data, headers={"content-type": ctype})
    assert r.status_code == 200 and r.json()["updated_at"] == now.updated_at
    assert client.update("m", fr, files)["updated_at"] > now.updated_at
    assert seen == [{now.id: 1}] * 3 and store._holds == {} and not now.dir.exists()


def test_a_job_that_does_not_commit_leaves_the_map_exactly_as_it_was(
        client: Client) -> None:  # noqa: F811
    _map(client)
    store = client.service.store
    answers = [client.get(f"/api/maps/m{p}", n) for p, n in READS]
    before = files_of(store)
    fr, files = frames_for(client, [base_pose(60.0)], tag="e", depth=False)
    again, img = frames_for(client, [base_pose(0.0)], tag="a")
    job = client.update("m", fr + again, {**files, **img}, accept_if={"max_rejected_share": 0.1})
    assert job["state"] == "rejected" and job["updated_at"] is None
    client.backend.infer_error = True
    job = client.update("m", fr, files)
    assert job["state"] == "failed" and job["updated_at"] is None
    assert files_of(store) == before
    assert [client.get(f"/api/maps/m{p}", n) for p, n in READS] == answers


def test_delete_is_busy_while_a_job_is_queued(client: Client) -> None:  # noqa: F811
    """api.md §5: ``map_busy`` while a job of the map is only queued."""
    _map(client)
    client.service.jobs.stop()
    fr, files = frames_for(client, [base_pose(70.0)], tag="g")
    j = client.post_update("m", {"frames": fr}, files)
    r = client.http.delete("/api/maps/m")
    assert r.status_code == 409 and client.check(r, None)["error"]["code"] == "map_busy"
    client.service.jobs.start()
    assert client.wait(j["job_id"])["state"] == "committed"
    assert client.http.delete("/api/maps/m").status_code == 204
