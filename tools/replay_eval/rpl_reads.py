"""``reads.atomic`` (specs/evaluation.md "Atomic reads") and the contracts on ``updated_at``: only a
map's current state can be read, so what a read says of itself, its ``updated_at``, is checked
against the states the map is known to have had."""

from __future__ import annotations

import hashlib
import json
import struct
import threading
from dataclasses import dataclass
from typing import Any

from rpl_api import Api, ApiError

# the points read, repeated in one box: enough of the cloud to tell two states apart
POINTS: dict[str, Any] = {"voxel_m": 0.10, "max_points": 20_000}


def digest(body: Any) -> str:
    """An answer's content, its ``running_job`` apart: that changes with the jobs, not with the
    map's state."""
    data = body if isinstance(body, bytes) else json.dumps(
        {k: v for k, v in body.items() if k != "running_job"}, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def updated_at(body: Any) -> str:
    """The ``updated_at`` of an answer about a map; of the bird's-eye image, its PNG text's."""
    if not isinstance(body, bytes):
        return str(body["updated_at"])
    at = 8  # past the signature: chunks of a length, a type, the data and a checksum
    while at < len(body):
        n, kind = struct.unpack_from(">I4s", body, at)
        key, _, text = body[at + 8:at + 8 + n].partition(b"\0")
        if kind == b"tEXt" and key == b"updated_at":
            return text.decode("latin-1")
        at += n + 12
    raise ValueError("the image has no updated_at")


@dataclass
class Read:
    kind: str
    newest: str  # the latest updated_at of the answers received before it was sent
    updated_at: str
    digest: str


class AtomicReads:
    """The reads of one map from the sending of an update (that is not its first) until after
    its commit, each kind repeated (``round``); ``results`` tells which answered from one
    state."""

    def __init__(self, api: Api, path: str, caps: set[str]) -> None:
        summary, _ = api.call("GET", path, "GET map", "MapSummary")
        b = summary["bounds_m"]
        box = {k: ",".join(f"{v:.4f}" for v in b[k]) for k in ("min", "max")}
        self.kinds: list[tuple[str, str, str | None, dict[str, Any] | None]] = [
            ("", "GET map", "MapSummary", None)]
        for group, name, schema, params in (
                ("O8", "objects", "Objects", None), ("O6", "grid", "Grid", None),
                ("O6", "points", "Points", {**box, **POINTS}),
                ("O1", "birdseye", "Birdseye", None), ("O1", "birdseye.png", None, None)):
            if group in caps:
                self.kinds.append(("/" + name, "GET " + name, schema, params))
        self.path = path
        self.known = {updated_at(summary)}
        self.newest = updated_at(summary)
        self.reads: list[Read] = []
        self.lock = threading.Lock()

    def reported(self, at: str | None) -> None:
        """A job's answer gave the ``updated_at`` its commit made."""
        if at is not None:
            with self.lock:
                self.known.add(at)
                self.newest = max(self.newest, at)

    def round(self, api: Api, job_id: str = "") -> None:
        """One read of each kind. The job is asked at once about a commit it has not reported
        yet, which a later one could hide from its next poll."""
        for tail, route, schema, params in self.kinds:
            with self.lock:
                newest = self.newest
            body, _ = api.call("GET", self.path + tail, route, schema, params=params)
            read = Read(tail, newest, updated_at(body), digest(body))
            with self.lock:
                self.reads.append(read)
                self.newest = max(self.newest, read.updated_at)
                heard = read.updated_at in self.known
            if job_id and not heard:
                job, _ = api.call("GET", f"/api/jobs/{job_id}", "GET job", "Job")
                self.reported(job.get("updated_at"))

    def results(self) -> list[bool]:
        """Per read: whether it answered from one state."""
        bodies: dict[tuple[str, str], set[str]] = {}
        for r in self.reads:
            bodies.setdefault((r.kind, r.updated_at), set()).add(r.digest)
        return [r.updated_at in self.known and r.updated_at >= r.newest
                and len(bodies[r.kind, r.updated_at]) == 1 for r in self.reads]


def content(api: Api, path: str, caps: set[str]) -> tuple[str, str] | None:
    """The map's ``updated_at`` with the digest of its objects read (without O8, its summary's),
    which a dry run and a job without a commit leave as they are; None without the map."""
    try:
        body, _ = api.call("GET", path + "/objects", "GET objects", "Objects") if "O8" in caps \
            else api.call("GET", path, "GET map", "MapSummary")
    except ApiError as e:
        if e.code != "map_not_found":
            raise
        return None
    return updated_at(body), digest(body)


def commits(job: dict[str, Any], before: tuple[str, str] | None,
            after: tuple[str, str] | None) -> dict[str, bool]:
    """The contracts of a job that ended, from ``content`` before it was sent and after: a
    commit's ``updated_at`` is the map's and later than the one before it; without a commit the
    map is as it was."""
    at = job.get("updated_at")
    if at is None:
        return {"contract.unchanged_without_commit": after == before}
    return {"contract.updated_at_increases": after is not None and after[0] == at
            and (before is None or at > before[0])}


def one_entry_each(names: list[str], entries: list[dict[str, Any]]) -> bool:
    """evaluation.md "Contracts": one entry per image sent, in request order, with a pose when,
    and only when, it is not rejected."""
    return [e["name"] for e in entries] == names and all(
        (e["T_map_cam"] is None) == (e["status"] == "rejected") for e in entries)
