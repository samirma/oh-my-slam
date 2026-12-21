"""The objects read (O8): ``GET /api/maps/{name}/objects`` (map.md §5) [``Objects``].

An anchored map commits each version's object records and surfaces with it
(``versions/<n>.objects.json``, written by ``prior_first`` from ``mapping.anchored_objects``);
this module adds each object's ``region`` from the version's default grid (``nav.object_regions``,
5 cm cells, the default band, the answer a default ``GET grid`` shares) and keeps the answer per
version (``derived/<n>/objects.json``, and in memory: ``DerivedVersion.answer``), computed when
the version is prepared, before it is published, so a read only returns it.

A map of the older mapper has no such records: its objects (``derived`` meta) are listed from
what that mapper records (README "Objects of the older mapper"): its score and label votes (the
``detection_votes`` shares: each label's votes over its observing frames); the
observed colour and the centre's spread from the object's points in the version's cloud; the
versions from the mapper's update ids, translated by the version record's ``update_versions``
(each update id of the version's line and the version that committed it: a version with no
mapper update and a revert do not shift them, ``update.update_versions``). That mapper does not record which views bound a box, so
every extent is ``partial`` (not seen in full). An object without those records, or without
points in the cloud, is not listed: the read never makes a field up. Its ``state`` and
``moved_from_m`` come from that mapper's moves and removals that the version record commits,
against its base version's answer (``_tracked``): a removed object is listed ``struck`` once,
from that committed record.

Each record of a version whose label vocabulary holds client labels (map.md §5, oms/2.4) carries
``label_scores`` (``label_scores``): its label first, then the other labels of its
``detection_votes`` by share, at most three, each scored by its share."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.mapping.anchored_objects import extent_from, vote_share, yaw_deg
from oh_my_slam.segmentation.api import color_for_id
from oh_my_slam.segmentation.detect import PASSAGE_LABELS, door_leaf, normalize_label
from oh_my_slam.service import nav
from oh_my_slam.service.derived import Derived, DerivedVersion
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.store import Store

CACHE = "objects.json"
LABEL_SCORES = 3  # map.md §5 ``label_scores``: at most this many candidates


def label_scores(o: dict[str, Any]) -> list[dict[str, Any]]:
    """An object record's ``label_scores`` (map.md §5, oms/2.4): its ``label`` first, then the
    other labels of its ``detection_votes`` with a share, highest first (ties as the votes list
    them: by label), at most ``LABEL_SCORES``, each scored by its ``detection_votes`` share. A
    label with no share is no candidate, its own included (a record without votes lists
    none)."""
    shares = {e["label"]: float(e["share"]) for e in o.get("detection_votes") or []}
    rest = [e["label"] for e in o.get("detection_votes") or [] if e["label"] != o["label"]]
    return [{"label": lab, "score": shares[lab]}
            for lab in [o["label"], *rest] if shares.get(lab, 0.0) > 0.0][:LABEL_SCORES]


# map.md §5 "Label choice" (oms/2.4): a client label beats a default label whose vote share
# exceeds its own by no more than this (absolute). One view's vote of an object seen from about
# seven views (a robot's pass) is a share of about 0.14: the client label wins when it trails by
# at most about one view's vote, never against a label two views ahead
CLIENT_LABEL_MARGIN = 0.15


def _share(votes: list[dict[str, Any]], label: str) -> float:
    """A label's ``detection_votes`` share (0 without an entry)."""
    return max((float(e["share"]) for e in votes if e["label"] == label), default=0.0)


def _fits(label: str, o: dict[str, Any]) -> bool:
    """Whether a record may carry ``label`` (map.md §5 "Doorways"): an opening is never an
    object, and ``door`` only on a leaf's box (``door_leaf``); a record without a size, any
    label but an opening."""
    lab = normalize_label(label)
    if lab in PASSAGE_LABELS:
        return False
    size = o.get("size_m")
    return lab != "door" or size is None or door_leaf(size)


def chosen_label(o: dict[str, Any], vocabulary: list[str]) -> str:
    """An object record's label by the label choice (map.md §5, oms/2.4, P25a). ``E`` is the
    engine's own choice (the record's ``label``, its evidence rule) and ``L`` the best-share
    label of its ``detection_votes`` (the first of the highest share, as the votes list them).

    1. A label with no share is never chosen: when ``E`` has none (share 0 or no entry), ``E``
       becomes ``L``.
    2. A client label (``is_client``: equal, by ``normalize_label``, to a label of the version's
       stored vocabulary, whether or not it also equals a default) chosen as ``E`` stays.
    3. Else the client label of the highest share within ``CLIENT_LABEL_MARGIN`` of ``L``'s
       share (``L`` itself when it is one), applied once against ``L``.
    4. Else ``E``.

    Only the labels the record's shape can carry take part (``_fits``, map.md §5 "Doorways").

    A record without votes keeps its label (no ``L``)."""
    engine = o["label"]
    # a label the record's shape cannot carry is never chosen (map.md §5 "Doorways": a door
    # object is a leaf; an opening is no object): the engine's own label passed that test
    votes = [e for e in o.get("detection_votes") or [] if _fits(str(e["label"]), o)]
    if not votes:
        return str(engine)
    best = max(votes, key=lambda e: float(e["share"]))  # the first of the highest share
    if _share(votes, engine) <= 0.0:
        engine = best["label"]
    client = {normalize_label(v) for v in vocabulary}

    def is_client(label: str) -> bool:
        return normalize_label(label) in client

    if is_client(engine):
        return str(engine)
    top = float(best["share"])
    near = [e for e in votes if is_client(e["label"]) and float(e["share"]) > 0.0
            and top - float(e["share"]) <= CLIENT_LABEL_MARGIN + 1e-9]
    return str(max(near, key=lambda e: float(e["share"]))["label"]) if near else str(engine)


def with_label_scores(answer: dict[str, Any], vocabulary: list[str]) -> dict[str, Any]:
    """An ``Objects`` answer whose records take their label by the label choice
    (``chosen_label``, map.md §5: a label with no share is never chosen, on every version) and
    carry ``label_scores`` when the version's label vocabulary (``vocabulary``: the client's
    labels as stored, never the defaults) holds any (map.md §5: present whenever it does).
    Idempotent (an answer kept on disk before oms/2.4 gets them on its read); the answer itself
    when it changes nothing."""
    out = []
    for o in answer["objects"]:
        o = {**o, "label": chosen_label(o, vocabulary)}
        out.append({**o, "label_scores": label_scores(o)} if vocabulary else o)
    if out == answer["objects"]:
        return answer
    return {**answer, "objects": out}


# the ``Objects`` answer of a version of the map by its number, None when it cannot be read
Base = Callable[[int], dict[str, Any] | None]
# what an answer adds to a record (``compute``, ``with_label_scores``): a base version's record
# taken again gets the version's own
ANSWER_KEYS = ("color", "region", "label_scores")


def _mapper_records(dv: DerivedVersion, base: Base | None = None) -> dict[str, Any]:
    """The objects of a map of the older mapper, from what it records; their ``state`` and
    ``moved_from_m`` against the base version's committed records (``_tracked``)."""
    cloud = dv.cloud()
    sig = [float(f["sigma_pos_m"]) for f in dv.record["frames"] if f.get("sigma_pos_m")]
    pose_sigma = float(np.median(sig)) if sig else 0.0
    # each keyframe's camera centre by the mapper's frame name: the views of its objects
    cams = {f["internal"]: np.asarray(f["T_map_cam"], np.float64)[:3, 3]
            for f in dv.record["frames"] if f.get("internal")}
    # the mapper's update ids as the versions of the history that committed them (a version
    # recorded before this: the ids themselves)
    updates = {int(k): int(v) for k, v in (dv.record.get("update_versions") or {}).items()}

    def as_version(u: int) -> int:
        return updates.get(u, u)

    out = []
    for o in dv.meta.get("objects", []):
        oid = int(o.get("id") or 0)
        if oid < 1 or o.get("score") is None or not o.get("created_update"):
            continue
        if o["label"] in PASSAGE_LABELS or (o["label"] == "door" and not door_leaf(o["size_m"])):
            continue  # an opening is a passage, and a door object is a leaf (map.md §5)
        mine = cloud["object_id"] == oid
        if not mine.any():
            continue
        # its sightings' observed colour (map.md §5 ``mean_rgb``); a legacy record whose
        # sightings carry none: its cloud points' median
        rgb = np.asarray(o["mean_rgb"], np.float64) if o.get("mean_rgb") is not None \
            else np.median(cloud["rgb"][mine].astype(np.float64), axis=0)
        xyz = cloud["xyz"][mine].astype(np.float64)
        spread = float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean()))
        # its views but the masked ones (map.md §5 "Ignored pixels": no view count)
        n = max(int(o.get("view_observations", o.get("observations")) or 1), 1)
        votes = o.get("label_votes") or {}
        labels = sorted(votes, key=lambda k: (-float(votes[k]), k)) or [o["label"]]
        # that mapper's per-label votes over its observing frames (map.md §5), but its masked
        # views' (``view_votes``: no vote, no denominator, "Ignored pixels")
        shown = o.get("view_votes", votes)
        m = max(int(o.get("view_observations", n)), 1)
        # its votes are score sums, and one frame may give several (two detections merged, two
        # labels): scaled to at most one per observing frame, so the shares sum to at most 1
        # (map.md §5 ``detection_votes``, ``label_scores``)
        cast = sum(float(v) for v in shown.values())
        over = m / cast if cast > m else 1.0
        shares = [{"label": k, "share": vote_share(float(shown[k]) * over, m)} for k in shown]
        first = min(max(as_version(int(o["created_update"])), 1), dv.version)
        last = min(max(as_version(int(o.get("last_seen_update") or o["created_update"])),
                       first), dv.version)
        out.append({"id": oid, "label": o["label"], "detected_as": labels,
                    "score": round(min(max(float(o["score"]), 0.0), 1.0), 4),
                    "centre_m": o["centre_m"], "size_m": o["size_m"],
                    # in (-90, 90] once rounded: -89.9999 rounds to 90, never to -90
                    "yaw_deg": yaw_deg(float(o["yaw_deg"])),
                    "sigma_centre_m": round(math.hypot(pose_sigma, spread / math.sqrt(n)), 4),
                    "extent_seen": _mapper_extent(o, cams),
                    "mean_rgb": [round(c) for c in rgb],
                    "detection_votes": sorted(shares, key=lambda e: (-e["share"], e["label"])),
                    "state": "confirmed", "moved_from_m": None,
                    "first_seen_version": first, "last_seen_version": last,
                    "supported_by": None, "inside_of": None,
                    # the map x, y of the keyframes that saw it: an object on a wall belongs to
                    # the region it was seen from (map.md §5 ``region``)
                    "seen_from": sorted({(round(float(cams[v["frame"]][0]), 3),
                                          round(float(cams[v["frame"]][1]), 3))
                                         for v in o.get("views", []) if v["frame"] in cams})})
    return {"objects": _tracked(dv, out, base), "surfaces": []}



def _tracked(dv: DerivedVersion, out: list[dict[str, Any]], base: Base | None
             ) -> list[dict[str, Any]]:
    """The older mapper's object records ``out`` with their movement and removal (map.md §5
    "Movement and removal on every engine"), from the changes the version record commits
    (``object_changes``: the ids that mapper's ``_moves`` moved and its ``_absence`` removed in
    the version's update) against its base version's committed records (``objects_base``,
    read through ``base``):

    * an object of the base version that this version moved is ``moved``, ``moved_from_m`` its
      base record's ``centre_m``;
    * one ``moved`` in the base version stays so, with the same ``moved_from_m``, until an
      update sees it again (``last_seen_version`` this version's): then ``confirmed``;
    * an object of the base version this version removed is listed ``struck``: the base
      version's record (its ``last_seen_version`` not advanced), ``moved_from_m`` null.

    A record without a base version (a first version, or one recorded before this) is
    ``confirmed``; a ``struck`` record is never carried into a later version."""
    b = dv.record.get("objects_base")
    was = None if b is None or base is None else base(int(b))
    if was is None:
        return out
    before = {int(o["id"]): o for o in was["objects"] if o.get("state") != "struck"}
    changes = dv.record.get("object_changes") or {}
    moved = {int(i) for i in changes.get("moved") or []}
    for o in out:
        old = before.get(int(o["id"]))
        if old is None:
            continue
        if o["id"] in moved:
            o["state"], o["moved_from_m"] = "moved", old["centre_m"]
        elif old.get("state") == "moved" and o["last_seen_version"] < dv.version:
            o["state"], o["moved_from_m"] = "moved", old["moved_from_m"]
    listed = {int(o["id"]) for o in out}
    for i in changes.get("struck") or []:
        old = before.get(int(i))
        if old is not None and int(i) not in listed:
            out.append({**{k: v for k, v in old.items() if k not in ANSWER_KEYS},
                        "state": "struck", "moved_from_m": None, "seen_from": []})
    return out


def _mapper_extent(o: dict[str, Any], cams: dict[str, Any]) -> dict[str, str]:
    """``extent_seen`` of an older-mapper object from the views it recorded (``views``: each its
    keyframe, its points' centroid and whether its mask kept off the image border), the rule of
    the prior-first engine (``anchored_objects.extent_from``) on its yaw's axes, with the
    support plane that mapper measured under it (``support_z``) bounding its bottom; ``partial``
    on every axis when the builder recorded none (a map derived before they were read)."""
    views = []
    for v in o.get("views", []):
        c = cams.get(v["frame"])
        if c is None:
            continue
        ray = np.asarray(v["centroid"], np.float64) - c
        n = float(np.linalg.norm(ray))
        if n > 0:
            views.append((ray / n, [not v["uncut"]] * 4))
    a = math.radians(float(o["yaw_deg"]))
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0],
                  [0.0, 0.0, 1.0]])
    return extent_from(R, views, bool(o.get("supported")))


def compute(store: Store, ids: nav.Ids, dv: DerivedVersion,
            files: dict[str, Any] | None = None, base: Base | None = None) -> dict[str, Any]:
    """The ``Objects`` body of a derived version (without ``schema``), from its committed
    records (``files``, before it is published; else the store's); an older mapper's against
    its base version's answer (``base``, ``_tracked``)."""
    p = store.version_file(dv.name, dv.version, CACHE)
    data = (files or {}).get(CACHE)
    if data is None:
        data = json.loads(p.read_text()) if p.exists() else _mapper_records(dv, base)
    objects = data["objects"]
    regions: dict[int, int | None] = {}
    if objects:
        answer = nav.grid_answer(dv, ids, nav.DEFAULT_CELL_M, *nav.DEFAULT_Z_BAND, None,
                                 nav.HEIGHT_CAP_M)
        regions = nav.object_regions(answer, objects,
                                     {o["id"]: o.get("seen_from", []) for o in objects})
    return with_label_scores({
        "map": dv.name, "map_version": dv.version, "scale_source": dv.record["scale_source"],
        "scale_sigma_rel": dv.record["scale_sigma_rel"],
        "objects": [{**{k: v for k, v in o.items() if k != "seen_from"},
                     "color": list(color_for_id(o["id"])), "region": regions.get(o["id"])}
                    for o in objects],
        "surfaces": data["surfaces"]}, dv.record.get("labels") or [])


def body(store: Store, derived: Derived, ids: nav.Ids, dv: DerivedVersion,
         files: dict[str, Any] | None = None) -> dict[str, Any]:
    """The answer of a version: computed once (``prepare``'s hook, with its ``files``), kept
    on disk and in memory."""
    def base(n: int) -> dict[str, Any] | None:
        """An earlier version's answer (an older mapper's base version, ``_tracked``): None when
        it is gone."""
        try:
            return body(store, derived, ids, derived.get(dv.name, n))
        except ApiError:
            return None

    def load() -> dict[str, Any]:
        path = derived.dir(dv.name) / str(dv.version) / CACHE
        if path.exists():
            # the answer's scale is the version's as it reads now (a cache kept before oms/2.12
            # may hold the nominal monocular one)
            cached = {**json.loads(path.read_text()), "scale_source": dv.record["scale_source"],
                      "scale_sigma_rel": dv.record["scale_sigma_rel"]}
            return with_label_scores(cached, dv.record.get("labels") or [])
        out = compute(store, ids, dv, files, base)
        atomic_write_json(path, out)
        return out

    got: dict[str, Any] = dv.answer(("objects",), load)
    return got
