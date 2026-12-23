"""The objects read (O8): ``GET /api/maps/{name}/objects`` (map.md §5) [``Objects``].

An anchored map commits each version's object records and surfaces with it
(``versions/<n>.objects.json``, written by ``prior_first`` from ``mapping.anchored_objects``);
this module adds each object's ``region`` from the version's default grid (``nav.object_regions``,
5 cm cells, the default band, the answer a default ``GET grid`` shares) and keeps the answer per
version (``derived/<n>/objects.json``, and in memory: ``DerivedVersion.answer``), computed when
the version is prepared, before it is published, so a read only returns it.

Each record of a version whose label vocabulary holds client labels (map.md §5, oms/2.4) carries
``label_scores`` (``label_scores``): its label first, then the other labels of its
``detection_votes`` by share, at most three, each scored by its share."""

from __future__ import annotations

import json
from typing import Any

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.segmentation.api import color_for_id
from oh_my_slam.segmentation.detect import PASSAGE_LABELS, door_leaf, normalize_label
from oh_my_slam.service import nav
from oh_my_slam.service.derived import Derived, DerivedVersion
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


def compute(store: Store, ids: nav.Ids, dv: DerivedVersion,
            files: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``Objects`` body of a derived version (without ``schema``), from its committed
    records (``files``, before it is published; else the store's)."""
    data = (files or {}).get(CACHE)
    if data is None:
        data = json.loads(store.version_file(dv.name, dv.version, CACHE).read_text())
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
    def load() -> dict[str, Any]:
        path = derived.dir(dv.name) / str(dv.version) / CACHE
        if path.exists():
            # the answer's scale is the version's as it reads now (a cache kept before oms/2.12
            # may hold the nominal monocular one)
            cached = {**json.loads(path.read_text()), "scale_source": dv.record["scale_source"],
                      "scale_sigma_rel": dv.record["scale_sigma_rel"]}
            return with_label_scores(cached, dv.record.get("labels") or [])
        out = compute(store, ids, dv, files)
        atomic_write_json(path, out)
        return out

    got: dict[str, Any] = dv.answer(("objects",), load)
    return got
