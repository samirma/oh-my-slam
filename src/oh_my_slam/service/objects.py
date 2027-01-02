"""The objects read (O8): ``GET /api/maps/{name}/objects`` (map.md §5) [``Objects``].

A commit stores the state's object records and surfaces (``State.objects``, made by
``mapping.map_objects``); this module adds each object's ``region`` from the state's default
grid (``nav.object_regions``, 5 cm cells, the default band, the answer a default ``GET grid``
shares) and keeps the answer (``CACHE`` among the state's derived files, and in memory:
``DerivedState.answer``), computed when the state is prepared, before its commit takes effect, so
a read only returns it.

Each record of a map with a label vocabulary (map.md §5) carries ``label_scores``
(``service.labels``): the label chosen for it first, then the other labels of its
``detection_votes`` by share, at most three, each scored by its share; none without a share.

``write_label`` is the client's label of an object (O13): ``PUT
/api/maps/{name}/objects/{id}/label`` (api.md §13)."""

from __future__ import annotations

import json
import re
from typing import Any

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.mapping.map_objects import ObjectMap
from oh_my_slam.segmentation.api import color_for_id
from oh_my_slam.service import nav
from oh_my_slam.service.derived import DerivedState
from oh_my_slam.service.errors import ApiError, invalid
from oh_my_slam.service.labels import chosen_label, label_choice, label_scores, vocabulary
from oh_my_slam.service.store import Store, job_updated_at, map_replaced

CACHE = "objects.5.0.json"  # by the rules of 5.0: a map of 4 keeps an answer by the older ones


def compute(ids: nav.Ids, ds: DerivedState) -> dict[str, Any]:
    """The ``Objects`` content of a state (without its ``State.header``)."""
    data = ds.state.objects()
    objects = data["objects"]
    regions: dict[int, int | None] = {}
    if objects:
        answer = nav.grid_answer(ds, ids, nav.DEFAULT_CELL_M, *nav.DEFAULT_Z_BAND, None,
                                 nav.HEIGHT_CAP_M)
        age = {f["internal"]: i for i, f in enumerate(ds.record["frames"])}
        regions = nav.object_regions(answer, objects, {
            o.id: [s.cam[:2] for s in sorted(o.views(), key=lambda s: age[s.kid])]
            for o in ObjectMap.load(ds.state.mapper).objects})
    choice, known = label_choice(ds.record), vocabulary(ds.state)
    out = []
    for o in objects:
        o = {"client_label": None, **o, "label": chosen_label(o, choice),
             "color": list(color_for_id(o["id"])), "region": regions.get(o["id"])}
        o.pop("seen_from", None)  # in the maps of 4.0
        out.append({**o, "label_scores": label_scores(o)} if known else o)
    return {"objects": out, "surfaces": data["surfaces"]}


def content(ids: nav.Ids, ds: DerivedState) -> dict[str, Any]:
    """``compute``, once per state, kept on disk and in memory."""
    def load() -> dict[str, Any]:
        path = ds.dir / CACHE
        if path.exists():
            cached: dict[str, Any] = json.loads(path.read_text())
            return cached
        out = compute(ids, ds)
        atomic_write_json(path, out)
        return out

    got: dict[str, Any] = ds.answer(("objects",), load)
    return got


def check_id(text: str) -> str:
    """An object id as a request's path writes it, of any length: Python makes no number of
    thousands of digits."""
    if not re.fullmatch("[1-9][0-9]*", text):
        raise invalid("id", f"object id {text!r}: it must be a positive integer")
    return text


def write_label(store: Store, name: str, oid: str, req: dict[str, Any]) -> dict[str, Any]:
    """The ``ObjectLabels`` of a valid ``ObjectLabelWrite``: a commit of the map's current state
    with that label, made again on the new one when another commit replaces that state meanwhile."""
    given, at = req["label"].strip(), None
    while at is None:
        with store.reading(name) as state:
            data = state.objects()  # map_unreadable goes before map_replaced
            if state.record["created_at"] != req["map_created_at"]:
                raise map_replaced("label", name, req["map_created_at"],
                                   state.record["created_at"])
            o = next((o for o in data["objects"] if str(o["id"]) == oid and o["state"] != "struck"),
                     None)
            if o is None:
                raise ApiError("object_not_found", f"map {name!r} has no object {oid}",
                               {"map": name, "id": oid})
            o["client_label"] = given
            at = store.commit(name, state, {
                **state.record, "job_updated_at": job_updated_at(state.record)},
                state.mapper, data)
            label = chosen_label(o, label_choice(state.record))
    return {"map": name, "updated_at": at, "id": int(oid), "label": label,
            "client_label": given}
