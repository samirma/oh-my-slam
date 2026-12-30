"""The objects read (O8): ``GET /api/maps/{name}/objects`` (map.md §5) [``Objects``].

A commit stores the state's object records and surfaces (``State.objects``, made by
``mapping.map_objects``); this module adds each object's ``region`` from the state's default
grid (``nav.object_regions``, 5 cm cells, the default band, the answer a default ``GET grid``
shares) and keeps the answer (``CACHE`` among the state's derived files, and in memory:
``DerivedState.answer``), computed when the state is prepared, before its commit takes effect, so
a read only returns it.

Each record of a state whose label vocabulary holds client labels (map.md §5) carries
``label_scores`` (``service.labels``): its label first, then the other labels of its
``detection_votes`` by share, at most three, each scored by its share."""

from __future__ import annotations

import json
from typing import Any

from oh_my_slam.core.atomic import atomic_write_json
from oh_my_slam.segmentation.api import color_for_id
from oh_my_slam.service import nav
from oh_my_slam.service.derived import DerivedState
from oh_my_slam.service.labels import with_label_scores

CACHE = "objects.json"


def compute(ids: nav.Ids, ds: DerivedState) -> dict[str, Any]:
    """The ``Objects`` content of a state (without its ``State.header``)."""
    data = ds.state.objects()
    objects = data["objects"]
    regions: dict[int, int | None] = {}
    if objects:
        answer = nav.grid_answer(ds, ids, nav.DEFAULT_CELL_M, *nav.DEFAULT_Z_BAND, None,
                                 nav.HEIGHT_CAP_M)
        regions = nav.object_regions(answer, objects,
                                     {o["id"]: o.get("seen_from", []) for o in objects})
    vocabulary = ds.record.get("labels") or []
    return {"objects": [with_label_scores({
                **{k: v for k, v in o.items() if k != "seen_from"},
                "color": list(color_for_id(o["id"])), "region": regions.get(o["id"])}, vocabulary)
                for o in objects],
            "surfaces": data["surfaces"]}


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
