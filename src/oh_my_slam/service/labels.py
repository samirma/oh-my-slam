"""A map's label vocabulary, its objects' client labels, and an object record's label and
``label_scores`` as every answer gives them (map.md §5): the label choice between the vocabulary
and the defaults."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from oh_my_slam.segmentation.detect import normalize_label
from oh_my_slam.service.store import State

LABEL_SCORES = 3  # map.md §5 ``label_scores``: at most this many candidates


def distinct(labels: Iterable[str]) -> list[str]:
    """The ``labels`` trimmed, equal ones once, in their first form."""
    first: dict[str, str] = {}
    for label in labels:
        first.setdefault(normalize_label(label), label.strip())
    return list(first.values())


def client_labels(state: State | None) -> dict[int, str]:
    """The client labels of a state's objects, by id; without a struck one's, which is no longer
    in the map."""
    return {} if state is None else {
        o["id"]: o["client_label"] for o in state.objects()["objects"]
        if o["state"] != "struck" and o.get("client_label")}  # not in the maps of 4.0


def vocabulary(state: State | None, sent: Iterable[str] = ()) -> list[str]:
    """A map's label vocabulary, with the labels ``sent`` to it. The default labels are in it only
    where a client gave them (``segmentation.detect.vocabulary`` adds them for detection)."""
    return distinct([*([] if state is None else state.record["labels"]),
                     *client_labels(state).values(), *sent])


def label_choice(record: dict[str, Any]) -> list[str]:
    """The vocabulary that a state's objects have their labels from: that of its last update (a
    client's label written since changes no object's ``label``, map.md §2)."""
    chosen: list[str] = record.get("label_choice", record["labels"])  # not in the maps of 4.0
    return chosen


def label_scores(o: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``label_scores`` (map.md §5) of an object record whose ``label`` is the one that
    ``chosen_label`` gives, which has a share when any label has: it first, then the other labels of
    its ``detection_votes`` with a share, highest first (ties as the votes list them: by label), at
    most ``LABEL_SCORES``, each scored by its share."""
    shares = {e["label"]: float(e["share"]) for e in o.get("detection_votes") or []}
    rest = [e["label"] for e in o.get("detection_votes") or [] if e["label"] != o["label"]]
    return [{"label": lab, "score": shares[lab]}
            for lab in [o["label"], *rest] if shares.get(lab, 0.0) > 0.0][:LABEL_SCORES]


# map.md §5 "Label choice": a vocabulary label beats a default label whose vote share
# exceeds its own by no more than this (absolute). One view's vote of an object seen from about
# seven views (a robot's pass) is a share of about 0.14: the vocabulary label wins when it trails by
# at most about one view's vote, never against a label two views ahead
VOCABULARY_LABEL_MARGIN = 0.15


def _share(votes: list[dict[str, Any]], label: str) -> float:
    """A label's ``detection_votes`` share (0 without an entry)."""
    return max((float(e["share"]) for e in votes if e["label"] == label), default=0.0)


def chosen_label(o: dict[str, Any], choice: list[str]) -> str:
    """An object record's label by the label choice (map.md §5). ``E`` is the
    record's own label (its evidence rule) and ``L`` the best-share label of its
    ``detection_votes`` (the first of the highest share, as the votes list them).

    1. A label with no share is never chosen: when ``E`` has none (share 0 or no entry), ``E``
       becomes ``L``.
    2. A vocabulary label (``known``: equal, by ``normalize_label``, to one of ``choice``,
       ``label_choice``, whether or not it also equals a default) chosen as ``E`` stays.
    3. Else the vocabulary label of the highest share within ``VOCABULARY_LABEL_MARGIN`` of ``L``'s
       share (``L`` itself when it is one), applied once against ``L``.
    4. Else ``E``.

    A record without votes keeps its label (no ``L``)."""
    own = o["label"]
    votes = o.get("detection_votes") or []
    if not votes:
        return str(own)
    best = max(votes, key=lambda e: float(e["share"]))  # the first of the highest share
    if _share(votes, own) <= 0.0:
        own = best["label"]
    asked = {normalize_label(v) for v in choice}

    def known(label: str) -> bool:
        return normalize_label(label) in asked

    if known(own):
        return str(own)
    top = float(best["share"])
    near = [e for e in votes if known(e["label"]) and float(e["share"]) > 0.0
            and top - float(e["share"]) <= VOCABULARY_LABEL_MARGIN + 1e-9]
    return str(max(near, key=lambda e: float(e["share"]))["label"]) if near else str(own)
