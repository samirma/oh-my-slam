"""An object record's label and ``label_scores`` as every answer gives them (map.md §5): the label
choice between the map's vocabulary and the defaults."""

from __future__ import annotations

from typing import Any

from oh_my_slam.segmentation.detect import normalize_label

LABEL_SCORES = 3  # map.md §5 ``label_scores``: at most this many candidates


def label_scores(o: dict[str, Any]) -> list[dict[str, Any]]:
    """An object record's ``label_scores`` (map.md §5): its ``label`` first, then the
    other labels of its ``detection_votes`` with a share, highest first (ties as the votes list
    them: by label), at most ``LABEL_SCORES``, each scored by its ``detection_votes`` share. A
    label with no share is no candidate; the list is empty when the record's own has none."""
    shares = {e["label"]: float(e["share"]) for e in o.get("detection_votes") or []}
    rest = [e["label"] for e in o.get("detection_votes") or [] if e["label"] != o["label"]]
    if shares.get(o["label"], 0.0) <= 0.0:
        return []
    return [{"label": lab, "score": shares[lab]}
            for lab in [o["label"], *rest] if shares.get(lab, 0.0) > 0.0][:LABEL_SCORES]


# map.md §5 "Label choice": a client label beats a default label whose vote share
# exceeds its own by no more than this (absolute). One view's vote of an object seen from about
# seven views (a robot's pass) is a share of about 0.14: the client label wins when it trails by
# at most about one view's vote, never against a label two views ahead
CLIENT_LABEL_MARGIN = 0.15


def _share(votes: list[dict[str, Any]], label: str) -> float:
    """A label's ``detection_votes`` share (0 without an entry)."""
    return max((float(e["share"]) for e in votes if e["label"] == label), default=0.0)


def chosen_label(o: dict[str, Any], vocabulary: list[str]) -> str:
    """An object record's label by the label choice (map.md §5). ``E`` is the
    record's own label (its evidence rule) and ``L`` the best-share label of its
    ``detection_votes`` (the first of the highest share, as the votes list them).

    1. A label with no share is never chosen: when ``E`` has none (share 0 or no entry), ``E``
       becomes ``L``.
    2. A client label (``is_client``: equal, by ``normalize_label``, to a label of the map's
       stored vocabulary, whether or not it also equals a default) chosen as ``E`` stays.
    3. Else the client label of the highest share within ``CLIENT_LABEL_MARGIN`` of ``L``'s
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
    client = {normalize_label(v) for v in vocabulary}

    def is_client(label: str) -> bool:
        return normalize_label(label) in client

    if is_client(own):
        return str(own)
    top = float(best["share"])
    near = [e for e in votes if is_client(e["label"]) and float(e["share"]) > 0.0
            and top - float(e["share"]) <= CLIENT_LABEL_MARGIN + 1e-9]
    return str(max(near, key=lambda e: float(e["share"]))["label"]) if near else str(own)


def with_label_scores(o: dict[str, Any], vocabulary: list[str]) -> dict[str, Any]:
    """A record with its label by the label choice (``chosen_label``) and, when the map's label
    vocabulary (``vocabulary``: the client's labels as stored, never the defaults) holds any, its
    ``label_scores`` (map.md §5)."""
    o = {**o, "label": chosen_label(o, vocabulary)}
    return {**o, "label_scores": label_scores(o)} if vocabulary else o
