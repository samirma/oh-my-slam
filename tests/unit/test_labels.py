"""The label of an object and its candidates (``service.labels``; map.md §5 "Label choice",
``label_scores``), and the labels of a request against the default ones."""

from __future__ import annotations

from oh_my_slam.segmentation import detect as dt
from oh_my_slam.segmentation.detect import default_vocabulary, normalize_label
from oh_my_slam.service import schema
from oh_my_slam.service.labels import (
    VOCABULARY_LABEL_MARGIN,
    chosen_label,
    distinct,
    label_scores,
)


def test_label_scores_list_the_label_then_the_votes() -> None:
    """map.md §5 ``label_scores``: the record's label first, then the other labels
    with a share, highest first, at most three, each its ``detection_votes`` share."""
    votes = [{"label": "cup", "share": 0.4}, {"label": "red mug", "share": 0.3},
             {"label": "bowl", "share": 0.2}, {"label": "vase", "share": 0.1},
             {"label": "jar", "share": 0.0}]
    o = {"label": "red mug", "detection_votes": votes}
    assert label_scores(o) == [{"label": "red mug", "score": 0.3}, {"label": "cup", "score": 0.4},
                               {"label": "bowl", "score": 0.2}]
    assert sum(e["score"] for e in label_scores(o)) <= 1.0
    assert label_scores({"label": "cup", "detection_votes": votes[:1]}) == [
        {"label": "cup", "score": 0.4}]  # fewer labels got votes: fewer entries
    # a label with no share is no candidate (map.md §5), the record's own included
    assert label_scores({"label": "box", "detection_votes": []}) == []
    assert label_scores({"label": "box", "detection_votes": votes[4:]}) == []
    item = schema.defs()["MapObject"]["properties"]["label_scores"]
    assert item["maxItems"] == 3
    assert schema.SCHEMA_VERSION == "oms/5.0"


def test_a_vocabulary_label_that_is_also_a_default_wins_within_the_margin() -> None:
    """map.md §5 "Label choice": a label is one of the vocabulary also when it equals a default
    (``egg``): at 0.30 it beats the default ``orange`` at 0.40 (the gap within
    ``VOCABULARY_LABEL_MARGIN``), not one ahead by more; the best-share label stays when it is in
    the vocabulary; an empty vocabulary changes no label."""
    assert "egg" in default_vocabulary() and VOCABULARY_LABEL_MARGIN == 0.15
    votes = [{"label": "orange", "share": 0.4}, {"label": "egg", "share": 0.3}]
    rec = {"label": "orange", "detection_votes": votes}
    assert chosen_label(rec, ["Egg"]) == "egg"
    far = {**rec, "detection_votes": [{"label": "orange", "share": 0.5}, votes[1]]}
    assert chosen_label(far, ["egg"]) == "orange"
    mine = {"label": "egg", "detection_votes": [{"label": "egg", "share": 0.5},
                                                {"label": "orange", "share": 0.45}]}
    assert chosen_label(mine, ["egg", "orange"]) == "egg"
    assert chosen_label(rec, []) == "orange"


def test_a_label_without_a_share_is_never_chosen() -> None:
    """map.md §5 "Label choice": the engine's own choice stays (it need not be the best
    share), but one with no share (share 0, or no entry) gives way to the best-share label, on
    every update; then the vocabulary rule applies."""
    votes = [{"label": "cup", "share": 0.6}, {"label": "mug", "share": 0.5},
             {"label": "bowl", "share": 0.3}, {"label": "jar", "share": 0.0}]
    assert chosen_label({"label": "jar", "detection_votes": votes}, []) == "cup"
    assert chosen_label({"label": "box", "detection_votes": votes}, []) == "cup"  # no entry
    assert chosen_label({"label": "bowl", "detection_votes": votes}, []) == "bowl"  # E stays
    assert chosen_label({"label": "box", "detection_votes": []}, ["box"]) == "box"  # no votes
    # E replaced by L, then a vocabulary label within the margin of L's share wins
    assert chosen_label({"label": "jar", "detection_votes": votes}, ["Mug"]) == "mug"
    # a vocabulary label the engine chose stays, even far behind the best share
    far = [{"label": "cup", "share": 0.9}, {"label": "mug", "share": 0.1}]
    assert chosen_label({"label": "mug", "detection_votes": far}, ["mug"]) == "mug"
    # also when another of the vocabulary has the best share
    near = [{"label": "cup", "share": 0.5}, {"label": "mug", "share": 0.45}]
    assert chosen_label({"label": "mug", "detection_votes": near}, ["mug", "cup"]) == "mug"
    # a vocabulary label with no share is never chosen either
    zero = [{"label": "cup", "share": 0.6}, {"label": "mug", "share": 0.0}]
    assert chosen_label({"label": "mug", "detection_votes": zero}, ["mug"]) == "cup"
    # whatever the record's shape: a door or a doorway is a label like any other
    cab = [{"label": "door", "share": 0.5}, {"label": "cabinet", "share": 0.4}]
    box = {"label": "cabinet", "size_m": [0.9, 0.6, 2.0], "detection_votes": cab}
    assert chosen_label(box, ["door"]) == "door"


def test_labels_compare_unicode_case_folded() -> None:
    """map.md §5: labels are equal when their Unicode case-folded forms are, after
    trimming, ``_`` read as a space and whitespace runs collapsed; the first form is kept."""
    assert normalize_label(" Straße_Sign ") == normalize_label("STRASSE   sign") == "strasse sign"
    assert distinct([" Straße sign", "strasse_SIGN", "red mug"]) == ["Straße sign", "red mug"]


def test_prompts_merge_the_defaults_case_insensitively() -> None:
    defaults = list(dt.default_prompts())
    first = dt.default_vocabulary()[0]
    got = dt.prompts([first.upper(), "  Red  Mug ", "red mug", "", "blue_box"])
    assert got[:len(defaults)] == defaults and got[len(defaults):] == ["Red  Mug", "blue_box"]
    assert dt.label_of("Red  Mug") == "red mug"
    assert dt.vocabulary(["Red Mug"])[-1] == "Red Mug" and dt.prompts() == defaults
