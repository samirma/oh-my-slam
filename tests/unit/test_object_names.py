"""Which name an object gets and whether it is listed under it: a name one view is sure of, on a
box of a size the name can have; one record for one thing (one place, one worktop, a door's leaf);
several wordings per label."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oh_my_slam.mapping import anchored_objects as ao
from oh_my_slam.mapping.anchored_objects import Box, MapObject, ObjectMap, View
from oh_my_slam.segmentation import detect
from oh_my_slam.segmentation.api import Detection
from tests.synth.table import TOP, Item, TableScene
from tests.unit.test_anchored_objects import EYES, _side, view
from tests.unit.test_segmentation import BoxDetector


def _seen(kid: str, eye: int, label: str, score: float) -> View:
    sc = TableScene(items=[Item(label, [((0.15, 0.15, TOP), (0.35, 0.3, TOP + 0.12))])])
    v = view(kid, EYES[eye], sc)
    v.dets = [Detection(d.label, score, d.source, d.mask, d.box) for d in v.dets]
    return v


def _labels(om: ObjectMap) -> list[str]:
    return [o["label"] for o in om.records()["objects"]]


def test_doubtful_names_do_not_add_up_to_an_object(tmp_path: Path) -> None:
    """Two views at 0.3 make no name; the object is listed once one view is sure of it."""
    om = ObjectMap(tmp_path)
    om.update([_seen("a", 0, "toolbox", 0.3), _seen("b", 1, "toolbox", 0.3)], 1, 0.0)
    assert len(om.objects) == 1 and _labels(om) == []
    om.update([_seen("c", 2, "toolbox", 0.6)], 2, 0.0)
    assert _labels(om) == ["toolbox"]


def test_a_label_the_client_asked_for_is_listed_from_any_score(tmp_path: Path) -> None:
    """... in two views; one view must still be sure."""
    om = ObjectMap(tmp_path)
    om.update([_seen("a", 0, "toolbox", 0.3)], 1, 0.0, asked=["Toolbox "])
    assert _labels(om) == []
    om.update([_seen("b", 1, "toolbox", 0.3)], 2, 0.0, asked=["Toolbox "])
    assert _labels(om) == ["toolbox"]


def test_a_name_must_fit_the_size_of_the_object(tmp_path: Path) -> None:
    """A person printed on a book's cover is no person, however sure the detector is; a map whose
    scale is uncertain refutes less."""
    views = [_seen("a", 0, "person", 0.9), _seen("b", 1, "person", 0.9)]
    om = ObjectMap(tmp_path)
    om.update(views, 1, 0.0)
    assert _labels(om) == [] and om.objects[0].trust(om.objects[0].sightings) < ao.TRUSTED_SCORE
    loose = ObjectMap(tmp_path)
    loose.update(views, 1, 0.0, scale_sigma_rel=0.65)
    assert _labels(loose) == ["person"]
    # a label only the label scores gave, or no box yet: nothing to trust
    o = MapObject(1, {}, others={"cup": 0.9})
    assert o.trust([]) == 0.0
    assert detect.size_fit("vending machine", 9.0, True) == 1.0  # no typical size


def test_a_doubtful_object_seen_gone_was_never_there(tmp_path: Path) -> None:
    empty = TableScene(items=[])
    gone = [view(f"g{i}", EYES[i], empty, detect=False) for i in (0, 1, 2)]
    om = ObjectMap(tmp_path)
    doubtful = [_seen("a", 0, "toolbox", 0.3), _seen("b", 1, "toolbox", 0.3)]
    assert om.update([*doubtful, *gone], 1, 0.0) == [] and om.objects == []


def test_two_objects_in_one_place_are_one(tmp_path: Path) -> None:
    """Two names for one thing, once in the same view and of two mean colours: each one's points
    lie on the other's. A part of it, a neighbour and a door are not it."""
    a, b = _side(3, "blender", "pqr", 0.0), _side(5, "water dispenser", "rs", 0.01, rgb=200.0)
    assert ao.one_thing(a, b) == 0.0 and ao.one_place(a, b) == pytest.approx(2.0)
    om = ObjectMap(tmp_path)
    om.objects = [a, b]
    seen = view("r", EYES[0], TableScene(items=[]), detect=False)
    om._merge({5}, {3: [("seen", 1.0, seen)], 5: [("seen", 1.0, seen)]}, [seen], None)
    assert [o.id for o in om.objects] == [3] and len(a.sightings) == 5
    a = _side(3, "blender", "pqr", 0.0)
    part = _side(5, "box", "rs", 0.01)
    part.points[:, 1:] *= 0.3
    part.box = ao.fitted_box(part.points, "box", None)
    assert ao.one_place(a, part) == 0.0
    assert ao.one_place(a, _side(5, "box", "rs", 0.2)) == 0.0
    assert ao.one_place(a, _side(5, "box", "rs", 2.0)) == 0.0
    assert ao.one_place(a, _side(5, "door", "rs", 0.01)) == 0.0


def _piece(oid: int, label: str, x0: float, x1: float, version: int, z: float = 0.9
           ) -> MapObject:
    o = _side(oid, label, "ab", 0.0)
    x, y = np.meshgrid(np.linspace(x0, x1, 20), np.linspace(0.1, 0.5, 20))
    o.points = np.tile(np.stack([x.ravel(), y.ravel(), np.full(400, z)], 1), (2, 1)
                       ).astype(np.float32)
    o.box = ao.fitted_box(o.points, label, None)
    o.first_seen_version, o.published = version, True
    return o


def test_pieces_of_one_worktop_are_one_object(tmp_path: Path) -> None:
    """The views of a long worktop name its ends a desk and a bed: they lie on one measured
    surface. A published id of an earlier version stays, as does what lies elsewhere."""
    om = ObjectMap(tmp_path)
    om.surfaces = [ao.Surface(0.9, [[0, 0], [2, 0], [2, 0.6], [0, 0.6]], 1.2, [1, 0.3],
                              [0, 0, 2, 0.6])]
    om.objects = [_piece(1, "desk", 0.0, 0.6, 1), _piece(2, "bed", 1.4, 2.0, 2),
                  _piece(3, "table", 1.0, 1.3, 1), _piece(4, "bed", 1.4, 2.0, 2, z=0.5),
                  _piece(5, "desk", 3.0, 3.6, 2), _piece(6, "toaster", 0.0, 0.6, 2),
                  _piece(7, "carpet", 0.0, 0.6, 2)]
    om._join_surfaces(2, None)
    assert [o.id for o in om.objects] == [1, 3, 4, 5, 6, 7]
    assert om.by_id()[1].box is not None and len(om.by_id()[1].sightings) == 4
    assert set(om.by_id()[1].votes) == {"desk", "bed"}


def test_a_door_whose_views_disagree_in_depth_is_still_a_leaf(tmp_path: Path) -> None:
    """Each view sees a thin leaf, at distances 0.3 m apart: together they make a block, which is
    no door (map.md §5). The leaf is the one the largest view sees; a block in most views is no
    leaf."""
    def door(depth: float, gap: float) -> MapObject:
        o = _side(1, "door", "abc", 0.0)
        y, z = np.meshgrid(np.linspace(0, 0.9, 20), np.linspace(0, 2.0, 20))
        parts = [np.stack([i * gap + np.linspace(0, depth, 400), y.ravel(), z.ravel()], 1)
                 for i in range(3)]
        o.points = np.concatenate(parts).astype(np.float32)
        o.source = np.repeat(np.arange(3, dtype=np.int32), 400)
        for i, s in enumerate(o.sightings):
            s.centre, s.pixels = np.median(parts[i], axis=0).tolist(), 100 + i
        o.published = True
        return o

    om = ObjectMap(tmp_path)
    leaf = door(0.05, 0.15)
    om._fit(leaf, None)
    assert leaf.box is not None and ao.listed(leaf)
    assert leaf.box.centre[0] == pytest.approx(0.325, abs=0.03)
    block = door(0.6, 0.0)
    om._fit(block, None)
    assert isinstance(block.box, Box) and not ao.listed(block)


def test_a_label_has_several_wordings(tmp_path: Path) -> None:
    """The detector is shown every wording of a label and reports the label; a wording the client
    asked for is the client's label, prompted once."""
    img = tmp_path / "k.png"
    Image.new("RGB", (100, 60)).save(img)
    shown: list[list[str]] = []

    class Recording(BoxDetector):
        def segment_image(self, req):  # type: ignore[no-untyped-def]
            shown.append(list(req.labels))
            return super().segment_image(req)

    client = Recording([("cooktop", 0.7, (10, 5, 60, 55))])
    assert [d.label for d in detect.detect(img, client=client, max_side=100)] == ["stove"]  # type: ignore[arg-type]
    assert {"stove", "cooktop"} <= set(shown[-1])
    dets = detect.detect(img, client=client, max_side=100, labels=["Cooktop"])  # type: ignore[arg-type]
    assert [d.label for d in dets] == ["cooktop"]
    assert [s.casefold() for s in shown[-1]].count("cooktop") == 1
    assert detect.extra_labels(["Cooktop", "mouse"]) == ("Cooktop",)


def test_a_name_every_view_agrees_on_needs_no_sure_view(tmp_path: Path) -> None:
    """Three views at 0.4 that gave no other name list it: two do not, nor three weaker ones,
    nor three of which one also saw something else."""
    def run(scores: list[float], other: float = 0.0) -> list[str]:
        views = [_seen(f"k{i}", i, "toolbox", s) for i, s in enumerate(scores)]
        if other:
            views[0].dets[0].alternatives["suitcase"] = other
        om = ObjectMap(tmp_path)
        om.update(views, 1, 0.0)
        return _labels(om)

    assert run([0.3, 0.4, 0.3]) == ["toolbox"]
    assert run([0.4, 0.4]) == [] and run([0.3, 0.3, 0.3]) == []
    assert run([0.3, 0.4, 0.3], other=0.25) == []
    # of a size the name does not have: an uncertain scale excuses it only for a sure view
    small = [_seen(f"k{i}", i, "microwave oven", 0.48) for i in range(3)]
    om = ObjectMap(tmp_path)
    om.update(small, 1, 0.0, scale_sigma_rel=0.65)
    assert _labels(om) == [] and om.objects[0].trust(om.objects[0].sightings, 0.65) > 0.35


def test_a_keyframe_judges_as_far_as_its_depth_is_fused(tmp_path: Path) -> None:
    """A car that passed: seen once, its place seen through by later keyframes farther than 6 m,
    whose multi-view depth is fused that far."""
    car = TableScene(items=[Item("toolbox", [((0.15, 0.15, TOP), (0.35, 0.3, TOP + 0.12))])])
    for far, left in ((ao.JUDGE_MAX_DEPTH_M, 0), (0.5, 1)):
        gone = [view(f"g{i}", EYES[i], TableScene(items=[]), detect=False) for i in (1, 2)]
        for v in gone:
            v.range_m = far
        om = ObjectMap(tmp_path)
        om.update([view("a", EYES[0], car), *gone], 1, 0.0)
        assert len(om.objects) == left


def test_one_view_lists_only_what_its_depth_reaches(tmp_path: Path) -> None:
    """A single detection beyond the range its keyframe's depth is fused to has no surface in
    the map: it waits for a second view, as does one that a later keyframe sees gone."""
    om = ObjectMap(tmp_path)
    far = _seen("a", 0, "toolbox", 0.9)
    far.range_m = 0.5
    om.update([far], 1, 0.0)
    assert _labels(om) == [] and om.objects[0].sightings[0].beyond
    again = _seen("b", 1, "toolbox", 0.9)
    again.range_m = 0.5
    om.update([again], 2, 0.0)
    assert _labels(om) == ["toolbox"]
    om = ObjectMap(tmp_path)
    gone = view("g", EYES[1], TableScene(items=[]), detect=False)
    gone.depth_rel = ao.MONO_DEPTH_REL  # one monocular view does not strike it
    om.update([_seen("a", 0, "toolbox", 0.9), gone], 1, 0.0)
    assert len(om.objects) == 1 and _labels(om) == []


def test_a_passing_thing_does_not_move_to_one_seen_once_far_away(tmp_path: Path) -> None:
    """Two views of a car, two that see its place empty, and one of a like car far down the
    road: the first is struck, the second waits. Near enough to be fused, it is the first,
    moved."""
    def boxed(kid: str, eye: int, x: float) -> View:
        sc = TableScene(items=[Item("toolbox", [((x, 0.15, TOP), (x + 0.2, 0.3, TOP + 0.12))])])
        return view(kid, EYES[eye], sc)

    for far, state in ((ao.JUDGE_MAX_DEPTH_M, "moved"), (0.5, "struck")):
        gone = [view(f"g{i}", EYES[i], TableScene(items=[]), detect=False) for i in (1, 2)]
        last = boxed("z", 3, 0.75)
        last.range_m = far
        om = ObjectMap(tmp_path)
        om.update([boxed("a", 0, 0.15), boxed("b", 4, 0.15), *gone, last], 1, 0.0)
        assert [o["state"] for o in om.records()["objects"]] == [state]


def test_the_objects_judge_as_far_as_the_cloud_is_fused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``fuse_objects`` gives each keyframe the range its own depth is fused to."""
    from concurrent.futures import Future

    from oh_my_slam.mapping.anchored import AnchoredMap, fusion_range_m
    from tests.synth.room import base_pose
    from tests.unit.test_anchored import frame

    m = AnchoredMap(tmp_path / "m")
    pls = m.update([frame(f"f{i}", base_pose(10.0 * i)) for i in range(2)])
    far = m.keyframes[1]
    far.multi_view = True
    monkeypatch.setattr("oh_my_slam.mapping.anchored.MULTI_VIEW_MEDIANS", 20.0)
    done: Future[list[Detection]] = Future()
    done.set_result([])
    got: list[View] = []
    real = ObjectMap.update

    def update(self: ObjectMap, views: list[View], *a: object, **k: object) -> object:
        got.extend(views)
        return real(self, views, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(ObjectMap, "update", update)
    ao.fuse_objects(m, [(p, None, tmp_path, done) for p in pls], 1, lambda path, r, d, size: d)
    assert [v.range_m for v in got] == [ao.JUDGE_MAX_DEPTH_M, fusion_range_m(got[1].depth)]
    assert got[1].range_m > ao.JUDGE_MAX_DEPTH_M
