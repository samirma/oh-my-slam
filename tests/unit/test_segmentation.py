"""Segmentation on synthetic frames with the fake client: detection filters, exclusive masks,
lifting, OBBs and ids/colours."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.segmentation import detect
from oh_my_slam.segmentation.api import (
    pixel_owners,
)
from tests.fakes.client import FakeClient, FakeFrame, FakeInstance
from tests.synth.scene import default_room, look_at, render

K = Intrinsics(260.0, 260.0, 160.0, 120.0, 320, 240)


@pytest.fixture
def synth(tmp_path: Path) -> tuple[FakeClient, Path]:
    room = default_room()
    pose = look_at(np.array([2.6, 2.2, 1.6]), np.array([0.0, 0.0, 0.4]))
    r = render(room, pose, K)
    inst = []
    for k, box in enumerate(room.boxes):
        m = r.ids == k + 2
        if m.sum() > 100:
            inst.append(FakeInstance(box.label, 0.9 - 0.1 * k, m))
    # a low-score detection and a duplicate (same mask, other label)
    inst.append(FakeInstance("cabinet", 0.3, r.ids == 2))
    inst.append(FakeInstance("cupboard", 0.6, r.ids == 2))
    inst.append(FakeInstance("floor", 0.95, r.ids == 0))
    client = FakeClient()
    up = pose.R.T @ np.array([0.0, 0.0, 1.0])
    img = client.add(tmp_path / "room.png", r.rgb, FakeFrame(r.depth, K, up, inst, pose=pose))
    return client, img


def test_detect_filters_and_orders(synth) -> None:  # type: ignore[no-untyped-def]
    client, img = synth
    dets = detect.detect(img, client=client)
    labels = [d.label for d in dets]
    assert "floor" not in labels  # background concept never reported
    assert labels.count("cabinet") == 1 and "cupboard" not in labels  # duplicate suppressed
    assert all(d.score >= 0.5 for d in dets)
    assert [d.score for d in dets] == sorted([d.score for d in dets], reverse=True)
    hi = detect.detect(img, client=client, min_score=0.85)
    assert {d.label for d in hi} <= {"cabinet"}


def test_detect_shows_the_prompts_and_reports_the_labels(tmp_path: Path) -> None:
    """The detector is asked for each label's prompt ('mouse' for 'computer mouse'), never for
    the label it replaces, and its detections are reported under the label."""
    m = np.zeros((48, 64), bool)
    m[10:30, 10:40] = True
    inst = [FakeInstance("mouse", 0.8, m), FakeInstance("computer mouse", 0.95, m),
            FakeInstance("tv", 0.7, ~m)]
    client = FakeClient()
    img = client.add(tmp_path / "desk.png", np.zeros((48, 64, 3), np.uint8),
                     FakeFrame(np.ones((48, 64), np.float32), Intrinsics(50, 50, 32, 24, 64, 48),
                               np.array([0.0, -1.0, 0.0]), inst))
    dets = detect.detect(img, client=client)  # type: ignore[arg-type]
    assert [(d.label, d.score) for d in dets] == [("computer mouse", 0.8), ("tv", 0.7)]


class BoxDetector:
    """A detector reporting fixed (label, score, box) rectangles on a 100 x 60 image."""

    def __init__(self, dets: list[tuple[str, float, tuple[int, int, int, int]]]) -> None:
        self.dets = dets

    def segment_image(self, req):  # type: ignore[no-untyped-def]
        from oh_my_slam.client import protocol as p
        from oh_my_slam.core import rle

        inst = []
        for label, score, (x0, y0, x1, y1) in self.dets:
            m = np.zeros((60, 100), bool)
            m[y0:y1, x0:x1] = True
            inst.append(p.Instance(label=label, score=score, source="yoloe",
                                   box_xyxy=[x0, y0, x1, y1], mask=rle.encode(m)))
        return p.SegmentResponse(width=100, height=60, instances=inst)


def test_edge_on_screens_are_dropped(tmp_path: Path) -> None:
    """A 'tv' or 'computer monitor' box narrower than half its height is no screen (a picture
    frame seen edge-on), unless the image's left or right border cuts it; other classes and
    wider screens are kept."""
    img = tmp_path / "shelf.png"
    Image.new("RGB", (100, 60)).save(img)
    client = BoxDetector([("tv", 0.9, (40, 5, 55, 55)), ("tv", 0.8, (0, 5, 15, 55)),
                          ("tv", 0.7, (85, 5, 100, 55)), ("computer monitor", 0.65, (60, 10, 70, 50)),
                          ("chair", 0.6, (20, 5, 30, 55)), ("tv", 0.55, (20, 0, 80, 4))])
    dets = detect.detect(img, client=client, max_side=100)  # type: ignore[arg-type]
    assert [(d.label, d.score) for d in dets] == [("tv", 0.8), ("tv", 0.7), ("chair", 0.6),
                                                  ("tv", 0.55)]
    assert detect.edge_on_screen("tv", (40, 5, 55, 55), 100)
    assert not detect.edge_on_screen("tv", (40, 5, 66, 55), 100)  # just wide enough
    assert not detect.edge_on_screen("person", (40, 5, 55, 55), 100)


def test_labels_alone_are_prompted_without_the_defaults(tmp_path: Path) -> None:
    """Frame analysis with ``labels_only`` (api.md §7): the detector is shown the labels alone,
    a default label in the wording the detector knows, equal labels once."""
    assert detect.prompt_of(" Computer_Mouse ") == "mouse" and detect.prompt_of("mouse") == "mouse"
    assert detect.prompt_of("  Red  Mug ") == "Red  Mug"
    labels = ["Red Mug", "computer mouse", "red_mug", " ", "TV", "Mouse"]
    assert detect.own_prompts(labels) == ["Red Mug", "mouse", "tv"]
    img = tmp_path / "shelf.png"
    Image.new("RGB", (100, 60)).save(img)
    shown: list[list[str]] = []

    class Recording(BoxDetector):
        def segment_image(self, req):  # type: ignore[no-untyped-def]
            shown.append(list(req.labels))
            return super().segment_image(req)

    client = Recording([("mouse", 0.9, (40, 5, 80, 55)), ("Red Mug", 0.8, (0, 5, 30, 55))])
    dets = detect.detect(img, client=client, max_side=100, labels=labels, defaults=False)  # type: ignore[arg-type]
    assert shown == [["Red Mug", "mouse", "tv"]]
    assert [(d.label, d.score) for d in dets] == [("computer mouse", 0.9), ("red mug", 0.8)]
    from oh_my_slam.segmentation.api import detect_on_grid

    dets = detect_on_grid(img, (50, 30), client, labels=["cup"], defaults=False)  # type: ignore[arg-type]
    assert shown[-1] == ["cup"] and dets[0].mask.shape == (30, 50)
    detect.detect(img, client=client, max_side=100, labels=["blue box"])  # type: ignore[arg-type]
    assert shown[-1] == [*detect.default_prompts(), "blue box"]


def _rect(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    m = np.zeros((10, 10), bool)
    m[r0:r1, c0:c1] = True
    return m


def exclusive_masks(dets: list[detect.Detection], shape: tuple[int, int]) -> list[np.ndarray]:
    """Per-detection masks after ``pixel_owners`` gave every pixel to at most one detection."""
    owner = pixel_owners(dets, shape)
    return [owner == i for i in range(len(dets))]


@pytest.mark.parametrize("cup_score", [0.55, 0.95])
def test_exclusive_masks_nested_object_keeps_its_pixels(cup_score: float) -> None:
    """A plate on a table: the smaller mask keeps its pixels whether it scores lower or higher
    than the larger one around it, and every pixel has at most one owner."""
    dets = [detect.Detection("table", 0.9, "yoloe", _rect(0, 10, 0, 10), (0, 0, 10, 10)),
            detect.Detection("cup", cup_score, "yoloe", _rect(2, 4, 2, 4), (2, 2, 4, 4))]
    table, cup = exclusive_masks(dets, (10, 10))
    assert cup.sum() == 4 and table.sum() == 96 and not (cup & table).any()
    assert [m.sum() for m in exclusive_masks(dets[::-1], (10, 10))] == [4, 96]  # order-free


def test_exclusive_masks_low_score_detections_get_only_leftover_pixels() -> None:
    """Below the default threshold a detection never takes pixels from one at or above it (such
    detections are mostly fragments of the object around them), but nests among its peers."""
    trusted = detect.Detection("chair", 0.6, "yoloe", _rect(0, 6, 0, 10), (0, 0, 10, 6))
    fragment = detect.Detection("chair", 0.3, "yoloe", _rect(2, 8, 2, 6), (2, 2, 6, 8))
    chair, frag = exclusive_masks([trusted, fragment], (10, 10))
    assert chair.sum() == 60 and frag.sum() == 8 and not (chair & frag).any()
    low_table = detect.Detection("table", 0.45, "yoloe", _rect(0, 10, 0, 10), (0, 0, 10, 10))
    low_cup = detect.Detection("cup", 0.3, "yoloe", _rect(2, 4, 2, 4), (2, 2, 4, 4))
    table, cup = exclusive_masks([low_table, low_cup], (10, 10))
    assert cup.sum() == 4 and table.sum() == 96


class PassDetector:
    """A detector whose output depends on the image it is shown, like YOLOE: on the fine pass
    (the image at 1024 px) a dark screen is a 'television' at 0.13 and a window with its frame
    scores 0.51; on the coarse pass (768 px, upsampled by the detector) the screen is a 'computer
    monitor' at 0.56, the window without its frame (IoU 0.67) scores 0.7, and a wire appears
    (small: the coarse pass's small detections are dropped). Regions are fractions of the image."""

    FINE = (("television", 0.13, (0.3, 0.1, 0.8, 0.5)), ("cup", 0.9, (0.05, 0.5, 0.12, 0.6)),
            ("window", 0.51, (0.0, 0.0, 0.3, 0.45)))
    COARSE = (("computer monitor", 0.56, (0.3, 0.1, 0.8, 0.5)),
              ("window", 0.7, (0.0, 0.0, 0.3, 0.3)), ("wire", 0.6, (0.5, 0.6, 0.55, 0.62)))

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size
        self.requests: list[tuple[int, int, float]] = []

    def clone(self) -> PassDetector:
        return self

    def close(self) -> None:
        pass

    def segment_image(self, req):  # type: ignore[no-untyped-def]
        from oh_my_slam.client import protocol as p
        from oh_my_slam.core import rle
        from oh_my_slam.core.images import size_at_max_side

        self.requests.append((req.max_side, req.imgsz, req.conf))
        w, h = size_at_max_side(*self.size, req.max_side)
        fine = req.max_side >= max(self.size) or req.max_side == detect.DETECT_SIDE
        inst = []
        for label, score, (x0, y0, x1, y1) in self.FINE if fine else self.COARSE:
            if score <= req.conf:
                continue
            box = [x0 * w, y0 * h, x1 * w, y1 * h]
            m = np.zeros((h, w), bool)
            m[round(box[1]):round(box[3]), round(box[0]):round(box[2])] = True
            inst.append(p.Instance(label=label, score=score, source="yoloe", box_xyxy=box,
                                   mask=rle.encode(m)))
        return p.SegmentResponse(width=w, height=h, instances=inst)


def test_small_images_take_one_detection_pass(tmp_path: Path) -> None:
    img = tmp_path / "small.png"
    Image.new("RGB", (640, 480)).save(img)
    client = PassDetector((640, 480))
    dets = detect.detect(img, client=client, max_side=768)  # type: ignore[arg-type]
    assert [r[0] for r in client.requests] == [detect.DETECT_SIDE]
    assert [d.label for d in dets] == ["cup", "window"] and dets[0].mask.shape == (480, 640)


class ScreenDetector(PassDetector):
    """Two narrow 'tv' boxes (0.375 as wide as tall): the fine pass's ends inside the image, the
    coarse pass's is cut by the right border of the image the detector was shown."""

    FINE = (("tv", 0.8, (0.75, 0.1, 0.9, 0.9)),)  # type: ignore[assignment]
    COARSE = (("tv", 0.7, (0.85, 0.1, 1.0, 0.9)),)  # type: ignore[assignment]


def test_the_edge_on_rule_measures_the_pass_image(tmp_path: Path) -> None:
    """The edge-on screen rule compares a box with the width of the pass image it lies on (1024
    or 768 px), neither the input's (2000 px) nor the caller's grid: on either grid the coarse
    pass's border-cut 'tv' is kept and the fine pass's dropped."""
    from oh_my_slam.core.images import size_at_max_side

    img = tmp_path / "wall.png"
    Image.new("RGB", (2000, 1000)).save(img)
    for side in (detect.DETECT_SIDE, detect.COARSE_SIDE):  # the two passes
        client = ScreenDetector((2000, 1000))
        dets = detect.detect(img, client=client, max_side=side)  # type: ignore[arg-type]
        assert [r[0] for r in client.requests] == [detect.DETECT_SIDE, detect.COARSE_SIDE]
        assert [(d.label, d.score) for d in dets] == [("tv", 0.7)]
        gw, gh = size_at_max_side(2000, 1000, side)
        assert dets[0].box == pytest.approx((0.85 * gw, 0.1 * gh, gw, 0.9 * gh))


def test_fuse_passes_and_resample_mask() -> None:
    a = detect.Detection("window", 0.51, "yoloe", _rect(0, 6, 0, 10), (0, 0, 10, 6))
    b = detect.Detection("window", 0.7, "yoloe", _rect(0, 4, 0, 10), (0, 0, 10, 4))  # IoU 0.67
    c = detect.Detection("cup", 0.6, "yoloe", _rect(0, 4, 0, 10), (0, 0, 10, 4))
    assert detect.fuse_passes([[a], [b]]) == [b]
    assert detect.fuse_passes([[a, c], []]) == [c, a]  # one pass: nothing is fused
    assert detect.fuse_passes([[b], [a]]) == detect.fuse_passes([[a], [b]])  # order-free
    m = _rect(2, 6, 4, 8)
    np.testing.assert_array_equal(detect.resample_mask(m, (10, 10)), m)
    half = detect.resample_mask(m, (5, 5))
    assert half.shape == (5, 5) and half.sum() == 4 and half[1:3, 2:4].all()


def test_the_score_floor_asked_of_the_detector(synth) -> None:  # type: ignore[no-untyped-def]
    """``min_score`` is not bounded below: the detector is asked down to ``min_score`` itself
    under ``DETECTION_FLOOR``; a floor that would leave detections out is refused."""
    client, img = synth
    assert detect.request_floor(0.5) == detect.request_floor(0.85) == detect.TRUSTED_SCORE
    assert detect.request_floor(0.3) == detect.DETECTION_FLOOR
    assert detect.request_floor(0.01) == 0.01 and detect.request_floor(-1.0) == 0.0
    with pytest.raises(ValueError):  # the default floor lies above it: those would be missing
        detect.detect(img, client=client, min_score=detect.DETECTION_FLOOR / 2)
    with pytest.raises(ValueError):
        detect.detect(img, client=client, min_score=0.3, floor=-0.1)


def test_a_detection_with_hardly_a_pixel_is_dropped(synth) -> None:  # type: ignore[no-untyped-def]
    client, img = synth
    speck = np.zeros((K.height, K.width), bool)
    speck[5, 5] = True
    client.frames[str(img.resolve())].instances.append(FakeInstance("vase", 0.9, speck))
    assert "vase" not in {d.label for d in detect.detect(img, client=client)}
