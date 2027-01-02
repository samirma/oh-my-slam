"""Geometry-first candidates (``segmentation.regions``), the closer looks at them
(``detect.detect_regions``) and their labelling (``segmentation.api.label_regions``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.segmentation import api, detect, regions
from oh_my_slam.segmentation.api import Detection

K = Intrinsics(300.0, 300.0, 160.0, 120.0, 320, 240)
DOWN = np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 0.35], [0, 0, 0, 1]])


def worktop() -> np.ndarray:
    """A worktop 0.35 m below a camera looking straight down: a plate's 2 cm rim (its inside at
    the worktop's level), a 6 cm item, a gripper under the camera with a farther part joined to
    it, and a 1 mm sheet (flat: no candidate)."""
    d = np.full((240, 320), 0.35, np.float32)
    yy, xx = np.mgrid[:240, :320]
    r = np.hypot(xx - 80, yy - 80)
    d[(r >= 40) & (r <= 50)] = 0.33
    d[150:190, 200:240] = 0.29
    d[200:240, 140:180] = 0.10  # the gripper
    d[215:240, 180:200] = 0.30  # its farther part
    d[20:60, 250:300] = 0.349
    d[0:2, :] = 0.0
    return d


def test_raised_regions_of_a_view_from_above() -> None:
    found = regions.raised_regions(worktop(), K, DOWN, 0.01)
    assert len(found) == 2
    plate = next(r for r in found if r.box[0] < 100)
    assert plate.mask[80, 80]  # the rim's inside is filled
    assert abs(plate.height_m - 0.02) < 1e-3
    assert abs(next(r for r in found if r is not plate).height_m - 0.06) < 1e-3


def test_no_regions_without_a_view_down_or_a_support() -> None:
    side = DOWN.copy()
    side[:3, :3] = [[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]
    assert regions.raised_regions(worktop(), K, side, 0.01) == []
    assert regions.raised_regions(np.zeros((240, 320), np.float32), K, DOWN, 0.01) == []
    rough = np.random.default_rng(0).uniform(0.2, 0.34, (240, 320)).astype(np.float32)
    assert regions.raised_regions(rough, K, DOWN, 0.01) == []
    assert regions.support_level(np.zeros(0)) is None
    # a candidate wider than an object is none; monocular noise hides a 2 cm rim
    big = np.full((240, 320), 0.35, np.float32)
    big[60:180, 20:300] = 0.30
    big[10:20, 10:20] = 0.30  # too small to be an object
    wide = Intrinsics(100.0, 100.0, 160.0, 120.0, 320, 240)
    assert regions.raised_regions(big, wide, DOWN, 0.01) == []
    valid = np.ones((240, 320), bool)
    assert len(regions.raised_regions(worktop(), K, DOWN, 0.05, valid)) == 1


class CropDetector:
    """Reports one detection over the middle of whatever crop it is shown, and records the
    crops' sizes."""

    def __init__(self, label: str, score: float) -> None:
        self.label, self.score, self.sizes = label, score, []

    def segment_image(self, req):  # type: ignore[no-untyped-def]
        from oh_my_slam.client import protocol as p
        from oh_my_slam.core import rle

        w, h = Image.open(req.image_path).size
        self.sizes.append((w, h))
        m = np.zeros((h, w), bool)
        m[h // 4:3 * h // 4, w // 4:3 * w // 4] = True
        inst = [p.Instance(label=self.label, score=self.score, source="yoloe",
                           box_xyxy=[w / 4, h / 4, 3 * w / 4, 3 * h / 4], mask=rle.encode(m)),
                p.Instance(label="wall", score=0.9, source="yoloe", box_xyxy=[0, 0, w, h],
                           mask=rle.encode(np.ones((h, w), bool))),
                p.Instance(label="pen", score=0.9, source="yoloe", box_xyxy=[0, 0, 2, 2],
                           mask=rle.encode(np.pad(np.ones((2, 2), bool),
                                                  ((0, h - 2), (0, w - 2)))))]
        return p.SegmentResponse(width=w, height=h, instances=inst)


class CrowdedDetector(CropDetector):
    """A crop detector that also reports the middle square as a surer bowl, and then the top left
    corner as a cup, the surest."""

    def segment_image(self, req):  # type: ignore[no-untyped-def]
        from oh_my_slam.core import rle

        res = super().segment_image(req)
        w, h = res.width, res.height
        corner = np.zeros((h, w), bool)
        corner[:h // 5, :w // 5] = True
        mid = res.instances[0]
        res.instances += [mid.model_copy(update={"label": "bowl", "score": 0.5}),
                          mid.model_copy(update={"label": "cup", "score": 0.6,
                                                 "box_xyxy": [0, 0, w / 5, h / 5],
                                                 "mask": rle.encode(corner)})]
        return res


def test_a_closer_look_gives_each_thing_once_the_surest_first(tmp_path: Path) -> None:
    img = tmp_path / "top.png"
    Image.new("RGB", (640, 480), (200, 200, 200)).save(img)
    client = CrowdedDetector("plate", 0.3)
    [look] = detect.detect_regions(img, [(60, 60, 200, 180)], (320, 240),
                                   client, 0.2)  # type: ignore[arg-type]
    assert [(d.label, d.score) for d in look] == [("cup", 0.6), ("bowl", 0.5)]


def test_closer_looks_are_labelled_on_the_raised_area(tmp_path: Path) -> None:
    img = tmp_path / "top.png"
    Image.new("RGB", (640, 480), (200, 200, 200)).save(img)
    found = regions.raised_regions(worktop(), K, DOWN, 0.01)
    client = CropDetector("plate", 0.3)
    boxes = [r.box for r in found]
    looks = detect.detect_regions(img, boxes, (320, 240), client, 0.5)  # type: ignore[arg-type]
    assert [[d.label for d in ds] for ds in looks] == [[], []]  # under min_score
    looks = detect.detect_regions(img, boxes, (320, 240), client, 0.2)  # type: ignore[arg-type]
    assert [[d.label for d in ds] for ds in looks] == [["plate"], ["plate"]]
    assert min(min(s) for s in client.sizes) >= detect.CROP_MIN_PX
    d = looks[0][0]
    assert d.mask.shape == (240, 320) and d.mask[80, 80]
    assert 60 <= (d.box[0] + d.box[2]) / 2 <= 100
    assert detect.detect_regions(img, [], (320, 240), client, 0.2) == []  # type: ignore[arg-type]
    # kept on the raised area, unless the frame already has it; covered regions are skipped
    labelled = api.label_regions(found, looks, [])
    assert sorted(x.label for x in labelled) == ["plate", "plate"]
    assert len(api.label_regions(found, looks, [looks[0][0]])) == 1
    # the same thing seen in two looks is one, the surer; the surest comes first
    surer = Detection("bowl", 0.4, "yoloe", d.mask, d.box)
    surest = Detection("cup", 0.5, "yoloe", looks[1][0].mask, looks[1][0].box)
    both = api.label_regions([found[0], *found], [[d], [surer], [surest]], [])
    assert [x.label for x in both] == ["cup", "bowl"]
    off = Detection("plate", 0.3, "yoloe", np.roll(d.mask, 120, axis=1), d.box)
    assert api.label_regions(found[:1], [[off]], []) == []
    assert api.uncovered_regions(found, []) == found
    assert api.uncovered_regions(found, [Detection("plate", 0.9, "yoloe", found[0].mask,
                                                   (0, 0, 1, 1))]) == found[1:]


class ScoreDetector(CropDetector):
    """A crop detector whose class-wise pass (``per_label``) also scores the middle square as
    a bowl and a wall."""

    def segment_image(self, req):  # type: ignore[no-untyped-def]
        res = super().segment_image(req)
        if req.per_label:
            mid = res.instances[0]
            res.instances += [mid.model_copy(update={"label": "bowl", "score": 0.12}),
                              mid.model_copy(update={"label": "bowl", "score": 0.08}),
                              mid.model_copy(update={"label": "wall", "score": 0.5})]
        return res


def test_look_closer_adds_the_regions_and_the_label_scores(tmp_path: Path) -> None:
    img = tmp_path / "top.png"
    Image.new("RGB", (320, 240), (200, 200, 200)).save(img)
    found = regions.raised_regions(worktop(), K, DOWN, 0.01)
    client = ScoreDetector("mirror", 0.4)
    m = np.zeros((240, 320), bool)
    m[60:180, 80:240] = True  # the full image's middle square, as the detector reports it
    first = Detection("mirror", 0.6, "yoloe", m, (80, 60, 240, 180))
    out = api.look_closer(img, found, [first], (320, 240), client,  # type: ignore[arg-type]
                          0.2)
    assert out[0].alternatives == {"bowl": 0.12}  # its own label and the background are not
    # the plate's raised area looked at closer (the detection covers the other item's)
    assert len(out) == 2 and out[1].mask[80, 80]
    covered = Detection("mirror", 0.6, "yoloe", np.ones((240, 320), bool), (0, 0, 320, 240))
    assert len(api.look_closer(img, found, [covered], (320, 240), client)) == 1  # type: ignore[arg-type]
    assert detect.label_scores(img, [], (320, 240), client) == []  # type: ignore[arg-type]
