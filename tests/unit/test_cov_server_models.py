"""The inference server's model adapters around their models, offline: torch
and the model libraries are the NumPy doubles of ``tests.fakes.fake_torch``, so what is checked is
the adapters' own work — how each model is loaded and warmed up, what it is given (pixels, units,
priors, devices) and how its output becomes the protocol response (units, masks, files)."""

from __future__ import annotations

import copy
import math
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from oh_my_slam.client import protocol as p
from oh_my_slam.core import rle
from oh_my_slam.core.images import load_rgb
from oh_my_slam.server import models
from oh_my_slam.server.gpu_worker import CpuFinish
from oh_my_slam.server.models import geometry_moge as gm
from oh_my_slam.server.models import gravity_geocalib as gg
from oh_my_slam.server.models import multiview_loopmap as lm
from oh_my_slam.server.models import seg_yoloe as sy
from tests.fakes.fake_torch import Device, Tensor, installed, libraries, make_torch


def _image(path: Path, w: int, h: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)
    return path


@pytest.fixture
def torch() -> Iterator[types.ModuleType]:
    fake = make_torch()
    with installed({"torch": fake}):
        yield fake


# ------------------------------------------------------------------------------------------------
# registry and device


@pytest.mark.parametrize(("available", "cuda", "device"),
                         [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")])
def test_mps_is_preferred_when_available(available: bool, cuda: bool, device: str) -> None:
    with installed({"torch": make_torch(mps_available=available, cuda_available=cuda)}):
        assert models.select_device() == device


def test_the_registry_holds_one_adapter_per_server_route() -> None:
    reg = models.build_registry()
    assert list(reg.adapters) == ["geometry", "gravity", "segment_yoloe", "multiview"]
    assert [type(a) for a in reg.adapters.values()] == [
        gm.MoGeGeometry, gg.GeoCalibGravity, sy.YoloeSegmenter, lm.LoopMapMultiview]
    # nothing is loaded until the GPU thread loads it: the server is not ready yet
    assert reg.status() == "error" and all(reg.get(k) is None for k in reg.adapters)


def test_loading_logs_each_model_and_every_failure() -> None:
    class Adapter:
        def __init__(self, key: str, fail: bool) -> None:
            self.key, self.name, self.fail = key, key.upper(), fail
            self.precision = None if fail else "fp16"

        def load(self, device: str) -> None:
            if self.fail:
                raise OSError("no weights")

        def warmup(self) -> None:
            pass

    reg = models.Registry()
    reg.add(Adapter("a", fail=True))
    reg.add(Adapter("b", fail=False))
    lines: list[str] = []
    reg.load_all("mps", log=lines.append)
    assert lines == ["loading A on mps", "failed to load A: OSError: no weights", "loading B on mps"]
    assert reg.state["a"].error == "OSError: no weights" and reg.get("b") is not None
    assert reg.status() == "error" and reg.precision == "fp16" and reg.device == "mps"


# ------------------------------------------------------------------------------------------------
# GeoCalib


class _GeoCalib:
    """GeoCalib's ``calibrate`` in the parts the adapter runs: the image processor, the network
    (``model``), the least-squares refinement (``_LM``) and the post-processing; ``result`` is
    what the refinement and post-processing give."""

    last: _GeoCalib

    def __init__(self, weights: str) -> None:
        self.weights, self.device, self.evaluated = weights, None, False
        self.calls: list[tuple[str, Any]] = []
        self.result: dict[str, Any] = {}
        self.model = types.SimpleNamespace(
            backbone=lambda data: self._seen("backbone", data, {"features": "hl"}),
            ll_enc=lambda data: {"features": "ll"},
            perspective_decoder=lambda data: self._seen("decoder", data, {
                "up_field": self._drawn(1, 2, 4, 4),
                "latitude_field": Tensor(np.zeros((1, 1, 4, 4), np.float32), self.device)}))
        _GeoCalib.last = self

    def _seen(self, what: str, data: Any, out: Any) -> Any:
        self.calls.append((what, data))
        return out

    def _drawn(self, *shape: int) -> Tensor:
        """As GeoCalib's decoder, whose factorisation starts from random numbers."""
        import torch

        out: Tensor = torch.rand(*shape, device=self.device)
        return out

    def to(self, device: Device) -> _GeoCalib:
        self.device = str(device)
        return self

    def eval(self) -> _GeoCalib:
        self.evaluated = True
        return self

    def image_processor(self, img: Tensor) -> dict[str, Any]:
        self.calls.append(("image", img))
        return {"image": img, "scales": Tensor([0.5, 0.5], img.device)}

    def _post_process(self, camera: Any, img_data: dict[str, Any], out: dict[str, Any]
                      ) -> tuple[Any, dict[str, Any]]:
        self.calls.append(("post", img_data))
        return camera, out


class _LM:
    def __init__(self, conf: dict[str, Any]) -> None:
        assert conf == {}  # GeoCalib's defaults: the pinhole model, intrinsics not shared

    def __call__(self, out: dict[str, Any]) -> dict[str, Any]:
        model = _GeoCalib.last
        model.calls.append(("lm", out))
        return dict(model.result)


def _calibration(f: list[float], vec: list[float], unc: bool = True) -> dict[str, Any]:
    grav = types.SimpleNamespace(vec3d=Tensor([vec]), roll=Tensor([0.1]), pitch=Tensor([-0.2]))
    res: dict[str, Any] = {"gravity": grav, "camera": types.SimpleNamespace(f=Tensor([f]))}
    if unc:
        res |= {"roll_uncertainty": Tensor([0.01]), "pitch_uncertainty": Tensor([0.02]),
                "focal_uncertainty": Tensor([5.0])}
    return res


@pytest.fixture
def geocalib(torch: types.ModuleType) -> Iterator[gg.GeoCalibGravity]:
    with installed(libraries({"geocalib": {"GeoCalib": _GeoCalib},
                              "geocalib.lm_optimizer": {"LMOptimizer": _LM}})):
        g = gg.GeoCalibGravity()
        g.load("mps")
        yield g


def _called(model: _GeoCalib, what: str) -> list[Any]:
    return [data for name, data in model.calls if name == what]


def test_geocalib_loads_the_pinhole_weights_on_the_device_and_warms_up(
        geocalib: gg.GeoCalibGravity) -> None:
    model = _GeoCalib.last
    assert geocalib.model is model and geocalib.device == "mps"
    assert model.weights == "pinhole" and model.device == "mps" and model.evaluated
    model.result = _calibration([300.0, 300.0], [0.0, -1.0, 0.0])
    geocalib.warmup()  # both parts, on the loading (GPU) thread
    img, = _called(model, "image")
    assert img.shape == (1, 3, 240, 320) and img.device == "mps"
    assert "prior_focal" not in _called(model, "backbone")[0]
    assert len(_called(model, "lm")) == len(_called(model, "post")) == 1


def test_geocalib_runs_its_network_on_the_device_and_the_refinement_after_on_the_cpu(
        geocalib: gg.GeoCalibGravity, tmp_path: Path) -> None:
    path = _image(tmp_path / "g.png", 1280, 960)
    model = _GeoCalib.last
    model.result = _calibration([480.0, 500.0], [0.0, -2.0, 0.0])
    part = geocalib.run(p.GravityRequest(image_path=str(path), focal_px=1000.0))
    # the network ran: the model reads the 640 px image as a float NCHW tensor in [0, 1] on the
    # device ...
    assert isinstance(part, CpuFinish)
    img, = _called(model, "image")
    rgb = load_rgb(path, max_side=640)
    assert img.shape == (1, 3, 480, 640) and img.device == "mps" and img.dtype == np.float32
    np.testing.assert_allclose(img.a[0], rgb.transpose(2, 0, 1) / 255.0, rtol=1e-6)
    # ... with the focal prior in its pixels (half the original's), scaled as ``calibrate`` does
    data, = _called(model, "backbone")
    assert data["prior_focal"].device == "mps" and float(data["prior_focal"].a[0]) == 250.0
    assert data["camera_R_rig"] is None
    assert not _called(model, "lm")  # the refinement is left to ``finish``
    res = p.GravityResponse.model_validate(part.finish())
    # the refinement and post-processing read CPU tensors only (they run off the GPU thread)
    out, = _called(model, "lm")
    assert set(out) == {"up_field", "latitude_field", "image", "scales", "prior_focal",
                        "camera_R_rig"}
    assert all(v.device == "cpu" for v in out.values() if isinstance(v, Tensor))
    img_data, = _called(model, "post")
    assert all(v.device == "cpu" for v in img_data.values())
    # the answer: unit up vector, degrees, and focal lengths in pixels of the original image
    assert res.up_cam == [0.0, -1.0, 0.0]
    assert res.roll_deg == pytest.approx(math.degrees(0.1))
    assert res.pitch_deg == pytest.approx(math.degrees(-0.2))
    assert res.roll_unc_deg == pytest.approx(math.degrees(0.01))
    assert res.pitch_unc_deg == pytest.approx(math.degrees(0.02))
    assert res.focal_px == pytest.approx(1000.0) and res.focal_unc_px == pytest.approx(10.0)
    assert res.vfov_deg == pytest.approx(math.degrees(2 * math.atan(480 / (2 * 500.0))))


def test_the_same_image_gets_the_same_up_each_time(geocalib: gg.GeoCalibGravity,
                                                   torch: types.ModuleType) -> None:
    model = _GeoCalib.last
    model.result = _calibration([480.0], [0.0, -1.0, 0.0])
    image = np.zeros((48, 64, 3), np.uint8)
    geocalib.estimate_array(image, None)
    torch.rand(3)  # what another model draws in between
    geocalib.estimate_array(image, None)
    first, again = _called(model, "lm")
    assert np.array_equal(first["up_field"].a, again["up_field"].a)


def test_geocalib_without_prior_single_focal_and_missing_uncertainties(
        geocalib: gg.GeoCalibGravity, tmp_path: Path) -> None:
    path = _image(tmp_path / "s.png", 320, 240)  # small: read as it is
    model = _GeoCalib.last
    model.result = _calibration([250.0], [0.0, 0.0, 3.0], unc=False)
    res = geocalib.run(p.GravityRequest(image_path=str(path))).finish()
    assert "prior_focal" not in _called(model, "backbone")[0]  # no prior
    assert res["focal_px"] == pytest.approx(250.0) and res["up_cam"] == [0.0, 0.0, 1.0]
    assert res["roll_unc_deg"] == res["pitch_unc_deg"] == res["focal_unc_px"] == 0.0
    assert res["vfov_deg"] == pytest.approx(math.degrees(2 * math.atan(240 / 500.0)))
    model.result = _calibration([0.0], [0.0, -1.0, 0.0])
    assert geocalib.run(p.GravityRequest(image_path=str(path))).finish()["vfov_deg"] == 0.0


# ------------------------------------------------------------------------------------------------
# YOLOE


class _Head:
    """The network's last layer, which tells its hooks what it gives: with our weights, of one image,
    a column for every candidate (its box, its score under each label, its mask's coefficients),
    and the masks' prototypes; beside them what training needs."""

    def __init__(self) -> None:
        self.hooks: list[Any] = []

    def register_forward_hook(self, hook: Any) -> None:
        self.hooks.append(hook)

    def give(self, scores: np.ndarray) -> None:
        box, mask = np.full((4, len(scores)), 7.0), np.full((32, len(scores)), 0.5)
        said = np.concatenate([box, scores.T, mask]).astype(np.float32)
        for hook in self.hooks:
            hook(self, None, ((Tensor(said[None], "mps"), "prototypes"), {}))


class _YOLOE:
    last: _YOLOE

    def __init__(self, weights: str) -> None:
        self.weights, self.device = weights, None
        self.events: list[tuple[Any, ...]] = []
        self.result: Any = None
        self.scores: Any = None  # of the candidates under each label
        self.kept: list[int] = []  # the candidates that are the detections of ``result``
        self.predictor = types.SimpleNamespace()
        self.model = self  # the network (``YOLOEModel``): its get_text_pe keeps the encoder
        self.head = _Head()
        _YOLOE.last = self

    def __getitem__(self, i: int) -> _Head:
        assert i == -1
        return self.head

    def to(self, device: str) -> None:
        self.device = device

    def get_text_pe(self, names: list[str], cache_clip_model: bool = False) -> Tensor:
        assert cache_clip_model  # the text encoder stays resident (inference.md)
        self.events.append(("text_pe", tuple(names)))
        return Tensor(np.array([[[float(len(n))] for n in names]], np.float32), "mps")

    def set_classes(self, names: list[str], pe: Any) -> None:
        self.events.append(("set_classes", tuple(names), pe.a[0, :, 0].tolist()))

    def predict(self, img: np.ndarray, **kwargs: Any) -> list[Any]:
        self.events.append(("predict", img, kwargs))
        if self.scores is not None:
            copy.deepcopy(self.head).give(self.scores)  # the library runs a copy of the network
            if self.predictor._feats is not None:  # the values (1 x n x 1 x candidates) of those kept
                (values,) = self.predictor._feats
                self.result.feats = Tensor(values.a[0, :, 0].T[self.kept], "mps")
        return [self.result]


def _result(masks: np.ndarray | None, boxes: list[list[float]], scores: list[float],
            classes: list[int]) -> Any:
    class Boxes:
        xyxy = Tensor(np.asarray(boxes, np.float32).reshape(-1, 4), "mps")
        conf = Tensor(np.asarray(scores, np.float32), "mps")
        cls = Tensor(np.asarray(classes, np.float32), "mps")

        def __len__(self) -> int:
            return len(scores)

    m = None if masks is None else types.SimpleNamespace(data=Tensor(masks, "mps"))
    return types.SimpleNamespace(masks=m, boxes=Boxes())


@pytest.fixture
def yoloe(torch: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
          ) -> Iterator[sy.YoloeSegmenter]:
    monkeypatch.setattr(sy, "weights_dir", lambda: tmp_path / "weights")
    for var in ("YOLO_CONFIG_DIR", "YOLO_VERBOSE"):  # restored (unset) after the test
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    with installed(libraries({"ultralytics": {"YOLOE": _YOLOE}})):
        s = sy.YoloeSegmenter()
        s.load("mps")
        yield s


def test_yoloe_loads_its_weights_from_the_weights_folder(yoloe: sy.YoloeSegmenter,
                                                         tmp_path: Path) -> None:
    import os

    model = _YOLOE.last
    wd = tmp_path / "weights"
    assert yoloe.model is model and model.weights == str(wd / "yoloe-26x-seg.pt")
    assert model.device == yoloe.device == "mps"
    # Ultralytics keeps its settings in the weights folder and stays quiet
    assert (wd / "ultralytics").is_dir() and os.environ["YOLO_CONFIG_DIR"] == str(wd / "ultralytics")
    assert os.environ["YOLO_VERBOSE"] == "False"


def test_yoloe_warmup_sets_a_vocabulary_and_runs_once(yoloe: sy.YoloeSegmenter) -> None:
    model = _YOLOE.last
    model.result = _result(None, [], [], [])
    yoloe.warmup()
    assert model.events[:2] == [("text_pe", ("chair", "table")),
                                ("set_classes", ("chair", "table"), [5.0, 5.0])]
    _, img, kwargs = model.events[2]
    assert img.shape == (320, 320, 3) and img.dtype == np.uint8 and not img.any()
    assert kwargs == {"imgsz": 320, "conf": 0.5, "device": "mps", "verbose": False}


def test_yoloe_embeds_each_label_once(yoloe: sy.YoloeSegmenter, monkeypatch: pytest.MonkeyPatch
                                      ) -> None:
    model = _YOLOE.last
    model.result = _result(None, [], [], [])
    rgb = np.zeros((8, 8, 3), np.uint8)

    def vocabulary_events(labels: list[str]) -> list[tuple[Any, ...]]:
        n = len(model.events)
        assert yoloe.detect_array(rgb, labels, 0.1, 0.5, 64) == []
        return [e for e in model.events[n:] if e[0] != "predict"]

    assert vocabulary_events(["cup"]) == [("text_pe", ("cup",)), ("set_classes", ("cup",), [3.0])]
    assert vocabulary_events(["cup"]) == []  # the active vocabulary: nothing to do
    # a vocabulary costs its new labels alone, in whatever order the known ones come
    assert vocabulary_events(["table", "cup", "chairs"]) == [
        ("text_pe", ("table", "chairs")), ("set_classes", ("table", "cup", "chairs"), [5.0, 3.0, 6.0])]
    assert vocabulary_events(["cup"]) == [("set_classes", ("cup",), [3.0])]
    monkeypatch.setattr(sy, "MAX_CACHED_LABELS", 2)  # beyond it the cache starts afresh
    assert vocabulary_events(["table"])[0] == ("text_pe", ("table",))
    assert list(yoloe._embedded) == ["table"]


def test_yoloe_scores_every_detection_under_the_labels_asked_for(yoloe: sy.YoloeSegmenter) -> None:
    """Also under a label that it is not detected as, however low, and beside candidates that have
    its very score, detected or not."""
    model = _YOLOE.last
    rgb = np.zeros((10, 10, 3), np.uint8)
    names = ["cup", "bowl", "egg"]
    # four candidates, three labels; the detections are some of the candidates, best first
    model.scores = np.array([[0.1, 0.8, 0.9], [0.5, 0.001, 0.3], [0.1, 0.8, 0.2], [0.2, 0.8, 0.4]],
                            np.float32)
    model.kept = [3, 2, 1]
    masks = np.ones((3, 10, 10), np.float32)
    model.result = _result(masks, [[0, 0, 9, 9]] * 3, [0.8, 0.8, 0.5], [1, 1, 0])
    got = yoloe.detect_array(rgb, names, 0.05, 0.6, 64, scored=["egg", "cup"])
    assert [d["scores"] for d in got] == [
        {"egg": pytest.approx(0.4), "cup": pytest.approx(0.2)},
        {"egg": pytest.approx(0.2), "cup": pytest.approx(0.1)},
        {"egg": pytest.approx(0.3), "cup": pytest.approx(0.5)}]
    # a request without them asks the library for nothing more
    assert [d["scores"] for d in yoloe.detect_array(rgb, names, 0.05, 0.6, 64)] == [{}] * 3
    assert model.predictor._feats is None


def test_yoloe_detections_on_the_image_grid(yoloe: sy.YoloeSegmenter) -> None:
    model = _YOLOE.last
    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[..., 0], rgb[..., 2] = 200, 10  # red image: the model is given BGR
    small = np.zeros((3, 20, 30), np.float32)
    small[0, 2:6, 3:9] = 0.9  # an instance at half the image's resolution
    small[1, :, :] = 0.3  # below the mask threshold everywhere: dropped
    small[2, 10:12, 20:30] = 0.7
    model.result = _result(small, [[1, 2, 3, 4], [0, 0, 1, 1], [5, 6, 7, 8]], [0.8, 0.6, 0.4],
                           [1, 0, 0])
    dets = yoloe.detect_array(rgb, ["cup", "bowl"], 0.05, 0.6, 1024)
    _, img, kwargs = model.events[-1]
    assert img.flags.c_contiguous and np.all(img[..., 0] == 10) and np.all(img[..., 2] == 200)
    assert kwargs == {"imgsz": 1024, "conf": 0.05, "iou": 0.6, "device": "mps",
                      "retina_masks": True, "verbose": False, "max_det": 300, "agnostic_nms": True}
    assert [(d["label"], d["score"], d["source"]) for d in dets] == [
        ("bowl", pytest.approx(0.8), "yoloe"), ("cup", pytest.approx(0.4), "yoloe")]
    assert dets[0]["box_xyxy"] == [1.0, 2.0, 3.0, 4.0]
    for d, m in zip(dets, (small[0], small[2]), strict=True):  # nearest-neighbour upscaling
        np.testing.assert_array_equal(d["mask_array"], np.kron(m > 0.5, np.ones((2, 2), bool)))
    # masks already on the image grid are taken as they are
    full = np.zeros((1, 40, 60), np.float32)
    full[0, 5:9, 7:13] = 1.0
    model.result = _result(full, [[7, 5, 13, 9]], [0.9], [0])
    (det,) = yoloe.detect_array(rgb, ["cup", "bowl"], 0.05, 0.6, 1024)
    np.testing.assert_array_equal(det["mask_array"], full[0] > 0.5)
    # every label of a candidate: class-wise selection
    yoloe.detect_array(rgb, ["cup", "bowl"], 0.05, 0.6, 1024, per_label=True)
    assert model.events[-1][2]["agnostic_nms"] is False


def test_yoloe_nothing_detected(yoloe: sy.YoloeSegmenter) -> None:
    model = _YOLOE.last
    rgb = np.zeros((10, 10, 3), np.uint8)
    for result in (_result(None, [[0, 0, 1, 1]], [0.9], [0]),  # no masks
                   _result(np.zeros((0, 10, 10)), [], [], [])):  # no boxes
        model.result = result
        assert yoloe.detect_array(rgb, ["cup"], 0.1, 0.5, 64) == []


def test_yoloe_response_masks_are_rle_on_the_request_grid(yoloe: sy.YoloeSegmenter,
                                                          tmp_path: Path) -> None:
    path = _image(tmp_path / "y.png", 1600, 1200)
    model = _YOLOE.last
    masks = np.zeros((1, 600, 800), np.float32)
    masks[0, 100:300, 200:500] = 1.0
    model.result = _result(masks, [[200, 100, 500, 300]], [0.7], [0])
    model.kept = [0]
    model.scores = np.array([[0.7]], np.float32)
    res = p.SegmentResponse.model_validate(yoloe.run(p.SegmentRequest(
        image_path=str(path), labels=["sofa"], max_side=800, imgsz=640, scored=["sofa"])))
    assert (res.width, res.height) == (800, 600)
    _, img, kwargs = model.events[-1]
    assert img.shape == (600, 800, 3) and kwargs["imgsz"] == 640
    (inst,) = res.instances
    assert inst.label == "sofa" and inst.box_xyxy == [200.0, 100.0, 500.0, 300.0]
    assert inst.scores == {"sofa": pytest.approx(0.7)}
    np.testing.assert_array_equal(rle.decode(inst.mask), masks[0] > 0.5)


# ------------------------------------------------------------------------------------------------
# MoGe-2


class _MoGe:
    """MoGe-2's calling structure: ``infer`` runs ``self.forward`` (points head through ``_remap_points``,
    mask and scale heads), then a post-processing that depends on ``fov_x``."""

    built: _MoGe

    def __init__(self, normal_head: bool = True, sdpa: bool = True) -> None:
        self.device = "cpu"
        self.forwards = 0
        self.sdpa = False
        if normal_head:
            self.normal_head = object()
        if sdpa:
            self.enable_pytorch_native_sdpa = lambda: setattr(self, "sdpa", True)

    @classmethod
    def from_pretrained(cls, repo: str) -> _MoGe:
        assert repo == gm.REPO_ID
        return cls.built

    def to(self, device: Device) -> _MoGe:
        self.device = str(device)
        return self

    def eval(self) -> _MoGe:
        return self

    def _remap_points(self, points: Tensor) -> Tensor:
        return points * 2.0

    def forward(self, image: Tensor, num_tokens: int) -> dict[str, Tensor]:
        self.forwards += 1
        img = image.a[0]  # (3, H, W)
        head = np.stack([img[0], img[1], 1.0 + img[2]], axis=-1)[None]  # NHWC
        return {"points": self._remap_points(Tensor(head, image.device)),
                "mask": Tensor((img[0] > 0.3).astype(np.float32)[None], image.device),
                "metric_scale": Tensor(np.array([1.5], np.float32), image.device)}

    def infer(self, image: Tensor, num_tokens: int, fov_x: float | None = None,
              use_fp16: bool = True) -> dict[str, Tensor]:
        out = self.forward(image[None], num_tokens=num_tokens)
        f = 0.8 if fov_x is None else 0.5 / math.tan(math.radians(fov_x) / 2)
        depth = out["points"].a[0, ..., 2] * out["metric_scale"].a[0] * f
        K = np.array([[f, 0, 0.5], [0, f, 0.5], [0, 0, 1]], np.float32)
        return {"depth": Tensor(depth, self.device),
                "mask": Tensor(out["mask"].a[0] > 0.5, self.device),
                "intrinsics": Tensor(K, self.device)}


def _moge(model: _MoGe, device: str = "cpu") -> gm.MoGeGeometry:
    _MoGe.built = model
    g = gm.MoGeGeometry()
    g.load(device)
    return g


@pytest.fixture
def moge_lib(torch: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(gm, "cached_file", lambda repo, filename: None)  # not cached
    with installed(libraries({"moge.model.v2": {"MoGeModel": _MoGe}})):
        yield


def test_moge_loads_the_cached_checkpoint_without_asking_the_hub(
        moge_lib: None, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(gm, "cached_file", lambda repo, filename: f"/cache/{repo}/{filename}")
    monkeypatch.setattr(_MoGe, "from_pretrained",
                        classmethod(lambda cls, path: (seen.append(path), cls.built)[1]))
    _moge(_MoGe())
    assert seen == [f"/cache/{gm.REPO_ID}/model.pt"]


def test_moge_drops_the_normal_head_and_uses_native_attention_when_present(
        moge_lib: None) -> None:
    g = _moge(_MoGe(), "mps")
    assert not hasattr(g.model, "normal_head") and g.model.sdpa and g.model.device == "mps"
    assert g.fp16 and g.precision == "fp16-autocast"  # gate G2: fp16 autocast on MPS
    g.warmup()
    assert g.model.forwards == 1


def test_moge_builds_without_a_normal_head_or_attention_switch_load_as_they_are(
        moge_lib: None) -> None:
    model = _MoGe(normal_head=False, sdpa=False)
    g = _moge(model)
    assert g.model is model and not model.sdpa
    assert not g.fp16 and g.precision == "fp32"  # the CPU runs in fp32


def test_moge_gives_arrays_of_its_maps(moge_lib: None, rng: np.random.Generator) -> None:
    rgb = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    out = _moge(_MoGe()).infer_array(rgb, None, 100)
    assert out["mask"].dtype == np.float32 and out["depth"].shape == (12, 16)
    assert out.keys() == {"depth", "mask", "intrinsics"}


def test_moge_response_in_pixels_with_its_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                                ) -> None:
    path = _image(tmp_path / "m.png", 400, 300)
    depth = np.full((300, 400), 2.0, np.float32)
    depth[0, 0], depth[0, 1], depth[0, 2] = np.inf, -1.0, 0.0
    K = np.array([[0.8, 0, 0.5], [0, 0.8 * 4 / 3, 0.5], [0, 0, 1]])

    def infer(self: Any, rgb: np.ndarray, fov: float | None, tokens: int,
              fp16: bool | None = None) -> dict[str, Any]:
        assert rgb.shape == (300, 400, 3) and tokens == 1800
        return {"depth": depth, "intrinsics": K}

    monkeypatch.setattr(gm.MoGeGeometry, "infer_array", infer)
    res = p.GeometryResponse.model_validate(gm.MoGeGeometry().run(p.GeometryRequest(
        image_path=str(path), out_dir=str(tmp_path / "o"), num_tokens=1800)))
    assert (res.width, res.height, res.orig_width, res.orig_height) == (400, 300, 400, 300)
    assert res.intrinsics == p.PixelIntrinsics(fx=320.0, fy=320.0, cx=200.0, cy=150.0)
    assert res.fov_x_deg == pytest.approx(math.degrees(2 * math.atan(400 / 640)))
    # without a validity mask from the model, valid = finite and positive depth
    saved, valid = np.load(res.depth_path), np.load(res.mask_path)
    assert valid[0, :3].tolist() == [0, 0, 0] and saved[0, :3].tolist() == [0.0, 0.0, 0.0]
    assert valid.sum() == 300 * 400 - 3 and np.all(saved[valid.astype(bool)] == 2.0)
