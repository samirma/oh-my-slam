"""YOLOE-26x-seg with text prompts: open-vocabulary instance proposals with raw scores.

Weights (``yoloe-26x-seg.pt``) and the MobileCLIP2-B text encoder (``mobileclip2_b.ts``) are
downloaded by Ultralytics into the weights directory, which is the server's working directory.
Text embeddings are cached per label, and the text encoder stays resident once loaded (by the
warm-up): a new vocabulary costs its new labels alone (inference.md, No start-up wait).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from oh_my_slam.client.protocol import SegmentRequest
from oh_my_slam.core import rle
from oh_my_slam.core.images import load_rgb
from oh_my_slam.core.paths import weights_dir

WEIGHTS = "yoloe-26x-seg.pt"
MAX_CACHED_LABELS = 4096


class YoloeSegmenter:
    key = "segment_yoloe"
    name = "YOLOE-26x-seg"

    def __init__(self) -> None:
        self.model: Any = None
        self.device = "cpu"
        self._embedded: dict[str, Any] = {}
        self._active: tuple[str, ...] | None = None
        self._scored: list[int] = []  # the labels to score every detection under, by position

    def load(self, device: str) -> None:
        wd = weights_dir()
        (wd / "ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(wd / "ultralytics"))
        os.environ.setdefault("YOLO_VERBOSE", "False")
        from ultralytics import YOLOE

        self.device = device
        self.model = YOLOE(str(wd / WEIGHTS))
        self.model.to(device)

        def scores(head: Any, given: Any, out: Any) -> None:
            (said, _), _ = out
            self.model.predictor._feats = (
                [said[:, [4 + i for i in self._scored], None]] if self._scored else None)

        # The library passes on only the score each detection is detected with, but also what its
        # predictor finds in ``_feats`` (a map of values, the candidates in a row): of every
        # detection the values of its candidate (``feats`` of the results). The network's last
        # layer says of every candidate its box (4 rows), its score under each label, and what its
        # mask is made of. A function, no method: the library runs a copy of the network, its hooks
        # copied with it.
        self.model.model.model[-1].register_forward_hook(scores)

    def warmup(self) -> None:
        self._set_vocabulary(("chair", "table"))
        img = np.zeros((320, 320, 3), np.uint8)
        self.model.predict(img, imgsz=320, conf=0.5, device=self.device, verbose=False)

    def _set_vocabulary(self, names: tuple[str, ...]) -> None:
        if self._active == names:
            return
        import torch

        if len(self._embedded) > MAX_CACHED_LABELS:
            self._embedded.clear()
        new = [n for n in dict.fromkeys(names) if n not in self._embedded]
        if new:
            # the YOLOE network's own call, which can keep the text encoder resident (the
            # wrapper's builds it again for every vocabulary)
            pe = self.model.model.get_text_pe(new, cache_clip_model=True)
            self._embedded.update({n: pe[:, i:i + 1] for i, n in enumerate(new)})
        self.model.set_classes(list(names), torch.cat([self._embedded[n] for n in names], 1))
        self._active = names

    def detect_array(self, rgb: np.ndarray, labels: list[str], conf: float, iou: float,
                     imgsz: int, per_label: bool = False, scored: list[str] | None = None
                     ) -> list[dict[str, Any]]:
        names = tuple(labels)
        self._set_vocabulary(names)
        self._scored = [names.index(n) for n in scored or ()]
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        results = self.model.predict(
            bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            retina_masks=True,
            verbose=False,
            max_det=300,
            agnostic_nms=not per_label,
        )
        r = results[0]
        out: list[dict[str, Any]] = []
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            return out
        masks = r.masks.data.detach().cpu().numpy() > 0.5
        boxes = r.boxes.xyxy.detach().cpu().numpy()
        scores = r.boxes.conf.detach().cpu().numpy()
        classes = r.boxes.cls.detach().cpu().numpy().astype(int)
        h, w = rgb.shape[:2]
        under = r.feats.detach().cpu().numpy().tolist() if scored else [()] * len(scores)
        for m, b, s, c, each in zip(masks, boxes, scores, classes, under, strict=True):
            if m.shape != (h, w):
                import cv2

                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if not m.any():
                continue
            out.append(
                {
                    "label": names[c],
                    "score": float(s),
                    "source": "yoloe",
                    "box_xyxy": [float(v) for v in b],
                    "mask_array": m,
                    "scores": dict(zip(scored or (), each, strict=True)),
                }
            )
        return out

    def run(self, req: SegmentRequest) -> dict[str, Any]:
        rgb = load_rgb(Path(req.image_path), max_side=req.max_side)
        h, w = rgb.shape[:2]
        dets = self.detect_array(rgb, req.labels, req.conf, req.iou, req.imgsz, req.per_label,
                                 req.scored)
        instances = []
        for d in dets:
            m = d.pop("mask_array")
            d["mask"] = rle.encode(m)
            instances.append(d)
        return {"width": w, "height": h, "instances": instances, "timings": {}}
