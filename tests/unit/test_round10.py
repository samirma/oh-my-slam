"""Round 10: the supporting frames' timing (P19), ignored pixels and the label
vocabulary (P18, oms/2.3), and object extents over many views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import Drift
from tests.fakes.service import state
from tests.synth.room import base_pose
from tests.unit.test_anchored import frame, new_map
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import (
    CAM,
    client,  # noqa: F401
    frames_for,
)

# -- P19: a frame joins the drift support at its job's commit -----------------------------------


def _far(T: np.ndarray, dx: float) -> np.ndarray:
    W = T.copy()
    W[:3, 3] += [dx, 0.0, 0.0]
    return W


def test_a_confirmed_frame_supports_only_from_its_commit() -> None:
    """map.md §1 "Supporting frames" (P19): a drifting frame the job confirms is a supporting
    frame of the committed state, but the job's later predictions (a retry, a rerun, the close)
    still grow the sigma from the support as it was; the next job counts it."""
    d = Drift(np.eye(4), np.eye(4), fit_sigma=(0.01, 0.1), support=[[0.0, 0.0, 0.0]])
    P = _far(np.eye(4), 4.0)
    before = d.predict(P, 0.02, 1.0)
    d.confirm(P, P)
    assert P[:3, 3].tolist() in d.support and d.to_json()["support"] == d.support
    assert "fresh" not in d.to_json()
    assert d.predict(P, 0.02, 1.0)[1:] == before[1:]  # its own bound is not loosened
    d.fresh = []  # the next job (``begin_job``)
    assert d.predict(P, 0.02, 1.0)[1] < before[1]


def test_the_prior_first_job_never_reads_its_own_confirmations(tmp_path: Path) -> None:
    """P19 on the prior-first engine: after a held job's registration closed its drift
    (``_close_drift``), its confirmed frame is in the support but not in what the job's later
    passes predict with; ``begin_job`` of the next job lets it support."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0), p="drifting")])
    m.drift = Drift(m.keyframes[0].T, m.keyframes[0].T, fit_sigma=(0.01, 0.1),
                    support=[[50.0, 50.0, 50.0]])
    f = frame("d1", base_pose(10), p="drifting")
    pls = m.update([f], hold=True)
    assert pls[0].status == "registered"
    c = np.asarray(f.prior["T_map_cam"])[:3, 3].tolist()  # type: ignore[index]
    assert c in m.drift.support and c in m.drift.fresh
    in_job = m._predict(f)
    assert in_job is not None
    m.end_job(pls, False)
    m.begin_job()
    after = m._predict(f)
    assert after is not None and after[1] < in_job[1]
    assert an.MAX_EVIDENCE == 500


# -- P18: ignored pixels contribute nothing, on every engine ------------------------------------


def _png8(a: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


FEET_ROW = 190  # the rows below it show the robot's own feet, 0.32 m away


def _feet_frames(c: Client, poses: list[np.ndarray], tag: str, depth: bool = True
                 ) -> tuple[list[Any], dict[str, bytes]]:
    import hashlib

    from tests.synth.room import png_depth
    from tests.unit.test_service_prior_first import shot

    fr, files = frames_for(c, poses, tag=tag, depth=depth)
    for i, T in enumerate(poses):
        img, _, z = shot(T)
        z = z.copy()
        z[FEET_ROW:, 100:220] = 0.32
        if depth:
            files[f"{tag}{i}d"] = png_depth(z)
        c.backend.mono_depth[hashlib.sha256(img).hexdigest()] = z
    return fr, files


def _near_occupied(c: Client, name: str) -> int:
    import base64

    g = c.get(f"/api/maps/{name}/grid?cell_m=0.05", "Grid")
    st = np.frombuffer(base64.b64decode(g["layers"]["state"]["data"]), np.uint8) \
        .reshape(g["shape"])
    ox, oy = g["origin_m"]
    rows, cols = np.nonzero(st == 2)
    xy = np.c_[ox + (cols + 0.5) * 0.05, oy + (rows + 0.5) * 0.05]
    cams = np.array([np.asarray(f["T_map_cam"])[:2, 3]
                     for f in c.record(name)["frames"]])
    d = np.linalg.norm(xy[:, None, :] - cams[None], axis=2).min(1) if len(xy) else np.zeros(0)
    return int((d < 0.5).sum())


@pytest.mark.parametrize("depth", [True, False], ids=["sensor", "monocular"])
def test_a_camera_seeing_its_own_feet_in_its_mask_leaves_no_trace(
        client: Client, depth: bool) -> None:  # noqa: F811
    """map.md §2 "Ignored pixels" (P18), prior-first engine: the feet a camera sees in its
    ignore mask give no occupied cell near it (the reported phantom cells 0.30-0.34 m away), no
    cloud point, no keypoint (registration or locate) and no stored depth; without the mask the
    same feet are occupied (the control)."""
    mask = np.zeros((240, 320), np.uint8)
    mask[FEET_ROW:, :] = 255
    poses = [base_pose(30.0 * k) for k in range(3)]
    fr, files = _feet_frames(client, poses, "c", depth)
    assert client.update("control", fr, files, cameras={"cam": CAM})["state"] == "committed"
    assert _near_occupied(client, "control") > 0
    cam = {**CAM, "ignore_mask": "mask"}
    fr, files = _feet_frames(client, poses, "m", depth)
    asked = client.backend.infer_ignores
    asked.clear()
    job = client.update("m", fr, {**files, "mask": _png8(mask)}, cameras={"cam": cam})
    assert job["state"] == "committed"
    # nor floor evidence for the up direction each photo shows
    assert asked and all(i is not None and i[FEET_ROW:].all() for i in asked)
    assert _near_occupied(client, "m") == 0
    from oh_my_slam.mapping.anchored import AnchoredMap

    am = AnchoredMap.load(state(client.service.store).mapper)
    for k in am.keyframes:
        am._load_kf(k)
        assert k.feats is not None and (k.feats.kps[:, 1] < FEET_ROW).all()
        ign = am.ignore_of(k.id)
        d = am.depth_of(k.id)
        assert ign is not None and d is not None and not d[ign].any()
    # the cloud has no point at the feet (0.32 m ahead, below the camera)
    pts = client.get("/api/maps/m/points?min=-0.6,-0.6,0.05&max=0.6,0.6,0.45", "Points")
    ctrl = client.get("/api/maps/control/points?min=-0.6,-0.6,0.05&max=0.6,0.6,0.45", "Points")
    assert ctrl["xyz"]["shape"][0] > 0 and pts["xyz"]["shape"][0] == 0
    # the locate index's keypoints avoid them too
    feats = list((state(client.service.store).derived / "features").glob("*-m*.npz"))
    assert feats and all((np.load(p)["uv"][:, 1] < FEET_ROW).all() for p in feats)


def test_detections_mostly_on_ignored_pixels_are_dropped() -> None:
    """map.md §2 (P18): a detection with more than ``IGNORED_DETECTION_MAX_SHARE`` of its mask
    on the ignored pixels gives no object and no vote; a camera whose view of an object falls
    on its ignored pixels does not count as seeing it."""
    from oh_my_slam.core.constants import IGNORED_DETECTION_MAX_SHARE
    from oh_my_slam.core.images import on_grid
    from oh_my_slam.core.types import Intrinsics
    from oh_my_slam.mapping import anchored_objects as ao
    from oh_my_slam.segmentation.detect import Detection

    assert IGNORED_DETECTION_MAX_SHARE == 0.5
    ign = np.zeros((20, 30), bool)
    ign[10:] = True
    low = np.zeros((20, 30), bool)
    low[12:] = True
    half = np.zeros((20, 30), bool)
    half[5:15] = True
    dets = [Detection("rug", 0.9, "default", low, (0, 12, 30, 20)),
            Detection("chair", 0.8, "default", half, (0, 5, 30, 15)),
            Detection("box", 0.7, "default", np.zeros((4, 4), bool), (0, 0, 30, 6))]
    kept = ao.unignored(dets, ign)
    assert [d.label for d in kept] == ["chair", "box"]
    # a kept detection loses its ignored pixels: none reaches its colour, area or ownership
    assert not (kept[0].mask & ign).any() and kept[0].mask.sum() == half[:10].sum()
    assert kept[1].mask is dets[2].mask  # no mask on the grid: the box alone, as it was
    assert ao.unignored(dets, None) == dets
    assert on_grid(None, (2, 2)) is None and on_grid(np.zeros((4, 4), bool), (2, 2)) is None
    assert on_grid(ign, (40, 60)).shape == (40, 60)  # type: ignore[union-attr]
    K = Intrinsics(30.0, 30.0, 15.0, 10.0, 30, 20)
    T = np.eye(4)
    below = np.array([0.0, 0.2, 1.0])  # row 16: ignored
    above = np.array([0.0, -0.2, 1.0])  # row 4
    # the frustum is the image's, ignored pixels included: whether the view is one of the
    # object is the masked-view rule's (map.md §5), not where its centre falls
    assert ao.in_view(below, T, K) and ao.in_view(above, T, K)
    assert not ao.in_view(np.array([5.0, 0.0, 1.0]), T, K)  # in front, off the image


def test_mapanything_depth_on_ignored_pixels_counts_for_nothing() -> None:
    from oh_my_slam.core.types import Intrinsics
    from oh_my_slam.mapping import register_ma as rm

    ign = np.zeros((20, 30), bool)
    ign[10:] = True
    v = rm.MvView(np.eye(4), np.ones((10, 15), np.float32), np.eye(3))
    K = Intrinsics(30.0, 30.0, 15.0, 10.0, 30, 20)
    chunk = [rm.New(0, Path("a"), K, ignore=ign), rm.New(1, Path("b"), K)]
    out = rm._without_ignored([v, v, v], [None] + [f.ignore for f in chunk])
    assert out[0] is v and out[2] is v
    assert not out[1].depth[5:].any() and out[1].depth[:5].all()
    # an anchor's ignored pixels too: MapAnything saw every image unaltered (map.md §2)
    out = rm._without_ignored([v, v], [ign, np.zeros((20, 30), bool)])
    assert not out[0].depth[5:].any() and out[0].depth[:5].all() and out[1] is v


def test_a_thumbnail_takes_no_ignored_pixel(tmp_path: Path) -> None:
    """The anchors' thumbnail similarity (``register_ma._thumb``): the ignored pixels take no
    part, so a frame with the robot's body over half of it matches its view without it."""
    import cv2

    from oh_my_slam.mapping import register_ma as rm
    from tests.fakes.service import textured

    (tmp_path / "a.jpg").write_bytes(textured(4, 320, 240))
    img = cv2.imread(str(tmp_path / "a.jpg"))
    body = img.copy()
    body[120:] = 255  # the robot's body over the bottom half
    cv2.imwrite(str(tmp_path / "b.png"), body)
    ign = np.zeros((240, 320), bool)
    ign[120:] = True
    a, b = rm._thumb(tmp_path / "a.jpg", ign), rm._thumb(tmp_path / "b.png", ign)
    raw = rm._thumb(tmp_path / "b.png")
    assert a is not None and b is not None and raw is not None
    assert float((a * b).sum()) > 0.99 and float((a * raw).sum()) < 0.9
    assert not b[12:].any()  # the ignored cells hold the mean
    full = rm._thumb(tmp_path / "a.jpg", np.ones((240, 320), bool))
    assert full is not None and not full.any()
    assert rm._thumb(tmp_path / "none.jpg") is None


# -- P18: the label vocabulary (oms/2.3) --------------------------------------------------------


def test_labels_are_validated_as_the_field_labels(client: Client) -> None:  # noqa: F811
    fr, files = frames_for(client, [base_pose(0)], tag="a")
    for bad in ([""], ["   "], ["x" * 65], ["ok"] * 65, [3]):
        req = {"frames": fr, "cameras": {"cam": CAM}, "labels": bad}
        doc = client.post_update("m", req, files, status=400)
        assert doc["error"]["code"] == "invalid_request"
        assert doc["error"]["details"]["field"] == "labels", bad
    doc = client.post_update("m", {"frames": fr, "cameras": {"cam": CAM}, "nope": 1}, files,
                             status=400)
    assert doc["error"]["details"]["field"] != "labels"


def test_the_label_vocabulary_is_the_union_of_the_updates(client: Client) -> None:  # noqa: F811
    """map.md §5 (oms/2.3): each update's labels join the map's vocabulary (case-insensitive,
    trimmed, never the defaults); detection prompts with the defaults and it; the summary
    reports it, a dry run the merged one."""
    from oh_my_slam.segmentation.detect import default_vocabulary

    fr, files = frames_for(client, [base_pose(0)], tag="a")
    job = client.update("m", fr, files, cameras={"cam": CAM}, labels=[" Red Mug ", "chair"])
    assert job["state"] == "committed"
    assert client.backend.prompted and client.backend.prompted[-1] == ["Red Mug", "chair"]
    assert client.get("/api/maps/m", "MapSummary")["labels"] == ["Red Mug", "chair"]
    fr, files = frames_for(client, [base_pose(20)], tag="b")
    req = {"frames": fr, "labels": ["red mug", "Lamp Shade"]}
    from tests.unit.test_service_prior_first import dry

    d = dry(client, "m", fr, files, labels=["red mug", "Lamp Shade"])
    defaults = list(default_vocabulary())
    assert d["labels"][:len(defaults)] == defaults
    extra = d["labels"][len(defaults):]
    assert "Red Mug" in extra and "Lamp Shade" in extra and "red mug" not in extra
    assert "chair" in defaults and "chair" not in extra
    job = client.wait(client.post_update("m", req, files)["job_id"])
    assert job["state"] == "committed"
    s = client.get("/api/maps/m", "MapSummary")
    assert s["labels"] == ["Red Mug", "chair", "Lamp Shade"]


def test_labels_compare_unicode_case_folded() -> None:
    """map.md §5 (SI-28): labels are equal when their Unicode case-folded forms are, after
    trimming, ``_`` read as a space and whitespace runs collapsed; the first form is kept."""
    from oh_my_slam.segmentation.detect import normalize_label
    from oh_my_slam.service.update import map_labels

    assert normalize_label(" Straße_Sign ") == normalize_label("STRASSE   sign") == "strasse sign"
    assert map_labels({"labels": ["Straße sign"]}, ["strasse_SIGN", "red mug"]) \
        == ["Straße sign", "red mug"]


def test_prompts_merge_the_defaults_case_insensitively() -> None:
    from oh_my_slam.segmentation import detect as dt

    defaults = list(dt.default_prompts())
    first = dt.default_vocabulary()[0]
    got = dt.prompts([first.upper(), "  Red  Mug ", "red mug", "", "blue_box"])
    assert got[:len(defaults)] == defaults and got[len(defaults):] == ["Red  Mug", "blue_box"]
    assert dt.label_of("Red  Mug") == "red mug"
    assert dt.vocabulary(["Red Mug"])[-1] == "Red Mug" and dt.prompts() == defaults


# -- extent_seen over many views ----------------------------------------------------------------


def test_objects_seen_from_many_views_are_seen_in_full(tmp_path: Path) -> None:
    """map.md §5 ``extent_seen`` from the views that bound the box: objects on a table seen
    uncut from around and above, two rings of keyframes and one overhead, are ``full`` on every
    axis (the prior-first engine records each sighting's ray and cut borders)."""
    import math

    from oh_my_slam.mapping.anchored import Cloud
    from oh_my_slam.mapping.anchored_objects import ObjectMap
    from tests.synth.table import TableScene
    from tests.unit.test_anchored_objects import view

    sc = TableScene()
    eyes = [(0.6 + r * math.cos(2 * math.pi * k / 12), 0.4 + r * math.sin(2 * math.pi * k / 12), h)
            for k in range(12) for h, r in ((1.6, 1.0), (1.2, 1.3))] + [(0.6, 0.41, 2.2)]
    cloud = Cloud()
    om = ObjectMap(tmp_path)
    views = [view(f"k{i}", e, sc, cloud) for i, e in enumerate(eyes)]
    om.update(views, 1, 0.0)
    om.finish(cloud.points(), 1.5, np.array([v.centre for v in views]), 0.0)
    recs = om.records()["objects"]
    assert {o["label"] for o in recs} >= {"box", "basket", "apple"}
    for o in recs:
        assert o["extent_seen"] == {"x": "full", "y": "full", "z": "full"}, o["label"]
