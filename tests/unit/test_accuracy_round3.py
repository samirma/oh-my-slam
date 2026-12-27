"""The third accuracy round: free space where the robot stood (map.md §6 "Where the robot
stood is free"), one thing seen from one place at two distances (map.md §5) and a measured depth scale's
content only where its points vouch for it (map.md §1 "Keyframe depth scale")."""

from __future__ import annotations

import copy
import functools
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import anchored_objects as ao
from oh_my_slam.mapping import navgrid as ng
from oh_my_slam.mapping import standpoint as sp
from oh_my_slam.mapping.anchored import AnchoredMap, Keyframe
from oh_my_slam.mapping.anchored_objects import MapObject, ObjectMap, Sighting, Turn
from oh_my_slam.service.store import State, clone_tree
from tests.fakes.service import state
from tests.synth import stereo as syn
from tests.synth.room import base_pose
from tests.unit import test_keyframe_scale as ks
from tests.unit.test_accuracy_round1 import FORWARD, KG, _cell, _wall_view
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import CAM, client, frames_for  # noqa: F401

walk = ks.walk  # the fixture


# -- where cameras stood ---------------------------------------------------------------------------


def test_one_view_s_surface_does_not_take_the_place_a_camera_stood() -> None:
    stand = ng.Stand(FORWARD, np.asarray(KG), 64, 48)
    where = ng.stood_places([stand], math.inf)
    assert where.shape == (1, 3) and where[0, 2] == ng.VOXEL_M  # no floor: its own cell
    assert ng.stood_places([], 0.0).shape == (0, 3)
    low = ng.stood_places([stand], float(FORWARD[2, 3]) - 0.6)
    assert low[0, 2] == pytest.approx(ng.blind_radius(stand, float(FORWARD[2, 3]) - 0.6))
    for stood, kept in ((None, False), (np.array([[1.02, 0.0, 0.3]]), True),
                        (np.array([[5.0, 0.0, 0.3]]), False)):
        v = ng.Volume()
        for i in range(4 * ng.MAX_WEIGHT + 1):
            assert v.integrate(f"a{i}", _wall_view(3.0), KG, FORWARD, stood=stood)
        c = _cell(v, 1.02)
        was = v.free[c]
        assert v.integrate("b", _wall_view(1.0), KG, FORWARD, stood=stood)
        assert v.hit[c] > 0 and v.free[c] == (was if kept else 0)


# -- one thing at two distances --------------------------------------------------------------------

K = Intrinsics(400.0, 400.0, 320.0, 240.0, 640, 480)


def _turned(deg: float) -> np.ndarray:
    """A camera at the origin looking along x, turned left by ``deg``."""
    a = math.radians(deg)
    f = np.array([math.cos(a), math.sin(a), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([[math.sin(a), -math.cos(a), 0.0], [0.0, 0.0, -1.0], f], 1)
    return T


POSES = {"a": _turned(0.0), "b": _turned(8.0), "c": _turned(-6.0), "d": _turned(3.0),
         "far": _turned(70.0)}


def _turn(p: str, q: str, parallax: float = 1.0) -> Turn | None:
    if "far" in (p, q):
        return None
    A, B = POSES[p], POSES[q]
    return Turn(A[:3, :3].T @ B[:3, :3], K, K, A, B, parallax, K, K)


def _seen(oid: int, label: str, at: dict[str, float], az: float = 0.0, half: float = 2.0,
          rgb: float = 90.0, rel: float = 0.05) -> MapObject:
    """A thing ``half`` degrees about the direction ``az`` as keyframes see it at their own
    distances (``at``)."""
    d = np.radians(np.linspace(-half, half, 15))
    u, w = np.meshgrid(d + math.radians(az), d)
    ray = np.stack([np.cos(u) * np.cos(w), np.sin(u) * np.cos(w), np.sin(w)], -1).reshape(-1, 3)
    c = [math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0]
    s = [Sighting(k, [r * x for x in c], r, 225, [False] * 4, c, [0.0] * 3, 0.01, [rgb] * 3,
                  label, 0.8, rel) for k, r in at.items()]
    o = MapObject(oid, {label: 0.8 * len(s)}, s,
                  np.concatenate([ray * r for r in at.values()]).astype(np.float32),
                  np.repeat(np.arange(len(s), dtype=np.int32), len(ray)))
    o.box = ao.fitted_box(o.points, label, None)
    return o


def test_one_thing_two_depths_put_apart_is_one_object(tmp_path: Path) -> None:
    near, far = _seen(3, "vase", {"a": 3.0}), _seen(5, "bottle", {"b": 5.5, "c": 5.0})
    assert ao.one_thing(near, far) == 0.0  # metres apart
    assert ao.one_sight(near, far, _turn) == pytest.approx(1.0)
    # its neighbour on the same shelf, 5 degrees beside it, is another thing at any distance
    beside = _seen(6, "vase", {"b": 5.5}, az=5.0)
    assert ao.one_sight(near, beside, _turn) == 0.0
    assert ao.one_sight(near, _seen(6, "vase", {"b": 5.5}, az=20.0), _turn) == 0.0
    assert ao.one_sight(near, _seen(5, "vase", {"a": 5.5}), _turn) == 0.0  # seen beside it
    assert ao.one_sight(near, _seen(5, "door", {"b": 5.5}), _turn) == 0.0
    assert ao.one_sight(near, _seen(5, "vase", {"b": 5.5}, rgb=200.0), _turn) == 0.0
    assert ao.one_sight(near, _seen(5, "vase", {"b": 5.5}, rel=0.01), _turn) == 0.0  # sensor
    assert ao.one_sight(near, _seen(5, "vase", {"far": 5.5}), _turn) == 0.0  # no turn measured
    # half on it: one thing under labels that go together, not under others
    assert ao.one_sight(near, _seen(5, "vase", {"b": 5.5}, az=2.0), _turn) >= ao.MERGE_SHARE
    assert ao.one_sight(near, _seen(5, "chair", {"b": 5.5}, az=2.0), _turn) == 0.0
    assert ao.one_sight(near, _seen(5, "chair", {"b": 5.5}), _turn) == pytest.approx(1.0)

    om = ObjectMap(tmp_path)
    other = [_seen(i, "lamp", {"c": 2.0}, az=60.0 + 20.0 * i) for i in (8, 9)]
    om.objects = [near, beside, far, *other]
    v = {k: ao.View(k, T, 0.01, K, np.zeros((2, 2), np.float32), np.zeros((2, 2, 3), np.uint8),
                    []) for k, T in POSES.items()}
    ev = {3: [("seen", 1.0, v["a"])], 5: [("seen", 1.0, v["b"]), ("seen", 1.0, v["c"])],
          6: [("seen", 1.0, v["b"])], 8: [("seen", 1.0, v["c"])], 9: [("seen", 1.0, v["c"])]}
    before = ao.sigma_centre(near)
    om._merge({3, 5, 6, 8, 9}, ev, list(v.values()), None, _turn)
    assert [o.id for o in om.objects] == [3, 6, 8, 9]
    # its distance is no better known than its sightings agree
    assert ao.sigma_centre(near) > 0.7 > before


def test_masks_of_a_turn_that_cannot_tell() -> None:
    P = _seen(3, "vase", {"a": 3.0}).points.astype(np.float64)
    t = _turn("a", "b")
    assert t is not None and ao.same_mask(P, 2.0 * P, t) == pytest.approx(1.0)
    assert ao.same_mask(P[:5], P, t) is None
    shifted = _turn("a", "b", parallax=20.0)
    assert shifted is not None and ao.same_mask(P, P, shifted) is None
    edge = _turn("a", "b")
    assert edge is not None
    away = _seen(3, "vase", {"a": 3.0}, az=-35.0).points  # in a's image, out of b's
    assert ao.same_mask(away, away, edge) is None
    # its keyframe's pose has moved since: the points are not where it saw them
    assert ao.same_mask(P, P, replace(edge, T_a=_turned(180.0))) is None


def test_masks_are_compared_on_the_grid_their_points_were_lifted_from() -> None:
    """The multi-view model's depth comes with a focal length of its own: the points of one
    mask then lie off the camera's rays, outside its image for one near the border."""
    t = _turn("a", "b")
    assert t is not None
    P = _seen(3, "vase", {"a": 3.0}, az=30.0).points.astype(np.float64)  # in both images
    assert ao.same_mask(P, 2.0 * P, t) == pytest.approx(1.0)
    G = Intrinsics(100.0, 100.0, 80.0, 60.0, 160, 120)  # its focal length: that of K
    half = replace(G, fx=50.0, fy=50.0)

    def lifted(k: str) -> np.ndarray:  # its pixels in k's image, through ``half``
        T = POSES[k]
        uv, _ = ao.project((P - T[:3, 3]) @ T[:3, :3], G.K())
        return np.c_[half.rays(uv), np.ones(len(uv))] * 3.0 @ T[:3, :3].T + T[:3, 3]

    A, B = lifted("a"), lifted("b")
    assert ao.same_mask(A, B, t) is None  # through the camera's focal length: out of view
    assert ao.same_mask(A, B, replace(t, G_a=half, G_b=half)) == pytest.approx(1.0)


def test_a_view_does_not_judge_where_its_depth_is_withheld() -> None:
    o = _seen(3, "vase", {"a": 3.0, "c": 3.0})
    v = ao.View("b", POSES["b"], 0.01, K, np.full((480, 640), 6.0, np.float32),
                np.zeros((480, 640, 3), np.uint8), [])
    verdict = ao.judge(o, v)
    assert verdict is not None and verdict[0] == "gone"  # seen through
    v.withheld = np.zeros((480, 640), bool)
    assert ao.judge(o, v) == verdict
    v.withheld[:, 320:] = True  # b looks left of it
    assert ao.judge(o, v) is None


def test_the_images_measure_the_turn(tmp_path: Path, walk: list[syn.Shot]) -> None:
    room = syn.ainex_room()
    m = AnchoredMap(tmp_path / "m")
    for i, yaw in enumerate((0.0, 12.0, 90.0)):
        m.update([ks.frame(f"t{i}", syn.render(room, syn.head(0.0, yaw_deg=yaw), i))],
                 lambda _: None)
    a, b, c = m.keyframes
    turned = functools.partial(sp.turned, m, sp.Pairs())
    t = turned(a.id, b.id)
    assert t is not None and an.rot_deg(t.R_ab) == pytest.approx(12.0, abs=1.0)
    assert turned(a.id, c.id) is None  # no view in common
    # a rotation far from the committed poses' (repeated texture) is none
    T = b.T.copy()
    b.T = T @ an.pose(an.exp_so3(np.array([0.0, math.radians(15.0), 0.0])), np.zeros(3))
    assert functools.partial(sp.turned, m, sp.Pairs())(a.id, b.id) is None
    b.T, b.feats = T, None
    assert functools.partial(sp.turned, m, sp.Pairs())(a.id, b.id) is None  # no features


# -- what a measured scale covers ------------------------------------------------------------------


def test_the_cells_far_from_every_point() -> None:
    g = Intrinsics(135.0, 135.0, 160.0, 120.0, 320, 240)
    y, x = np.mgrid[0:240:4, 0:320:4]
    everywhere = np.stack([x.ravel(), y.ravel()], 1) + 0.5
    every = np.ones(len(everywhere), bool)
    assert an.uncovered_cells(everywhere, every, g) is None
    left = everywhere[:, 0] < 160
    cells = an.uncovered_cells(everywhere[left], every[left], g)
    assert cells is not None
    out = an.cells_mask(cells, (240, 320))
    assert not out[:, :168].any() and out[:, 184:].all()
    # points whose own depth contradicts the scale cover nothing, beside ones that agree neither
    cells = an.uncovered_cells(everywhere, left, g)
    assert cells is not None
    out = an.cells_mask(cells, (240, 320))
    assert not out[:, :160].any() and out[:, 160:].all()


def test_a_scale_unlike_k_gives_content_only_around_its_points(
        tmp_path: Path, walk: list[syn.Shot], monkeypatch: pytest.MonkeyPatch) -> None:
    def job(name: str) -> tuple[AnchoredMap, Keyframe]:
        m = AnchoredMap(tmp_path / name)
        for i, s in enumerate(walk[:2]):
            f = ks.frame(f"f{i}", s, trust="metric", sigma=0.01)
            f.height_m = f.height_sigma_m = None
            m.update([f], lambda _: None)
        return m, m.confirmed()[1]

    _, near_k = job("like")
    assert near_k.content_factor is not None and near_k.content_out is None
    monkeypatch.setattr(an, "MONO_FLOOR_BOUND_REL", 0.21)  # its sigma still lies below it
    m, b = job("unlike")
    assert b.content_factor is not None and b.stereo_scale is not None
    assert abs(math.log(b.stereo_scale / m.scale.k)) > 0.21
    assert b.content_out is not None and b.grid is not None and b.K_grid is not None
    content = m.content_grid(b)
    assert content is not None
    out = an.cells_mask(b.content_out, (content.shape[0], content.shape[1]))
    assert 0.0 < out.mean() < 1.0 and not content[out].any()
    assert np.allclose(content[~out], b.grid[~out] * b.content_factor)
    # registration keeps the whole depth, at k; the stored keyframe keeps what it withholds
    ref = m._grid(b)
    assert ref is not None and (ref.depth[out] > 0).any()
    m.save()
    back = AnchoredMap.load(m.root)
    k = back.keyframe(b.id)
    assert k is not None and k.content_out == b.content_out
    kept = back.content_depth(b.id)
    assert kept is not None and not kept[out].any()
    shape = (content.shape[0], content.shape[1])
    where = k.withheld(shape)
    assert where is not None and (where == out).all()
    k.floor_factor = 1.1  # the floor's own correction holds for the whole image
    assert k.withheld(shape) is None and (k.content_of(b.grid)[out] > 0).any()


def test_a_point_without_a_depth_vouches_for_nothing(walk: list[syn.Shot]) -> None:
    from oh_my_slam.mapping import motion

    uv = np.array([[100.0, 100.0], [500.0, 400.0]])
    vouch = np.abs(np.array([0.5, np.nan]) - 0.5) < np.abs(np.array([0.5, np.nan]))
    out = an.uncovered_cells(uv, vouch, K)
    assert out is not None
    mask = an.cells_mask(out, (480, 640))
    assert not mask[100, 100] and mask[400, 500]
    assert np.isnan(motion.PairScale(0, "none", None, None, 0).ln).all()


def test_votes_take_no_absence_from_a_withheld_place() -> None:
    o = _seen(3, "vase", {"a": 3.0})
    o.box = ao.Box(o.points.mean(0).astype(float), np.full(3, 0.1), 0.0)
    cams: list[Any] = [("a", POSES["a"], K, None), ("b", POSES["b"], K, None)]
    assert ao.detection_votes(o, cams) == [{"label": "vase", "share": 0.5}]
    everywhere = [("b", POSES["b"], K, np.ones((480, 640), bool))]
    assert ao.detection_votes(o, cams, everywhere) == [{"label": "vase", "share": 1.0}]
    mine = [("a", POSES["a"], K, np.ones((480, 640), bool))]  # what it did detect counts
    assert ao.detection_votes(o, cams, mine) == [{"label": "vase", "share": 0.5}]


# -- whose stand keeps its free space --------------------------------------------------------------


def test_only_cameras_that_give_evidence_keep_their_place(
        client: Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """map.md §3: a frame left out of the grid, or without a usable depth, keeps no disc, though
    its stand still makes free-by-rule cells (§6)."""
    fr, files = frames_for(client, [base_pose(0), base_pose(30), base_pose(60)], tag="a")
    client.update("m", fr, files, cameras={"cam": CAM})
    svc = client.service.derived
    assert svc is not None
    now = state(client.service.store)
    v = copy.deepcopy(now.record)

    def derive(to: str) -> None:
        svc._derive(State("m", tmp_path / to, v), None)

    for to in ("d0", "d1", "d2"):
        clone_tree(now.mapper, tmp_path / to / "mapper")
    seen: list[int] = []
    real = ng.stood_places
    monkeypatch.setattr(ng, "stood_places",
                        lambda st, z: (seen.append(len(st)), real(st, z))[1])
    derive("d0")
    v["frames"][1]["height_inconsistent"] = True
    derive("d1")
    im = svc.read_map(now.mapper)
    none = v["frames"][2]["internal"]
    monkeypatch.setattr(svc, "read_map", lambda p: replace(im, depth=lambda n: (
        np.zeros((240, 320), np.float32) if n == none else im.depth(n))))
    derive("d2")
    assert seen == [3, 2, 1]
    assert len(svc._stands(v, now.cameras)) == 3
