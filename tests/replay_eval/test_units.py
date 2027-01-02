"""Readers of images, layout, geometry, floor plan, validation and the API client."""

from __future__ import annotations

import dataclasses
import importlib
import io
import json
import math
import socket
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import rpl_api
import rpl_floorplan as fp
import rpl_geometry as geo
import rpl_images as img
import rpl_layout
import rpl_validate
from PIL import Image

from . import synth
from .fake_server import Config, Fake


# ---- layout ---------------------------------------------------------------------------------
def test_layout_merge_and_errors(tmp_path: Path) -> None:
    assert rpl_layout.load_layout(None) == rpl_layout.LAYOUT
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"frame_time": {"utc_offset_h": 2}, "new": [1]}))
    lay = rpl_layout.load_layout(p)
    assert lay["frame_time"]["utc_offset_h"] == 2 and lay["new"] == [1]
    assert lay["frame_time"]["pattern"] == rpl_layout.LAYOUT["frame_time"]["pattern"]
    p.write_text("[1]")
    with pytest.raises(rpl_layout.LayoutError, match="JSON object"):
        rpl_layout.load_layout(p)
    with pytest.raises(rpl_layout.LayoutError, match=r"missing key 'b'.*keys present: a"):
        rpl_layout.need({"a": 1}, "b", "here")
    with pytest.raises(rpl_layout.LayoutError, match="expected a JSON object"):
        rpl_layout.need([1], "b", "here")


# ---- images ---------------------------------------------------------------------------------
def test_image_sizes_and_errors() -> None:
    assert img.image_size(synth.jpeg(64, 48)) == (64, 48)
    assert img.image_size(synth.png(5, 4)) == (5, 4)
    assert img.mime(synth.png(1, 1)) == "image/png"
    with pytest.raises(img.ImageError, match="not a JPEG"):
        img.mime(b"GIF89a")
    with pytest.raises(img.ImageError, match="corrupt"):
        img.image_size(b"\xff\xd8\x00\x00\x00\x00")
    fill = b"\xff\xd8\xff" + synth.jpeg(7, 3)[2:]  # a fill byte before the first marker
    assert img.image_size(fill) == (7, 3)
    no_sof = b"\xff\xd8\xff\xe0\x00\x04ab"  # data ends without a scan
    with pytest.raises(img.ImageError, match="start-of-frame"):
        img.image_size(no_sof)
    sig = img.PNG_SIGNATURE
    chunk = struct.pack(">I", 0) + b"tEXt" + b"\x00" * 4
    with pytest.raises(img.ImageError, match="IHDR"):
        img.image_size(sig + chunk)  # no IEND either
    ihdr_second = sig + chunk + synth.png(9, 2)[len(sig):]
    assert img.image_size(ihdr_second) == (9, 2)


def test_exif_focal() -> None:
    e = synth.focal_entries(400.0)
    assert img.exif_focal_px(synth.jpeg(8, 8, synth.tiff_exif(e))) == pytest.approx((400, 400))
    assert img.exif_focal_px(synth.png(2, 2, synth.tiff_exif(e, ">"))) == pytest.approx(
        (400, 400))
    # entries in IFD0, inch unit, other numeric types, skipped kinds, a zero denominator
    inch = [(0x920A, 10, (2, 1)), (0xA20E, 5, (254, 10)), (0xA210, 4, 2), (0x0001, 9, -3),
            (0x0002, 2, 4), (0x0003, 3, 0), (0x0004, 5, (1, 0))]
    fx, fy = img.exif_focal_px(synth.jpeg(8, 8, synth.tiff_exif(inch, exif_ifd=False)))
    assert fx == pytest.approx(2 * 25.4 / 25.4) and fy == fx
    no_unit = synth.focal_entries(10.0, unit=None)
    assert img.exif_focal_px(synth.jpeg(1, 1, synth.tiff_exif(no_unit)), "cm") == \
        pytest.approx((1.0, 1.0))
    assert img.exif_focal_px(synth.jpeg(1, 1)) is None
    assert img.exif_focal_px(synth.png(1, 1)) is None
    assert img.exif_focal_px(synth.jpeg(1, 1, b"XX\x00\x00\x00\x00\x00\x00")) is None
    assert img.exif_focal_px(synth.jpeg(1, 1, b"II")) is None
    assert img.exif_focal_px(synth.jpeg(1, 1, synth.tiff_exif([(0x920A, 5, (1, 1))]))) is None

    assert img.exif_focal35(synth.jpeg(1, 1, synth.tiff_exif([(0xA405, 3, 28)]))) == 28.0
    assert img.exif_focal35(synth.jpeg(1, 1, synth.tiff_exif([(0xA405, 3, 26)], ">"))) == 26.0
    assert img.exif_focal35(synth.jpeg(1, 1, synth.tiff_exif([(0xA405, 3, 0)]))) is None  # unknown
    assert img.exif_focal35(synth.jpeg(1, 1)) is None


@pytest.mark.parametrize(("channels", "colour"), [(1, 0), (3, 2)], ids=["grey", "colour"])
def test_a_png_is_read_without_pillow(channels: int, colour: int) -> None:
    """The evaluators need only numpy: every row filter of the format, against Pillow's reading."""
    rng = np.random.default_rng(0)
    h, w = 15, 11
    rows = b"".join(bytes([r % 5]) + rng.integers(0, 256, channels * w, np.uint8).tobytes()
                    for r in range(h))

    def png(form: tuple[int, ...], body: bytes) -> bytes:
        def chunk(kind: bytes, b: bytes) -> bytes:
            return struct.pack(">I", len(b)) + kind + b + struct.pack(">I", zlib.crc32(kind + b))

        z = zlib.compress(body)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, *form)) \
            + chunk(b"IDAT", z[:50]) + chunk(b"IDAT", z[50:]) + chunk(b"IEND", b"")

    good = png((8, colour, 0, 0, 0), rows)
    with Image.open(io.BytesIO(good)) as image:
        assert np.array_equal(img.png_pixels(good, channels).squeeze(), np.asarray(image))
    for bad in (b"GIF89a", synth.jpeg(1, 1), good[:60], png((8, 2 - colour, 0, 0, 0), rows),
                png((8, colour, 0, 0, 1), rows), png((8, colour, 0, 0, 0), rows[1:]),
                png((8, colour, 0, 0, 0), b"\x05" + rows[1:])):
        with pytest.raises(img.ImageError):
            img.png_pixels(bad, channels)


# ---- geometry -------------------------------------------------------------------------------
def test_geometry_basics() -> None:
    assert geo.mat4(list(range(16))).shape == (4, 4)
    with pytest.raises(ValueError, match="4x4"):
        geo.mat4([1, 2, 3])
    with pytest.raises(ValueError, match="4 numbers"):
        geo.quat_to_R([1, 0, 0])
    R = geo.rot_z(0.3)
    assert np.allclose(geo.quat_to_R([0, 0, math.sin(0.15), math.cos(0.15)], "xyzw"), R)
    assert np.allclose(geo.quat_to_R([math.cos(0.15), 0, 0, math.sin(0.15)]), R)
    assert geo.yaw_of_R(R) == pytest.approx(0.3)
    assert geo.wrap_deg(270) == -90 and geo.wrap_deg(-180.0) == -180.0
    assert geo.angle_deg(np.eye(3), R) == pytest.approx(math.degrees(0.3))
    T = geo.make_T(R, [1, 2, 3])
    assert np.allclose(geo.inv_T(T) @ T, np.eye(4))
    assert geo.optical_yaw_deg(synth.R_BODY_OPT) == pytest.approx(0.0)


def test_umeyama() -> None:
    rng = np.random.default_rng(3)
    src = rng.normal(size=(10, 3))
    true = geo.Sim3(1.3, geo.rot_z(0.7), np.array([1.0, -2.0, 0.5]))
    sim, rms = geo.umeyama(src, true.points(src))
    assert sim.s == pytest.approx(1.3) and rms < 1e-9
    assert np.allclose(sim.R, true.R) and sim.yaw_deg == pytest.approx(math.degrees(0.7))
    assert np.allclose(sim.pose(np.eye(4))[:3, :3], true.R)
    reflected = src * np.array([1, 1, -1])  # a reflection: the det correction
    sim, _ = geo.umeyama(src, reflected)
    assert np.linalg.det(sim.R) == pytest.approx(1.0)
    line = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])  # collinear: yaw-only fit
    sim, rms = geo.umeyama(line, true.points(line))
    assert sim.s == pytest.approx(1.3) and rms < 1e-9
    R = geo.rot_z(0.4)
    T = geo.rigid_fit(src, src @ R.T + 1.0)
    assert np.allclose(T[:3, :3], R) and np.allclose(T[:3, 3], 1.0)
    assert np.linalg.det(geo.rigid_fit(src, reflected)[:3, :3]) == pytest.approx(1.0)
    T = geo.rigid_fit(line, line + 2.0, R)  # collinear: translation only, rotation kept
    assert np.allclose(T[:3, :3], R) and np.allclose(T @ np.r_[line[1], 1], np.r_[line[1] + 2, 1])
    assert np.allclose(geo.rigid_fit(line[:2], line[:2])[:3, :3], np.eye(3))
    Rs = [geo.rot_z(a) for a in (0.01, -0.01, 0.0, 2.0)]  # one outlier
    M, spread = geo.mean_rotation(Rs)
    assert geo.angle_deg(M, np.eye(3)) < 0.1 and spread == pytest.approx(math.degrees(0.01), 0.2)
    assert np.linalg.det(geo.project_rotation(-np.eye(3))) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="two point pairs"):
        geo.umeyama(line[:1], line[:1])
    with pytest.raises(ValueError, match="coincide"):
        geo.umeyama(np.zeros((3, 3)), line)


def test_fit_poses() -> None:
    """Rotation fitted on rotations, then scale and shift on positions: works on two collinear
    frames even when the frame is tilted in 3-D."""
    c, s = math.cos(math.radians(8.0)), math.sin(math.radians(8.0))
    tilt_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    true = geo.Sim3(2.1, tilt_x @ geo.rot_z(0.5), np.array([1.2, -0.4, 0.7]))
    dst = [geo.make_T(geo.rot_z(0.3 * k), [0.2 * k, 0.0, 0.0]) for k in range(2)]
    inv_R = true.R.T
    src = [geo.make_T(inv_R @ T[:3, :3], inv_R @ (T[:3, 3] - true.t) / true.s) for T in dst]
    sim = geo.fit_poses(src, dst)
    assert sim.s == pytest.approx(true.s)
    assert np.allclose(sim.R, true.R) and np.allclose(sim.t, true.t)
    # non-exact rotations and positions: R averages all pose pairs, shift has zero mean residual
    noisy_dst = [geo.make_T(geo.rot_z(0.2 * k), [0.3 * k, 0.1 * (k % 2), 0.0]) for k in range(3)]
    rot_noise = [geo.rot_z(math.radians(d)) for d in (10.0, -2.0, -4.0)]
    offs = [(0.03, 0.0, 0.0), (-0.02, 0.01, 0.0), (-0.01, -0.01, 0.0)]
    noisy_src = [geo.make_T(inv_R @ r @ T[:3, :3], inv_R @ (T[:3, 3] - true.t) / true.s + np.array(o))
                 for T, r, o in zip(noisy_dst, rot_noise, offs, strict=True)]
    ls = geo.fit_poses(noisy_src, noisy_dst)
    M = sum(d[:3, :3] @ s[:3, :3].T for s, d in zip(noisy_src, noisy_dst, strict=True))
    U, _, Vt = np.linalg.svd(M)
    want_R = U @ np.diag([1.0, 1.0, -1.0 if np.linalg.det(U @ Vt) < 0 else 1.0]) @ Vt
    assert np.allclose(ls.R, want_R, atol=1e-12)
    assert geo.angle_deg(ls.R, noisy_dst[0][:3, :3] @ noisy_src[0][:3, :3].T) > 5.0
    res = np.array([ls.point(s[:3, 3]) - d[:3, 3]
                    for s, d in zip(noisy_src, noisy_dst, strict=True)])
    assert np.allclose(res.mean(axis=0), 0.0, atol=1e-12) and np.linalg.norm(res[0]) > 1e-2
    with pytest.raises(ValueError, match="two pose pairs"):
        geo.fit_poses(src[:1], dst[:1])
    with pytest.raises(ValueError, match="coincide"):
        geo.fit_poses([src[0], src[0]], dst)
    flipped = [geo.make_T(T[:3, :3], -T[:3, 3]) for T in src]
    with pytest.raises(ValueError, match="positive"):
        geo.fit_poses(flipped, dst)
    ortho = [geo.make_T(np.eye(3), [0.0, 0.0, 0.0]), geo.make_T(np.eye(3), [0.0, 0.2, 0.0])]
    with pytest.raises(ValueError, match="positive"):
        geo.fit_poses(ortho, [geo.make_T(np.eye(3), [0.0, 0.0, 0.0]),
                              geo.make_T(np.eye(3), [0.2, 0.0, 0.0])])


# ---- floor plan -----------------------------------------------------------------------------
def plan() -> fp.FloorPlan:
    return fp.load_house(synth.house(), floor_z=0.0)


def test_house_reader() -> None:
    p = plan()
    assert len(p.rooms) == 2 and len(p.doors) == 1
    door = p.doors[0]
    assert np.allclose(door.centre, [4.0, 1.45]) and door.width == pytest.approx(0.9)
    labels = {o.label: o for o in p.objects}
    assert labels["Mug"].parent == "DiningTable|1|1"
    assert labels["Apple"].parent == "Bowl|1|3"
    assert labels["Sofa"].support_z == 0.0 and labels["Mug"].support_z is None
    assert np.allclose(labels["Mug"].centre, [2.0, 2.5, 0.85])
    # both copies of the door wall are cut
    on_door_line = [(a, b) for a, b in p.walls if abs(a[0] - 4) < 1e-9 and abs(b[0] - 4) < 1e-9]
    assert len(on_door_line) == 4
    assert fp.ray_cast(p, np.array([2.0, 1.45]), 0.0) == pytest.approx(5.0)  # through the door
    assert fp.ray_cast(p, np.array([2.0, 0.5]), 0.0) == pytest.approx(2.0)
    assert fp.ray_cast(p, np.array([2.0, 0.5]), 0.0, max_m=1.0) is None


def test_find_house_in_an_episode(tmp_path: Path) -> None:
    patterns = rpl_layout.LAYOUT["files"]["house"]
    assert fp.scene_names("procthor:7") == ["procthor:7", "procthor_7", "7"]
    assert fp.scene_names("7") == ["7"]
    assert fp.find_house(tmp_path, patterns, "procthor:7") is None
    # files that are not a house are passed over: broken JSON, a list, rooms without polygons
    (tmp_path / "meta.json").write_text(json.dumps({"verdict": "pass"}))
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "list.json").write_text("[1]")
    (tmp_path / "rooms.json").write_text(json.dumps({"rooms": [{"id": 1}]}))
    (tmp_path / "empty.json").write_text(json.dumps({"rooms": []}))
    (tmp_path / "bin.json").write_bytes(b"\xff\xfe")
    assert not fp.is_house(tmp_path / "missing.json")
    assert fp.find_house(tmp_path, patterns, "procthor:7") is None
    (tmp_path / "house").mkdir()
    (tmp_path / "house" / "a.json").write_text(json.dumps(synth.house()))
    assert fp.find_house(tmp_path, patterns, "procthor:7") == tmp_path / "house" / "a.json"
    (tmp_path / "procthor_7.json").write_text(json.dumps(synth.house()))
    assert fp.find_house(tmp_path, patterns, "procthor:7") == tmp_path / "procthor_7.json"
    (tmp_path / "house.json").mkdir()  # a folder of that name is not the file
    assert fp.find_house(tmp_path, patterns, "procthor:7") == tmp_path / "procthor_7.json"
    assert fp.find_house(tmp_path, ["*.json"], "") == tmp_path / "procthor_7.json"


def test_house_variants_and_errors() -> None:
    walls = [{"id": "wall|1|0.00|0.00|2.00|0.00"},  # no polygon: ends from the id
             {"id": "w2", "polygon": [synth.thor(0, 0), synth.thor(0, 0, 2), synth.thor(0, 2)]}]
    gaps = [{"wall0": "wall|1|0.00|0.00|2.00|0.00",
             "holePolygon": [{"x": 0.0, "y": 0}, {"x": 0.5, "y": 2}]},  # at the wall start
            {"wall0": "wall|1|0.00|0.00|2.00|0.00",
             "holePolygon": [{"x": 1.5, "y": 0}, {"x": 2.0, "y": 2}]}]  # at its end
    p = fp.load_house({"rooms": [{"floorPolygon": [synth.thor(0, 0), synth.thor(2, 0),
                                                   synth.thor(2, 2)]}],
                       "walls": walls, "doors": gaps}, [])
    xs = sorted((round(a[0], 3), round(b[0], 3)) for a, b in p.walls if a[1] == b[1] == 0)
    assert xs == [(0.5, 1.5)]
    assert fp._cut((np.array([0.0, 0]), np.array([1.0, 0])),
                   [fp.Door("d", np.array([2.0, 0]), np.array([3.0, 0]))]) != []
    with pytest.raises(rpl_layout.LayoutError, match="polygon"):
        fp.load_house({"walls": [{"id": "x"}]}, [])
    flat = {"id": "wall|1|0|0|1|0", "polygon": [synth.thor(0, 0), synth.thor(0, 0, 2)]}
    assert np.allclose(fp._wall_ends(flat, "w")[1], [1, 0])  # a degenerate polygon: the id
    with pytest.raises(rpl_layout.LayoutError, match="not a wall id"):
        fp.load_house({"walls": walls, "doors": [{"wall0": "nope", "holePolygon": []}]}, [])
    r = fp.rasterise(fp.FloorPlan(rooms=[np.array([[0, 0], [1, 0], [1, 1.0]])]))
    assert fp.WALL not in r.classes


def test_raster_classes() -> None:
    r = fp.rasterise(plan())
    pts = np.array([[2.0, 1.5], [0.0, 1.5], [4.0, 1.45], [0.12, 1.5], [-3, -3], [4.0, 0.5]])
    assert list(r.classify(pts)) == [fp.FLOOR, fp.WALL, fp.DOOR, fp.BORDER, fp.OUTSIDE, fp.WALL]
    d = fp.poly_distance(np.array([[0.5, 0.5], [5.0, 0.5]]), np.array([[0, 0], [1, 0], [1, 1],
                                                                        [0, 1.0]]))
    assert d[0] == 0 and d[1] == pytest.approx(4.0)


def test_what_an_object_lies_in() -> None:
    """map.md section 5 for the truth's objects: on what it rests, within the box seen from above and
    lower than its top by more than the margin; whatever the objects are."""
    def box(name: str, x: float, z: float, size: tuple[float, float, float], parent: str | None = None,
            R: np.ndarray | None = None) -> fp.TruthObject:
        return fp.TruthObject(name, name, np.array([x, 0.0, z]), parent, size=np.array(size),
                              origin="base", R=R)

    crate = box("crate", 0.0, 0.0, (0.6, 0.2, 0.3))
    tray = box("tray", 0.0, 0.01, (0.2, 0.1, 0.05), "crate")
    egg = box("egg", 0.05, 0.02, (0.04, 0.04, 0.05), "tray")
    assert fp.lies_in(crate, [crate]) == ""
    assert fp.lies_in(tray, [crate, tray]) == "crate"
    assert fp.lies_in(egg, [crate, tray, egg]) == "tray"  # the innermost
    for z, want in ((0.0449, "tray"), (0.0451, "crate")):  # 0.015 m below the tray's top
        assert fp.lies_in(dataclasses.replace(egg, centre=np.array([0.05, 0.0, z])),
                          [crate, tray, egg]) == want
    beside = dataclasses.replace(tray, centre=np.array([0.31, 0.0, 0.01]))
    assert fp.lies_in(beside, [crate, tray]) == ""
    assert fp.lies_in(dataclasses.replace(tray, centre=np.array([0.25, 0.09, 0.01])), [crate]) == "crate"
    turned = dataclasses.replace(crate, R=synth.rot_z(math.pi / 2))  # its long side along y now
    assert fp.lies_in(dataclasses.replace(tray, centre=np.array([0.25, 0.0, 0.01])), [turned]) == ""
    # a centre stands for its underside with its size alone
    assert fp.lies_in(dataclasses.replace(tray, origin="centre"), [crate]) == "crate"
    assert fp.lies_in(dataclasses.replace(tray, origin="centre", size=None), [crate]) is None
    assert fp.lies_in(tray, [dataclasses.replace(crate, size=None)]) is None


def test_what_an_object_rests_on_when_the_truth_does_not_say() -> None:
    def box(name: str, x: float, z: float, h: float | None, w: float = 0.2) -> fp.TruthObject:
        return fp.TruthObject(name, name, np.array([x, 0.0, z]), origin="base",
                              size=None if h is None else np.array([w, w, h]))

    crate, tray, egg = box("crate", 0, 0.0, 0.3, 0.6), box("tray", 0, 0.01, 0.1), box("egg", 0.05, 0.02, None)
    table_leg, lid = box("leg", 0.0, 0.0, 0.1), box("lid", 0.0, 0.3, 0.02)
    centred = fp.TruthObject("ball", "ball", np.array([0.0, 0.0, 0.05]))  # its underside is not known
    fp.resting(objs := [crate, tray, egg, table_leg, lid, centred])
    # one level with the crate's underside stands beside it on what holds both; one on its top is on it,
    # which the box does not tell
    assert [o.parent for o in objs] == [None, "crate", "tray", None, None, None]


def test_recorded_requests_lose_their_heights() -> None:
    body = {"cameras": {"c": {"fx": 1, "height_above_floor_m": 0.5}},
            "frames": [{"name": "a", "height_above_floor_m": 0.4, "height_sigma_m": 0.01}],
            "accept_if": {"max_residual_m": 0.1, "scale_from_heights": True}}
    assert rpl_api.without_heights(body) == {
        "cameras": {"c": {"fx": 1}}, "frames": [{"name": "a"}], "accept_if": {"max_residual_m": 0.1}}


# ---- validation -----------------------------------------------------------------------------
def test_validator_full_and_minimal() -> None:
    v = rpl_validate.Validator()
    assert v.full
    assert v.errors("Health", {}) != []
    assert v.errors("Nope", {}) == ["unknown schema definition 'Nope'"]
    m = rpl_validate.Validator(use_jsonschema=False)
    assert not m.full
    assert m.errors("Locate", {"schema": "oms/5.0", "map": "m",
                               "updated_at": "2026-01-01T00:00:00.000Z", "frames": [],
                               "scale_sigma_rel": 0}) == []
    errs = m.errors("Locate", {"schema": "x/1"})
    assert any("scale_sigma_rel" in e for e in errs) and any("does not match" in e for e in errs)
    assert m.errors("Health", [1]) == ["<root>: expected an object for Health"]
    m.defs["Mixed"] = {"required": ["a"], "allOf": [{"type": "object"}]}
    assert m.errors("Mixed", {"a": 1}) == []


def test_validate_without_jsonschema(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    mod = importlib.reload(rpl_validate)
    try:
        assert mod.jsonschema is None and not mod.Validator().full
    finally:
        monkeypatch.undo()
        importlib.reload(rpl_validate)


# ---- API client -----------------------------------------------------------------------------
def test_api_errors_and_retries() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    api = rpl_api.Api(f"http://127.0.0.1:{port}", rpl_validate.Validator(), retries=1,
                      retry_wait_s=0.0)
    with pytest.raises(rpl_api.ApiError) as e:
        api.call("GET", "/api/health", "GET health", "Health")
    assert e.value.status == 0 and e.value.code == "connection"
    with Fake(Config()) as fake:
        api = rpl_api.Api(fake.url, rpl_validate.Validator())
        with pytest.raises(rpl_api.ApiError) as e:
            api.call("GET", "/api/maps/none", "GET map", "MapSummary")
        assert e.value.code == "map_not_found" and not e.value.retryable
        assert api.log.calls[-1].schema == "ErrorBody" and api.log.calls[-1].schema_errors == []
        clone = api.clone()
        assert clone.log is api.log and clone.session is not api.session


def test_standalone_imports() -> None:
    """The tool imports only the standard library, numpy, requests, optional jsonschema and its
    own modules: it runs from a bare checkout, never importing the service."""
    import ast

    allowed = set(sys.stdlib_module_names) | {"numpy", "requests", "jsonschema"}
    folder = Path(rpl_api.__file__).parent
    own = {p.stem for p in folder.glob("*.py")}
    for path in folder.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                top = n.split(".")[0]
                assert top in allowed or top in own, f"{path.name} imports {n}"


def test_label_rule() -> None:
    import rpl_labels as lb

    rule = lb.LabelRule()
    assert [lb.normalise(n) for n in ("Apple_1", "Mug|1|2", "DiningTable", "dining table",
                                      "cherries", "dishes", "boxes", "tomatoes", "cups", "glass",
                                      "bus", "sofa-2")] == [
        "apple", "mug", "diningtable", "diningtable", "cherry", "dish", "box", "tomato", "cup",
        "glass", "bus", "sofa"]
    assert rule.canon("Mug") == "cup" and rule.canon("couch") == "sofa"
    assert rule.same("Mug", "cup") and rule.same("TV", "television")
    assert rule.same("CoffeeTable", "table") and not rule.same("ab", "cab")
    assert not rule.same("apple", "orange") and not rule.same("", "apple")
    strict = lb.LabelRule.from_layout({"synonyms": [["cup", "mug"]], "suffix_match": False})
    assert not strict.same("CoffeeTable", "table") and strict.same("mug", "Cup")
    d = rule.describe()
    assert d["examples"]["DiningTable|1|1"] == "diningtable" and d["steps"]
    assert rpl_layout.LAYOUT["labels"]["synonyms"] == lb.DEFAULT_SYNONYMS
