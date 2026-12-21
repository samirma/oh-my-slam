"""The visloc-rs SfM back end (``mapping.sfm_visloc``, ``OH_MY_SLAM_SFM_BACKEND=visloc``): the
setting, the database's export as the mapper's replay folder, the mapper run, its text model read
back on the database's camera, ids and keypoints, and ``Sfm.map_incremental``'s switch with its
fallbacks to COLMAP. The mapper is a fake executable (``FAKE_MAPPER``): no visloc-rs here."""

from __future__ import annotations

import stat
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from oh_my_slam.core.errors import UsageError
from oh_my_slam.mapping import api as mapping_api
from oh_my_slam.mapping import sfm_visloc
from oh_my_slam.mapping.sfm import EXTEND_SEED, Sfm, SfmError, SfmModel

# Writes the text model(s) visloc-rs writes for the manifest it is given, its own image ids
# 0, 1, ... in manifest order: FAKE_VISLOC_MODE all (one model of every frame), split (the frames
# but the last two, and a second model of the last two), few (two frames), none (no model),
# fail (exit 3). Its focal length is the manifest's times 1.01; the seed goes to mapper.log.
FAKE_MAPPER = r'''
import os, sys
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
mode = os.environ.get("FAKE_VISLOC_MODE", "all")
print("fake mapper", mode)
if mode == "fail":
    print("thread 'main' panicked")
    sys.exit(3)
out = Path(a["--out-colmap"])
out.mkdir(parents=True, exist_ok=True)
(out / "mapper.log").write_text("seed " + a["--random-seed"] + "\n")
lines = Path(a["--manifest"]).read_text().splitlines()
s = next(l.split() for l in lines if l.startswith("S "))
w, h, fx, fy, cx, cy = s[3], s[4], float(s[5]), float(s[6]), s[7], s[8]
names = [l.split()[2] for l in lines if l.startswith("F ")]
feats = Path(a["--features-dir"])
groups = {"all": [names], "split": [names[:-2], names[-2:]], "few": [names[:2]],
          "none": []}[mode]
for k, group in enumerate(groups):
    m = out / "model" / str(k)
    m.mkdir(parents=True)
    (m / "cameras.txt").write_text(f"1 PINHOLE {w} {h} {fx * 1.01} {fy * 1.01} {cx} {cy}\n")
    rows = []
    for i, n in enumerate(group):
        kp = [l.split() for l in (feats / (Path(n).stem + "_features.txt")).read_text().splitlines()]
        pts = " ".join(f"{x} {y} {j if j < 3 else -1}" for j, (x, y) in enumerate(kp))
        rows.append(f"{i} 1 0 0 0 {0.1 * i} 0 0 1 {n}\n{pts}\n")
    (m / "images.txt").write_text("".join(rows))
    tracks = [" ".join(f"{i} {j}" for i in range(len(group))) for j in range(3)]
    (m / "points3D.txt").write_text("".join(
        f"{j} {0.1 * j} 0.2 5 255 255 255 0 {t}\n" for j, t in enumerate(tracks)))
'''


@pytest.fixture
def mapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "bin" / sfm_visloc.MAPPER_NAME
    path.parent.mkdir()
    path.write_text(f"#!{sys.executable}\n{FAKE_MAPPER}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(sfm_visloc.BACKEND_ENV, "visloc")
    monkeypatch.setenv(sfm_visloc.MAPPER_ENV, str(path))
    return path


def _db(path: Path, names: list[str], prior: bool = True, model: str = "SIMPLE_PINHOLE",
        params: tuple[float, ...] = (100.0, 32.0, 24.0), n: int = 20) -> dict[str, int]:
    """A database of ``names`` sharing one 64 x 48 camera, ``n`` keypoints each."""
    import pycolmap

    db = pycolmap.Database.open(str(path))
    try:
        cam = pycolmap.Camera(model=model, width=64, height=48, params=list(params))
        cam.has_prior_focal_length = prior
        cid = db.write_camera(cam)
        ids = {nm: int(db.write_image(pycolmap.Image(name=nm, camera_id=cid))) for nm in names}
        for k, i in enumerate(ids.values()):
            kp = np.stack([np.linspace(5, 59, n), np.full(n, 10.0 + k)], 1).astype(np.float32)
            db.write_keypoints(i, kp)
        return ids
    finally:
        db.close()


def _pair(path: Path, i: int, j: int, inliers: int) -> None:
    import pycolmap

    db = pycolmap.Database.open(str(path))
    try:
        g = pycolmap.TwoViewGeometry()
        g.config = 2
        g.inlier_matches = np.stack([np.arange(inliers), np.arange(inliers)[::-1]],
                                    1).astype(np.uint32)
        db.write_two_view_geometry(i, j, g)
    finally:
        db.close()


def _read_pairs(path: Path) -> tuple[list[tuple[str, int]], list[tuple[int, int, Any]]]:
    data = path.read_bytes()
    assert data.startswith(sfm_visloc.PAIRS_MAGIC)
    o = len(sfm_visloc.PAIRS_MAGIC)

    def q() -> int:
        nonlocal o
        (v,) = struct.unpack_from("<Q", data, o)
        o += 8
        return int(v)

    images = []
    for _ in range(q()):
        ln = q()
        name = data[o:o + ln].decode()
        o += ln
        images.append((name, q()))
    pairs = []
    for _ in range(q()):
        i, j, m = q(), q(), q()
        pairs.append((i, j, np.frombuffer(data, "<u4", 2 * m, o).reshape(m, 2)))
        o += 8 * m
    assert o == len(data)
    return images, pairs


# --- the setting -----------------------------------------------------------------------------


def test_the_back_end_is_colmap_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(sfm_visloc.BACKEND_ENV, raising=False)
    assert sfm_visloc.backend() == "colmap"
    monkeypatch.setenv(sfm_visloc.BACKEND_ENV, " VisLoc ")
    assert sfm_visloc.backend() == "visloc"
    monkeypatch.setenv(sfm_visloc.BACKEND_ENV, "glomap")
    with pytest.raises(UsageError, match="expected one of"):
        sfm_visloc.backend()


def test_the_mapper_is_the_named_executable_else_the_one_on_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mapper: Path) -> None:
    assert sfm_visloc.mapper_bin() == str(mapper)
    plain = tmp_path / "plain"
    plain.write_text("")
    monkeypatch.setenv(sfm_visloc.MAPPER_ENV, str(plain))
    with pytest.raises(SfmError, match=r"not an executable file .*cargo build"):
        sfm_visloc.mapper_bin()
    monkeypatch.delenv(sfm_visloc.MAPPER_ENV)
    monkeypatch.setenv("PATH", str(mapper.parent))
    assert sfm_visloc.mapper_bin() == str(mapper)
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(SfmError, match=r"was not found .*OH_MY_SLAM_VISLOC_MAPPER"):
        sfm_visloc.mapper_bin()


def test_a_visloc_back_end_without_its_mapper_fails_at_the_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(sfm_visloc.BACKEND_ENV, raising=False)
    assert Sfm(tmp_path / "db.db", tmp_path, tmp_path / "w").visloc_bin is None
    monkeypatch.setenv(sfm_visloc.BACKEND_ENV, "visloc")
    monkeypatch.delenv(sfm_visloc.MAPPER_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(SfmError, match="visloc-rs mapper"):
        Sfm(tmp_path / "db.db", tmp_path, tmp_path / "w")


# --- export ----------------------------------------------------------------------------------


def test_the_export_is_the_databases_images_keypoints_and_verified_matches(
        tmp_path: Path) -> None:
    db = tmp_path / "db.db"
    ids = _db(db, ["c.jpg", "a.jpg", "b.jpg", "x.jpg"])
    _pair(db, ids["b.jpg"], ids["c.jpg"], 16)  # the database stores it as (c, b)
    _pair(db, ids["c.jpg"], ids["a.jpg"], 14)  # too few inliers
    _pair(db, ids["a.jpg"], ids["x.jpg"], 20)  # x is not exported
    port = sfm_visloc.export(db, tmp_path / "port", ["a.jpg", "b.jpg", "c.jpg"], hold_focal=True)
    assert isinstance(port, sfm_visloc.Port)
    assert port.ids == {"c.jpg": 1, "a.jpg": 2, "b.jpg": 3}
    manifest = (tmp_path / "port" / "manifest.txt").read_text().splitlines()
    assert manifest[1:] == ["S 0 1 64 48 100.0 100.0 32.0 24.0 1 0 0 0 0 0 0",
                            "F 1 c.jpg 0", "F 2 a.jpg 0", "F 3 b.jpg 0"]
    opts = (tmp_path / "port" / "mapper_options.txt").read_text()
    assert "abs_pose_max_error=4\n" in opts and "ba_refine_focal_length=0" in opts
    kp = np.loadtxt(tmp_path / "port" / "features" / "a_features.txt")
    np.testing.assert_allclose(kp, port.keypoints[2], atol=1e-5)
    images, pairs = _read_pairs(tmp_path / "port" / "pairs.bin")
    assert images == [("c.jpg", 20), ("a.jpg", 20), ("b.jpg", 20)]
    ((i, j, m),) = pairs
    assert (i, j, len(m)) == (0, 2, 16)
    # the database holds (b, c) as written: c's keypoint 15 - k matches b's keypoint k
    np.testing.assert_array_equal(m[0], [15, 0])
    sfm_visloc.export(db, tmp_path / "port", None, hold_focal=False)
    assert "ba_refine_focal_length=1" in (tmp_path / "port" / "mapper_options.txt").read_text()
    assert len(_read_pairs(tmp_path / "port" / "pairs.bin")[0]) == 4


def test_a_lens_keypoints_are_exported_where_its_pinhole_sees_them(tmp_path: Path) -> None:
    import pycolmap

    db = tmp_path / "db.db"
    _db(db, ["a.jpg"], model="SIMPLE_DIVISION", params=(100.0, 32.0, 24.0, -0.2))
    port = sfm_visloc.export(db, tmp_path / "port", None, hold_focal=False)
    assert isinstance(port, sfm_visloc.Port)
    raw = port.keypoints[1]
    d = (raw - [32.0, 24.0]) / 100.0
    pin = d / (1 - 0.2 * np.sum(d * d, axis=1, keepdims=True)) * 100.0 + [32.0, 24.0]
    np.testing.assert_allclose(np.loadtxt(tmp_path / "port/features/a_features.txt"), pin,
                               atol=1e-5)
    assert port.camera.model == pycolmap.CameraModelId.SIMPLE_DIVISION


def test_the_mapper_takes_one_camera_with_a_focal_prior(tmp_path: Path) -> None:
    import pycolmap

    db = tmp_path / "db.db"
    _db(db, ["a.jpg", "b.jpg"], prior=False)
    assert sfm_visloc.export(db, tmp_path / "p", None, False) == "no focal length prior"
    d = pycolmap.Database.open(str(db))
    try:
        cid = d.write_camera(pycolmap.Camera(model="SIMPLE_PINHOLE", width=64, height=48,
                                             params=[90.0, 32.0, 24.0]))
        d.write_image(pycolmap.Image(name="c.jpg", camera_id=cid))
    finally:
        d.close()
    assert sfm_visloc.export(db, tmp_path / "p", None, False) == "2 cameras"
    assert sfm_visloc.export(db, tmp_path / "p", [], False) == "0 cameras"


# --- run and read back -----------------------------------------------------------------------


def test_a_failing_mapper_reports_its_last_lines(tmp_path: Path, mapper: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_VISLOC_MODE", "fail")
    with pytest.raises(SfmError, match=r"failed \(3\): fake mapper fail \| thread 'main' pan"):
        sfm_visloc.run(str(mapper), tmp_path, tmp_path / "out", 0, tmp_path / "colmap.log")
    monkeypatch.setenv("FAKE_VISLOC_MODE", "none")
    _db(tmp_path / "db.db", ["a.jpg"])
    sfm_visloc.export(tmp_path / "db.db", tmp_path / "port", None, False)
    assert sfm_visloc.run(str(mapper), tmp_path / "port", tmp_path / "out", 0,
                          tmp_path / "colmap.log") == []


def test_the_model_comes_back_on_the_databases_camera_ids_and_keypoints(
        tmp_path: Path, mapper: Path) -> None:
    db = tmp_path / "db.db"
    ids = _db(db, ["b.jpg", "a.jpg", "c.jpg"])
    port = sfm_visloc.export(db, tmp_path / "port", None, False)
    assert isinstance(port, sfm_visloc.Port)
    (d,) = sfm_visloc.run(str(mapper), tmp_path / "port", tmp_path / "out", 0,
                          tmp_path / "colmap.log")
    rec = sfm_visloc.to_colmap(d, port)
    assert {im.name: im.image_id for im in rec.images.values()} == ids
    (cam,) = rec.cameras.values()
    assert cam.model.name == "SIMPLE_PINHOLE" and cam.has_prior_focal_length
    np.testing.assert_allclose(cam.params, [101.0, 32.0, 24.0])
    assert port.camera.params[0] == 100.0  # the database's camera is not changed
    im = rec.images[ids["a.jpg"]]
    np.testing.assert_allclose([p.xy for p in im.points2D], port.keypoints[ids["a.jpg"]],
                               atol=1e-4)
    np.testing.assert_allclose(im.cam_from_world().translation, [0.1, 0, 0])
    assert rec.num_points3D() == 3
    assert all(p.track.length() == 3 and p.error >= 0 for p in rec.points3D.values())
    assert sorted(el.image_id for el in rec.points3D[1].track.elements) == sorted(ids.values())


# --- Sfm.map_incremental ---------------------------------------------------------------------


def _colmap_maps(monkeypatch: pytest.MonkeyPatch, recs: dict[int, Any]) -> list[Any]:
    """COLMAP's incremental mapping replaced: it returns ``recs``; its options are recorded."""
    import pycolmap

    calls: list[Any] = []

    def fake(db: str, images: str, out: str, opts: Any, input_path: str = "") -> dict[int, Any]:
        calls.append((opts, input_path))
        return recs

    monkeypatch.setattr(pycolmap, "incremental_mapping", fake)
    return calls


def _sfm(tmp_path: Path, names: list[str], **kw: Any) -> tuple[Sfm, dict[str, int]]:
    ids = _db(tmp_path / "db.db", names, **kw)
    return Sfm(tmp_path / "db.db", tmp_path, tmp_path / "work"), ids


def test_a_new_map_on_the_visloc_back_end_is_visloc_rs_model(
        tmp_path: Path, mapper: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _colmap_maps(monkeypatch, {})
    names = [f"f{i}.jpg" for i in range(5)]
    s, ids = _sfm(tmp_path, names)
    model = s.map_incremental(tmp_path / "out", hold_focal=True)
    assert model is not None and not calls
    assert model.method == "sfm-incremental" and model.notes["sfm_backend"] == "visloc"
    assert model.registered == names and model.notes["reconstructions"] == [5]
    assert {im.image_id for im in model.rec.images.values()} == set(ids.values())
    out = tmp_path / "out" / "visloc"
    assert (out / "out" / "mapper.log").read_text() == f"seed {EXTEND_SEED}\n"
    assert "ba_refine_focal_length=0" in (out / "port" / "mapper_options.txt").read_text()
    assert "fake mapper all" in (tmp_path / "work" / "colmap.log").read_text()
    # an explicit seed is the mapper's; several models: the largest, the others kept
    monkeypatch.setenv("FAKE_VISLOC_MODE", "split")
    model = s.map_incremental(tmp_path / "out", seed=2)
    assert model is not None and (out / "out" / "mapper.log").read_text() == "seed 2\n"
    assert model.registered == names[:3] and model.notes["reconstructions"] == [3, 2]
    assert [sorted(im.name for im in r.images.values()) for r in model.others] == [names[3:]]


@pytest.mark.parametrize("mode, reason", [
    ("fail", "visloc-rs mapper failed"),
    ("few", "visloc-rs placed 2 of 5 images"),
    ("none", "visloc-rs placed 0 of 5 images"),
])
def test_colmap_maps_where_visloc_rs_fails_or_places_too_few(
        tmp_path: Path, mapper: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
        reason: str) -> None:
    monkeypatch.setenv("FAKE_VISLOC_MODE", "all")
    s, _ = _sfm(tmp_path, [f"f{i}.jpg" for i in range(5)])
    colmap = s.map_incremental(tmp_path / "base")
    assert colmap is not None
    monkeypatch.setenv("FAKE_VISLOC_MODE", mode)
    calls = _colmap_maps(monkeypatch, {0: colmap.rec})
    model = s.map_incremental(tmp_path / "out", seed=1)
    assert model is not None and len(calls) == 1 and calls[0][0].random_seed == 1
    assert model.notes["sfm_backend"] == "colmap"
    assert model.notes["sfm_backend_fallback"] == reason
    # on the colmap back end the same map carries no back-end note (today's notes, unchanged)
    monkeypatch.setenv(sfm_visloc.BACKEND_ENV, "colmap")
    model = Sfm(s.db, tmp_path, tmp_path / "work").map_incremental(tmp_path / "plain", seed=1)
    assert model is not None and len(calls) == 2
    assert "sfm_backend" not in model.notes and "sfm_backend_fallback" not in model.notes


def test_colmap_maps_a_camera_without_a_focal_prior_and_every_extension(
        tmp_path: Path, mapper: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s, _ = _sfm(tmp_path, ["a.jpg", "b.jpg", "c.jpg"], prior=False)
    calls = _colmap_maps(monkeypatch, {})
    assert s.map_incremental(tmp_path / "out") is None and len(calls) == 1
    assert not (tmp_path / "out" / "visloc" / "out").exists()
    # an extension of a stored model never goes to visloc-rs
    base = tmp_path / "base"
    base.mkdir()
    import pycolmap

    pycolmap.Reconstruction().write(str(base))
    assert s.map_incremental(tmp_path / "ext", input_path=base, fix_existing=True) is None
    assert calls[1][1] == str(base) and not (tmp_path / "ext").exists()


def test_the_update_records_the_mapper_that_posed_the_map() -> None:
    notes: dict[str, Any] = {"two_view": {}}
    mapping_api._backend_notes(notes, SfmModel(None, "sfm-global"))
    assert notes == {"two_view": {}}
    model = SfmModel(None, "sfm-incremental",
                     {"sfm_backend": "colmap", "sfm_backend_fallback": "no focal length prior"})
    mapping_api._backend_notes(notes, model)
    assert notes["sfm_backend"] == "colmap"
    assert notes["sfm_backend_fallback"] == "no focal length prior"
