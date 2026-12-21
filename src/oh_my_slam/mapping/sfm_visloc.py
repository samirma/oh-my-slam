"""New-map incremental mapping through the visloc-rs mapper (``OH_MY_SLAM_SFM_BACKEND=visloc``).

visloc-rs (v0.6.0) ports COLMAP's incremental mapper, without a database reader, a global mapper
or an extension of an existing model. So everything else stays on COLMAP: features, matching and
verification fill the COLMAP database as before; this module exports its keypoints and verified
matches as the mapper's replay folder, runs the mapper binary as a subprocess
(``colmap_incremental_mapper``), and reads its models back as ``pycolmap.Reconstruction`` on the
database's own camera, image ids and keypoints, which every COLMAP step after it (the extension of
the model, triangulation with held poses) expects. ``Sfm.map_incremental`` uses it only for a new
map (no input model) with one camera that carries a focal prior, and maps with COLMAP when it
fails or places too few images (README "SfM back end").
"""

from __future__ import annotations

import copy
import os
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.errors import UsageError
from oh_my_slam.mapping import panorama
from oh_my_slam.mapping.sfm import MIN_INLIERS, SfmError

BACKEND_ENV = "OH_MY_SLAM_SFM_BACKEND"
MAPPER_ENV = "OH_MY_SLAM_VISLOC_MAPPER"
BACKENDS = ("colmap", "visloc")
MAPPER_NAME = "colmap_incremental_mapper"
INSTALL_HINT = ("build it from visloc-rs v0.6.0 with: cargo build --release --example "
                f"{MAPPER_NAME}, and put it on the PATH or name it in {MAPPER_ENV}")
PAIRS_MAGIC = b"VISLOC-COLMAP-1\0"


def backend() -> str:
    """``OH_MY_SLAM_SFM_BACKEND``: ``colmap`` (the default) or ``visloc``."""
    v = os.environ.get(BACKEND_ENV, "").strip().lower() or "colmap"
    if v not in BACKENDS:
        raise UsageError(f"{BACKEND_ENV}={v!r}: expected one of {BACKENDS}")
    return v


def mapper_bin() -> str:
    """The visloc-rs mapper: ``OH_MY_SLAM_VISLOC_MAPPER``, else ``colmap_incremental_mapper``
    on the PATH."""
    given = os.environ.get(MAPPER_ENV, "").strip()
    if given:
        if not (Path(given).is_file() and os.access(given, os.X_OK)):
            raise SfmError(f"{MAPPER_ENV}={given!r} is not an executable file — {INSTALL_HINT}")
        return given
    path = shutil.which(MAPPER_NAME)
    if path is None:
        raise SfmError(f"the visloc-rs mapper ({MAPPER_NAME}) was not found — {INSTALL_HINT}")
    return path


@dataclass
class Port:
    """An exported database: its one camera, every exported image's raw keypoints and id."""

    camera: Any  # pycolmap.Camera
    ids: dict[str, int]  # image name -> database image id
    keypoints: dict[int, NDArray[np.float64]]  # database image id -> raw keypoints (N, 2)


def export(db_path: Path, port: Path, only: list[str] | None, hold_focal: bool
           ) -> Port | str:
    """The database's images (``only``: these), keypoints and verified matches as the mapper's
    replay folder ``port``; or why the mapper cannot take them (several cameras, or a camera
    without a focal prior: visloc models every camera as calibrated). Frame ids are the database's
    image ids and the sensor's camera id the database's. Keypoints of a camera with distortion
    are given where its pinhole sees them; the lens is the database camera's, held."""
    import pycolmap

    db = pycolmap.Database.open(str(db_path))
    try:
        wanted = None if only is None else set(only)
        images = sorted((im for im in db.read_all_images()
                         if wanted is None or im.name in wanted), key=lambda im: im.image_id)
        cams = {im.camera_id for im in images}
        if len(cams) != 1:
            return f"{len(cams)} cameras"
        cam = db.read_camera(cams.pop())
        if not cam.has_prior_focal_length:
            return "no focal length prior"
        raw = {im.image_id: np.asarray(db.read_keypoints(im.image_id), np.float64)[:, :2]
               for im in images}
        index = {im.image_id: i for i, im in enumerate(images)}
        pairs = []
        pair_ids, geoms = db.read_two_view_geometries()
        for pid, g in zip(pair_ids, geoms, strict=True):
            a, b = pycolmap.pair_id_to_image_pair(int(pid))
            m = np.asarray(g.inlier_matches, np.uint32).reshape(-1, 2)
            if a in index and b in index and len(m) >= MIN_INLIERS:  # a verified pair
                # a pair's ids are ascending, as the images' indices: (i, j) with i < j
                pairs.append((index[a], index[b], m))
    finally:
        db.close()
    shutil.rmtree(port, ignore_errors=True)
    (port / "features").mkdir(parents=True)
    K = np.asarray(cam.calibration_matrix())
    w, h = int(cam.width), int(cam.height)
    with (port / "manifest.txt").open("w") as f:
        f.write("# generalized-rig-manifest-v1\n")
        f.write(f"S 0 {cam.camera_id} {w} {h} {float(K[0, 0])!r} {float(K[1, 1])!r} "
                f"{float(K[0, 2])!r} {float(K[1, 2])!r} 1 0 0 0 0 0 0\n")
        f.writelines(f"F {im.image_id} {im.name} 0\n" for im in images)
    # upstream's single-camera options; the reprojection limit grows with the image
    err = min(12.0, max(4.0, 12.0 * max(w, h) / 1600.0))
    (port / "mapper_options.txt").write_text(
        f"abs_pose_max_error={err:g}\nabs_pose_min_num_inliers=30\n"
        "structure_less_registration_fallback=1\nstructure_less_min_verified=10\n"
        f"ba_refine_focal_length={0 if hold_focal else 1}\n")
    lens = panorama.distorted(cam)
    for im in images:
        px = raw[im.image_id]
        np.savetxt(port / "features" / f"{Path(im.name).stem}_features.txt",
                   panorama.pinhole_pixels(cam, px) if lens else px, fmt="%.6f")
    with (port / "pairs.bin").open("wb") as fb:
        fb.write(PAIRS_MAGIC + struct.pack("<Q", len(images)))
        for im in images:
            name = im.name.encode()
            fb.write(struct.pack("<Q", len(name)) + name + struct.pack("<Q", len(raw[im.image_id])))
        fb.write(struct.pack("<Q", len(pairs)))
        for i, j, m in sorted(pairs, key=lambda p: (p[0], p[1])):
            fb.write(struct.pack("<QQQ", i, j, len(m)) + np.ascontiguousarray(m, "<u4").tobytes())
    return Port(cam, {im.name: int(im.image_id) for im in images}, raw)


def run(binary: str, port: Path, out: Path, seed: int, log_path: Path) -> list[Path]:
    """The mapper on the replay folder ``port``, its output in ``out``, its stdout and stderr
    appended to ``log_path``: the folders of the models it wrote (``out/model/<k>``)."""
    shutil.rmtree(out, ignore_errors=True)
    args = [binary, "--manifest", str(port / "manifest.txt"), "--features-dir",
            str(port / "features"), "--pairs-export", str(port / "pairs.bin"), "--out-colmap",
            str(out), "--random-seed", str(seed)]
    with log_path.open("a") as f:
        res = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        tail = log_path.read_text(errors="replace").splitlines()[-6:]
        raise SfmError(f"visloc-rs mapper failed ({res.returncode}): " + " | ".join(tail))
    models = out / "model"
    return sorted(p for p in models.iterdir() if p.is_dir()) if models.is_dir() else []


def to_colmap(model_dir: Path, port: Port) -> Any:
    """The mapper's text model as a ``pycolmap.Reconstruction`` on the database's camera (its
    model, principal point and lens; the focal length the mapper's), image ids and raw keypoints,
    with its points' reprojection errors (the mapper writes none)."""
    import pycolmap

    src = pycolmap.Reconstruction(str(model_dir))
    cam = port.camera
    f = float(np.mean([c.focal_length_x for c in src.cameras.values()]))
    params = np.asarray(cam.params, np.float64).copy()
    params[list(cam.focal_length_idxs())] = f
    cam = copy.copy(cam)
    cam.params = params.tolist()
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(cam)
    ids = {}
    for im in src.images.values():
        image_id = port.ids[im.name]
        new = pycolmap.Image(name=im.name, keypoints=port.keypoints[image_id],
                             camera_id=cam.camera_id, image_id=image_id)
        rec.add_image_with_trivial_frame(new, im.cam_from_world())
        ids[im.image_id] = image_id
    for p in src.points3D.values():
        track = pycolmap.Track()
        for el in p.track.elements:
            track.add_element(ids[el.image_id], el.point2D_idx)
        rec.add_point3D(p.xyz, track)
    rec.update_point_3d_errors()
    return rec
