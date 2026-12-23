"""``core`` file handling at its edges: crash-safe writes that fail, write targets that cannot be
written, PLY headers the reader refuses or skips, empty RLE masks, EXIF that cannot be used, and
the small pose / similarity helpers."""

from __future__ import annotations

import os
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oh_my_slam.core import atomic, images, rle
from oh_my_slam.core.geometry import rot_z
from oh_my_slam.core.types import Pose

# --- crash-safe writes -------------------------------------------------------------------------


def _leftovers(folder: Path) -> list[str]:
    return sorted(f for f in os.listdir(folder) if f.startswith("."))


def test_a_failed_write_keeps_the_previous_file_and_leaves_no_temporary(tmp_path: Path) -> None:
    target = tmp_path / "scene.json"
    target.write_text("previous")
    with pytest.raises(TypeError):
        atomic.atomic_write_bytes(target, "not bytes")  # type: ignore[arg-type]
    assert target.read_text() == "previous" and _leftovers(tmp_path) == []


def test_a_failed_array_save_keeps_the_previous_file_and_leaves_no_temporary(
        tmp_path: Path) -> None:
    target = tmp_path / "depth.npy"
    atomic.atomic_save_npy(target, np.arange(3))
    with pytest.raises(ValueError):  # object arrays would need pickling, which is refused
        atomic.atomic_save_npy(target, np.array([{"a": 1}], dtype=object))
    assert np.load(target).tolist() == [0, 1, 2] and _leftovers(tmp_path) == []


def test_published_files_get_the_usual_mode_not_mkstemps_0600(tmp_path: Path) -> None:
    atomic.atomic_write_bytes(tmp_path / "a.bin", b"x")
    atomic.atomic_save_npy(tmp_path / "a.npy", np.zeros(2))
    umask = os.umask(0)
    os.umask(umask)
    for name in ("a.bin", "a.npy"):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o666 & ~umask


# --- PLY -----------------------------------------------------------------------------------------


# --- RLE -----------------------------------------------------------------------------------------


def test_an_empty_mask_round_trips() -> None:
    empty = np.zeros((0, 5), bool)
    assert rle.encode_counts(empty) == []
    enc = rle.encode(empty)
    assert enc == {"size": [0, 5], "counts": ""}
    assert rle.decode(enc).shape == (0, 5)



# --- EXIF ----------------------------------------------------------------------------------------


def test_an_implausible_exif_focal_length_is_ignored(tmp_path: Path) -> None:
    img = Image.new("RGB", (400, 300))
    exif = Image.Exif()
    sub = exif.get_ifd(0x8769)
    # a 4 mm lens on a 1000 px/mm focal plane: 4000 px, a 5.7 degree field of view for 400 px
    sub[0x920A], sub[0xA20E], sub[0xA210] = 4.0, 1000.0, 4
    path = tmp_path / "tele.jpg"
    img.save(path, exif=exif)
    assert images.exif_focal_px(path) is None and images.exif_intrinsics(path) is None


def test_a_broken_exif_sub_directory_keeps_the_main_tags() -> None:
    exif = Image.Exif()
    exif[0x0110] = "Camera"  # Model
    exif[0x8769] = 26  # an Exif sub-IFD pointer Pillow cannot follow here (it raises)
    with pytest.raises(AttributeError):
        exif.get_ifd(0x8769)
    tags = images._exif_dict(types.SimpleNamespace(getexif=lambda: exif))  # type: ignore[arg-type]
    assert tags["Model"] == "Camera" and tags["ExifOffset"] == 26


# --- poses and similarities ----------------------------------------------------------------------


def test_the_camera_centre_is_the_translation_a_copy() -> None:
    pose = Pose(rot_z(0.4), np.array([1.0, 2.0, 3.0]))
    c = pose.center
    assert c.tolist() == [1.0, 2.0, 3.0]
    c[0] = 9.0
    assert pose.t[0] == 1.0
    np.testing.assert_allclose(pose.apply(np.zeros((1, 3)))[0], pose.center)
