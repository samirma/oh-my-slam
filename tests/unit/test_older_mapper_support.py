"""The older mapper's drift support rule (map.md §1 "Drift estimate", every engine): a frame
supports the estimate with at least 100 inliers across its references and an 8 x 8 overlap of
at least 10 % with one of them (``service.update._can_support``, ``sfm.SfmModel.image_stats``);
and its conflict rule (api.md §4, binding R813-conflict): a conflicting frame is confirmed, so
``prior_conflict``, only when one single reference gives it 100 inliers covering 10 % of its
cells (``service.update._measurable``, the stats' ``ref_measurable``); else it is kept at its
prior, ``conflict_unsupported``."""

from __future__ import annotations

from typing import Any

import numpy as np

from oh_my_slam.mapping.sfm import SfmModel
from oh_my_slam.service.backend import InternalFrame
from oh_my_slam.service.update import _can_support, _measurable
from tests.unit.test_mapping_cov_sfm import _reconstruction


def _f(stats: dict[str, float]) -> InternalFrame:
    return InternalFrame("a", "a", np.eye(4), 100.0, stats)


def test_support_needs_the_inliers_and_the_overlap_with_one_reference() -> None:
    assert _can_support(_f({"observations": 100.0, "ref_overlap": 0.10}))
    assert not _can_support(_f({"observations": 99.0, "ref_overlap": 0.5}))
    assert not _can_support(_f({"observations": 400.0, "ref_overlap": 0.09}))
    assert not _can_support(_f({"observations": 400.0}))  # no overlap recorded: none


def test_image_stats_measure_the_best_overlap_with_one_other_image() -> None:
    rec = _reconstruction([0.0, 0.5, 1.0])  # keypoint 0 of every image on one point
    st = SfmModel(rec, "m").image_stats("f0.jpg")
    assert st["observations"] == 1.0
    assert st["ref_overlap"] == round(1 / 64, 4)  # one of the 8 x 8 cells
    alone = SfmModel(_reconstruction([0.0]), "m").image_stats("f0.jpg")
    assert alone["observations"] == 1.0 and alone["ref_overlap"] == 0.0  # no other image
    none = SfmModel(_reconstruction([0.0, 0.5], points=False), "m").image_stats("f0.jpg")
    assert none == {"observations": 0.0, "reproj_error": 0.0, "ref_overlap": 0.0,
                    "ref_measurable": 0.0}


def _shared(refs: list[int], cells: int, ref_cell: bool = False) -> Any:
    """f0 (64 x 48 px, 8 x 6 px cells) with one keypoint per entry of ``refs``, each on a point
    it shares with image f<ref> alone; keypoint j lies in cell j % ``cells`` of its 8 x 8 grid
    (in the other images too, or with ``ref_cell`` in their first cell alone)."""
    import pycolmap

    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(
        pycolmap.Camera.create_from_model_id(1, pycolmap.CameraModelId.SIMPLE_PINHOLE, 100.0,
                                             64, 48))
    uv = [np.array([(j % cells) % 8 * 8 + 4.0, (j % cells) // 8 * 6 + 3.0])
          for j in range(len(refs))]
    for i in range(max(refs) + 1):
        img = pycolmap.Image(name=f"f{i}.jpg", camera_id=1, image_id=i + 1,
                             points2D=[pycolmap.Point2D(np.array([4.0, 3.0]) if ref_cell and i
                                                        else p) for p in uv])
        rec.add_image_with_trivial_frame(
            img, pycolmap.Rigid3d(pycolmap.Rotation3d(np.eye(3)), np.array([-0.1 * i, 0, 0])))
    for j, r in enumerate(refs):
        track = pycolmap.Track()
        track.add_element(1, j)
        track.add_element(r + 1, j)
        rec.add_point3D(np.array([0.0, 0.0, 5.0]), track, np.zeros(3, np.uint8))
    return rec


def _stats(refs: list[int], cells: int) -> dict[str, float]:
    return SfmModel(_shared(refs, cells), "m").image_stats("f0.jpg")


def test_one_reference_with_100_inliers_over_10_percent_is_measurable() -> None:
    st = _stats([1] * 100, 7)  # 7 of the 64 cells: 10.9 %
    assert st["observations"] == 100.0 and st["ref_measurable"] == 1.0
    assert _measurable(_f(st)) and _can_support(_f(st))


def test_inliers_spread_over_references_are_not_measurable() -> None:
    st = _stats([1, 2] * 50, 64)  # 100 inliers, 50 on each reference, both spread over the cells
    assert st["observations"] == 100.0 and st["ref_overlap"] >= 0.10
    assert st["ref_measurable"] == 0.0 and not _measurable(_f(st))
    assert _can_support(_f(st))  # the drift support rule counts across references


def test_100_inliers_on_one_reference_under_10_percent_are_not_measurable() -> None:
    st = _stats([1] * 100, 6)  # 6 of the 64 cells: 9.4 %
    assert st["ref_measurable"] == 0.0 and not _measurable(_f(st))
    assert _stats([1] * 99, 64)["ref_measurable"] == 0.0  # one inlier short


def test_a_frame_without_the_stat_is_not_measurable() -> None:
    assert not _measurable(_f({"observations": 400.0, "ref_overlap": 0.5}))
    assert not _measurable(_f({"pose_matches": 400.0}))  # placed by its pose matches


def test_the_overlap_is_the_reference_image_s() -> None:
    """map.md §1 "Overlap": the shared observations' coverage of the other (reference) image:
    f0's 100 keypoints spread over 7 of its cells meet one cell of f1's image alone."""
    st = SfmModel(_shared([1] * 100, 7, ref_cell=True), "m").image_stats("f0.jpg")
    assert st["observations"] == 100.0 and st["ref_overlap"] == round(1 / 64, 4)
    assert st["ref_measurable"] == 0.0
