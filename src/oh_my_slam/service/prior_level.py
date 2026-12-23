"""Whether a new map's priors are level (map.md §1 "Level priors", oms/2.24).

The map takes the priors' frame, so priors tilted against gravity tilt the whole map for good.
Up to ``SAMPLE`` photos of the first update, looking in different directions, each give the
gravity they see (GeoCalib refined by the floor plane: ``Mono.up_cam``), turned by the frame's own
prior as sent. One photo's estimate can be far off, so the estimates vote on the measured up, in
two frames, for a prior can be tilted in two ways:

* ``map``: the priors' frame itself is tilted, the measured up then the same for every photo;
* ``camera``: each camera points higher or lower than its prior says (a mounting angle left out
  of the poses), the measured up then the same for every photo as seen from its own heading.

The one more photos agree on is taken, and only a well supported one can refuse the update. The
constants' evidence is in README "Level priors"."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.geometry import angle_between_deg
from oh_my_slam.mapping.anchored import natural_key

if TYPE_CHECKING:
    from oh_my_slam.service.backend import Mono
    from oh_my_slam.service.update import _Frame

LIMIT_DEG = 10.0  # the priors' largest angle from the measured gravity
SAMPLE = 8  # the photos asked for their gravity
# (agreement, least angle): estimates within the first of one of them agree with it. A tilt far
# beyond the limit is as sure with estimates that agree less closely
AGREE_DEG = ((6.0, 0.0), (15.0, 30.0))
MIN_AGREEING = 4  # fewer agreeing photos, or no majority, are a weak estimate
Z = np.array([0.0, 0.0, 1.0])


def _rotation(fr: _Frame) -> NDArray[np.float64]:
    assert fr.work.prior is not None
    return np.asarray(fr.work.prior["T_map_cam"], np.float64)[:3, :3]


def sample(frames: list[_Frame], prev: dict[str, Any] | None) -> list[_Frame]:
    """The frames whose gravity is asked, none on a later update or without priors: of those with
    a prior whose image passed the checks (a blurred or plain one tells nothing), the first in
    canonical order, then each time the one looking farthest from those chosen."""
    if prev is not None:
        return []
    can = sorted((fr for fr in frames if fr.work.trust in ("metric", "drifting")
                  and fr.reason is None and fr.unconfirmed is None and fr.path is not None),
                 key=lambda fr: (natural_key(fr.work.name), fr.work.camera_id, fr.work.index))
    out = can[:1]
    while len(out) < min(SAMPLE, len(can)):
        axes = np.array([_rotation(fr)[:, 2] for fr in out])
        rest = [fr for fr in can if all(fr is not x for x in out)]
        out.append(min(rest, key=lambda fr: round(float((axes @ _rotation(fr)[:, 2]).max()), 6)))
    return out


def measure(frames: list[_Frame], mono: Callable[[_Frame], Mono]) -> dict[str, Any] | None:
    """The ``PriorGravity`` of the sampled ``frames`` (``mono``: each one's monocular answer with
    its gravity); None when no frame gives an estimate."""
    of_map, of_camera = [], []
    for fr in frames:
        up = mono(fr).up_cam
        if up is None:
            continue
        R = _rotation(fr)
        v = R @ np.asarray(up, np.float64)
        v /= np.linalg.norm(v)
        yaw = math.atan2(R[1, 2], R[0, 2])  # the prior's heading
        c, s = math.cos(yaw), math.sin(yaw)
        of_map.append(v)
        of_camera.append(np.array([c * v[0] + s * v[1], c * v[1] - s * v[0], v[2]]))
    if not of_map:
        return None
    votes = [_vote(np.array(of_map), np.array(of_camera), agree) for agree, _ in AGREE_DEG]
    for vote, (_, least) in zip(votes, AGREE_DEG, strict=True):
        n, angle = vote["agreeing"], vote["angle_deg"]
        if n >= MIN_AGREEING and 2 * n > len(of_map) and angle >= least:
            return {**vote, "state": "tilted" if angle > LIMIT_DEG else "level"}
    return {**votes[0], "state": "weak"}


def _vote(of_map: NDArray[np.float64], of_camera: NDArray[np.float64], agree: float
          ) -> dict[str, Any]:
    """The up direction most estimates agree on within ``agree`` degrees, in the frame where more
    of them do (as many: the priors' frame), as a ``PriorGravity`` without its ``state``."""
    group, camera = _agreeing(of_map, agree), _agreeing(of_camera, agree)
    tilt_of = "map"
    if len(camera) > len(group):
        group, tilt_of = camera, "camera"
    up = group.sum(axis=0)
    up /= np.linalg.norm(up)
    return {"angle_deg": round(angle_between_deg(up, Z), 3), "limit_deg": LIMIT_DEG,
            "tilt_of": tilt_of, "up": [round(float(v), 5) for v in up],
            "frames": len(of_map), "agreeing": len(group)}


def _agreeing(ups: NDArray[np.float64], agree: float) -> NDArray[np.float64]:
    """The largest group of the directions ``ups`` (unit rows) within ``agree`` degrees of one of
    them; of equal groups the closest."""
    apart = np.array([[angle_between_deg(a, b) for b in ups] for a in ups])
    near = apart <= agree
    best = min(range(len(ups)), key=lambda i: (-int(near[i].sum()), float(apart[i][near[i]].sum())))
    return ups[near[best]]


def refuses(level: dict[str, Any] | None) -> bool:
    """Whether the check refuses the update (``priors_not_level``)."""
    return level is not None and level["state"] == "tilted"


def recorded(angle_deg: float) -> dict[str, Any]:
    """The ``PriorGravity`` of a map committed before the check: the angle one photo gave, which
    its first update reported."""
    return {"angle_deg": angle_deg, "limit_deg": LIMIT_DEG, "state": "unchecked"}
