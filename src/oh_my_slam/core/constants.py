"""Defaults and input types shared across the package. No imports, so reading them loads
nothing heavy."""

from __future__ import annotations

DEFAULT_MIN_SCORE = 0.5  # detection confidence threshold
SERVICE_PORT = 9091  # server.sh --port (specs/api.md §1)

# server.sh starts and stops the inference server (specs/inference.md); the errors of the code
# that needs it name the command that restarts both
START_INFERENCE_SERVER = "./server.sh"
RESTART_INFERENCE_SERVER = "./server.sh --stop && ./server.sh"

# The reconstruction's working resolution: the long side, in pixels, of the depth
# grid an image is reconstructed on, whose pixels the pixel-level point-cloud attributes count
MAX_GRID_SIDE = 1024

# The relative noise of the depth of a map's image, as the map's objects and grid allow for it. It
# was set for a monocular model's depth and not measured again for LoopMap's; the fusion asks how
# far two views of one surface differ, which was (``fused_map.DEPTH_REL``)
MAP_DEPTH_REL = 0.05

# The registration minimum (api.md §4, §6): two images show the same from this many verified
# matches, and the ``few_features`` check of an update and a locate asks this many keypoints.
REGISTRATION_MIN = 15

# The floor band (map.md §5-§6): a surface within max(FLOOR_BAND_MIN_M, FLOOR_BAND_SIGMAS x the
# floor's height sigma) of the floor estimate is floor: it never makes an occupied cell, a
# passage or a floor-standing object. FLOOR_SIGMA_DEFAULT_M: the sigma of a floor nothing
# measured (too few floor points).
FLOOR_BAND_MIN_M = 0.06
FLOOR_BAND_SIGMAS = 3.0
FLOOR_SIGMA_DEFAULT_M = 0.02
# map.md §2 "Ignored pixels": a detection with more than this share of its mask (its box when it
# has no mask) inside the ignored pixels (the camera's and the frame's ignore masks) is dropped
IGNORED_DETECTION_MAX_SHARE = 0.5


def floor_band_m(floor_sigma_m: float) -> float:
    """The floor band's half thickness for a floor of height sigma ``floor_sigma_m``."""
    return max(FLOOR_BAND_MIN_M, FLOOR_BAND_SIGMAS * floor_sigma_m)
