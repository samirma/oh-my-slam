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

# The registration minimum (api.md §4, §6): a pose needs this many inliers, and the update and
# locate ``few_features`` check asks this many keypoints (one constant for both).
REGISTRATION_MIN = 15

# The floor band (map.md §5-§6): a surface within max(FLOOR_BAND_MIN_M, FLOOR_BAND_SIGMAS x the
# floor's height sigma) of the floor estimate is floor: it never makes an occupied cell, a
# passage or a floor-standing object. FLOOR_SIGMA_DEFAULT_M: the sigma of a floor nothing
# measured (too few floor points, or a version recorded before oms/2.2).
FLOOR_BAND_MIN_M = 0.06
FLOOR_BAND_SIGMAS = 3.0
FLOOR_SIGMA_DEFAULT_M = 0.02
# map.md §2 "Texture-aliasing guards", api.md §6 "Floor points" (oms/2.13): the per-point floor of
# a lifted point's relative depth sigma (monocular depth), in the depth-consistency guard and in
# a floor point's height sigma
DEPTH_POINT_SIGMA_REL = 0.10
# map.md §2 "Ignored pixels": a detection with more than this share of its mask (its box when it
# has no mask) inside the ignored pixels (the camera's and the frame's ignore masks) is dropped
IGNORED_DETECTION_MAX_SHARE = 0.5


def floor_band_m(floor_sigma_m: float) -> float:
    """The floor band's half thickness for a floor of height sigma ``floor_sigma_m``."""
    return max(FLOOR_BAND_MIN_M, FLOOR_BAND_SIGMAS * floor_sigma_m)
