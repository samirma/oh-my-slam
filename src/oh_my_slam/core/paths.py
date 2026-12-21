"""Well-known locations: server runtime files, model weights, scratch space."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

# macOS limits AF_UNIX paths to 104 bytes including the terminator.
_MAX_SOCKET_PATH = 100


def cache_dir() -> Path:
    """The user's cache folder for oh-my-slam: ``~/Library/Caches`` on macOS, else (a CUDA host,
    high_level_spec.md §10) ``$XDG_CACHE_HOME``, by default ``~/.cache``."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "oh-my-slam"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "oh-my-slam"


def runtime_dir() -> Path:
    env = os.environ.get("OH_MY_SLAM_RUNTIME_DIR")
    base = Path(env) if env else cache_dir()
    base.mkdir(parents=True, exist_ok=True)
    return base


def socket_path() -> Path:
    """Unix socket of the inference server; falls back to a short /tmp path if too long."""
    path = runtime_dir() / "srv.sock"
    if len(str(path).encode()) <= _MAX_SOCKET_PATH:
        return path
    digest = hashlib.sha256(str(runtime_dir()).encode()).hexdigest()[:10]
    short = Path("/tmp") / f"oms-{digest}"
    short.mkdir(mode=0o700, parents=True, exist_ok=True)
    return short / "srv.sock"


def state_file() -> Path:
    return runtime_dir() / "server.json"


def lock_file() -> Path:
    return runtime_dir() / "server.lock"


def server_log() -> Path:
    return runtime_dir() / "server.log"


def weights_dir() -> Path:
    base = cache_dir() / "weights"
    base.mkdir(parents=True, exist_ok=True)
    return base


def scratch_dir() -> Path:
    """Per-user scratch space for request files (depth maps written by the server)."""
    base = runtime_dir() / "scratch"
    base.mkdir(parents=True, exist_ok=True)
    return base
