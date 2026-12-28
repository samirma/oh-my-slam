"""The external multi-view engines (README "External multi-view engines"): joint models that
take MapAnything's place for the frames the geometric engine leaves unplaced
(``DEFAULT_NONE_ENGINE``, ``OH_MY_SLAM_NONE_ENGINE``).

Their code and weights are not part of this repository (their licences forbid it or make it
unwise): each engine is a manifest here (``core/engines/<name>.json``) that pins an external
checkout, its Python environment and its weights, and a runner (``server/runners/run_<name>.py``)
that the inference server starts in that environment, one process per call. The checkouts are
under ``OH_MY_SLAM_MULTIVIEW_HOME``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

NONE_ENGINE_ENV = "OH_MY_SLAM_NONE_ENGINE"  # ``service.prior_first.none_engine``
MAPANYTHING = "mapanything"  # what a machine without the default engine runs
# The one switch of the engine without that variable, in the service and the inference server
# alike: a manifest's name (used where it is installed) or ``MAPANYTHING``, which makes every
# external engine opt-in.
DEFAULT_NONE_ENGINE = "loopmap"
HOME_ENV = "OH_MY_SLAM_MULTIVIEW_HOME"
DEFAULT_HOME = "~/oh-my-slam-data/ports"
MANIFESTS = Path(__file__).parent / "engines"


class EngineUnavailableError(RuntimeError):
    """An external engine that is not installed as its manifest pins it."""


@dataclass(frozen=True)
class Weights:
    """A weights file: its path in the Hugging Face cache (``models--…/snapshots/<revision>/…``)
    and its SHA-256."""

    path: str
    sha256: str


@dataclass(frozen=True)
class Engine:
    """An external engine as its manifest pins it."""

    name: str
    title: str
    licence: str
    folder: str  # under the engines' home
    repo: str  # the checkout, under ``folder``
    package: str  # its Python package, under ``repo``
    commit: str
    source_sha256: str  # of the package's sources (``source_digest``), the port's changes included
    weights: tuple[Weights, ...]
    max_views: int  # the views of one call
    overlap: int  # the views of the map each later call repeats, at most
    timeout_s: float  # wall time of one call, loading included

    @property
    def home(self) -> Path:
        return Path(os.environ.get(HOME_ENV) or DEFAULT_HOME).expanduser() / self.folder

    @property
    def python(self) -> Path:
        return self.home / ".venv" / "bin" / "python"

    @property
    def checkout(self) -> Path:
        return self.home / self.repo

    def weight_files(self) -> list[Path]:
        return [hub_cache() / w.path for w in self.weights]

    def missing(self) -> list[Path]:
        """What is not there at all of the environment, the checkout and the weights."""
        return [p for p in (self.python, self.checkout / self.package, *self.weight_files())
                if not p.exists()]

    def verify(self) -> None:
        """``EngineUnavailableError`` unless the environment, the checkout (its commit and the
        digest of its sources) and the weights (their SHA-256) are the pinned ones."""
        where = f"{self.title} ({self.name}) under {self.home} ({HOME_ENV})"
        for p in self.missing():
            raise EngineUnavailableError(f"{where}: {p} is missing")
        head = subprocess.run(["git", "-C", str(self.checkout), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if head != self.commit:
            raise EngineUnavailableError(f"{where}: the checkout is at commit {head or '?'}, "
                                         f"expected {self.commit}")
        got = source_digest(self.checkout / self.package)
        if got != self.source_sha256:
            raise EngineUnavailableError(f"{where}: the sources of {self.package} have the "
                                         f"digest {got}, expected {self.source_sha256}")
        for w, p in zip(self.weights, self.weight_files(), strict=True):
            with p.open("rb") as f:
                got = hashlib.file_digest(f, "sha256").hexdigest()
            if got != w.sha256:
                raise EngineUnavailableError(f"{where}: {p} has the SHA-256 {got}, expected "
                                             f"{w.sha256}")


def hub_cache() -> Path:
    """The Hugging Face cache (``HF_HUB_CACHE``, else ``HF_HOME``'s, else the default)."""
    env = os.environ.get("HF_HUB_CACHE")
    home = os.environ.get("HF_HOME") or "~/.cache/huggingface"
    return Path(env or f"{home}/hub").expanduser()


def source_digest(package: Path) -> str:
    """The SHA-256 of a package's ``*.py`` files: their relative paths and digests, in path
    order."""
    h = hashlib.sha256()
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*.py")}
    for rel in sorted(files):
        h.update(rel.encode() + b"\0" + hashlib.sha256(files[rel].read_bytes()).digest())
    return h.hexdigest()


def names() -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in MANIFESTS.glob("*.json")))


def load(name: str) -> Engine:
    d = json.loads((MANIFESTS / f"{name}.json").read_text())
    return Engine(**{**d, "name": name, "weights": tuple(Weights(**w) for w in d["weights"])})


def asked() -> str:
    """The name ``OH_MY_SLAM_NONE_ENGINE`` gives, "" when it is unset."""
    return os.environ.get(NONE_ENGINE_ENV, "").strip().lower()


def preferred() -> Engine | None:
    """The external engine asked for or the default, installed or not; None for a built-in one
    (the inference server's: it verifies the engine and says what is wrong with it)."""
    v = asked() or DEFAULT_NONE_ENGINE
    return load(v) if v in names() else None


def none_engine() -> str:
    """The engine's name: the one asked for, else the default where it is installed, else
    ``MAPANYTHING``. An installed engine that the inference server does not verify still
    answers with a typed failure, and MapAnything takes over."""
    e = preferred()
    return MAPANYTHING if e is not None and not asked() and e.missing() \
        else asked() or DEFAULT_NONE_ENGINE


def selected() -> Engine | None:
    """The external engine ``none_engine`` names, None for the built-in ones."""
    v = none_engine()
    return load(v) if v in names() else None
