"""The images of a call adjusted together to what they show, through the lens the request states
(README "The stated lens").

A multi-view answer is a start: its model estimates the lens itself, and what it is off by goes into
the cameras' places. ``adjust`` finds the same spots in every two images that overlap (``_match``),
moves the cameras and the spots until the stated lens sees each spot where it was found
(``_solve``), and bends each image's depth to the spots (``_bent``). The cameras it is told to hold
stay as they are. Where that does not work out for every image (``holds``), none is moved."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.geometry import project, unproject_pixels
from oh_my_slam.core.images import filled, on_grid, size_at_max_side
from oh_my_slam.core.types import Intrinsics
from oh_my_slam.mapping.checks import median_depth
from oh_my_slam.mapping.placement import SIGMA_DEG, SIGMA_SHIFT, View

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

THREADS = 8  # pairs of images matched at once (OpenCV and numpy release the GIL)
SIDE = 640  # px: the longer side of an image as it is matched; the lengths below are at this size
SPOTS, SPOTS_EACH = 12000, 1000  # spots looked for: in all images together at most, in one at most
OVERLAP = 0.12  # an image is matched with those that show at least this share of its spots, ...
PARTNERS = 8  # ... the ones that show most of them
BACK_PX = 1.0  # a match found from either image is the same to this
ALIKE, AROUND = 0.8, 21  # two images correlate by this around a match, in so many pixels squared
GRAIN_PX, GRAIN = 4.0, 6.0  # texture this near a spot counts; the squared gradient half trusted
MATCH_PX = 0.5  # one sigma of a match
WILD = 2.0  # a match off by more than this many sigmas counts less and less
DEPTHS = 0.03  # one sigma of how far an image's depths are off together (ln)
ROUNDS = 2  # the second time the images are found in each other from better places
STEPS, TRIES = 40, 8  # at most: to move the cameras, and for how long to go in one of them
STILL = 1e-5  # ... which is enough when it betters the whole by less than this share
# when a call takes its adjusted places (``holds``)
GOOD_PX = 2.0  # a match agrees when it lies this near where the adjusted cameras see it
AGREE = 0.97  # the share of an image's matches that do: where more are wrong, others may be too
OFF_PX = 0.35  # how far off those are (RMS), in pixels of the image as it is matched (``SIDE``)
#   whatever its own size: optical flow is right to 0.1 to 0.31 in clear images, and wrong matches
#   that agree with each other were off by 0.44; so are right ones in noisy images, which it refuses
LEAST, LEAST_DEG = 0.005, 0.4  # one sigma of an adjusted image that no match can tell of: of its
#   place, as a share of its depth, and of its turn. Most of it is the map's frame, not the image: the
#   cameras that fix it stand close together, and a millimetre between them turns it by 0.3 to 0.4
SURER = 2.0  # by so many times surer than the model's own sigmas its place and turn must be: with few
#   matches nothing is left to disagree, and what is hardly surer is not worth taking
BENT = 0.03  # a spot whose depth is farther than this from the bent one counts less and less
CENTRE_PX = 1.0  # one sigma of a stated lens's centre, in pixels of the image as it is matched


@dataclass
class Picture:
    """An image as it is matched: its grey levels, evened out, its pixels that say nothing (ignored,
    or next to one), the squared gradients around each pixel (xx, xy, yy) and its stated lens."""

    grey: NDArray[np.uint8]
    off: Mask
    grain: NDArray[np.float32]
    K: Intrinsics


@dataclass
class Hold:
    """How well the adjustment holds an image."""

    agree: float  # the share of its matches that lie where they should, ...
    off_px: float  # ... and how far off these are (RMS)
    sigma: float  # how unsure its matches leave its place, in the scene's depths, ...
    sigma_deg: float  # ... and its turn


def holds(h: Hold) -> bool:
    """Whether an image bears its adjusted place out: its matches agree, and make it surer than
    the model does."""
    return h.agree >= AGREE and h.off_px <= OFF_PX and h.sigma <= SIGMA_SHIFT / SURER \
        and h.sigma_deg <= SIGMA_DEG / SURER


def picture(rgb: NDArray[np.uint8], K: Intrinsics, ignore: Mask | None) -> Picture:
    """``rgb`` prepared to be matched."""
    w, h = size_at_max_side(rgb.shape[1], rgb.shape[0], SIDE)
    off = np.zeros((h, w), bool)
    if (ignored := on_grid(ignore, rgb.shape)) is not None:
        share = cv2.resize(ignored.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        off = cv2.dilate((share > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    small = np.asarray(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), np.uint8)
    grey = cv2.cvtColor(filled(small, off), cv2.COLOR_RGB2GRAY).astype(np.float32)
    fine = grey - _blurred(grey, 3 * GRAIN_PX)
    even = fine / (np.sqrt(_blurred(fine * fine, 6 * GRAIN_PX)) + 2.0) * 40.0 + 128.0
    dx, dy = (cv2.Sobel(grey, cv2.CV_32F, *d) / 8.0 for d in ((1, 0), (0, 1)))
    grain = np.stack([_blurred(g, GRAIN_PX) for g in (dx * dx, dx * dy, dy * dy)], -1)
    # K counts pixels from the middle of the first one, the code here from its corner
    K = replace(K, cx=K.cx + 0.5, cy=K.cy + 0.5).resized(w, h)
    return Picture(np.clip(even, 0, 255).astype(np.uint8), off, grain, K)


def _blurred(x: NDArray[np.float32], sigma: float) -> NDArray[np.float32]:
    return np.asarray(cv2.GaussianBlur(x, (0, 0), sigma), np.float32)


# -- the same spots in two images ------------------------------------------------------------------


@dataclass
class _Spots:
    """Spots spread evenly over every image: whose each is, and its pixel (column, row)."""

    of: NDArray[np.intp]
    at: NDArray[np.intp]


@dataclass
class _Matches:
    """What two images both show, one row a match, pair by pair: ``spot`` of the image ``a``, its ray
    in the image ``b``, and per ray the square root of the inverse covariance of that."""

    a: NDArray[np.intp]
    b: NDArray[np.intp]
    spot: NDArray[np.intp]
    there: Array
    trust: Array


def _only[T: (_Matches, _Seen)](x: T, rows: Mask) -> T:
    """Some of the rows of ``x``."""
    return type(x)(*(getattr(x, f.name)[rows] for f in fields(x)))


NO_ROWS = np.zeros(0, np.intp)
NONE = _Matches(NO_ROWS, NO_ROWS, NO_ROWS, np.zeros((0, 2)), np.zeros((0, 2, 2)))


def _on(p: Picture, depth: NDArray[np.float32]) -> NDArray[np.float32]:
    """A view's depth on its picture's grid, NaN where it has none around."""
    d = np.where(depth > 0, depth, np.nan).astype(np.float32)
    return np.asarray(cv2.resize(d, p.off.shape[::-1]), np.float32)


def _spots(pictures: Sequence[Picture]) -> _Spots:
    each = min(SPOTS_EACH, SPOTS // len(pictures))
    of, at = [], []
    for i, p in enumerate(pictures):
        h, w = p.off.shape
        step = max(1, round(math.sqrt(h * w / each)))
        rows, cols = np.mgrid[step // 2:h:step, step // 2:w:step]
        of.append(np.full(rows.size, i))
        at.append(np.column_stack([cols.ravel(), rows.ravel()]))
    return _Spots(np.concatenate(of), np.concatenate(at))


def _carried(pictures: Sequence[Picture], views: Sequence[View], longer: Sequence[float], a: int,
             b: int, at: NDArray[Any], z: NDArray[Any]) -> Array:
    """Where the image ``b`` has what ``a`` shows at its pixels ``at``, at the depths ``z``: by the
    poses of ``views`` and lenses so many times as long as the stated ones (NaN where it cannot)."""
    lens = [replace(K, fx=K.fx * by, fy=K.fy * by).K()
            for K, by in ((pictures[i].K, longer[i]) for i in (a, b))]
    T = np.linalg.inv(views[b].T) @ views[a].T
    X = unproject_pixels(at[:, 0] + 0.5, at[:, 1] + 0.5, z, lens[0])
    return project(X @ T[:3, :3].T + T[:3, 3], lens[1])[0] - 0.5


def _match(pictures: Sequence[Picture], views: Sequence[View], longer: Sequence[float],
           spots: _Spots, held: int, stop: Callable[[], bool]) -> _Matches:
    """The same spots in every two images that overlap, but for two of the first ``held``: one image
    is carried into the other (``_carried``), and optical flow goes the rest of the way.
    Nothing when one of the others has none to be found in, nor once ``stop`` says so."""
    n, pairs = len(pictures), set()
    depths = [_on(p, v.depth) for p, v in zip(pictures, views, strict=True)]
    for a in range(n):
        mine = spots.at[spots.of == a]
        shown = []
        for b in (b for b in range(n) if b != a and max(a, b) >= held):
            to = _carried(pictures, views, longer, a, b, mine, depths[a][mine[:, 1], mine[:, 0]])
            inside = ((to > 0) & (to < pictures[b].off.shape[::-1])).all(1).mean()
            if inside >= OVERLAP:
                shown.append((-inside, b))
        pairs |= {(min(a, b), max(a, b)) for _, b in sorted(shown)[:PARTNERS]}
    if not {*range(held, n)} <= {i for pair in pairs for i in pair}:
        return NONE

    def match(pair: tuple[int, int]) -> _Matches:
        a, b = pair
        if stop():
            return NONE
        p, q, mine = pictures[a], pictures[b], np.flatnonzero(spots.of == a)
        h, w = p.off.shape
        everywhere = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 2)
        to = _carried(pictures, views, longer, a, b, everywhere, depths[a].ravel())
        there, good = _flow(p, q, np.nan_to_num(to, nan=-1.0).reshape(h, w, 2).astype(np.float32))
        cols, rows = spots.at[mine].T
        found = good[rows, cols]
        at = there[rows, cols][found]
        return _Matches(np.full(len(at), a), np.full(len(at), b), mine[found],
                        q.K.rays(at + 0.5), _trust(q, at))

    with ThreadPoolExecutor(THREADS) as pool:
        got = [NONE, *pool.map(match, sorted(pairs))]
    return _Matches(*(np.concatenate([getattr(m, f.name) for m in got]) for f in fields(_Matches)))


def _flow(a: Picture, b: Picture, to: NDArray[np.float32]) -> tuple[NDArray[np.float32], Mask]:
    """Where ``b`` shows each pixel of ``a``, from about where it does (``to``), and where that can be
    relied on: the flow back leads to the same pixel, and the two look alike around it."""
    (h, w), (H, W) = a.off.shape, b.off.shape

    def shown(to: NDArray[np.float32]) -> Mask:
        off = cv2.remap(b.off.astype(np.uint8), to, None, cv2.INTER_NEAREST, borderValue=1)
        out: Mask = (off == 0) & (to > 1).all(-1) & (to < [W - 2, H - 2]).all(-1)
        return out

    inside = ~a.off & shown(to)
    was = np.where(inside, a.grey, 128).astype(np.uint8)
    now = np.where(inside, cv2.remap(b.grey, to, None, cv2.INTER_LINEAR), 128).astype(np.uint8)
    flow: Any = cv2.DISOpticalFlow_create(  # type: ignore[attr-defined]
        cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    there, back = flow.calc(was, now, None), flow.calc(now, was, None)
    at = (np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1) + there).astype(np.float32)
    off = np.linalg.norm(there + cv2.remap(back, at, None, cv2.INTER_LINEAR), axis=-1)
    to = np.asarray(cv2.remap(to, at, None, cv2.INTER_LINEAR), np.float32)
    x = was.astype(np.float32)
    y = cv2.remap(b.grey, to, None, cv2.INTER_LINEAR).astype(np.float32)
    window = (AROUND, AROUND)
    mx, my = cv2.blur(x, window), cv2.blur(y, window)
    both = (cv2.blur(x * x, window) - mx * mx) * (cv2.blur(y * y, window) - my * my)
    alike = cv2.blur(x * y, window) - mx * my > ALIKE * np.sqrt(np.maximum(both, 1.0))
    clear = cv2.erode(inside.astype(np.uint8), np.ones(window, np.uint8), borderValue=0) > 0
    return to, clear & shown(to) & (off < BACK_PX) & alike


def _trust(p: Picture, at: NDArray[np.float32]) -> Array:
    """``_Matches.trust`` of matches at the pixels ``at``: a match is right across the texture there,
    and says nothing along a straight grain."""
    cols, rows = at.round().astype(int).T
    xx, xy, yy = p.grain[rows, cols].T
    S, one = np.stack([xx, xy, xy, yy], -1).reshape(-1, 2, 2).astype(float), np.eye(2)
    W = S @ np.linalg.inv(S + GRAIN * one)
    # the root of a 2 x 2 matrix, by its determinant's (0 but for rounding along a straight grain)
    root = np.sqrt(np.maximum(np.linalg.det(W), 0.0))[:, None, None]
    size = np.sqrt(np.trace(W, axis1=1, axis2=2)[:, None, None] + 2.0 * root + 1e-12)
    out: Array = (W + root * one) / size @ np.diag([p.K.fx, p.K.fy]) / MATCH_PX
    return out


# -- cameras and spots together --------------------------------------------------------------------


@dataclass
class _Scene:
    """Cameras (turn and place) and spots (their rays and depths, ln, in the images ``of`` which they
    are), in one unit."""

    R: Array
    C: Array
    of: NDArray[np.intp]
    ray: Array
    depth: Array


@dataclass
class _Seen:
    """Each match in a scene: its spot from the camera it is of and from the other one, along the
    scene's axes, and in the other one; and how far that is from the match (sigmas)."""

    near: Array
    far: Array
    there: Array
    off: Array


def _look(s: _Scene, m: _Matches) -> _Seen:
    near = np.einsum("nij,nj->ni", s.R[m.a], (s.ray * np.exp(s.depth)[:, None])[m.spot])
    far = near + s.C[m.a] - s.C[m.b]
    there = np.einsum("nji,nj->ni", s.R[m.b], far)
    there[:, 2] = np.maximum(there[:, 2], 1e-3)  # behind the camera: far off
    off = np.einsum("nij,nj->ni", m.trust, there[:, :2] / there[:, 2:] - m.there)
    return _Seen(near, far, there, off)


def _slopes(s: _Scene, m: _Matches, seen: _Seen, D: Array, there: Array) -> tuple[Array, Array]:
    """How what changes by ``D`` with a spot's place (matches x k x 3, along the scene's axes) and by
    ``there`` with its ray in the other image (x k x 2) changes with the two cameras (x k x 16, of
    each its turn, its place and its lens centre, as a ray) and with the spot's depth (x k)."""
    a = np.concatenate([-np.cross(D, seen.near[:, None]), D,
                        -D @ s.R[m.a][:, :, :2] * np.exp(s.depth)[m.spot, None, None]], 2)
    b = np.concatenate([np.cross(D, seen.far[:, None]), -D, there], 2)
    return np.concatenate([a, b], 2), np.einsum("nij,nj->ni", D, seen.near)


@dataclass
class _Normal:
    """The normal equations of a scene: of the cameras (8 each, ``_slopes``), of the spots' depths,
    and both."""

    H: Array
    g: Array
    V: Array
    gz: Array
    E: Array


def _rows(m: _Matches, n: int) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """The matches of every two images, and which of the numbers of ``n`` cameras are theirs."""
    pairs = np.split(np.arange(len(m.a)), np.flatnonzero(np.diff(m.a * n + m.b)) + 1)
    return [(rows, np.add.outer([8 * m.a[rows[0]], 8 * m.b[rows[0]]], np.arange(8)).ravel())
            for rows in pairs]


def _normal(s: _Scene, m: _Matches, seen: _Seen) -> _Normal:
    """The equations of one step, each match counting the less the farther it is off (``WILD``)."""
    n, count, z = 8 * len(s.R), len(s.depth), seen.there[:, 2]
    D = np.zeros((len(z), 2, 3))
    D[:, 0, 0] = D[:, 1, 1] = 1.0 / z
    D[:, :, 2] = -seen.there[:, :2] / z[:, None] ** 2
    J, Jz = _slopes(s, m, seen, m.trust @ D @ s.R[m.b].transpose(0, 2, 1), m.trust)
    w = 1.0 / np.sqrt(1.0 + (seen.off ** 2).sum(1) / WILD ** 2)[:, None]
    J, Jz, off = J * w[:, None], Jz * w, seen.off * w
    H, g, E = np.zeros((n, n)), np.zeros(n), np.zeros((count, n))
    for rows, at in _rows(m, len(s.R)):
        H[np.ix_(at, at)] += np.einsum("nij,nik->jk", J[rows], J[rows])
        g[at] += np.einsum("nij,ni->j", J[rows], off[rows])
        E[np.ix_(m.spot[rows], at)] += np.einsum("nij,ni->nj", J[rows], Jz[rows])
    return _Normal(H, g, np.bincount(m.spot, (Jz ** 2).sum(1), count),
                   np.bincount(m.spot, (Jz * off).sum(1), count), E)


@dataclass
class _Unsure:
    """What is not known of a solved scene, as errors that have nothing to do with each other: each
    of ``ways`` moves the cameras (8 each) by one sigma, those from ``lens`` on by the lens centres
    (``CENTRE_PX``); ``spots`` is how the spots' depths go with the cameras, and ``own`` the variance
    that they have besides. ``size``: each spot's part in the size of the scene; ``held``: how many
    images are held."""

    ways: Array
    lens: int
    spots: Array
    own: Array
    size: Array
    held: int

    def sigma(self, of: Array, depths: Array, lens: bool) -> Array:
        """One sigma of numbers that change by ``of`` with the cameras and by ``depths`` with the
        spots' depths, the ``lens`` centres' errors among the reasons or not. What is not known of
        the size is left out where no image holds it: it is no image's own. So it is, for how depths
        go together (``lens``), where the depths of one image do."""
        part = self.size * (self.held < (2 if lens else 1))
        ways = self.ways if lens else self.ways[:, :self.lens]
        by, size = (of + depths @ self.spots) @ ways, part @ self.spots @ ways
        both = by @ size + depths @ (self.own * part)
        var = (by ** 2).sum(1) + depths ** 2 @ self.own \
            - both ** 2 / (size @ size + part ** 2 @ self.own + 1e-12)
        out: Array = np.sqrt(np.maximum(var, 0.0))
        return out


@dataclass
class _Solved:
    """The scene that sees its matches best, how it sees them, and what is not known of it."""

    scene: _Scene
    seen: _Seen
    unsure: _Unsure


def _solve(s: _Scene, m: _Matches, held: int, centre: Array) -> _Solved:
    """Least squares (Levenberg-Marquardt, the spots eliminated) over all spots and the cameras but
    for the first ``held``, or the first one: a wild match counts little. The depths of an image
    together are held near what they were (``DEPTHS``), which gives the size where the cameras held
    do not. ``centre``: one sigma of each image's lens centre, as a ray."""
    n, first, used = len(s.R), s.depth, np.unique(m.spot)
    firm = 1.0 / (DEPTHS ** 2 * np.bincount(s.of[used], minlength=n).clip(1))[s.of]
    mine = np.zeros((n, 8), bool)
    mine[max(held, 1):, :6] = True
    free, lens = (np.flatnonzero(x) for x in (mine, np.arange(8 * n) % 8 >= 6))

    def cost(s: _Scene, seen: _Seen) -> float:
        return float(WILD ** 2 * np.log1p((seen.off ** 2).sum(1) / WILD ** 2).sum()
                     + (firm * (s.depth - first) ** 2).sum())

    def cameras(q: _Normal, damp: float) -> Array:
        H, E = q.H[np.ix_(free, free)], q.E[:, free]
        S = H + damp * np.diag(np.diag(H)) + 1e-6 * np.eye(len(H))
        out: Array = S - (E / ((q.V + firm) * (1.0 + damp))[:, None]).T @ E
        return out

    seen, damp = _look(s, m), 1e-4
    for _ in range(STEPS):
        q, was = _normal(s, m, seen), cost(s, seen)
        gz, done = q.gz + firm * (s.depth - first), True
        for _ in range(TRIES):
            V = (q.V + firm) * (1.0 + damp)
            step = np.zeros(8 * n)
            step[free] = -np.linalg.solve(cameras(q, damp), (q.g - q.E.T @ (gz / V))[free])
            turn, move = step.reshape(n, 8)[:, :3], step.reshape(n, 8)[:, 3:6]
            new = _Scene(np.array([cv2.Rodrigues(d)[0] for d in turn]) @ s.R, s.C + move, s.of,
                         s.ray, s.depth - (gz + q.E @ step) / V)
            then = _look(new, m)
            if (now := cost(new, then)) < was:
                s, seen, damp, done = new, then, damp / 6, now > was * (1.0 - STILL)
                break
            damp *= 8
        if done:
            break

    q = _normal(s, m, seen)
    own, ways = 1.0 / (q.V + firm), np.zeros((8 * n, len(free) + len(lens)))
    # the little damping keeps the matrix positive where the matches leave a camera loose
    root = np.linalg.inv(np.linalg.cholesky(cameras(q, 1e-9))).T
    ways[free, :len(free)] = root
    both = q.H[np.ix_(free, lens)] - (q.E[:, free] * own[:, None]).T @ q.E[:, lens]
    ways[free, len(free):] = -root @ (root.T @ both) * centre.repeat(2)
    ways[lens, len(free) + np.arange(len(lens))] = centre.repeat(2)
    size = np.bincount(used, minlength=len(own)) / len(used)
    return _Solved(s, seen, _Unsure(ways, len(free), -q.E * own[:, None], own, size, held))


# -- a call ------------------------------------------------------------------------------------------


def adjust(pictures: Sequence[Picture], answer: Sequence[View], views: Sequence[View], held: int,
           stop: Callable[[], bool]) -> tuple[list[View], Array] | None:
    """``views`` moved to where the stated lenses see what they show together, and their depths bent
    to it, but for the first ``held``, with one sigma of each one's place and turn (degrees); None
    when that does not hold up for every one of them (``holds``). ``answer``: the same as the model
    has them: its places go with the lenses that it found, so that one image is found in another by
    both the first time."""
    n, spots = len(views), _spots(pictures)
    rays = np.concatenate([p.K.rays(spots.at[spots.of == i] + 0.5) for i, p in enumerate(pictures)])
    rays = np.column_stack([rays, np.ones(len(rays))])
    centre = np.array([CENTRE_PX / p.K.fx for p in pictures])
    depths = [_on(p, v.depth) for p, v in zip(pictures, views, strict=True)]
    depth = np.array([depths[i][y, x] for i, (x, y) in zip(spots.of, spots.at, strict=True)])
    unit = float(np.nanmedian(depth))
    first = np.log(np.nan_to_num(depth, nan=unit) / unit)
    by, out, new = answer, list(views), range(held, n)
    longer = [math.exp(v.lens_off) for v in answer]
    for _ in range(ROUNDS):
        m = _match(pictures, by, longer, spots, held, stop)
        if stop() or not np.bincount(np.append(m.a, m.b), minlength=n)[held:].all():
            return None
        T = np.array([v.T for v in out])
        scene = _Scene(T[:, :3, :3], T[:, :3, 3] / unit, spots.of, rays, first)
        got = _solve(scene, m, held, centre)
        hold = [_hold(got, m, i) for i in range(n)]
        if not all(holds(hold[i]) for i in new):
            return None
        longer = [1.0] * n
        by = out = out[:held] + [_placed(out[i], got, i, unit) for i in new]
    # the depths are bent once, at the end: else what a spot says of them would count twice
    out = out[:held] + [_bent(pictures[i], out[i], got, m, i, unit) for i in new]
    far = [LEAST * (median_depth(v.depth) or 0.0) for v in out]
    return out, np.array([[math.hypot(h.sigma * unit, m), math.hypot(h.sigma_deg, LEAST_DEG)]
                          for h, m in zip(hold, far, strict=True)])


def _hold(got: _Solved, m: _Matches, i: int) -> Hold:
    off = np.linalg.norm(got.seen.off[(m.a == i) | (m.b == i)], axis=1) * MATCH_PX
    good = off[off < GOOD_PX]
    own, spots = np.eye(len(got.unsure.ways))[8 * i:8 * i + 6], np.zeros((6, len(got.unsure.own)))
    turn, move = (got.unsure.sigma(own, spots, lens=False) ** 2).reshape(2, 3).sum(1)
    return Hold(len(good) / max(len(off), 1),
                math.sqrt(float((good ** 2).sum()) / max(len(good), 1)),
                math.sqrt(move), math.degrees(math.sqrt(turn)))


def _placed(v: View, got: _Solved, i: int, unit: float) -> View:
    """Image ``i`` where its matches put it."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = got.scene.R[i], got.scene.C[i] * unit
    return replace(v, T=T)


def _bent(p: Picture, v: View, got: _Solved, m: _Matches, i: int, unit: float) -> View:
    """Image ``i`` with its depth bent to what its spots say of it: by a factor, and by a tilt over
    as much of the image as they cover. Each counts as far as it is surer, with lens centres that may
    be off (``CENTRE_PX``), than the depth is without it (``DEPTHS``)."""
    rays = np.where((m.a == i)[:, None], got.scene.ray[m.spot, :2], m.there)
    depth = np.where(m.a == i, got.scene.depth[m.spot], np.log(got.seen.there[:, 2]))
    h, w = p.off.shape
    cols, rows = (rays * [p.K.fx, p.K.fy] + [p.K.cx, p.K.cy]).astype(int).clip(0, [w - 1, h - 1]).T
    off = depth - np.log(_on(p, v.depth)[rows, cols] / unit)
    say = ((m.a == i) | (m.b == i)) & np.isfinite(off)
    if not say.any():
        return v
    low, high = rays[say].min(0), rays[say].max(0)

    def ways(rays: Array) -> Array:
        across = (rays - (low + high) / 2.0) / np.maximum((high - low) / 2.0, 1e-6)
        return np.column_stack([np.ones(len(rays)), across])

    x, by = _bend(ways(rays[say]), off[say])
    x /= 1.0 + (_unsure_bend(got, _only(m, say), _only(got.seen, say), i, by) / DEPTHS) ** 2
    H, W = v.depth.shape
    at = (np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1) + 0.5) * [w / W, h / H]
    bent = np.exp(ways(p.K.rays(at)).clip(-1.0, 1.0) @ x).reshape(H, W)
    return replace(v, depth=np.asarray(v.depth * bent, np.float32))


def _bend(A: Array, off: Array) -> tuple[Array, Array]:
    """The ``x`` for which ``A @ x`` comes nearest to ``off``, wild ones counting little (``BENT``),
    and how it changes with each of these."""
    x = np.zeros(A.shape[1])
    for k in range(10):
        w = 1.0 / (BENT ** 2 + (off - A @ x) ** 2) if k else np.ones(len(off))
        by = np.linalg.solve((A.T * w) @ A + 1e-6 * np.eye(len(x)), A.T * w)
        x = by @ off
    return x, by


def _unsure_bend(got: _Solved, m: _Matches, seen: _Seen, i: int, by: Array) -> Array:
    """One sigma of numbers that change by ``by`` with the depths (ln) that matches of image ``i``
    give it."""
    D = got.scene.R[m.b][:, None, :, 2] / seen.there[:, 2, None, None]
    J, Jz = _slopes(got.scene, m, seen, D, np.zeros((len(D), 1, 2)))
    J[m.a == i], Jz[m.a == i] = 0.0, 1.0  # there the depth is the spot's own
    of, depths = np.zeros((len(by), len(got.unsure.ways))), np.zeros((len(by), len(got.unsure.own)))
    for rows, at in _rows(m, len(got.scene.R)):
        of[:, at] += by[:, rows] @ J[rows, 0]
        depths[:, m.spot[rows]] += by[:, rows] * Jz[rows, 0]
    return got.unsure.sigma(of, depths, lens=True)
