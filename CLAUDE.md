# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## State of the repository

Implementation of `high_level_spec.md` (repository root) and `specs/` (`api.md`, `map.md`,
`inference.md`, `evaluation.md`, `ui.md`, `api.schema.json`). Package `src/oh_my_slam` (uv, Python 3.12);
`README.md` records the decisions the spec defers to it.

Commands:

- Environment: `uv sync`.
- Service: `./server.sh [--host 0.0.0.0] [--port 9091] [--data DIR]`, `./server.sh --status|--stop`.
  It starts the inference server when it is not running (log
  `~/Library/Caches/oh-my-slam/server.log`, or under `OH_MY_SLAM_RUNTIME_DIR`); its own log is
  `<data>/oms/service.log`.
- Offline tests: `uv run pytest -m "not models" -q --cov=oh_my_slam` (fails below 100 % line and
  branch). Real models: `OH_MY_SLAM_TEST_REAL_SERVER=1 uv run pytest -m models` with the inference
  server running.
- Lint/types/ownership: `uv run ruff check . && uv run mypy src && uv run lint-imports`.
- `SKILL.md`: `uv run python -m oh_my_slam.service.skill` regenerates it after any API change;
  `tests/unit/test_service_skill.py` fails while it is stale.
- Mapping features are SIFT (OpenCV); poses come from the prior-first engine
  (`mapping/anchored.py`), with a multi-view model for frames nothing else places.
- Evaluators (client-side, outside the package and its coverage rule; tests in
  `tests/replay_eval/`): `python tools/replay_eval/replay_eval.py ...` and
  `python tools/evaluate/evaluate.py [--url URL]` (specs/evaluation.md); thresholds in
  `examples/targets.json`, keyed by evaluation.md's metric ids.

torch lives only in the inference server process: never import it in the service. Never edit files in `.staging/` of a map.

## Spec invariants that span several sections

- **One client.** oh-my-slam exists to serve the robot-guide skill; a feature belongs only if a row
  of the client contract (high_level_spec.md §2) needs it. Robot knowledge reaches it only as
  camera pose priors and camera parameters, but for places (below). A second, human audience —
  the operator — gets a console at `/ui/` (O11, `specs/ui.md`, operator contract U1–U10); it
  creates, updates and deletes maps and cancels jobs only on an explicit operator action, through
  the public API. It is no reason to keep a response field (exceptions: high_level_spec.md §1,
  Pruning).
- **One entry point.** `server.sh` (`oh_my_slam.service`) serves the whole API under `/api/` on
  port 9091, reachable from the LAN; it owns no model and manages the inference server.
- **API and schema.** Every JSON body follows `specs/api.schema.json` (oms/3.x; minors are
  additive but for the exceptions high_level_spec.md §7 allows, each recorded in the Schema
  versions table of `README.md`; a package copy at
  `src/oh_my_slam/service/api.schema.json` must equal it). Requests are validated against it;
  tests check every response against it. `/api/openapi.json` and `SKILL.md` are generated from the
  same endpoint definitions (`service/routes.py`). Errors are typed (`code`, `retryable`); an
  unusable frame is an input status, never an error (exceptions: api.md §9).
- **Capabilities.** `GET /api/health → capabilities` lists the groups really implemented (read it
  there, or `service/app.py` `CAPABILITIES`, rather than a list kept here); the order of work is
  high_level_spec.md §12.
- **Map frame and state.** The map frame is fixed by a map's first update (the metric priors'
  frame when given — the main path: every robot starts with metric priors — else the drifting
  priors', else the first-camera rule) and never re-gauged: the mapper's frame is the map frame,
  each update places its frames in it, and what is placed moves only when a job re-registers a
  frame kept at its prior or re-places frames under a changed prior scale (map.md §1, §2). A map
  has one current state: a commit replaces it whole, and answers name it by `updated_at`; there are
  no map versions, no revert and no read of a past state (map.md §2). Every metric
  output carries `scale_source` and `scale_sigma_rel`.
- **Camera poses.** A request carries and an answer gives a camera pose only for an image of the
  request itself (high_level_spec.md §5). The console reads the poses of the last update's
  images from that update's own job, and draws one frustum per camera, that of its newest placed
  image (`specs/ui.md` §14).
- **Places** (O12, api.md §12). What clients write on a map for each other: stored, moved with the
  keyframes near them, and used for nothing else. They are no part of the map's state (map.md §2):
  a write is no commit and no job and leaves `updated_at`; a place's `stand` is no camera pose.
- **Jobs.** An update is an asynchronous job; a client disconnect never cancels it. Until O3
  a job commits once, after fusion, and fusion blocks it.
- **Ownership** (import-linter in `pyproject.toml`, `tests/unit/test_ownership.py`): `service`
  (HTTP, jobs, map store) > `mapping` (registration and anchoring, frame checks, fusion,
  objects, grid, the mapper's store, bird's-eye) > `segmentation`
  (detection, boxes, colours) > `reconstruction` (depth, point generation, cloud derivation) >
  `client` > `core`; `server` owns the models only. Nothing imports `service`; reconstruction never
  imports segmentation or mapping.
- **Units and frames.** Metres, degrees, seconds; map frame gravity-aligned with z up; camera
  optical frame x right, y down, z forward; `T_a_b` is the pose of b in a.

## Machine and tooling facts (verified locally)

- Apple M3 Pro, 18 GiB unified memory, macOS 27.0.1, no CUDA (`sysctl`, `sw_vers`, 2026-10-26).
  This is the serving machine where targets are measured (high_level_spec.md §10); the M4 Max
  with 36 GB and CUDA hosts must also run the service, their numbers reported separately.
- **PyTorch MPS:**
  - Two threads touching MPS in one process abort the whole process (pytorch#197805; its fix was
    reverted). Route *all* device work — load, `.to()`, forward, readback — through a single thread.
  - torch 2.13 produces corrupted attention output on macOS 26; use 2.14+.

## Working rules for this repo

- **Never bind a fixed port.** Orphaned processes from earlier work hold ports such as 8080, 8081
  and 8088.
- Run benchmarks one at a time; concurrent GPU work invalidates timings. Every mapping, inference or
  `-m models` command goes through one machine lock: `~/oh-my-slam-data/bin/heavy <cmd>` (Python `fcntl.flock` wrapper; macOS has no `flock`).
- Research subagents verify claims online only: no installs, weight downloads or local benchmarks.
  This machine is the user's daily driver.
- Only commit when the user requeres to