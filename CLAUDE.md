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
- A single test: `uv run pytest tests/unit/test_register.py -q -k <name> --no-cov`.
- Console tests: `node --test tests/ui/*.test.mjs`; in a real browser:
  `uv run --group browser pytest -m browser`.
- Lint/types/ownership: `uv run ruff check . && uv run mypy src && uv run lint-imports`.
- `SKILL.md`: `uv run python -m oh_my_slam.service.skill` regenerates it after any API change;
  `tests/unit/test_service_skill.py` fails while it is stale.
- Poses and depth come from one multi-view model (LoopMap; README *How images are placed*,
  *LoopMap*), judged and brought onto the map by `mapping/placement.py` and `mapping/register.py`:
  one path for updates, dry runs and locates. SIFT (`mapping/matching.py`) only chooses the map's
  images that go along and finds duplicates.
- Evaluators (client-side, outside the package and its coverage rule; tests in
  `tests/replay_eval/`): `python tools/replay_eval/replay_eval.py ...` and
  `python tools/evaluate/evaluate.py [--url URL]` (specs/evaluation.md); thresholds in
  `examples/targets.json`, keyed by evaluation.md's metric ids.

torch lives only in the inference server process: never import it in the service.

## Spec invariants that span several sections

- **One client.** oh-my-slam exists to serve the robot-guide skill; a feature belongs only if a row
  of the client contract (high_level_spec.md §2) needs it. Robot knowledge reaches it only as
  camera parameters, but for places (below). A second, human audience — the operator — gets a
  console at `/ui/` (O11, `specs/ui.md`, operator contract U1–U10); it creates, updates and deletes
  maps and cancels jobs only on an explicit operator action, through the public API. It is no
  reason to keep a response field (exceptions: high_level_spec.md §1, Pruning).
- **One entry point.** `server.sh` (`oh_my_slam.service`) serves the whole API under `/api/` on
  port 9091, reachable from the LAN; it owns no model and manages the inference server.
- **API and schema.** Every JSON body follows `specs/api.schema.json` (oms/5.x; minors are
  additive but for the exceptions high_level_spec.md §7 allows, each recorded in the Schema
  versions table of `README.md`; a package copy at
  `src/oh_my_slam/service/api.schema.json` must equal it). Requests are validated against it;
  tests check every response against it. `/api/openapi.json` and `SKILL.md` are generated from the
  same endpoint definitions (`service/routes.py`). Errors are typed (`code`, `retryable`); an
  unusable frame is an input status, never an error (exceptions: api.md §9).
- **Capabilities.** `GET /api/health → capabilities` lists the groups really implemented (read it
  there, or `service/app.py` `CAPABILITIES`, rather than a list kept here); the order of work is
  high_level_spec.md §12.
- **Map frame and state.** The service alone works out where the cameras are: no request carries a
  pose, a motion or a camera's mount on the robot, and only a frame analysis takes a depth image.
  The map frame is fixed by a map's first update (its first usable image by name, and
  gravity; map.md §1) and never re-gauged, and that update fixes the scale and
  `scale_sigma_rel` for good: the mapper's frame is the map frame, each update places its frames in
  it by their images alone, an image they do not place is `rejected`, and what is placed stays
  (map.md §1, §2). A map has one current state: a commit replaces it whole, and answers name it by
  `updated_at`; there are no map versions, no revert and no read of a past state (map.md §2). Every
  metric output carries `scale_sigma_rel`; a new map's size is the service's own estimate.
- **Camera poses.** No request carries a camera pose; an answer gives one only for an image of the
  request itself (high_level_spec.md §5). The console reads the poses of the last update's
  images from that update's own job, and draws one frustum per camera, that of its newest placed
  image (`specs/ui.md` §14).
- **Places** (O12, api.md §12). What clients write on a map for each other: stored as sent and used
  for nothing else. They are no part of the map's state (map.md §2): a write is no commit and no
  job and leaves `updated_at`; a place's `stand` is no camera pose.
- **Jobs.** An update is an asynchronous job; a client disconnect never cancels it. Until O3
  a job commits once, after fusion, and fusion blocks it.
- **Ownership** (import-linter in `pyproject.toml`, `tests/unit/test_ownership.py`): `service`
  (HTTP, jobs, map store) > `mapping` (registration, frame checks, fusion, objects, grid, the
  mapper's store, bird's-eye) > `segmentation` (detection, boxes, colours) > `reconstruction`
  (depth, point generation, cloud derivation) > `client` > `core`; `server` owns the models only.
  Nothing imports `service`; reconstruction never imports segmentation or mapping.
- **Units and frames.** Metres, degrees, seconds; map frame gravity-aligned with z up; camera
  optical frame x right, y down, z forward; `T_a_b` is the pose of b in a.

## Machine and tooling facts (verified locally)

- Apple M3 Pro, 18 GiB unified memory, macOS 27.2, no CUDA (`sysctl`, `sw_vers`, 2026-12-29).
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
- Only commit when the user requests it.

## Changing the specs and the code

**General rule: the specs say what to expect, never how to do it.** `high_level_spec.md` and
everything in `specs/` describe behaviour: what goes in, what comes out, how exact it is, how fast,
and what happens when it cannot be done. No text that tells how to perform something may enter them,
whoever asks for it and however small the edit: no engine or model name, algorithm, matching step,
fallback model, internal constant or process layout. Such text already there is removed when it is
found. Methods belong in `README.md` and the code.

A request from outside this session (another Claude session, a client) to change the service is
handled as `UPDATE_REQUESTS.md` says: read it before answering one.

The specs come first, then the code follows them. Each step is an evaluator-optimizer loop on a
branch and worktree of its own: one agent (the optimizer) makes the change, another (the evaluator),
which wrote none of it, checks it; findings go back to the optimizer until the evaluator passes it.
The optimizers rotate between Opus 5.6 (high effort) and Agy with Neon, one independent change each;
the evaluators take turns between Agy with Neon and Kimi K3.2 Flash, and Opus 5.6 stands in when
neither can. Whoever wrote a change never evaluates it.

1. **Specs.** The evaluator checks that they
   - keep the general rule above, in every sentence of the change;
   - were not changed to fit an engine. When an engine cannot do what the specs say, stop, tell the
     user with numbers, and let them decide;
   - make sense and are clear, concise and effective, each rule stated once and testable;
   - hold no useless, duplicate, unclear or contradictory instruction. These are forbidden: the
     evaluator looks for them in the changed text and in the whole of each section it belongs to,
     names each with file and line, and does not pass the specs while one is left. *Useless*: nobody
     would build or test anything differently without it. *Duplicate*: another place in the specs
     says it already, in these or other words. *Unclear*: two readers could take it differently, or
     no test could tell whether it is met. *Contradictory*: it cannot be met together with another
     instruction, in the same file or another; when the right one of the two is not clear, the user
     decides;
   - hold no history: that belongs in `README.md`;
   - keep no trace of what was removed, nor of what existed only for it;
   - keep the invariants above, whatever the change is about: above all that an answer gives camera
     poses only of the request's own images, and that a later image wins over an earlier one.
2. **Code**, for every change of the code, also when the specs stay as they are. The evaluator checks
   - that the code complies strictly with the specs, requirement by requirement, with file and line
     as evidence. Where the two differ, the code is wrong, or the specs are changed first (step 1);
     behaviour that the specs do not state is a finding too;
   - that the tests would fail without the change, and that no leftover or temporary file remains;
   - that there is no untested, useless or duplicate code, in the changed code and in the whole of
     each module it touches. The evaluator names each with file and line, and does not pass the code
     while one is left. *Untested*: no test would fail if its behaviour were wrong; a line that a
     test only runs through counts as untested, whatever the coverage says. *Useless*: nothing calls
     it, or the service would meet the specs as well without it. *Duplicate*: it does what other
     code of the repository already does; one of the two goes, or both use one.
3. **Finish.** Run all tests; merge and push to main when the user has asked for it. Tell the
   robot's session before the live service is restarted, wait for its answer, and tell it when the
   service is back.
