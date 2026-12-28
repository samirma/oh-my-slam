# Evaluation

Part of the [high-level specification](../high_level_spec.md) (§11).

## Command and outputs

Two evaluators measure the client contract, C15 apart (high_level_spec.md §11), and the rows of
the operator contract that a client can measure (high_level_spec.md §2). Both are client-side
tools under `tools/` that use only the public API; they are outside the service's scope
(high_level_spec.md §11).
* **Replay evaluator.** `tools/replay_eval/` is a standalone client of the public API: stdlib,
  numpy and requests only, no import from the service's code. It runs on the machine that holds
  the episodes and the simulator truth:
  `python tools/replay_eval/replay_eval.py --server URL --episodes DIR --house PATH
  --map-prefix NAME --out FILE.json`. Accuracy against simulator truth comes only from it.
* **Reference evaluator.** `tools/evaluate/`: `python tools/evaluate/evaluate.py [--url URL]
  [--out DIR] [--baseline PATH] [--set-baseline] [--requests DIR]` runs the reference captures,
  and optionally replays request sets recorded from earlier replays (`--requests`), for
  regression and latency without truth.

Every latency target is measured from a LAN client, uploads included, against the serving
machine (high_level_spec.md §10). Candidate implementations are each served on their own port
and run through the same replay evaluator.

* **Sequential.** It runs alone, one measurement at a time.
* **Service under test.** `--url` points the reference evaluator at a running service. Without
  it, it starts a service locally on a free port.
* **Outputs.** It writes `result.json` (machine-readable: each metric's value, target, pass/fail
  and the baseline comparison) and `summary.md` to `~/oh-my-slam-data/evaluations/<UTC>/`.
* **Data, not code.** Targets live in `examples/targets.json`, the single source of targets,
  keyed by the metric ids below; a stored baseline flags regressions. Both are data: changing
  them needs no code change. This document defines the metrics and does not repeat their
  thresholds.

## Replay of recorded episodes

`--episodes DIR` names a folder of robot-guide episodes `e<NNN>/`. Each one holds:
* `truth.jsonl`, the simulator ground truth:
  * a first `meta` line: robot, scene, `floor_z`;
  * `robot` lines: base pose over time;
  * `objects` lines;
* `agent_files/`: the run folders with frames, `views.json` (each frame's 4×4 optical pose in
  the robot's start frame), and update and locate results;
* `oms/agent_requests.jsonl`, `meta.json`, `verdict.md`;
* `robot_control/<robot>/calibration.md`;
* for ProcTHOR scenes, the house JSON (rooms with `floorPolygon`, walls, doors). Simulator world
  (x, y) is THOR (x, z), with z up. The episode layout does not fix its file name: the
  evaluator finds it by content (a JSON file whose rooms all hold a `floorPolygon`), and
  `--house` names it instead. Without either, the floor-plan metrics are not measured.

The replay sends the episode's frames to the API in the order the agent sent them, with the
camera from its calibration.
* An episode that records its jobs (`oms/jobs.json`: each job with its frames, priors and
  `accept_if`) is replayed job by job, in submission order.
* An episode without recorded jobs is replayed set by set, in capture-time order, each frame
  set one update. `oms/agent_requests.jsonl` logs the agent's commands, not every request it
  sent, so it decides neither the order nor which sets are sent. In such an episode the sets
  taken only to locate (`loc*`, `look*`) are located and not mapped, and every fifth frame of a
  mapped set is held out of its update and located right after it: the locate metrics need
  frames the map does not hold.

It runs it twice:
* once with the `views.json` poses as `metric` priors, for the base and the arm;
* once with `trust: none`, as for camera-only robots.

Each episode is replayed as a fresh map. `views.json` poses are in the robot's start frame *of
that run*, and for a warm run that is not the map frame of an earlier run.

It then compares the API's answers with the truth, after the single similarity transform from
the map frame to the simulator world that the map's first update fixed. Scale is judged on that
transform, not re-fitted per read.

## Metrics

Each metric's threshold is the entry of `examples/targets.json` under its id. Parameters that
are part of a definition (a distance, an angle, a cell size) stay here. A house-sized map has
up to 500 keyframes.

| Id | Contract | Metric |
| --- | --- | --- |
| `locate.recall` | C8 | Share of frames within 0.3 m and 15° of a keyframe that are located |
| `locate.median_pos_error` | C8 | Median position error of located frames |
| `locate.ambiguity_flagged` | C8 | Share of located frames whose pose error exceeds 0.10 m or 5° that carry a non-null `ambiguity` (a supported rival beyond 0.10 m or 5° is never silent, api.md §6) |
| `locate.sigma_right_median` | C8 | Median `sigma_pos_m` of located frames within 0.05 m of the truth, on a clear match (`rivals` empty) |
| `locate.sigma_containment` | C8 | Share of located frames whose position error ≤ 3 × `sigma_pos_m` and rotation error ≤ 3 × `sigma_rot_deg` |
| `locate.sigma_tightness` | C8 | Information, no target: median over located frames of error / sigma (position and rotation reported separately); near 1 means sigmas neither over- nor under-confident |
| `locate.sigma_tightness_bound` | C8 | Median over located frames of error / sigma, position and rotation separately, two-sided; maps whose `scale_source` is `monocular` are exempt from the lower bound, their scale sigma being a deliberately conservative constant (map.md §1) |
| `update.sigma_tightness` | C1, C4 | Information, no target: median over registered update frames only of error / sigma (position and rotation separately) |
| `update.sigma_tightness_bound` | C1, C4 | Median over registered update frames only of error / sigma, position and rotation separately, two-sided |
| `update.sigma_containment` | C1, C4 | Share of registered update frames whose committed-pose position error ≤ 3 × its position sigma and rotation error ≤ 3 × its rotation sigma |
| `update.sigma_containment_kept` | C1, C4 | Information, no target: the same share over `kept_at_prior` frames, against their reported sigmas |
| `scale.error_metric` | C2 | Scale error with `metric` priors |
| `scale.error_camera_height` | C2 | Scale error with camera height only |
| `scale.error_by_direction` | C2 | Worst relative scale error over four horizontal directions at 45° steps, measured on keyframe truth positions (distances between keyframes along each direction), not on walls. Verified by the error in all four directions within 3 × the stated `scale_sigma_rel`, and, without priors and with a camera height (`height_above_floor_m`), \|`floor_z_m`\| ≤ 0.02 m |
| `frame.shift` | C1 | Map-frame shift over an update: the same image located before and after it, median position and rotation change, beyond the stated `gauge_shift` (Camera poses, below) |
| `update.readable_latency` | C3 | Upload to the first commit that holds the frame: the job's first non-null `updated_at` (the registration's commit with `O3`, the only one with `O3-jobs`) |
| `fusion.time_per_frame` | C3 | Fusion time per new frame, maps up to 500 keyframes |
| `reads.atomic` | C3 | Share of reads sent during an update that answer from one state (Atomic reads, below) |
| `jobs.eta_accuracy` | C3 | Share of jobs whose `eta_s` when queued, and dry runs whose `predicted_s`, fall within the tolerance of the measured time; camera-only dry runs (no priors) included |
| `fusion.intermediate_interval` | C3 | Only when `O3` itself is claimed: longest interval between commits while fusion lasts longer than it |
| `inputs.reason_agreement` | C4 | Share of rejected inputs whose `reason` agrees with the truth (bare wall, too close, no overlap) |
| `gate.warping_rejected` | C6 | Share of the warping updates rejected by the gate parameters below |
| `gate.others_accepted` | C6 | Share of the other updates of the passing episodes accepted at those thresholds |
| `grid.floor_plan_agreement` | C9 | Share of observed cells agreeing with the floor plan (free inside rooms, occupied at walls) |
| `passages.door_recall` | C9 | Share of the floor plan's doors found as passages within 0.3 m |
| `passages.geometry` | C9 | Share of found doors whose `centre_m` is within the tolerance of the floor plan's door-gap centre and whose `width_m` is within the tolerance of its free width |
| `grid.floor_observed` | C9 | Share of free cells with `floor_observed` where the floor plan has floor |
| `grid.camera_cells_free` | C9 | Share of keyframe camera cells, and their near blind ring, that are `free`, cells over a truth drop excluded |
| `grid.floor_false_obstacles` | C9 | Service-occupied cells and floor-standing objects lower than 0.06 m on open floor: cells that are free floor in the truth floor plan with no object or fixture, restricted to cells inside some keyframe camera's view frustum within the height band (unseen floor counts neither way) (map.md §5–§6) |
| `grid.unconfirmed_occupancy` | C9, C10 | Computed with truth: occupied cells and floor-standing objects on truth open floor that lie inside the view of `kept_at_prior` frames only, and of no confirmed frame (a frame kept only for `too_close` with a `metric` prior counts as confirmed here, map.md §2); a frame's view is bounded by the floor-plan walls |
| `grid.drops` | C9 | Cells over a truth drop (a surface below the floor band, such as the room floor past a raised top) observed by some keyframe: share marked `occupied` with `floor_observed` 3; and, with `blind_disc` `footprint`, the number of free-by-rule cells over any truth drop |
| `grid.id_stability` | C9 | Share of regions and passages whose id is unchanged over an update where their geometry did not change |
| `features.region_set` | C9 | Share of frontiers bordering a region, and of objects in or on a region, with `region` set |
| `grid.band_occupied` | C9 | Share of cells holding an obstacle between the band's `z_min` and the requested `z_max` marked `occupied` |
| `grid.floor_height` | C9 | Floor height error, against the surface the robot stands on (map.md §6): the large horizontal plane nearest the priors' origin height, else the lowest large horizontal plane at most the furniture step below the nearest one below the cameras |
| `reads.latency` | C9, C10 | `GET grid` (5 cm cells) and `GET objects` on a house-sized map, each. Precomputing the locate index and read answers at commit counts toward `update.readable_latency`, not this metric |
| `objects.support_height` | C10 | Support height error of objects on a surface (`supported_by` surface `height_m`) |
| `objects.relations` | C10 | Share of `supported_by` / `inside_of` agreeing with the truth's relations |
| `objects.centre_error`, `objects.label_agreement`, `objects.id_stability` | C10 | Object centre error, label agreement and id stability across updates |
| `analysis.range_scan_error` | C11 | Range-scan error against the floor-plan walls within the band, relative to range |
| `analysis.label_match` | C14 | Frames analysed with the truth labels of the objects in view as `labels`: share of labels whose `matches` entry names an object for which `centre_m` and `centre_cam_m` transformed through the frame's pose are each within 0.10 m of the same visible truth object's centre for that label |
| `interactive.latency_under_load` | C12 | Locate, analyse and (when `O10` is in `capabilities`) one-frame dry-run latency while an update runs: ratio to idle latency, and absolute |
| `locate.latency_idle` | C12 | Locate while idle, per frame of the request |
| `update.later_wins` | C13 | `office_sequence/`, on the split runs that send the photos in name order, with an objects and a points read after each update. A read after an earlier update holds the cup, not `struck` (a run where none does fails). After the last update no object of the map is the cup (its record is `struck`, or already dropped); the other objects of the last read that held the cup keep their ids and boxes; and the points inside the cup's box of that read, its bottom quarter (the sill) left out, whatever their `object_id`, are at most a small share of those that carried the cup's id there then |
| `operator.lists_latency` | U1, U4 | `GET /api/maps` on a data folder of 50 maps, one of them house-sized, and `GET /api/jobs` with 100 kept jobs, each |
| `operator.console_load` | U6, C12 | Locate latency (as `locate.latency_idle`) and read latency (as `reads.latency`) while two console sessions run against the same house-sized map: ratio to the same measurement without them, and absolute. Measured again while an update runs, where `interactive.latency_under_load` must still hold |

**Camera poses.** An answer gives a camera pose only for an image of its own request
(high_level_spec.md §5), so every pose of the service that a metric uses is one it gave for an
image the evaluator sent:
* **In the map frame**, where a metric needs an image's pose (the alignment to the truth, the
  sigma, scale and camera-cell metrics, the alignment of split runs), it is the `T_map_cam` the
  update answered for that image in its `inputs[]`. When a metric measures the map after a later
  job, and a job in between lists the image in `quality.reregistered` or `quality.replaced`, or reports
  `quality.rebuilt` true, the evaluator sends the image again, to locate in the map as it then
  is, and uses that answer.
  * When the image is not located, it is left out only where its pose in the map is itself
    measured. It still counts as held by the map and, where a grid metric asks what the map's
    images see, it sees from its truth pose.
* **`frame.shift`** locates images of earlier updates, without a prior, before each update and
  after its commit: at least 5 per update, spread over the updates the map then holds, or all when
  it holds fewer. An image not located both times is left out, and the result states how many were.

**Before and after an update.** Only the map's current state can be read. What a metric compares
over an update (`frame.shift`, `grid.id_stability`, `objects.id_stability`) is therefore
read or located before the update is sent and again after its commit, and the evaluator sends no
other update of that map in between.

**Atomic reads.** For `reads.atomic` the evaluator repeats each kind of read of a map from the
sending of an update that is not its first until after its commit. A read counts as answered from one state when its
`updated_at` is one the map is known to have had (the one before the update, or one the job
reported), is not older than that of any answer received before the read was sent, and its body
equals that of every other answer to the same read with that `updated_at`, `running_job` apart.

**Interactive latency under load.** `interactive.latency_under_load` is one metric id with the
two target parts `ratio` and `abs_s` in `examples/targets.json`; O10 has no separate metric id.
Dry runs are sent as one-frame dry runs and timed per frame (one frame's seconds per dry run).
Each operation with both idle and busy samples — locate, analyse and dry runs (`O10` claimed) —
contributes a ratio sample `median(busy latency) / median(idle latency)`, and `ratio` is the
largest of those samples (its max reduction). `abs_s` is the p90 of the contributed busy
per-frame latencies, subject to **While an update runs** below for the update beside console
sessions (whose own samples there are locates, and dry runs still contribute outside that
session group). An operation whose group (`O5`, `O7` or `O10`) is not in `capabilities`
contributes no samples. Both parts are measured and judged by the evaluators from LAN timings.
An offline unit test checks only the absolute per-frame bound while fusion is held (and that an
update never blocks a dry run): it does not assert a busy/idle ratio on fake or millisecond
timings, which would be flaky.

**Gate parameters.** The C6 metrics send `accept_if {max_residual_m: 0.10, max_gauge_shift_m:
0.05, max_displacement_m: 0.10, max_displacement_deg: 3, max_rejected_share: 0.5}`, the
thresholds the client sends. The displacement gates catch a warping update whose stored
keyframes do not move. They are parameters of the
measurement, not targets, so `targets.json` does not hold them: it holds metric thresholds only.
A warping update is a test update whose priors, or whose images' geometry, slip by at least
0.3 m against the truth after its first frame; a clean update is one whose priors stay within
3 × their sigmas of the truth.

**Truth drops.** `grid.drops`, and the cells `grid.camera_cells_free` leaves out, are measured
on episodes whose robot stands on a raised top whose extent the truth gives, more than 0.06 m
above the room floor: the truth drop is the room floor past the top's edge. These are
parameters of the measurement:
* a cell is over the drop when its centre, through the alignment, lies more than one cell past
  the edge. A cell within one cell of the edge, on either side, is judged neither way, and
  `grid.camera_cells_free` leaves it out too: the alignment and the cell's own size leave its
  side open;
* a keyframe observes a drop cell when the cell's floor point projects into its image from
  its truth pose, lies within 3 m of the camera horizontally, and is seen past the top's edge,
  not through the top (the strip hidden behind the edge is not observed) nor, with a floor
  plan, through a wall;
* the `blind_disc` `footprint` grid is read with `footprint_radius_m` 0.15.

**Console sessions.** The `operator.*` metrics measure the operator contract
(high_level_spec.md §2) from a client, with no browser and no simulator truth, so either
evaluator may run them. A console session is the reference session of ui.md §9, replayed
request by request at its stated periods: it is the most one console page asks while it only
views. Two run at once for `operator.console_load`. The
sessions are a parameter of the measurement, like the gate parameters.
* **Lists.** For `operator.lists_latency` the evaluator brings the data folder to 50 maps and
  100 kept jobs through the public API, in the cheapest way: one-frame updates as fresh maps,
  and updates cancelled at once (a cancelled job is kept, api.md §4). The largest map of the
  run stands for the house-sized one. The result states the counts the lists answered and that
  map's keyframes; with fewer than 50 maps or 100 jobs the metric is not measured. The top-up
  may be switched off.
* **Each.** `operator.lists_latency` is judged on its largest sample, as `reads.latency`.
* **Console load.** `operator.console_load` is measured on a map of several updates, and the
  result states its keyframes. The same locate and read calls are timed at least 5 times just
  before the two sessions start, and at least 5 times from the moment they start, so the
  sessions' opening reads fall inside the measurement. The ratio is the larger of the locate
  and the read ratios of the two medians.
* **While an update runs.** One update of the run runs beside the two sessions. The locates
  timed during it give that update's own `interactive.latency_under_load` sample, ratio and
  absolute, so they are judged on their own and not averaged with updates that ran without
  sessions: each part is reduced over that update's locates alone, as it is over the other
  updates' together, and the worse of the two is judged against the part's one target.

## Reference captures

The reference captures in `examples/` measure the camera-only path: no priors, one camera with
EXIF or the calibration in `README.md`.
* `office_sequence/`: map update semantics: a cup of the first photos is gone in the last ones. One
  of its split runs is that of api.md §11: photos 1–9, a locate of photos 12 and 13 without
  `update_map`, then photos 10–13.
* `ainex-captures/`: turning in place, headings from file names (README "The ainex-captures file
  names").
* `camera/`: wide-angle lens, turning in place. Its camera is sent with an OpenCV distortion,
  the only capture that sends one. No measured calibration of this lens exists: the lens in
  `README.md` is the mapper's own fit of this camera, so the capture tests that the service
  uses a sent distortion (C1, C8), not how accurate that lens is. A measured calibration
  replaces it when one exists.

Each runs in one job and split into several. The split runs include one frame per job and an
interleaved split.

## Contracts

The evaluator checks these too; the target for each is zero violations:
* schema validity of every response against `api.schema.json`;
* atomic reads (as `reads.atomic`), and an `updated_at` that increases with every commit;
* a dry run, a locate without `update_map`, and a job that ends without a commit, leaving the map's
  `updated_at` and objects read as they were;
* one entry for each image sent, in request order, in the `inputs` of a job whose registration has
  run and in a locate's `frames`, with a pose when, and only when, it is not `rejected`;
* a job continuing after its client disconnects;
* `Server-Timing` present;
* bird's-eye `pixel_to_map` agreeing with the objects' footprints;
* on a service that claims `O11`: `GET /ui/` answers the console's page, `GET /api/maps` lists
  every map the run created, and `GET /api/jobs/{id}` answers every job of the run.
