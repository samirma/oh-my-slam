# oh-my-slam — High-Level Specification

## 1. Purpose and scope

oh-my-slam exists to serve one client: the **robot-guide skill**. The skill's goal states that
"at any point in time, the working map can be accessible", describing the most up-to-date map of
the scene, while a robot (a wheeled base, a humanoid or an arm, real or simulated) moves through
that scene. oh-my-slam builds and keeps that map from the robot's camera frames, and answers
the questions the skill's scripts ask about it.

**The operator.** One person also looks at the map and tends it: the operator, who
runs the robot, must be able to check what it acts on, and makes, extends and deletes maps by
hand. The operator is served by the **operator
console** (§6, [specs/ui.md](specs/ui.md)), a web page over the same API. The
operator is not a second client: the console adds no map feature. It changes a map only on an
explicit action of the operator, never by itself or as a side effect of viewing. It shows what the
client contract already provides. Of its own it needs two reads (api.md §10: the map list and the
job list) and one field, `camera_id` of a job's input (api.md §4). Locate's `update_map`
(api.md §6), which it also uses, is for either: the skill may use it, and need not.

**Scope test.** A feature belongs here only if a row of the client contract or of the operator
contract (§2) needs it. Anything else is removed (§13). oh-my-slam knows nothing about any
particular robot, scene or task:
* robot knowledge reaches it only as camera pose priors and camera parameters (§4), with one
  exception: **places**, what clients write on a map for each other (C15; api.md §12).
  The service stores them, moves them with the map, and uses them for nothing: no registration,
  locate, fusion, object, grid or frame analysis depends on one;
* footprints and height bands are parameters of the requests that need them.

The skill's scripts do all numeric work against this API, so every number the skill needs is in
a response body, with its unit, frame and uncertainty.

**The measure of "serves the skill"** is what each kind of robot can do with no geometry done
by the language model:
* **Base:** a wheeled base, or a walking robot, gets from locate, the grid and its passages
  everything it needs to plan a route and verify that it followed it.
* **Arm:** an arm gets from objects, support surfaces, frame analysis and points everything it
  needs to place its gripper and verify the outcome.

**Pruning.** A response field that no skill script reads is a candidate for removal. The skill
publishes the fields its client reads, and the rest are pruned in a later minor version. The
console is never a reason to keep a field: it shows whatever a body holds (ui.md §3). Only three
things are outside this rule:
* the operator reads (api.md §10), which the skill does not call;
* locate's `update_map` with its `job` (api.md §6), which is for the skill and the operator alike
  and which the skill need not use;
* `camera_id` of a job's input (api.md §4), the only field added to another answer for the console:
  it tells which of the map's cameras took an image, so the console can draw each camera at
  its newest placed image only (ui.md §14), with its lens (ui.md §15).

This document states requirements. Detailed decisions are recorded in `README.md` and must not
contradict it. Examples of such decisions: defaults, thresholds, encodings, palette.

| File | Contents |
| --- | --- |
| [specs/api.md](specs/api.md) | HTTP API: endpoints, requests, responses, errors |
| [specs/map.md](specs/map.md) | Map model: frame, state, update jobs, quality gate, objects, grid |
| [specs/inference.md](specs/inference.md) | Inference server and its lanes |
| [specs/ui.md](specs/ui.md) | Operator console: what it shows, how it is served, its load limits and tests |
| [specs/evaluation.md](specs/evaluation.md) | Replay evaluator and targets |
| [specs/api.schema.json](specs/api.schema.json) | JSON Schema (2020-12) of every request and response body |
| `SKILL.md` | Short API reference for the robot-guide client, generated from the API definitions |

## 2. Client contract

Each row is something the skill needs. Each row's test is in §11. Row numbers are stable; C5 is not
used.

| # | The skill needs | Provided by |
| --- | --- | --- |
| C1 | One map frame that never jumps: positions it stored before an update are still valid after it. | Anchored map frame (map.md §1) |
| C2 | The map's metric scale and how well it is known, so map distances can be driven. | `scale_source`, `scale_sigma_rel` on every metric output |
| C3 | A readable, current map at any moment, including while an update runs. | Atomic reads of the current state; two-phase update jobs once `O3` is claimed (map.md §2–§3) |
| C4 | To know, per frame sent, whether it was used, and why not. | Per-input status in the update result (api.md §4) |
| C6 | To reject an update automatically when it would damage the map. | Quality report and `accept_if` gate (map.md §4) |
| C7 | To check frames before sending them as an update. | Dry run (api.md §4) |
| C8 | Where the camera of each image it sends is, with an uncertainty and a warning when the answer is ambiguous. | Locate, which adds the frames to the map only when asked (`update_map`, api.md §6) |
| C9 | Where the robot can go: free, occupied and unknown floor, the frontiers, rooms and doorways. | Navigation grid (map.md §6) |
| C10 | The objects of the scene: what, where, how big, their real colour, whether they moved. | Object records (map.md §5) |
| C11 | What the camera sees now, without changing the map: objects, points, and a range scan. | Frame analysis (api.md §7) |
| C12 | Locate, frame analysis and dry runs answered within seconds even while an update runs. | Inference priority; lanes required once `O3` is claimed (inference.md) |
| C13 | A map that shows what is there now: a later observation wins over an earlier one, and what it shows to be gone is no longer in the map. | Update semantics (map.md §3, §5); example in api.md §11 |
| C14 | To find objects it names by text in what the camera sees now: the best match per name, with its 3-D centre (also in the camera's own frame), extent and image mask. | Frame analysis labels and matches (api.md §7) |
| C15 | To leave on the map, for other robots and later sessions, the things it confirmed and the rooms it knows, by name, with where it stood and how it got there; and to read them from the map with no memory of its own. | Places (api.md §12) |

**Operator contract.** Each row is something the operator needs in order to check
or tend the map. Each row's test is in ui.md §11 or in §11 below.

| # | The operator needs | Provided by |
| --- | --- | --- |
| U1 | To choose a map without knowing its name. | Map list (api.md §10); picker (ui.md §3) |
| U2 | To see the map as the robot uses it: where it may drive, which objects it holds and where. | Plan view and 3-D view (ui.md §4–§5) |
| U3 | To see how far each number can be trusted: the scale's source and sigma, the sigmas of a shown camera's pose, of objects, support surfaces and passages, what was observed and what was not. | Status bar, detail panels (ui.md §3, §6) |
| U4 | To see what became of each frame of an update, and why. | Job list (api.md §10); jobs view (ui.md §7) |
| U5 | To see whether the service is healthy and what it is busy with. | Service view (ui.md §8) |
| U6 | To look without changing the map and without slowing the robot's client. | Views that only read, with bounded load (ui.md §1, §9) |
| U7 | To make a map from images and add images to one, knowing beforehand what would become of each. | Update form with a dry run (ui.md §12), updates (api.md §4) |
| U8 | To delete a map and to cancel a job, never by accident. | Confirmed actions (ui.md §12), over the deletes of api.md |
| U9 | To see where the camera of each image it gives stands in the map, and how sure that is. The map changes only when the operator asks for it. | Locate images (ui.md §13), locate (api.md §6) |
| U10 | To follow the map as updates arrive, and to see where each camera of the last one stood at its newest placed image. | Current state (ui.md §3); last cameras (ui.md §14), over the jobs of api.md §4, §10 |

## 3. Frames and units

* **Units.** Metres, degrees, seconds, everywhere. Angles in responses are degrees.
* **Camera frame.** Optical axes: x right, y down, z forward.
* **Map frame.** Gravity-aligned and right-handed: x and y horizontal, z up. Yaw is measured
  counter-clockwise from +x about +z. How the frame is fixed is in map.md §1.
* **Poses.** `T_a_b` is the 4×4 homogeneous pose of frame b in frame a, written as nested
  row-major arrays `M[row][col]`. `T_map_cam` is the pose of the camera's *optical* frame in the
  map frame, so it maps optical-frame points to map-frame points.
* **Body frame.** Fixed to the robot's body: z up (along gravity when the body stands
  level), x forward, y left. `T_body_cam` is the pose of the camera's optical frame in it.
* **Scale.** Every response that carries map-frame metres, the answer to a place's write apart
  (api.md §12), also carries:
  * `scale_source`: one of `priors`, `depth`, `camera_height`, `monocular`, and `baseline`
    (frame analysis with motion stereo);
  * `scale_sigma_rel`: the relative one-sigma uncertainty of the map's scale.

## 4. Inputs

* **Frames.** Colour images: JPEG or PNG, 8-bit RGB. Each frame names its camera and may carry:
  * a pose prior;
  * a depth image: 16-bit PNG, depth along the optical axis, scale given per camera, 0 = no
    value.
* **Cameras.** Each camera is described once per map and can be referenced by id afterwards:
  * intrinsics `fx, fy, cx, cy` in pixels, and image size;
  * distortion: the OpenCV model, or none;
  * optional ignore mask, for pixels showing the robot itself. A frame may add its own mask,
    for example the arms in a head camera or a held object in a wrist camera. The two masks are
    combined, and a pixel in their union contributes nothing anywhere, on every engine, in every
    use (map.md §2, Ignored pixels);
  * optional height of the optical centre above the floor, with a sigma: the scale anchor for
    robots without metric priors. A frame may carry its own height, with a sigma, which
    overrides the camera's: a camera on a pan-tilt head or a wrist moves with the robot's joints.
* **Pose priors.** `T_map_cam` with a trust level:
  * `metric` — an absolute pose in the map frame, with position and rotation sigmas. For
    example, odometry with a known start, or kinematics of a fixed arm.
  * `drifting` — reliable relative motion between frames of one request, with drift over time.
  * `none` — no prior. This is the case for camera-only robots.

* **Body links.** A frame may carry its camera's mount on the robot's body
  (`T_body_cam`, per frame or fixed per camera) and the body's motion since an earlier named
  frame. Composed, they are a metric relative camera prior (api.md §4, Body links; map.md §1).

  Odometry, depth and joint kinematics reach oh-my-slam only through priors, body links and
  depth: an IMU's yaw, odometry and scan matching enter only as a body motion between frames.
  There is no raw IMU, stereo or LiDAR input.
* There is no video input. The client samples its own frames.

## 5. Map model and lifecycle

A map is created by its first committed update. It has one current **state**, which every later
commit replaces as a whole. No request can ask for an earlier state, compare with it or restore it.
* Reads are atomic: each answer comes from one state, the current one when the request arrives, and
  names it by `updated_at`, the instant of the map's last commit (map.md §2).
* `O3-jobs` runs an asynchronous **job** with one commit after fusion. The two phases
  and their separate commits are required once `O3` itself is claimed (§12):
  * **registration** adds the new frames to the map, provisionally, within seconds;
  * **fusion** then fuses their depth and objects.

  Each phase that succeeds commits.
* An update can be checked first (dry run) and gated (`accept_if`). A dry run, and a job that ends
  without a commit, leave the map exactly as it was.
* **Camera poses.** The only camera pose a request carries or an answer gives is that of an image
  of the request itself (for a job, of the update that made it). The camera poses of earlier
  requests are the mapper's internal working data: no request asks for them, and no answer, image
  or list gives them. The console shows only the camera poses of the images the operator gives
  (ui.md §13) and of those of the map's last update, read from that update's own job, and of the
  latter draws each camera at its newest placed image only (ui.md §14). A camera's mount on the
  robot's body (`T_body_cam`) is no such pose: it does not say where the camera stood.
* A map is deleted only by its delete request.

The details are in [specs/map.md](specs/map.md).

## 6. HTTP API

One long-lived service, `server.sh`, serves the whole API under `/api/`. [specs/api.md](specs/api.md)
defines it, and `/api/openapi.json` describes it.
* It listens on a fixed default port, **9091**.
* It is reachable from the LAN and from Docker containers using host networking.
* It owns no model: the inference server (§8) does.
* It also serves the operator console at `/ui/`, and `/` redirects there
  ([specs/ui.md](specs/ui.md) §2). The console is not part of the API.

## 7. Output schemas

Every JSON body follows [specs/api.schema.json](specs/api.schema.json), a flat, documented JSON
Schema (draft 2020-12). Each response names its schema version in `schema`. A change that
removes or renames a field raises the major version, as does one that narrows a field's allowed
values or changes its meaning — **except** while there is one client updated in step with the
service, when a removal, value narrowing or meaning change may ship in a minor if the client
update lands in the same step and the minor's entry in `README.md` (Schema versions) explicitly
records it. Those recorded in-step minors are the
exceptions to compatibility; every other minor only adds fields or enum
values, or changes no schema shape. The skill's client is written
against this schema.

## 8. Concurrency and latency

* **Reads.** Reads never wait for an update. These are map summary, objects, grid, points,
  bird's-eye image and jobs, the places (O12), whose writes do not wait either (api.md §12), and
  the operator reads (O11): map list and job list.
* **Interactive and bulk work.** Once `O3` is claimed, locate, frame analysis, dry runs and
  job registration run in the interactive lane, with priority over fusion in the bulk lane.
  Before `O3`, including `O3-jobs`, a single worker may instead give locate, frame analysis
  and dry runs priority over fusion. C12 applies in either case (inference.md).
* **Ordering.** One job writes a given map at a time. A map's further jobs queue in arrival
  order.
* **Disconnects.** A job continues when its client disconnects. Only a cancel request or a stop
  of the service ends it.
* **Operator console.** Viewing only reads, within the per-page bounds of ui.md §9, and enters no
  lane. The robot's client is measured with consoles open: `operator.console_load`
  (specs/evaluation.md). An update, a dry run or a locate the operator sends has no lane of its
  own: it takes its turn with the robot's. Before an update the console shows the active jobs and
  warns (ui.md §12).
* **Latency targets** (specs/evaluation.md; thresholds in `examples/targets.json`):
  * upload to a map that holds the frame: `update.readable_latency`;
  * fusion per new frame, for maps up to 500 keyframes: `fusion.time_per_frame`.

## 9. Uncertainty

Every estimate the skill acts on carries its uncertainty in the same response:
* the camera pose of an image of the request: position and rotation sigmas;
* a located camera: also its ambiguity, the distance to the second-best hypothesis;
* object centres: a sigma, and whether each extent was seen in full or partially;
* the map scale: its source and relative sigma;
* grid cells: an observation count, with the unknown state kept distinct from free;
* support surfaces, on every new estimate: a height sigma and a horizontal
  polygon-boundary sigma (map.md §5); a stored estimate without them has unknown uncertainty;
* passages: position sigmas for `centre_m` and `jambs_m`, and a width sigma (map.md §6).

An estimate the console shows has its uncertainty beside it, never the estimate alone
(ui.md §3–§6, §13, §14).

## 10. Constraints

* **Ownership.** Each concern has a single owner module, and none of it is reimplemented
  elsewhere:
  * depth and point-cloud generation;
  * segmentation, box fitting and colour;
  * mapping (registration, fusion, objects, grid, the mapper's own map);
  * the service layer: HTTP, jobs and the map store (commits, reads of the current state,
    deletion, places). It also owns the console's files and serves them.

  The ownership is enforced by import contracts.
* **Code.** Shared logic lives in one package. Any language or runtime that serves the
  targets is allowed, CUDA included. Models adapted for another runtime are third-party
  components like any other.
* **Console.** The console is static files inside the package (ui.md §2). It reads and
  changes maps only through the public API, so it reimplements no concern of an owner module.
* **Platforms.**
  * **The serving machine is where targets are measured.** It is the Mac that serves the
    episodes: an Apple M3 Pro with 18 GB, at 192.168.0.106 on the user's LAN. Every target holds
    there, measured from a LAN client.
  * An Apple M4 Max with 36 GB, and CUDA hosts (Linux x86_64 with an NVIDIA GPU; no other CUDA
    platform is required), must also run the service. Numbers measured on them are reported
    separately.
* **Errors.** Each error carries a typed, machine-readable code that says whether a retry can
  succeed (api.md §9). An input that cannot be used, such as a frame that cannot be located, is
  a per-input status in a successful response, never an error (exceptions: api.md §9).
* **Tests.** Every module is covered by offline unit tests: no network, no model weights, no
  running inference server, with models replaced by test doubles. The build fails below 100 %
  line and branch coverage of the whole package, models included. The evaluators are not part
  of the package (§11). The console's scripts are not Python and are outside that measure: the
  Python that serves them is covered like any module, and the scripts have their own tests
  (ui.md §11).
* **Licences.** Licences are not a blocker: the project is for personal and research use.
  Every third-party component and its licence is listed in `THIRD_PARTY_LICENSES.md`.

## 11. Evaluation

The evaluators are client-side tools. They may live in the repository under `tools/`, but they
are outside the service's scope: the service never depends on them, and the package does not
contain them.

A standalone evaluator replays recorded robot-guide episodes, from the base, the humanoid and
the arm, against the simulator's ground truth.
* It is a remote client of the API, run on the machine that holds the episodes and the truth.
* It also runs on the reference captures in `examples/`:
  * `office_sequence/`;
  * `ainex-captures/`;
  * `camera/`, the only one through a distorting lens: it covers the camera model's distortion
    (§4) for C1 and C8.
* It measures each client-contract row (§2) but C15, and the operator-contract rows a client can
  measure: U1, U4 and U6. The other operator rows are tested with the console (ui.md §11).
* C15 is tested by the offline unit tests (§10), the time limits of api.md §12 included: a place
  holds nothing the service estimates.
* Its targets are data in `examples/targets.json`, the single source of targets.

The details, with the metrics and the outputs, are in
[specs/evaluation.md](specs/evaluation.md).

## 12. Order of work and capabilities

This order of work is guidance, so a robot can run on the API as early as possible. A group is
claimed when it is served and passes its tests, whatever the order:
1. O1 + O4, with the removals of §13;
2. O5 + O6: a wheeled base can then run a whole episode;
3. O7: needed by the camera-only humanoid and the arm;
4. O2 + O3;
5. O8–O10;
6. O11, the operator console and its reads. It shows only what the running service's
   `capabilities` serve, so it can be claimed before every other group is;
7. O12, the places (api.md §12).

Until `O3` lands, an update commits once and fusion blocks it. `O2` is the map's state (map.md §2)
and its deletion (api.md §5).
`GET /api/health` lists the groups the running service implements in `capabilities` (`O1` …
`O12`), so the client can refuse what is missing instead of failing. A partly served group is
named by its part: `O3-jobs` means asynchronous jobs (202, then poll) and their cancel
(api.md §4), without the provisional phase, the commits during fusion or lanes: the rules of
map.md §3 that describe those bind once `O3` itself is claimed. O10 may be claimed without lanes,
provided a dry run never waits behind fusion; the C12 latency target stays its test.

Health, `GET /api/openapi.json`, timings and errors are base: every implementation serves
them, in no group. The group or groups of every other endpoint are named in api.md or map.md;
the bird's-eye reads belong to step 1 (§13).

## 13. Removed features

These features are removed: no row of §2 needs them.

* The public shell entry points `reconstruct.sh`, `segment.sh`, `mapper.sh`, `view.sh` and
  `start_inference_server.sh`. The inference server is managed by `server.sh` (inference.md).
* The rule that the HTTP API mirrors the command line byte for byte.
* The web application and the 3D viewer: an application of its own, with its own routes and
  actions (reconstruct, segment, update a map) beside the command line. The operator console
  (O11, ui.md) is not that application: it is a page over the public API, with no
  route of its own beyond its files.
* Video input and frame sampling (`-fps`).
* PLY and PNG variants of update and locate, and the bird's-eye layers option. The bird's-eye
  image remains, as a read.
* Map versions: their list, reads of a past one, comparison, retention and revert (§5).
* The map list as a call of the skill, and `agent_skill.md`. `SKILL.md` is a short API
  reference. The map list exists only as an operator read (`GET /api/maps`, api.md §10).
* The rule to ask the user before updating an existing map.
* The outdoor and video examples (`street2.mp4`), and the single-image reference
  `restaurant.jpg`. The episodes cover frame analysis.
* OpenLABEL output. It is replaced by the schema of §7.
* The single-image colour contract across artefacts. An object's `color` stays a display colour,
  a pure function of its id. Its observed appearance is `mean_rgb` (map.md §5).
