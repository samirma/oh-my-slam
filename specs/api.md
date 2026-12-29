# HTTP API — `server.sh`

Part of the [high-level specification](../high_level_spec.md) (§6). Every JSON body is defined in
[api.schema.json](api.schema.json) under the `$defs` name given in brackets, e.g.
[`UpdateRequest`].

```sh
server.sh [--port <n>] [--host <addr>] [--data <folder>]
server.sh --status | --stop
```

## 1. Service

* **Starting.** `server.sh` binds `--host` (default `0.0.0.0`) on `--port` (default **9091**):
  * it is reachable from the LAN and from Docker containers using host networking;
  * it starts the inference server ([inference.md](inference.md)) if it is not running;
  * once it accepts connections, it writes one line to stderr:
    `server.sh: listening on http://<host>:<port>/`.
* **Data.** Maps live under `--data` (default `~/oh-my-slam-data/`). One service runs per data
  folder.
* **`--status`** prints `GET /api/health` on stdout.
* **`--stop`** stops the service and the inference server it started.
* **Request bodies.**
  * Requests that carry images (`updates`, `locate` and `analyse`, dry runs included) are
    `multipart/form-data`. A part named `request` holds the JSON body, and every other part is a
    file, referenced from the JSON by its part name. Every part other than `request` must be
    referenced by at least one file field of that JSON (`PartName` fields: `image`, `ignore_mask`
    and a frame analysis's `depth`); an unreferenced part is `invalid_request` with `details.field`
    equal to that part's name (the first unreferenced part in multipart order), once `request` and
    the parts it references have been checked. A part is identified by its multipart `name`; no part
    needs a `filename`, and one that is given is ignored.
  * All other requests are `application/json`.
* **Query parameters.** One that the endpoint does not take is `invalid_request`, `details.field` its
  name.
* **Responses.**
  * Every JSON response carries `schema` (the schema version, e.g. `"oms/4.0"`), except
    `/api/openapi.json`, which is an OpenAPI document.
  * Every response carries the timings of the request in a `Server-Timing` header, for diagnosis
    only: it is the exception to the rule below. A figure that a body reports too is the same
    measurement.
  * No information the client acts on or uses to interpret an answer — a map name or its
    `updated_at`, job id or state, pose, scale, object, grid value, status, uncertainty or error fact — is carried
    only in headers. Other headers serve transport (`Location`, which duplicates `job_id` in
    the body, `ETag` and cache headers) or the diagnostic `Server-Timing` above.
* **Access.** Requests from the LAN are accepted without authentication: the service is meant
  for a trusted network. Upload caps are recorded in `README.md`.
* **Console** (O11). The same service serves the operator console at `/ui/`, and
  `GET /` redirects to it ([ui.md](ui.md) §2). The console is not part of the API: its
  responses are files, with no `schema`, and `/api/openapi.json` does not describe them.

## 2. Endpoints

Health, `GET /api/openapi.json`, timings (§8) and errors (§9) are base: every implementation
serves them, in no group. Each other endpoint's group or groups are named below or in map.md.

| Method and path | Purpose | Body → response |
| --- | --- | --- |
| `GET /api/health` | State of the service and the inference server, and the waiting work | → [`Health`] |
| `GET /api/openapi.json` | This API (base) | → OpenAPI 3.1 |
| `GET /api/maps` | The maps of the data folder (O11) | → [`Maps`] |
| `GET /api/jobs` | The jobs still kept (O11) | → [`Jobs`] |
| `POST /api/maps/{name}/updates` | Start an update job (creates the map) (O1, O4; job and gate groups below) | [`UpdateRequest`] → 202 [`Job`] |
| `POST /api/maps/{name}/updates?dry_run=1` | Check frames, write nothing (O10) | [`UpdateRequest`] → 200 [`DryRun`] |
| `GET /api/jobs/{id}` | Job state and result (O3, or O3-jobs) | → [`Job`] |
| `DELETE /api/jobs/{id}` | Cancel a job (O3, or O3-jobs) | → [`Job`] |
| `GET /api/maps/{name}` | Map summary, with the map's label vocabulary (O1) | → [`MapSummary`] |
| `GET /api/maps/{name}/objects` | Object records (O8) | → [`Objects`] |
| `GET /api/maps/{name}/grid` | Navigation grid (O6) | → [`Grid`] |
| `GET /api/maps/{name}/points` | The map's points inside a box (O6) | → [`Points`] |
| `GET /api/maps/{name}/birdseye.png` | Bird's-eye image (O1) | → `image/png` |
| `GET /api/maps/{name}/birdseye` | Its metadata (O1) | → [`Birdseye`] |
| `POST /api/maps/{name}/locate` | Locate frames in the map (O5); with `update_map`, also start an update with them (§6; the update's groups too) | [`LocateRequest`] → [`Locate`] |
| `DELETE /api/maps/{name}` | Delete the map (O2, §5) | → 204 |
| `GET /api/maps/{name}/places` | The map's places (O12, §12) | → [`Places`] |
| `PUT /api/maps/{name}/places/{id}` | Write a place, or replace it (O12) | [`PlaceWrite`] → [`Place`] |
| `DELETE /api/maps/{name}/places/{id}` | Delete a place (O12) | → 204 |
| `POST /api/frames/analyse` | Analyse one frame, no map change (O7) | [`AnalyseRequest`] → [`Analysis`] |

Groups of §4's endpoints: non-dry-run `POST /api/maps/{name}/updates` is the `O1` update of the
anchored map and returns `O4` per-input statuses in `inputs[]`. When it runs an asynchronous job,
that behaviour belongs to `O3`, or to its part `O3-jobs` (high_level_spec.md §12); `capabilities`
lists `O3-jobs` instead of `O3` for that subset, and either entry serves `GET /api/jobs/{id}`,
`DELETE /api/jobs/{id}` and polling the update. With neither `O3` nor `O3-jobs` an update commits
before it answers `202` with its job, so its `inputs[]` are in the `202` body. `accept_if` is `O9` (map.md §4),
and `?dry_run=1` is `O10`. `O4` is per-input status in update and dry-run results; map deletion is
`O2` (§5).

A map's `{name}` is 1–64 letters (A–Z, a–z), digits, `.`, `_` and `-`, starting with a letter or
digit, and is matched exactly. Another name is `invalid_request`, and so is the name of a new map
that differs only in upper and lower case from that of a map or of one that a job not yet ended creates.

Every `GET` under `/api/maps/{name}`, a locate and a dry run answer from the map's current state and
name it in `updated_at` (map.md §2, `updated_at` and Reads). No parameter or field asks for an
earlier one.

An unknown route answers HTTP 404 and a known route with another method HTTP 405, both with the
error code `invalid_request` (§9).

## 3. Cameras and frames in requests

* **`cameras`** — a dictionary from `camera_id` to [`Camera`]. A camera already known to the map
  may be omitted; sending it again with other values is refused (`camera_conflict`). A camera
  id, once defined, stays known to the map with its values (map.md §2, Ids). A camera sent by an
  earlier job of the same map that is still queued or running counts as known, so a later job may omit it. If that
  earlier job does not commit, the later job fails with `invalid_request`.
* **No poses in a request.** The service alone works out where the cameras are. No request says
  where a camera or the robot is or how it moved, or how a camera sits on the robot, its height
  above the floor (`height_above_floor_m`) apart: a field that does is an unknown field, and an
  unknown field anywhere in a request is `invalid_request`. The map frame is the map's own (map.md
  §1), not the frame of a robot's odometry or of its start: a client learns where a camera stands in
  it from the poses the service gives for the images it sent, in a job's `inputs[]` (§4; from the
  map's first job on) and by locate (§6). The map frame, the map's scale and the cameras placed
  never change afterwards (map.md §1); the content does, where later images show something else
  (map.md §3). What a place says (§12) is a client's note, used for no pose.
* **The first update fixes the scale**, `scale_source` and `scale_sigma_rel` (map.md §1, Scale). A
  camera height with the floor in view belongs in it: sent later it does not correct the map. A map
  that answers `monocular` and must be driven on is deleted (§5) and made again with it.
* **`frames[]`** — each [`FrameInput`] has:
  * `name`, unique within the map: a name the map or the request already holds is rejected
    `duplicate`, whatever the image;
  * `image`, a part name;
  * `camera_id`;
  * an optional `height_above_floor_m` with `height_sigma_m`, overriding the camera's. For a height
    sent without a sigma, or with 0, a camera's too, the scale takes the default in `README.md`,
    that of a height known well: a client less sure of a height sends its sigma. The floor is
    the surface the robot stands on, for an arm on a table the table top. A map has one floor, and
    every height sent for it is above that surface. A room's floor below the table is then a lower
    surface, and the cells past the table's edge that show it are drops (map.md §6). This holds
    where a height fixed z = 0 (map.md §1); on any other map the floor is the lowest large plane
    near the cameras, which for that arm may be the room's. So a first update sends a height for
    each of its cameras: any of its images may be the one that fixes the map frame;
  * an optional `ignore_mask`, a part name, combined with the camera's mask: a pixel in the
    union of the two masks contributes nothing anywhere (map.md §2, Ignored pixels).
* **`labels`** (update requests, optional) — text prompts added to the map's label
  vocabulary (map.md §5): at most 64 entries, each 1–64 characters after trimming. Labels are
  compared as map.md §5 defines (case-folded, `_` as a space). An invalid label refuses the
  request with `invalid_request` (`details.field: "labels"`); it is never a frame status. The
  objects read reports the effect on each record's label as `label_scores` (map.md §5).
* **Request order** is the order of addition (map.md §3). A client sends the images of one camera in
  the order they were taken: in the map a later frame wins, and the console draws each camera at
  the last of its placed images (ui.md §14). The service does not check this order and refuses no
  request for it.
* **`analyse`** takes one frame, with its camera inline or by id of a map's camera (`map`
  given).

## 4. Updates (O3, O4, O9, O10)

* **Starting a job.** `POST /api/maps/{name}/updates` creates the map if it does not exist. It
  answers `202` with the [`Job`] in state `queued`, and a `Location: /api/jobs/{id}` header that
  duplicates `job_id`. A locate with `update_map` also starts one (§6).
* **Sending an update again**, after a lost answer, adds nothing twice: each frame the first one added
  is `rejected` `duplicate`, `duplicate_of` its own name.
* **Watching a job.** `GET /api/jobs/{id}` returns:
  * its state, `progress` and `eta_s`;
  * `updated_at`, the map's `updated_at` (map.md §2) that its last commit made; null while it has
    committed nothing, so also in a job that ended without a commit;
  * `created_at` and `ended_at`;
  * `inputs[]` and `quality`, once registration has run;
  * `scale_source` and `scale_sigma_rel`, the map's: set whenever `inputs[]` holds a pose, null while
    there are no `inputs[]`;
  * `error`, null unless the job `failed`;
  * `timings_s`, the seconds the job spent, a map of stage name to seconds. It holds `fusion` once
    that has run; a consumer ignores the stages it does not know. The upload and the validation of the
    request come before the job and are not in it;
  * `focal_warnings`, optional, a rejected job's included: `{camera_id, stated_fx_px,
    estimated_fx_px, views}` for each camera whose images show another focal length than the one
    sent, by more than 8 %, with the number of images behind the estimate (at least 8). None is given
    where the service's estimate is not reliable, so its absence confirms nothing. It suggests
    checking the calibration, and changes nothing else in the answer or the map.

  An optional `?wait_s=<s>` (≤ 30) holds the answer until the state changes or the time
  passes. A job already in a terminal state (`committed`, `rejected`, `cancelled`, `failed`)
  answers at once, whatever `wait_s`.
* **Kept jobs.** Jobs are kept for 24 hours after they end, so that the client that sent one can read
  its answer; the poses in its `inputs[]` are given only there. A job stored in a format the service
  does not read is not kept (`job_not_found`).
* **Cancelling a job.** `DELETE /api/jobs/{id}` answers `200` with the [`Job`] as it is at
  that moment, at once: it never waits for the job to end (map.md §3, Cancel).
  * A `queued` job is `cancelled` in that answer.
  * A running job may still be in its running state in the answer. It ends `cancelled` within a second
    or, if that is later, once the frame in hand is done, never waiting for the rest of its frames.
    The client polls `GET /api/jobs/{id}` for the terminal state.
  * A cancel that arrives too late to stop the job, or after it ended, changes nothing and is no
    error: the answer is the job as it is. A client may therefore repeat a cancel, and reads
    `state` to learn what became of the job.
  * An id the service does not keep is `job_not_found`.
* **Inputs.** `inputs[]` has one [`InputStatus`] per frame sent, in request order:

  | Field | Meaning |
  | --- | --- |
  | `name` | The frame's name. |
  | `camera_id` | The `camera_id` the request gave for the frame, whatever the frame's `status`. Once the job has committed, it is the camera of that id in the map summary's `cameras`. |
  | `status` | `registered`, `provisional` (registered, its points, grid and objects not yet in the map; only with `O3`) or `rejected` (Choosing a status, below). A `rejected` frame is no part of the map. |
  | `reason` | Null for `registered` and `provisional`. Set for `rejected`: `no_overlap`, `few_features`, `plain`, `too_close`, `blur`, `duplicate`, `unusable_image` or `rotation_inconsistent`. |
  | `T_map_cam`, `sigma_pos_m`, `sigma_rot_deg` | The pose and its uncertainty. Null for a frame whose `status` is `rejected`. In a job that ends `rejected` (map.md §4) the frames keep their own statuses, and these fields hold the pose and sigmas that would have been committed. |
  | `min_distance_m`, `scene_distance_m` | With reason `too_close` only: the distance limit applied, and the frame's median scene depth. |
  | `duplicate_of` | With reason `duplicate` only: the name of the frame it duplicates. |
  | `detail` | `floor_not_judged` for a `registered` or `provisional` frame that adds nothing to the map but its place, because the floor it shows, in the map's metres, contradicts its sent height (map.md §2, Content withheld). Null for every other frame. |

  **Choosing a status.** Only its images decide whether a frame is placed (map.md §1). A frame **can
  be used** when it is none of `unusable_image`, `duplicate`, `too_close`, `plain`, `blur` and
  `few_features`:
  * `registered`: the frame can be used, and its images tie it to the map, directly or through other
    frames of the job. A map's first update keeps the image that fixes the map frame (map.md §1) and
    the frames tied to it; the others are `rejected`. The name order chooses that image, so the client
    gives the first name to the image that most others overlap.
  * `no_overlap`: the frame can be used, but nothing ties its images to the map. So end
    * the frames of a first update that are not tied to the image that fixes the map frame, even when
      they are tied to each other;
    * every frame of a later update that shows nothing the map holds;
    * the frames of one of a robot's cameras while they share nothing with the map, whatever its
      other cameras see.

    The client can send such a frame again under the same name, once the map holds what joins it.
    Past a stretch that gives no pose, such as a bare corridor, every image is `no_overlap` until one
    shares enough with an image of the map: the client goes back to what the map holds and sends
    images that overlap from there on.
  * `unusable_image`: the image is no 8-bit RGB JPEG or PNG, or its size is not the camera's.
  * `too_close`, `plain`, `blur`, `few_features`: the image cannot be used; the reason is the first
    that holds, in this order. `too_close`: the camera is nearer to the scene than
    `min_distance_m`; a frame that other images clearly confirm (a limit in `README.md`) is never
    rejected for distance. `plain`: a bare surface. `blur`: not sharp. `few_features`: too little
    detail to be placed by.
  * `rotation_inconsistent`: the images of the frame contradict the others of the update on how its
    camera is turned (map.md §4, Hard limits).
  * `duplicate`: `duplicate_of` names the frame it duplicates.
    * A frame whose name the map or the request already holds is always rejected (§3): of two frames
      of one request with the same name, the later in the request.
    * So is a view the map already has: a frame that lies within 0.02 m and 2° of a frame of the map,
      or of the same job, taken with the same camera, and that shows the same. Of two frames of one
      job the later in name order is the duplicate. One that shows something else there is
      `registered`, and the later observation wins (map.md §3, C13).
    * 0.02 m and 2° are defaults: `README.md` may raise them, but never to 0.05 m or 5°.

  The job of an update that registers no frame is `rejected`, `quality.failed_checks` holding
  `hard_limit` (map.md §4); when it was the map's first, no map is created.

  **Pose sigmas.** `sigma_pos_m` and `sigma_rot_deg` say how far the pose may be from the truth in
  the map frame: `update.sigma_containment` and `update.sigma_tightness_bound` (evaluation.md) judge
  them. A frame placed by a loosely placed one is no surer than it, and one that rests mostly on
  repeated floor texture is not given as sure (map.md §1). All sigmas are 3-D RMS (§6).

  **Scale check.** `quality.scale_check` compares the camera heights the client sent with the heights
  that the images show in the service's own estimate of metres: `{median_ratio, spread, frames}`, over
  the job's `registered` and `provisional` frames that have a sent height and show the floor. A
  frame's ratio is its sent height over the height its image shows. `median_ratio` is their median,
  `spread` a robust relative standard deviation of them, `frames` their count. Null when there is no
  such frame. A ratio far from 1 means a wrong height, or an error of the estimate.

* **Gate.** `accept_if` ([`AcceptIf`]) gates the job. The quality report and the gate are
  defined in map.md §4.
* **Dry run.** `?dry_run=1` answers synchronously with a [`DryRun`] and writes nothing. It predicts,
  per frame, what the update would answer:
  * `predicted_status` (`registered` or `rejected`) and `predicted_reason`;
  * the flags `plain` and `too_close`;
  * `prediction_uncertain: true` when the update may answer something else for this frame, and so for
    the whole update. A frame without it gets the predicted status from the same request, as long as
    the map does not change;
  * with `predicted_reason` `duplicate`: `duplicate_of`, as in `inputs[]`;
  * with `predicted_reason` `too_close`: `min_distance_m` and `scene_distance_m`, as in
    `inputs[]`.

  It also gives a predicted `quality`, `scale_source` and `scale_sigma_rel`, and `updated_at` (null
  for a new map). It accepts `labels` and reports in `labels` the vocabulary it would use (map.md
  §5).

## 5. Deleting a map (O2)

`DELETE /api/maps/{name}` deletes the map and answers `204`.
* It is refused with `map_busy` while a job of that map is queued, registering or fusing: it never
  cancels a job.
* A read already running ends with its answer.
* An update sent later under the same name makes a new map, with its own `created_at`.

## 6. Locate (O5)

* **Request.** `POST /api/maps/{name}/locate {frames[], cameras?, update_map?}` finds where each frame
  was taken in the map's current state. The map does not change unless `update_map` is true (Adding the
  frames to the map, below). Unlike an update, locate answers `invalid_request` for a frame whose
  image does not decode or is not its camera's size (`details.field` `frames[i].image`), and for a
  `name` repeated in the request (`frames[i].name`).
* **Response.** [`Locate`] gives `updated_at`, `scale_source`, `scale_sigma_rel`, and one entry
  per frame, in request order:

  | Field | Meaning |
  | --- | --- |
  | `name` | The frame's name. |
  | `status` | `located` or `rejected`. |
  | `reason` | When rejected: `no_overlap`, `few_features`, `plain` or `blur`; otherwise null. |
  | `T_map_cam`, `sigma_pos_m`, `sigma_rot_deg` | The pose and its uncertainty; null when rejected. The sigmas are those of the reported pose, not of its rivals. |
  | `ambiguity` | `{pos_m, rot_deg}` of the strongest rival, or null; see below. |
  | `rivals` | `[{pos_m, rot_deg, support}]`, every rival; empty when none. |
  | `height_consistent` | Whether the located camera height agrees with the expected one (Camera height, below); null without one. |

* **The reported pose** is the place an update would give the image: where stored frames contradict
  each other, the newest win (map.md §3). A place that disagrees with the expected camera height
  ranks below every one that agrees (Camera height, below). For a place that repeated floor texture
  supports, map.md §1 applies.
* **Sigma convention.** `sigma_pos_m` and `sigma_rot_deg` are 3-D RMS, for update and locate
  alike: σ² is the trace of the position or rotation covariance.
* **Locate sigmas** come from the images, the map and, on a `camera_height` map, the camera height,
  never from an estimate of where the camera is, so a client may fuse the answer with its own.
  `locate.sigma_containment` and `locate.sigma_tightness_bound` (evaluation.md) judge them.
* **Camera height.** On a map whose `scale_source` is `camera_height`, the expected height is the
  floor's plus the frame's `height_above_floor_m`, or else that of its camera, as the map holds it
  or, for a camera the map does not hold, as the request sends it.
  * `height_consistent` is false when the located height differs from it by more than three times
    the combined sigma of the expected height and of the height that the images alone give.
  * The sigma of the expected height is the `height_sigma_m` of the frame or, when the height is that
    of a camera the map does not hold, of that camera; else that of the heights which the map's images
    of that place were sent with; else how surely those images are placed; else the default in
    `README.md`.
  * `sigma_pos_m`, as reported, is never below that difference, whether `height_consistent` is true or
    false.
  * Without any height, `height_consistent` is null.
* **Ambiguity.** `ambiguity` is non-null whenever another place fits the image too.
  * A rival is a place farther than 0.10 m or 5° from the reported pose whose `support` is at least
    0.25. `support` is how strongly the image confirms it, over the best-confirmed place (at most 1).
  * `pos_m` and `rot_deg` are the distance from the rival to the reported pose.
  * `rivals` lists every rival, strongest first; `ambiguity` repeats its first entry. Rivals
    within 0.10 m and 5° of each other are one rival: only the strongest of them is listed.
* **Reasons.** `few_features`: the image has too little detail to be placed by. `no_overlap`: it has
  enough, but no place in the map fits. `plain` and `blur` are those of an update (§4).
* **Provisional frames (required once `O3` is claimed).** Locate also finds a place that only
  frames still provisional show.
* **Nothing located** is a `200` response with every frame `rejected`, not an error.
* **Adding the frames to the map.** With `update_map: true` (default false) the request
  also starts an ordinary update (§4) of the map, with the same cameras and frames: each frame's
  camera height and mask as sent.
  * The answer is the one locate gives without it, plus `job`: the queued [`Job`]. `job` is absent
    when `update_map` is false.
  * The job follows the update's rules alone. It takes every frame, those locate rejected
    included, and never uses a located pose. The status and the committed pose of each
    frame are in the job's `inputs[]`; the pose may differ from the located one.
  * The update's validation and its other refusals (`inference_unavailable`, `payload_too_large`
    for the free disk) also apply, before anything runs: the request then answers the error and
    locates nothing. A name the map already holds is no error: the job rejects that frame as
    `duplicate`.
  * The map must exist (`map_not_found`), and the job fails with `map_not_found` when, as it
    starts, the map the frames were located in was deleted, even if another one has its name.
    Making a map, `labels` and `accept_if` belong to the updates endpoint.
  * When locate answers an error, no job is queued.

## 7. Frame analysis (O7)

* **Request.** `POST /api/frames/analyse {image, camera + map? | camera_id + map, depth?,
  depth_scale_m?, ignore_mask?, outputs[], labels?, labels_only?, z_band_m?, bearing_step_deg?,
  voxel_m?, min_score?}` analyses one frame and changes nothing. It is multipart, as an update: a
  JSON part `request` and the file parts it names. A `map` gives the camera of a `camera_id` and its
  label vocabulary (Labels, below), nothing else: neither its frame, nor its scale, nor its objects.
  A camera whose height changes is sent inline, with its `height_above_floor_m` at this image: by
  `camera_id` it has the height stored with the map's camera.
* **Depth image.** The optional `depth` is a 16-bit single-channel PNG of the colour image's size,
  pixel-aligned with it (registered depth). A value times the request's `depth_scale_m` (default
  0.001) is metres along the optical axis (z-depth), 0 no value. Another size, or a part that is not
  a 16-bit PNG, is `invalid_request` (`details.field` `depth`). The ignore masks remove its pixels
  as they remove the image's.
* **Frame of the outputs.** Every output is in the **level camera frame** of the image, but for
  what is named in pixels or in the camera frame. Its origin is the camera's optical centre, z is
  up as the image, and the floor in it when it shows one, tell it, and +x is the camera's heading
  (high_level_spec.md §3).
  * `T_level_cam` is the pose of the camera's optical frame in it; its translation is 0.
  * **On the map.** With the pose `T_map_cam` that locate gives for the same image (§6),
    T_map_cam · T_level_cam⁻¹ takes a point, an object's centre or a beam's direction into the map
    frame, whatever way the camera looks. The metres are the analysis's own (Scale, below).
  * **The error of up** is in no sigma of the answer. It cancels in a point or a centre taken into
    the map frame as above. It stays in the heights and box axes of the level camera frame, and in
    what a range scan takes for floor or obstacle and at what range.
* **Outputs.** `outputs` chooses any of:
  * `objects` — [`AnalysisObject`]: as map.md §5, plus `bbox_px` and `centre_cam_m`, without
    the map-only fields (`state`, `moved_from_m`, `region`, `supported_by`,
    `inside_of`, `label_scores`, `detection_votes`), which only [`MapObject`] carries;
  * `masks` — implies `objects`: each object also carries `mask`, its pixels in the
    image (`{size: [height, width], counts}`, COCO run-length encoding, column-major, compressed
    string form), ignored pixels removed;
  * `points` — the frame's 3-D points (`float32` xyz), their object ids (`uint32`, 0 = none) and
    `rgb` (`uint8`), each as a base64 array, thinned to the voxel size given;
  * `range_scan` — per bearing in the horizontal plane: `range_m` and `kind`:
    * `obstacle`: the nearest surface within `z_band_m`;
    * `floor_end`: the farthest floor seen, when no obstacle is;
    * `unseen`.

    `z_band_m` is `[bottom, top]` in metres above the floor under the camera, not above the camera.
    That floor is the one the frame shows, else the plane that lies the sent
    `height_above_floor_m` below the camera. With neither, the floor is unknown and every beam is
    `unseen`: a client that sends the camera height always has a floor.
  * `depth` — the frame's depth at the image's size, as a base64 `uint16` array (rows ×
    columns), metres = value × 0.001, 0 = no value (also for a non-finite value), 65 535 beyond
    65.535 m: the input depth when given, else the service's estimate;
  * `depth_sigma` — σ(ln z) per pixel of `depth`, base64 `uint16`, value × 0.001, 0 where `depth`
    is 0, the scale's sigma included.
* **Labels.** `labels` are text prompts with the rules of an update's labels (§3): at
  most 64 entries, each 1–64 characters after trimming, compared as map.md §5 defines; an invalid
  label refuses the request with `invalid_request` (`details.field: "labels"`). Objects are looked
  for by the default vocabulary (`README.md`), the map's vocabulary when `map` is given, and
  `labels`; with `labels_only: true` (default false) by `labels` alone, and `labels_only` without
  `labels`, or with an empty list, is `invalid_request`. An object's `label` is the one it was
  detected as, in the client's form when it equals one of the request's `labels`.
* **Matches.** When `labels` is given, the response carries `matches`, one entry per
  client label in request order: `{label, object_id, score}`, the returned object (score at
  least `min_score`) whose `label` equals that label with the highest `score`, ties broken by
  the lower `id`; `object_id` and `score` are null when no returned object has that label.
  `matches` refers to `objects`, so a request with `labels` returns `objects` even when
  `outputs` does not name it.
* **Camera-frame centre.** Every [`AnalysisObject`] carries `centre_cam_m`, its box
  centre in the camera's optical frame (x right, y down, z forward), in metres at the output's
  scale: `centre_m` is T_level_cam · `centre_cam_m`.
* **Object ids.** Every detection gets an id of that answer alone, from 1 000 000 up, in `objects`
  and in the points' `object_id`: it names no object of a map. `object_id` 0 means no object.
  Points carry non-zero ids only when the request also asks for objects (`objects`, `masks` or
  `labels`).
* **Range-scan bearings.** The scan lists the whole circle, bearings k × `bearing_step_deg` in
  (−180°, 180°]; a bearing outside the camera's view is `unseen`. `bearing_step_deg` is at least
  0.1° (at most 3 600 beams), and `z_band_m`'s top must be above its bottom; otherwise
  `invalid_request`.
  * `bearing_deg` is counter-clockwise from the camera's heading, and `range_m` is measured from
    the camera's position projected on the floor.
* **Scale check.** When the camera gives `height_above_floor_m`, the response carries
  `scale_check`: that height against the one the frame shows, before the sent height rescales it.
  * `sent_height_m`; `model_height_m`, the camera's height above the floor in the frame's own depth;
    `ratio`, the first over the second;
  * `depth_source`: `sensor` with a depth image, else `monocular`, the service's estimate;
  * `floor_inlier_share`: the share of the frame's valid depth pixels that lie on the floor;
  * `floor_tilt_deg`: the angle between that floor and level as the image alone shows it: how far
    the depth and the image disagree on what is level.

  Without a floor in view, `model_height_m`, `ratio` and `floor_tilt_deg` are null and
  `floor_inlier_share` is 0. Absent without a sent height.
* **Beams that are not sure.** A range-scan beam reports a return only when enough pixels hold it (a
  minimum in `README.md`), and none at an edge: of the depth, of the image, of a part without
  depth or of the ignored pixels. Otherwise it is `unseen`, never a short-range `obstacle`. Each beam
  carries `support`, the number of pixels holding its return (for `floor_end`, the beam's floor
  pixels; 0 for `unseen`).
* **Upload.** An analysis stores nothing: only the upload cap applies (`payload_too_large`), not
  the free-disk rule of an update.
* **Scale.** The response carries `scale_source` and `scale_sigma_rel`: `depth` with the frame's
  depth, else `camera_height` when the camera gives its height and the frame shows the floor,
  else `monocular`.

## 8. Expected durations

* **Timings.** `GET /api/health` reports `timings`: the median and p90 seconds of the last 50
  measurements on this machine, as run:
  * per frame: registration, fusion, locate and frame analysis;
  * per request: grid and objects reads.

  Before any measurement, they report the values recorded in `README.md` for this machine,
  marked `source: default`.
* **Job estimates.** A [`Job`] fills `eta_s` from the moment it is queued: the queue ahead plus
  its own predicted registration and fusion.
* **Dry-run estimates.** A [`DryRun`] reports `predicted_s {registration, fusion}` for its frame
  set.

## 9. Errors

* **Error body.** Every error answers an [`ErrorBody`]: `schema`, and `error`, an [`Error`] with:
  * `code`, from a fixed list;
  * `message`, which says what to do;
  * `retryable`;
  * `details`.
* **Error list.**

  | `code` | HTTP | Retryable | When |
  | --- | --- | --- | --- |
  | `invalid_request` | 400 | no | Body or parameter fails validation; `details.field` names it |
  | `invalid_request` | 404 | no | Unknown route |
  | `invalid_request` | 405 | no | Method not allowed on a known route |
  | `camera_conflict` | 409 | no | Camera redefined with other values |
  | `map_not_found`, `job_not_found` | 404 | no | Unknown name or id |
  | `place_not_found` | 404 | no | Delete of a place the map does not hold (§12 only) |
  | `map_replaced` | 409 | no | Write of a place meant for another map than the one that has the name now (§12 only); `details.created_at` is the present map's |
  | `map_unreadable` | 410 | no | The map is stored in a format the service no longer reads (map.md §1): delete it and send its images again |
  | `map_busy` | 409 | yes | Delete during a queued or running job (§5) |
  | `inference_unavailable` | 503 | yes | Inference server down or starting. A retry succeeds only once it runs again, which a crashed one does not do by itself (inference.md, Crash) |
  | `out_of_memory` | 503 | yes | Device memory exhausted; the server recovers |
  | `payload_too_large` | 413 | no | Upload over the cap or the free disk |
  | `internal` | 500 | no | A bug; `details` names the failing stage |

* **Inputs are not errors.** A frame that cannot be used is never an error: it is an input
  status. Exceptions, all `invalid_request`: an image that does not decode or is not its
  camera's size, in locate (§6) and frame analysis (§7), and a name repeated in a locate request.

## 10. Operator reads (O11)

Two reads exist for the operator console ([ui.md](ui.md)). They are reads
like the others: they never wait for an update, never need the inference server, and change
nothing. A service that serves them and the console lists `O11` in `capabilities`.

They are outside the pruning rule of high_level_spec.md §1: the skill reads none of them.
`SKILL.md` does not list them. It carries one line instead, the console's address and link
form (`http://HOST:9091/ui/#map=<name>`, ui.md §3), so the skill can tell its user
where to look at the map.

* **Map list.** `GET /api/maps` answers [`Maps`]: every map that has a commit,
  ascending by name, each as a [`MapEntry`]:

  | Field | Meaning |
  | --- | --- |
  | `name` | The map's name. |
  | `created_at`, `updated_at` | The instants of its first and last commits (map.md §2). |
  | `frames`, `objects` | The numbers of its keyframes and of its objects, `struck` records left out (map.md §5), as in the map summary. |
  | `running_job` | As the map summary's. |
  | `active_jobs` | The map's queued and running jobs. |

  * Its time does not grow with the maps' sizes.
  * A data folder without maps answers an empty list, not an error.
  * A map whose first job has not committed is not listed: its job is in the job list.
  * An entry carries no map-frame metres, so no scale; the map summary has it.
  * There is no paging.
* **Job list.** `GET /api/jobs?map=<name>&limit=<n>` answers [`Jobs`]: the jobs the service
  still keeps (§4), queued and running ones included, newest `created_at` first.
  * `map` keeps one map's jobs. A name that is not a valid map name (§2) is `invalid_request`; a
    valid name with no job, or of a map that does not exist, answers an empty list.
  * `limit` (default 50, at most 500) caps the list, and `truncated` says whether it did.
  * Each [`JobEntry`] is the job without its `inputs`, `quality`, `focal_warnings`,
    `scale_source`, `scale_sigma_rel` and `timings_s`: `job_id`, `map`, `state`, `progress`,
    `eta_s`, `created_at`, `ended_at`, `updated_at`, and:

    | Field | Meaning |
    | --- | --- |
    | `frames` | The number of frames the request sent. |
    | `statuses` | `{registered, provisional, rejected}`: how many of its inputs have each status. Null until the job has `inputs`. |
    | `accepted`, `failed_checks` | The job's `quality.accepted` and `quality.failed_checks`; null and empty until the job has `quality`. |
    | `error_code` | The job's `error.code`, or null. |

  * The whole job is `GET /api/jobs/{id}`.
  * The jobs of a deleted map stay listed until their time passes.

## 11. Examples

The rules are those of the sections named; the examples add none. They use the 13 photos of
`examples/office_sequence`, one camera, here called by their place in name order.
A white cup stands on the window sill in photos 1–4. Photos 12 and 13 show the same place without
it, and no other object was moved.

1. **Make a map, then update it** (§4; map.md §3, §5).
   * `POST /api/maps/office/updates` with photos 1–9 makes the map. Once the job has committed, the
     objects read holds the cup, `confirmed`.
   * The same request with photos 10–13 updates it. Once that job has committed:
     * the map has a later `updated_at` and 13 keyframes;
     * the cup is `struck`: no point of the map carries its id, the summary does not count it, and
       the next update that commits drops its record;
     * the other objects photos 1–9 showed keep their ids.
   * Photos 10–13 sent one per update remove the cup too, at the latest with photo 13: after photo
     12, it is the second that shows the cup's place empty. The cup is then no object of the map:
     its record is `struck`, or already dropped when an earlier of these updates struck it.
2. **The cameras of an update's images** (§4, Inputs). The second job's `inputs` holds four
   entries, one for each of photos 10–13 in the order sent, each with its `camera_id`, its `status`
   and, unless `rejected`, its `T_map_cam` and sigmas. No entry is about photos 1–9. An update of
   one image has one entry.
3. **The cameras of images, with the map left as it is** (§6). `POST /api/maps/office/locate` with
   photos 12 and 13, sent between the two updates, answers `frames` with two entries in the order
   sent, each `located` with its `T_map_cam` and sigmas. No job is made; `updated_at`, the
   keyframes and the objects stay as they were, so the cup is still in the map. With
   `update_map: true` the answer is the same plus `job`, an update as in 1 and 2.

## 12. Places (O12)

A **place** is a named spot that a client writes on a map for other clients to read: a
thing it confirmed, or a room. The service stores it and uses it for nothing; it never makes,
judges, changes or removes one by itself.

* **Read.** `GET /api/maps/{name}/places` answers [`Places`]: the map's `created_at`,
  `updated_at` and scale, and `places`, the map's [`Place`] records ascending by `id`.
  The places are those of the map its `created_at` names, also when that map is deleted or made
  again meanwhile.
* **Write.** `PUT /api/maps/{name}/places/{id}` with a [`PlaceWrite`] makes the place of that id,
  or replaces it whole: a field left out is empty afterwards, whatever it was. It answers `200` with
  the [`Place`] as written.
  * The client chooses the `id`; it has the form of a map name (§2) and is matched exactly.
  * Of two writes of one id the later one wins. Writes of different ids never undo each other.
* **Delete.** `DELETE /api/maps/{name}/places/{id}` answers `204`, or `place_not_found` when the
  map holds no place of that id. It acts on the map that has the name when it arrives.
* **Fields.**

  | Field | In a write | Meaning |
  | --- | --- | --- |
  | `map_created_at` | required | The `created_at` of the map the place is meant for, character for character as the service gave it (map summary, map list or `Places`). Only in a write. |
  | `name` | required | The place's name, 1–200 characters. |
  | `kind` | required | `thing` or `room`. |
  | `position_m` | required | `[x, y, z]`, map frame. |
  | `other_names` | optional, else `[]` | Other names for it, a list of texts. |
  | `size_m` | optional, else null | `[x, y, z]`, each above 0; refused for a `room`. |
  | `stand` | optional, else null | `{position_m: [x, y], yaw_deg}`: where a robot stood when it confirmed the place, and its heading, counter-clockwise from +x. It says where the robot was, not a camera: it is no camera pose (high_level_spec.md §5). |
  | `route_m` | optional, else null | `[[x, y], ...]`: the way it was reached, in order. |
  | `confirmed_by`, `robot` | optional, else null | Texts of the client's own. |
  | `id`, `created_at`, `updated_at` | refused | Only in a [`Place`]: its id, and the instants of its first and its last write, UTC to the millisecond. A replacement keeps `created_at`; only a write changes `updated_at`. |

  A [`Place`] has every field of the table but `map_created_at`. Its values are the client's own,
  as sent: the service gives them no uncertainty, and the answer to a write carries no scale. A
  position keeps its meaning, since neither the map frame nor the map's scale ever changes
  (map.md §1).
* **The map must be the one meant.** A place never creates a map (`map_not_found`). When
  `map_created_at` is not the present map's `created_at`, the write is refused with `map_replaced`,
  whose `details.created_at` is the present one. This holds up to the instant the place is stored:
  a write that meets a deletion of the map never lands on a map made again under the name. On a map
  in an earlier format the three requests answer `map_unreadable` (map.md §1).
* **Refused writes.** Any other fault of a write is `invalid_request`, its `details.field` the
  field at fault (e.g. `stand.yaw_deg`): an unknown field, a value outside the table, more route
  points than the limit (`route_m`), or a new place on a map that holds the most it may (`id`).
  The limits are constants in `README.md`, 1 000 route points a place and 1 000 places a map; so is
  the cap on the body of a write (`payload_too_large`). A refused write changes nothing.
* **Which error.** The first that applies, on a write and a delete alike: the form of the map name
  and then of the `id` (`invalid_request`, `details.field` `name` or `id`); the body
  (`payload_too_large`, `invalid_request`); the map (`map_not_found`, `map_unreadable`);
  `map_replaced`; then the limit of places, or `place_not_found`.
* **No job.** A write or a delete is no update (map.md §2, Places): it changes no frame, object or
  grid and not the map's `updated_at`, so two `Places` with the same `updated_at` may differ in
  their places. None of the three requests waits for a job, is refused because of one, or needs the
  inference server.
* **Time.** On the serving machine, on a map of 300 keyframes and 1 000 places, also while an update
  runs, a write, a delete or a read answers within 0.2 s (median) with routes of 10 points on average.
  Longer routes take longer to read.
