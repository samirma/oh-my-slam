---
name: oh-my-slam
description: "Short reference of the oh-my-slam HTTP API (schema oms/2.26) for the robot-guide skill's client: update jobs (and dry runs) that build an anchored map from camera frames with pose priors, per-frame status and the quality gate; the map summary, objects and support surfaces, navigation grid, points near a place and bird's-eye image of any kept version; locating frames with uncertainty and ambiguity, and adding them to the map when asked; analysing one frame without changing a map (objects, the best match per label, image masks, points, a range scan); health and timings."
---

# oh-my-slam API

Generated from the API definitions (`python -m oh_my_slam.service.skill`); never edit it by hand. The full contract is `GET /api/openapi.json` (OpenAPI 3.1, its schemas those of `specs/api.schema.json`) and `specs/api.md`.

* Service: `server.sh` on port 9091, every route under `/api/`, reachable from the LAN.
* Every JSON body carries `schema` (`oms/2.26`); units are metres, degrees and seconds; `T_a_b` is the 4x4 row-major pose of b in a; the map frame has z up.
* Implemented groups (`GET /api/health` → `capabilities`): O1, O2, O3-jobs, O4, O5, O6, O7, O8, O9, O10, O11. Refuse what is missing instead of calling it.
* Errors answer `{schema, error: {code, message, retryable, details}}`; a frame that cannot be used is an input status, never an error; but locate and frame analysis answer `invalid_request` for an image that does not decode or is not its camera's size, and locate for a repeated frame name.
* Operator console (O11): a person can look at a map at `http://HOST:9091/ui/#map=<name>&version=<n>` (`version=latest` follows the newest); give your user that link to show what the robot acts on. The operator can also create, update and delete maps and cancel jobs there, so a map or a job of yours may be gone (`map_not_found`, `cancelled`).

## Endpoints

| Route | Groups | Purpose | Body | Response | Query |
| --- | --- | --- | --- | --- | --- |
| `GET /api/health` | base | Service, inference server and lane states |  | 200 [`Health`] |  |
| `GET /api/openapi.json` | base | This API (OpenAPI 3.1) |  | 200 |  |
| `POST /api/maps/{name}/updates` | O1, O4, O10 | Start an update job (creates the map); with dry_run=1, check the frames and write nothing | [`UpdateRequest`] (multipart: part `request` + file parts) | 202 [`Job`], 200 [`DryRun`] | `dry_run` |
| `GET /api/jobs/{id}` | O3, O3-jobs | Job state and result |  | 200 [`Job`] | `wait_s` |
| `DELETE /api/jobs/{id}` | O3, O3-jobs | Cancel a job and answer it: a queued one ends cancelled at once, a registering one at its next checkpoint, committing nothing; once it commits, or after it ended, a cancel changes nothing |  | 200 [`Job`] |  |
| `GET /api/maps/{name}` | O1 | Map summary |  | 200 [`MapSummary`] | `version` |
| `GET /api/maps/{name}/versions` | O2 | Kept versions (O2): each with its kind, job and counts; takes no ?version (400 invalid_request, details.field version) |  | 200 [`Versions`] |  |
| `POST /api/maps/{name}/revert` | O2 | Commit a copy of a kept version (O2) as a new version, and answer its summary; map_busy while a job of the map is registering or fusing, never for queued ones, which then start from it; keeps the camera registry and object ids, reuses the target's derived reads | [`RevertRequest`] (JSON) | 200 [`MapSummary`] |  |
| `GET /api/maps/{name}/objects` | O8 | Object records and support surfaces |  | 200 [`Objects`] | `version` |
| `GET /api/maps/{name}/grid` | O6 | Navigation grid |  | 200 [`Grid`] | `version`, `cell_m`, `z_min`, `z_max`, `footprint_radius_m`, `blind_disc`, `height_cap_m` |
| `GET /api/maps/{name}/points` | O6 | Fused points inside a box |  | 200 [`Points`] | `version`, `min`, `max`, `voxel_m`, `max_points` |
| `GET /api/maps/{name}/birdseye.png` | O1 | Bird's-eye image: the cloud and the objects' footprints with their ids, seen from above, no camera drawn; its text metadata records map_version and pixel_to_map |  | 200 `image/png` | `version` |
| `GET /api/maps/{name}/birdseye` | O1 | The bird's-eye image's metadata: size, pixel_to_map and the version's scale_source and scale_sigma_rel |  | 200 [`Birdseye`] | `version` |
| `POST /api/maps/{name}/locate` | O5 | Locate frames in the map; the map does not change, unless update_map is true: then an ordinary update with the same frames is queued too, and the answer carries its job | [`LocateRequest`] (multipart: part `request` + file parts) | 200 [`Locate`] |  |
| `DELETE /api/maps/{name}` | O2 | Delete the map and its versions; map_busy while a job of the map is queued or running (never cancels a job) |  | 204 |  |
| `POST /api/frames/analyse` | O7 | Analyse one frame, no map change (O7): objects (with labels, the best match per client label), image masks, points, a range scan, depth and its sigma, in the map frame (map and T_map_cam), the pose's own frame (T_map_cam alone) or a gravity-aligned camera frame; frames[] adds motion stereo (baseline scale) | [`AnalyseRequest`] (multipart: part `request` + file parts) | 200 [`Analysis`] |  |

Groups are those of `capabilities` (base: always served). A non-dry update is O1 and answers O4 statuses in `inputs[]`; its job, polled and cancelled through `/api/jobs/{id}`, is O3, which O3-jobs serves in full; `accept_if` is O9 and `?dry_run=1` O10. Locate's `update_map` needs the update's groups too.

An update answers `202` with a job (`Location: /api/jobs/{id}`); poll it with `?wait_s=30` until `state` is `committed`, `rejected`, `cancelled` or `failed`. `inputs[]` gives each frame's `status`, `reason`, `T_map_cam` and sigmas; `quality` the residuals and the gate, and `scale_check`, the sent camera heights against the frames' own floor heights (ratio near 1: they agree).

The priors of a map's first update must be level (z up, against gravity). When the photos show otherwise the job is `rejected` with `priors_not_level` and no map is made: `quality.prior_gravity` gives the angle, the limit and the measured up to correct the poses with; a dry run tells it beforehand.

```sh
curl -s http://HOST:9091/api/maps/home/updates \
  -F 'request={"cameras":{"head":{"fx":525,"fy":525,"cx":320,"cy":240,"width":640,"height":480}},"frames":[{"name":"f0","image":"f0","camera_id":"head","prior":{"trust":"metric","T_map_cam":[[0,0,1,0],[-1,0,0,0],[0,-1,0,0.5],[0,0,0,1]],"sigma_pos_m":0.02,"sigma_rot_deg":1}}]};type=application/json' \
  -F f0=@f0.jpg
curl -s 'http://HOST:9091/api/jobs/JOB_ID?wait_s=30'
```

`POST /api/maps/{name}/locate` gives each frame's pose in the map (`frames[]`, with its sigmas and `ambiguity`) and leaves the map as it is. `update_map` is for you and for the operator's console alike; you need not use it. With `update_map: true` (never with `version`) locate also queues an ordinary update with the same frames, those it rejected included: the answer's `job` is that update, to poll as any other; its `inputs[]` give each frame's status and committed pose.

`POST /api/frames/analyse` analyses one frame and changes nothing: `outputs` chooses `objects`, `masks`, `points`, `range_scan`, `depth` and `depth_sigma`; `labels` are text prompts, and `matches` then names the best object of each (`object_id` null when none). Outputs are in the map frame with `map` and `T_map_cam` (`frame: map`, detections of map objects carry their ids), in the pose's own frame with `T_map_cam` alone (`client`), else in a gravity-aligned camera frame (`gravity_camera`); every object also has `centre_cam_m`. Outside the map frame, a camera with `height_above_floor_m` gets `scale_check`: that height against the camera's height above the frame's own floor plane in its raw depth (`floor_tilt_deg`: that floor's tilt from the up axis). With `T_map_cam` the pose's up axis is the horizontal: a monocular floor tilted beyond 3 x `sigma_tilt_deg` (default 2) is turned onto it. Each range-scan beam has `support`, its pixels; one that no supported pixel holds is `unseen`. `frames` (at most 4: other images of the same camera, each with `T_ref_frame`, its pose in the reference's optical frame, and `sigma_pos_m`, `sigma_rot_deg`) adds motion stereo: the poses are refined on the images (never their length |t|), every output uses the depth fitted to the triangulated points, `motion.frames[]` gives each frame's `status`, and a frame whose |t| is known to 10 % gives `scale_source: baseline`; with a camera height, `baseline_check` compares the two scales and falls back to the height's. `depth_sigma` is sigma(ln z) per pixel (x 0.001).

```sh
curl -s http://HOST:9091/api/frames/analyse \
  -F 'request={"image":"f0","camera_id":"head","map":"home","outputs":["objects","range_scan"],"labels":["red mug"]};type=application/json' \
  -F f0=@f0.jpg
```

## Errors

| `code` | HTTP | Retryable |
| --- | --- | --- |
| `invalid_request` | 400 | no |
| `camera_conflict` | 409 | no |
| `map_not_found` | 404 | no |
| `job_not_found` | 404 | no |
| `version_gone` | 410 | no |
| `map_busy` | 409 | yes |
| `inference_unavailable` | 503 | yes |
| `out_of_memory` | 503 | yes |
| `payload_too_large` | 413 | no |
| `internal` | 500 | no |
