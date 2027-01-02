---
name: oh-my-slam
description: "Short reference of the oh-my-slam HTTP API (schema oms/5.0) for the robot-guide skill's client: update jobs (and dry runs) that build a map from camera images alone, per-frame status and pose and the quality gate; the map summary, objects and support surfaces, navigation grid, points near a place and bird's-eye image, each from the map's current state; locating frames with uncertainty and ambiguity, and adding them to the map when asked; analysing one frame without changing a map (objects, the best match per label, image masks, points, a range scan); the places robots leave on a map for each other by name (things, rooms); a label of the client's own on an object; health and timings."
---

# oh-my-slam API

Generated from the API definitions (`python -m oh_my_slam.service.skill`); never edit it by hand. The full contract is `GET /api/openapi.json` (OpenAPI 3.1, its schemas those of `specs/api.schema.json`) and `specs/api.md`.

* Service: `server.sh` on port 9091, every route under `/api/`, reachable from the LAN.
* Every JSON body carries `schema` (`oms/5.0`); units are metres, degrees and seconds; `T_a_b` is the 4x4 row-major pose of b in a; the map frame has z up.
* Implemented groups (`GET /api/health` → `capabilities`): O1, O2, O3-jobs, O4, O5, O6, O7, O8, O9, O10, O11, O12, O13. Refuse what is missing instead of calling it.
* Errors answer `{schema, error: {code, message, retryable, details}}`; a frame that cannot be used is an input status, never an error; but locate and frame analysis answer `invalid_request` for an image that does not decode or is not its camera's size, and locate for a repeated frame name.
* A map has one current state, which each commit replaces as a whole; every read answers from the state current as it arrives. `updated_at` names it: two answers with the same one come from the same state, another one tells that the map changed (a committed job gives the one it made). Another `created_at` tells that the map was deleted and made again: positions and ids kept from the old one are void.
* Operator console (O11): a person can look at a map at `http://HOST:9091/ui/#map=<name>`; give your user that link to show what the robot acts on. The operator can also create, update and delete maps and cancel jobs there, so a map or a job of yours may be gone (`map_not_found`, `cancelled`).

## Endpoints

| Route | Groups | Purpose | Body | Response | Query |
| --- | --- | --- | --- | --- | --- |
| `GET /api/health` | base | Service, inference server and lane states |  | 200 [`Health`] |  |
| `GET /api/openapi.json` | base | This API (OpenAPI 3.1) |  | 200 |  |
| `POST /api/maps/{name}/updates` | O1, O4, O10 | Start an update job (creates the map); with dry_run=1, check the frames and write nothing | [`UpdateRequest`] (multipart: part `request` + file parts) | 202 [`Job`], 200 [`DryRun`] | `dry_run` |
| `GET /api/jobs/{id}` | O3, O3-jobs | Job state and result |  | 200 [`Job`] | `wait_s` |
| `DELETE /api/jobs/{id}` | O3, O3-jobs | Cancel a job and answer it: a queued one ends cancelled at once, a registering one at its next checkpoint, committing nothing; once it commits, or after it ended, a cancel changes nothing |  | 200 [`Job`] |  |
| `GET /api/maps/{name}` | O1 | Map summary; updated_at, the instant of its last commit, names the state every read answers from |  | 200 [`MapSummary`] |  |
| `GET /api/maps/{name}/objects` | O8 | Object records and support surfaces |  | 200 [`Objects`] |  |
| `GET /api/maps/{name}/grid` | O6 | Navigation grid |  | 200 [`Grid`] | `cell_m`, `z_min`, `z_max`, `footprint_radius_m`, `blind_disc`, `height_cap_m` |
| `GET /api/maps/{name}/points` | O6 | Fused points inside a box |  | 200 [`Points`] | `min`, `max`, `voxel_m`, `max_points` |
| `GET /api/maps/{name}/birdseye.png` | O1 | Bird's-eye image: the cloud and the objects' footprints with their ids, seen from above, no camera drawn; its text metadata records updated_at and pixel_to_map |  | 200 `image/png` |  |
| `GET /api/maps/{name}/birdseye` | O1 | The bird's-eye image's metadata: size, pixel_to_map and the map's scale_sigma_rel |  | 200 [`Birdseye`] |  |
| `POST /api/maps/{name}/locate` | O5 | Locate frames in the map; the map does not change, unless update_map is true: then an ordinary update with the same frames is queued too, and the answer carries its job | [`LocateRequest`] (multipart: part `request` + file parts) | 200 [`Locate`] |  |
| `DELETE /api/maps/{name}` | O2 | Delete the map; map_busy while a job of the map is queued or running (never cancels a job) |  | 204 |  |
| `PUT /api/maps/{name}/objects/{id}/label` | O13 | Give an object a label of the client's own (client_label), in place of the one it had; the model's label stays. It waits for no job and makes a new updated_at | [`ObjectLabelWrite`] (JSON) | 200 [`ObjectLabels`] |  |
| `GET /api/maps/{name}/places` | O12 | The map's places: the things and rooms clients wrote on it for each other, each as it was sent |  | 200 [`Places`] |  |
| `PUT /api/maps/{name}/places/{id}` | O12 | Write a place, or replace it whole (a field left out is empty afterwards); no job, and updated_at stays. A map holds at most 1000 | [`PlaceWrite`] (JSON) | 200 [`Place`] |  |
| `DELETE /api/maps/{name}/places/{id}` | O12 | Delete a place |  | 204 |  |
| `POST /api/frames/analyse` | O7 | Analyse one frame, no map change (O7): objects (with labels, the best match per client label), image masks, points, a range scan, depth and its sigma, in the level camera frame (T_level_cam) | [`AnalyseRequest`] (multipart: part `request` + file parts) | 200 [`Analysis`] |  |

Groups are those of `capabilities` (base: always served). A non-dry update is O1 and answers O4 statuses in `inputs[]`; its job, polled and cancelled through `/api/jobs/{id}`, is O3, which O3-jobs serves in full; `accept_if` is O9 and `?dry_run=1` O10. Locate's `update_map` needs the update's groups too.

An update answers `202` with a job (`Location: /api/jobs/{id}`); poll it with `?wait_s=30` until `state` is `committed`, `rejected`, `cancelled` or `failed`. `inputs[]` gives each frame's `status`, `reason`, `T_map_cam` and sigmas; `quality` the residuals and the gate. Every image sent has its own entry, in the order sent, and its camera's pose unless it is `rejected`. Send the images of one camera in the order they were taken: in the map a later one wins, and the operator's console draws each camera at the last of its placed images.

The latest images win. An object they show gone from its place (two of them at least, in one update or several) is `struck` in `GET /api/maps/{name}/objects`: it is no longer in the map, its points and its obstacle are gone, `objects` in the map's summary does not count it, and the next update drops the record. Do not act on a `struck` object.

No request says where a camera or the robot is, nor how it moved: such a field is `invalid_request`. The images alone place each frame in the map's own frame, which is not your odometry's; `T_map_cam` in `inputs[]` and in a locate's answer tells where the camera stood. An image that shares nothing with the map is `rejected` with `no_overlap` and nothing of it is stored: go back to what the map holds, send images that overlap from there on, then send it again. A map's first update keeps its first image in name order and those tied to it: give the first name to the image that most others overlap. It also fixes the map's size for good, which is an estimate from the images: `scale_sigma_rel` says how rough its metres are. z = 0 is the height of the first image's camera; the floor is at `floor_z_m`.

`GET /api/maps/{name}/grid`: free means free at the map's floor, `floor_z_m`. A robot that stands on something higher, such as a table, must not take it as safe to drive, and the edge of what it stands on may not be marked as a drop.

```sh
curl -s http://HOST:9091/api/maps/home/updates \
  -F 'request={"cameras":{"head":{"fx":525,"fy":525,"cx":320,"cy":240,"width":640,"height":480}},"frames":[{"name":"f0","image":"f0","camera_id":"head"},{"name":"f1","image":"f1","camera_id":"head"}]};type=application/json' \
  -F f0=@f0.jpg -F f1=@f1.jpg
curl -s 'http://HOST:9091/api/jobs/JOB_ID?wait_s=30'
```

`POST /api/maps/{name}/locate` gives each frame's pose in the map (`frames[]`, with its sigmas and `ambiguity`), one entry per image in the order sent, and leaves the map as it is: use it to ask where one or several images were taken. `update_map` is for you and for the operator's console alike; you need not use it. With `update_map: true` locate also queues an ordinary update with the same frames, those it rejected included: the answer's `job` is that update, to poll as any other; its `inputs[]` give each frame's status and committed pose.

```sh
# where two images were taken, the map unchanged (cameras the map knows need not be sent)
curl -s http://HOST:9091/api/maps/home/locate \
  -F 'request={"frames":[{"name":"q1","image":"q1","camera_id":"head"},{"name":"q2","image":"q2","camera_id":"head"}]};type=application/json' \
  -F q1=@q1.jpg -F q2=@q2.jpg
```

`POST /api/frames/analyse` analyses one frame and changes nothing: `outputs` chooses `objects`, `masks`, `points`, `range_scan`, `depth` and `depth_sigma`; `labels` are text prompts, and `matches` then names the best object of each (`object_id` null when none). Outputs are in the level camera frame: the camera at the origin, z up, +x its heading; `T_level_cam` is the camera's pose in it. To bring an output into the map, locate the same image and apply `T_map_cam` x inverse(`T_level_cam`). `map` gives the camera of a `camera_id` and its labels, nothing else; the object ids (from 1 000 000) name no object of a map. Every object also has `centre_cam_m`. A depth image gives true metres (`scale_source: depth`); without one they are an estimate. Each range-scan beam has `support`, its pixels; one that no supported pixel holds is `unseen`, and so is every beam when the image shows no floor. `depth_sigma` is sigma(ln z) per pixel (x 0.001).

```sh
curl -s http://HOST:9091/api/frames/analyse \
  -F 'request={"image":"f0","camera_id":"head","map":"home","outputs":["objects","range_scan"],"labels":["red mug"]};type=application/json' \
  -F f0=@f0.jpg
```

`PUT /api/maps/{name}/objects/{id}/label` gives an object a label of your own, `client_label`, beside the model's `label`: every client reads it, an object it calls a door is a passage's leaf, and the next updates look for it. It waits for no job; `map_created_at` works as in the write of a place (below).

```sh
curl -s -X PUT http://HOST:9091/api/maps/home/objects/7/label \
  -H 'content-type: application/json' \
  -d '{"map_created_at":"2026-12-28T10:00:00.000Z","label":"blue mug"}'
```

`GET /api/maps/{name}/places` lists what robots left on the map for each other: things they confirmed and rooms, by name, each with its position and, when given, where the robot stood (`stand`) and how it got there (`route_m`). Read it before you search for a thing. `PUT /api/maps/{name}/places/{id}` writes one, replacing the whole place of that id; `map_created_at` is the map's `created_at` your positions belong to, and `map_replaced` tells that the map was made again since: they are void. The service keeps a place as it was sent and judges none: whether a thing is still there is yours to check, and yours to delete.

```sh
curl -s -X PUT http://HOST:9091/api/maps/home/places/freezer \
  -H 'content-type: application/json' \
  -d '{"map_created_at":"2026-12-28T10:00:00.000Z","name":"freezer","kind":"thing","position_m":[2.1,0.4,0.9],"stand":{"position_m":[1.2,0.4],"yaw_deg":0}}'
```

## Errors

| `code` | HTTP | Retryable |
| --- | --- | --- |
| `invalid_request` | 400 | no |
| `camera_conflict` | 409 | no |
| `map_not_found` | 404 | no |
| `job_not_found` | 404 | no |
| `place_not_found` | 404 | no |
| `object_not_found` | 404 | no |
| `map_replaced` | 409 | no |
| `map_unreadable` | 410 | no |
| `map_busy` | 409 | yes |
| `inference_unavailable` | 503 | yes |
| `out_of_memory` | 503 | yes |
| `payload_too_large` | 413 | no |
| `internal` | 500 | no |
