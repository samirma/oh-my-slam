# Map model

Part of the [high-level specification](../high_level_spec.md) (§5). Field names refer to
[api.schema.json](api.schema.json).

## 1. Anchored map frame (O1)

* **Fixed once.** The map frame is fixed by the first committed update. It never moves or turns
  afterwards, and no update moves a camera the map already holds, also when its images close a loop.
* **How it is fixed.** By one image of that update: the first, in name order, that can be used (api.md
  §4). It is `registered` whether or not another image overlaps it.
  * The origin, and so z = 0, is its optical centre.
  * +z is up (Up, below).
  * +x is that camera's heading (high_level_spec.md §3).
* **Name order** is the natural order of the names: a run of digits compares as a number and comes
  before any other character, and other characters compare by their code, so `f2` comes before
  `f10`. Names alike in this order (`f2`, `f02`) go by the codes of all their characters.
* **One connected map.** Only its images decide whether a frame is in the map, and where. A frame is
  in the map only when its images tie it, directly or through other registered frames, to the frame
  that fixed the map frame. Any other frame is `rejected`.
  * A camera that turns on the spot is placed like any other, in a first update too.
  * What stays fixed in the image while the camera turns, such as the robot's own body, does not
    decide where a frame is placed.
  * Which frames are placed, and where, does not depend on their order in the request, two frames of
    the same name (api.md §4, `duplicate`) and frames that contradict each other (§3) apart.
  * **Repeated floor texture** (planks, tiles, carpet) alone never places a frame, in an update or a
    locate: the frame is `rejected` `no_overlap`. A pose that rests mostly on such texture is not
    given as sure: its sigmas, or in a locate its `rivals`, cover the other places that fit.
  * **Limit.** Other repeated or symmetric content (a patterned wall, rooms alike) can make images
    agree on a wrong place. This is not always detected: a frame can then be committed at a wrong
    position.
* **Up.** +z is within 5° of the true up when the first update meets these conditions, whatever the
  order of the names in which it meets them:
  * every image shows one and the same level surface, such as the floor or a table top, over at least a
    third of all its pixels. An ignored pixel does not count as that surface;
  * at least 6 frames are registered, and at least 3 of them look at that surface at an elevation of
    55° to 65°, both included: the angle between the viewing direction and the surface, 90° being
    straight down;
  * steps of at most 30° in viewing direction, from one registered frame to another, join all of them.
* **Scale.** A map has one scale, the same everywhere in it. The first update fixes it with its
  `scale_sigma_rel`, and neither changes afterwards. The size of a new map is the service's own
  estimate from the images.
* **`scale_sigma_rel`** is the one-sigma relative uncertainty of the map's size: the relative error of
  any horizontal distance, in every direction, stays within 3 × `scale_sigma_rel`.
* **Maps of earlier versions.** The service reads the maps made since oms/4.0. Such a map keeps its
  frame, its scale and its own `scale_sigma_rel`, and is read, updated and located in like any other.
  A map in an older format is not opened, converted or rebuilt: every read, update, dry run, locate
  and frame analysis on it answers `map_unreadable` (api.md §9). It stays listed and can be deleted.

## 2. Map state (O2)

* **State.** A map has one current state, which each commit replaces as a whole: its registered
  frames (its **keyframes**), points, objects, grid, scale and label vocabulary. The camera poses of
  its frames are internal (high_level_spec.md §5, Camera poses). Nothing of a rejected frame is kept.
* **Ignored pixels.** A pixel in the union of the camera's ignore mask and the frame's own mask
  contributes nothing anywhere: not to where a frame is placed, to the points, the grid, the floor or
  the scale, to an object, its votes or its extent, nor to a check of the frame.
  * A detection that lies mostly in ignored pixels (a share in `README.md`) is dropped.
  * A view where an object lies mostly in ignored pixels, by the same share, is not a view of it.
* **`updated_at`.** The instant of the map's last commit, in UTC to the millisecond. It strictly
  increases from commit to commit of a map, whatever the clock does. So two answers about a map with
  the same `updated_at` come from the same state, and another one tells that the map changed.
  Nothing else numbers or names a state. `created_at` is the instant of the map's first commit:
  another value tells that the map was deleted and made again.
* **Reads.** A read, a locate and a dry run answer from the state that is current when the request
  arrives, whole, however many commits happen meanwhile, and name it in `updated_at`.
* **Commits.** A commit is atomic: a service stopped or killed at any point of it restarts with the
  old state or the new one, never a mixture. A dry run, and a job that ends without a commit, leave
  the state exactly as it was.
* **Storage.** Only the current state is kept: the space of a replaced one is freed once no running
  read or job uses it, at the latest when the service next starts.
* **Places** (O12). What clients write on the map for each other (api.md §12) is stored with the
  map, as sent, and is no part of its state. Writing or deleting a place is no commit, and no commit
  changes, moves or drops one: places last, over restarts too, until a client deletes them or the
  map is deleted; a map made again under the name begins with none. A service stopped or killed at
  any point of a write restarts with the places as before it or as after it.
* **Client labels** (O13). Writing the `client_label` of an object (api.md §13) is a commit, but no
  update. It changes at once that label, the map's label vocabulary (§5), and the passages and regions
  of the grid (§6) with what refers to them, and nothing else: no object's `label` changes before the
  next update. One written while an update runs is also in the state that the update commits.
* **Ids.** Object ids and surface ids are unique over the map's life and never reused. A camera id,
  once defined by a commit, stays known with its values and is never freed.

## 3. Update jobs (O3)

With `O3-jobs` a job commits once, at the end, and `registering` includes fusion. The provisional
frames, the `fusing` state and its commits, and a cancel during fusion apply only once `O3` itself is
claimed (high_level_spec.md §12).

An update request is validated synchronously and refused at once if it is invalid. Otherwise it
becomes a job with a `job_id`. A job goes through these states:

| State | Meaning |
| --- | --- |
| `queued` | Waiting for the map's earlier jobs. |
| `registering` | Places the new frames in the map and makes the quality report. If the gate (§4) passes, the frames are committed as provisional, and the reads answer with them from then on. |
| `fusing` | Adds their points, free space and objects. While it lasts longer than the interval in `README.md` (default 10 s), it commits at that interval, so the grid and objects grow during fusion. It commits again when fusion ends. |
| `committed` | Done: its last commit is made. |
| `rejected` | The gate or a hard limit failed (§4). Nothing was committed, and `quality` states why. |
| `cancelled` | Cancelled by `DELETE /api/jobs/{id}`, see below. |
| `failed` | Ended by an error. Whatever was committed stays as is; `error` says what happened. |

* **Cancel.**
  * A job cancelled while `queued` or `registering` commits nothing.
  * A job cancelled during fusion keeps what it has committed. Its frames stay provisional, and
    the next job fuses them.
* **Progress.** Each job reports `progress` (0–1) for its current phase and `eta_s`.
* **What ends a job.** A client disconnect never ends a job; a cancel, an error or a stop of
  the service does. A job still running when the service stops is `failed` on restart.
* **A later observation wins** (C13). A later job wins over an earlier one, and within one job a
  later frame over an earlier one, in request order. Capture timestamps are not used.
  * What a later image sees through is removed from the points and the grid, and the surface behind it
    takes its place. When an object counts as gone is decided by §5 (Movement and removal).
  * Where the images of a new frame tie it to the map but contradict other stored frames, on where
    things are or on how the cameras are turned, the new frame is placed all the same, and the map
    shows what it shows. Where the frames it ties to contradict each other, all those that agree go
    together, and the group with the newest frame gives its place; a frame that no other agrees with
    comes after every group, the newest first. Frames of one update that contradict each other count
    the same way, the later in the request as the newer.
  * A difference within the uncertainty of the two observations is no change.
* **Split updates.** Mapping one sequence in one job, or split across several in the same order,
  gives the same objects within the evaluator's targets: the objects of each split run are
  judged against the one-job run's (`objects.centre_error` and `objects.label_agreement`,
  after the similarity the evaluator fits on the camera centres the two runs answered for the
  same images), and each run's own map frame stays within `frame.shift` over each of its
  updates.

## 4. Quality report and gate (O9)

* **The quality report.** Every job whose frames were judged, a rejected one included, and every
  successful dry run reports `quality`. It is null when the job failed or was cancelled before that.
  * `gauge_shift`: how far the update moves the map: the median translation (m) and rotation (deg)
    of the cameras the map held before it. Null on a map's first update;
  * `previous_residuals`: the same movement per camera, median and largest, with the number of
    cameras;
  * `max_displacement_m` and `max_displacement_deg`: the largest distance and angle, over the
    update's registered frames, between the committed pose and the one the frame's images alone give.
    A frame whose images do not fix its distance counts only in the angle; null when there is no
    frame to count;
  * `rejected_share`: inputs rejected over inputs sent;
  * `low_confidence_share`: the share of the registered inputs whose pose sigma exceeds the
    threshold in `README.md`;
  * `accepted`, and `failed_checks`, the checks that failed.
* **The gate.** The request option `accept_if {max_residual_m, max_gauge_shift_m,
  max_displacement_m, max_displacement_deg, max_rejected_share}` is evaluated before anything is
  committed:
  * `max_residual_m` gates `previous_residuals.max_m`, `max_gauge_shift_m` the translation of
    `gauge_shift`, and each other option the field of its name;
  * a null value passes, and a field left out applies no check;
  * a job that fails a check, the hard limit included, is `rejected`, with `accepted` false and the
    check in `failed_checks`.
* **Hard limit.** With or without `accept_if`, an update that registers no frame fails the check
  `hard_limit`.

## 5. Objects (O8)

Each object record [`MapObject`] has the fields below; frame analysis returns the subset
[`AnalysisObject`] (api.md §7). Every field is present in an objects read, except `label_scores`,
where its row allows omission.

| Field | Meaning |
| --- | --- |
| `id` | Positive integer (§2, Ids). |
| `label`, `detected_as[]`, `score` | The model's label (Label choice, below), labels it was detected as, and confidence. |
| `client_label` | The label that a client gave the object (api.md §13), or null (Two labels, below). |
| `label_scores[]` | Up to the 3 best label candidates of the record, `{label, score}`: the first is `label`, the rest follow by score, highest first. `score` is the label's `detection_votes[].share`. A label without a share is no candidate, and the list is empty when `label` has no share. Present whenever the map's label vocabulary is not empty; otherwise it may be omitted. |
| `detection_votes[]` | `{label, share}`, highest share first: `share` is the number of frames that gave that label over the number of registered frames that had the object in view, detected or not. The shares sum to at most 1. |
| `centre_m`, `size_m`, `yaw_deg` | Upright oriented box in the map frame: z is up, x is the longer horizontal side. |
| `sigma_centre_m` | One-sigma uncertainty of the centre. |
| `extent_seen {x, y, z}` | `full` or `partial` per box axis, from the views that bound it. A view of the object's top seen uncut makes `z` `full` when the surface under it was measured, from any view. |
| `mean_rgb` | Observed colour: robust mean of the object's pixels in sRGB 0–255, from the views that saw it best. |
| `color` | Display colour only: a pure function of `id`. |
| `state` | `confirmed` (seen again where it was), `moved` (seen elsewhere: `moved_from_m` gives the earlier centre), or `struck` (seen gone). See Movement and removal, below. |
| `region` | The region of the default grid (§6) that the object belongs to: of the regions whose `polygon_m` its centre or footprint lies in, or within 0.05 m of, the one its footprint overlaps most, and of those overlapped equally the one with the lowest id; null when there is none. But when there are several and its centre is inside none of them, as with an object on the wall between two rooms, it is the one that holds the stand (§6) of the newest image in which the object was detected, among the images whose stand is in one of them, if there is any. |
| `supported_by` | `{kind: surface \| object, id}`: the surface of `surfaces[]` that it rests on or, when it rests on none of them, the object that it rests on; null when neither. |
| `inside_of` | `{id}` of the object that this one lies in, the innermost when several do, or null. Whatever the two objects are, one lies in the other when it rests on it, or on something else that lies in it, at a point that is within the other's box seen from above and lower than the top of that box by more than a margin (`README.md`), one for all objects. It may stand out above that top. An object that only leans against another does not rest on it. |

**Movement and removal.**
* An object is seen gone when, of the images added after the last one that detected it, more show
  its place without it than still show it there, and at least two do. These images may belong to
  different updates. An object that is only out of view, or hidden, keeps its state.
  * An image in which the object still stands in its place never counts as showing the place without
    it, also when the image shows what is behind the object through it.
* An object seen gone is `moved`, and keeps its id, when a like object (label, size and colour,
  `README.md`) is first detected in the update that would strike it. A like object that an earlier
  update detected keeps its own id, and the old record is `struck`.
* The commit that strikes an object also removes its points and its obstacle in the grid. The
  place a `moved` object left (`moved_from_m`) is cleared in the same way. What is removed stays
  out until a later image shows something there.
* A `struck` record says what the last update removed, and nothing else: the object is no longer
  in the map. No other record refers to it, no point carries its id, and `objects` in the map
  summary and the map list does not count it. The next update that commits drops the record.

api.md §11 has an example.

`Objects` also lists `surfaces[]`: the horizontal planes that face up and have at least a minimum
area (`README.md`), the floor and any lower one included. Each has `id`, `height_m`,
`polygon_m`, `area_m2`, `sigma_height_m` and `sigma_polygon_m`. A surface `id` is a positive integer
(§2, Ids).
* `sigma_height_m` is the one-sigma uncertainty of `height_m` in map metres, the errors common to all
  its points included.
* `polygon_m` bounds the **observed** surface. `area_m2` is the polygon's.
* `sigma_polygon_m` is the horizontal position sigma of the polygon's vertices, a 2-D RMS
  (`sqrt(trace Σ_xy)`), the largest over them.

* **Two labels.** `label` is always the model's, and `client_label` the client's. Where a rule depends
  on an object's label, either of the two meets it: in Movement and removal, and for the passages of
  the grid (§6).
  * An object that the images show in its place keeps its `id` and its `client_label`, also when the
    model gives it another label or no longer detects it. A `moved` object keeps both too. A `struck`
    record has its `client_label` until it is dropped.
* **Label vocabulary.** The map's vocabulary is part of its state: the `labels` of all its updates
  (api.md §3) and the `client_label` of every object in the map, equal labels kept once, in their
  first form.
  * The objects of the map are looked for by the default vocabulary (`README.md`) and the map's.
  * Two labels are equal when their Unicode case-folded forms are equal after trimming, reading `_`
    as a space and collapsing whitespace runs to one space. A label equal to a default stays in the
    map's vocabulary.
* **Label choice.** `label` is one of the labels in the record's `detection_votes`, if it has any; it
  need not be the one with the highest share.
  * A **vocabulary label** is one equal to a label of the map's vocabulary. A default label is not
    chosen while a vocabulary label's share is within a margin (`README.md`, an absolute difference of
    shares) of the highest share.
* **Floor.** Objects and grid share one floor estimate, `floor_z_m` with `floor_sigma_m`. Neither the
  floor nor a surface of `surfaces[]` is itself an object; what rests on one is kept whatever its height.

## 6. Navigation grid (O6)

`GET /api/maps/{name}/grid` returns a 2-D grid of what the images showed:
* cells seen through are **free**;
* cells holding surfaces within the height band are **occupied**, except floor;
* everything else is **unknown**.

**Where the robot stood is free.** The cell the robot stood on at each image (the image's
**stand**: the cell below its camera) is free, whatever the image saw. So is the ring around it
that the image could not see: the near blind zone on the floor, from the camera's height above the
floor and its lower field-of-view edge. Every registered frame makes these cells free by rule.
* **Blind disc extent.** The request's `blind_disc` chooses the disc: `full` (default)
  as above; `footprint`, the disc limited to `footprint_radius_m` around the stand (a request
  with `footprint` and no `footprint_radius_m` is `invalid_request`); `none`, the stand's own
  cell only. Whatever the extent, a disc cell is free by rule only when the straight segment
  from the stand to it crosses no drop cell (Drops, below), and a drop cell is never free by
  rule.

**The band applies as asked.** `occupied` uses the requested `z_min`–`z_max`, whatever its
height.

A cell under an overhang that lies wholly above the band's `z_max` is free if it was seen
through below the overhang, and unknown otherwise.

**After a commit.** The first read of the default grid, and of the grids of the last two distinct
parameter sets asked for on the map since the service started, meets `reads.latency` (evaluation.md)
like any later one.

**Parameters.**
* `cell_m`: the cell size, default 0.05 m (its range is in `README.md`).
* `z_min`, `z_max`: the height band, relative to the floor estimate `floor_z_m` (default
  0.05–1.8 m).
* Optional `footprint_radius_m`: the robot's radius.
* Optional `blind_disc` (Blind disc extent, above).
* `height_cap_m`: the ceiling of the `height_m` layer, relative to `floor_z_m`. Default 2.0 m,
  or the band's `z_max` when the request gives one.

**Floor.** `floor_z_m` is the map-frame z of the floor.
* It is the lowest of the large horizontal planes seen below every camera that lies at most the
  **floor step** below the nearest of them. The step (a constant in `README.md`) is more than 1.2 m
  and less than 2.4 m. A plane is large when it makes up at least a share (`README.md`) of what the
  images show. So for a robot on a raised top, such as a table, the floor is the lower one when the
  images show enough of it, and the edge of the top is then no drop.
* Without such a plane it is the lowest surface the images show below the cameras. When they show
  none, the map summary's `floor_z_m` is null, and the grid's is an assumed one (`README.md`).
* An update keeps the map's `floor_z_m` unless its new estimate differs from it by more than
  max(0.06 m, 3 × the new `floor_sigma_m`).
* `floor_sigma_m` is a robust standard deviation of the heights of the floor's points.

**Floor band.** A surface within max(0.06 m, 3 × `floor_sigma_m`) of `floor_z_m`, on either
side of it, is floor: it never makes an occupied cell or defines a passage, whatever `z_min`
is. What counts is the height of the surface itself, not that of the cell that holds it.

**Drops.** A cell whose floor was not observed and that holds a surface below the floor band is a
**drop**, such as a stair down or a hole. Its `state` is occupied (2), whatever the band, its
`floor_observed` is 3 and its `height_m` is that highest such surface's height, negative.
* A cell where the floor was observed is never a drop. A coarser grid still marks a cell that covers
  a drop as a drop, even when it also covers observed floor.
* A sagging or noisy floor makes no drop: neither floor that continues downwards by small steps nor a
  patch smaller than a minimum area is one (both limits are in `README.md`).
* Where an obstacle of the requested band stands, the cell is that obstacle.
* A drop whose lower surface no camera saw, such as the strip just past a raised top's edge that is
  only seen through, is not marked: it stays free or unknown with `floor_observed` 0, and only
  `blind_disc` `footprint` or `none` keeps free-by-rule cells off it.

**Header.**
* `updated_at`, `origin_m` (the corner of cell [0, 0]), `cell_m`, `shape [rows (y), cols (x)]`,
  `z_band_m` (the request's `z_min` and `z_max`), `floor_z_m`, `floor_sigma_m`, `height_cap_m` and
  `blind_disc`;
* `scale_sigma_rel`.

**Layers.** Each layer is a little-endian array, base64, row-major:
* `state`: uint8, 0 unknown, 1 free, 2 occupied;
* `observations`: uint16, the number of distinct frames that observed the place, at the map's own
  resolution (`README.md`): a coarser cell has the largest count within it, a finer one the count of
  the place it lies in;
* `height_m`: float32, the highest surface in the cell at or below `height_cap_m`, relative to
  `floor_z_m`, NaN if none, but for a drop cell (Drops, above);
* `floor_observed`: uint8:
  * 1 — a floor surface was observed in the cell at the floor height;
  * 2 — not observed, but free by rule: the robot stood here, or the cell lies in the near blind
    disc around a stand;
  * 3 — a drop (Drops, above);
  * 0 — not observed.

**Features.**
* `regions[]` — the free space split into regions at passages. Each region has `id`,
  `area_m2`, `polygon_m`, and `coverage_share`, the observed share of its floor, counting
  unknown cells enclosed by its boundary as unobserved.
* `passages[]` — narrowings between two regions, or between a region and a never-observed far
  side, that a robot can drive through. A narrowing counts only when it separates the free space: not
  one with free space connecting its two sides beside it, such as beside an isolated obstacle, nor
  one that only cuts off a pocket too small to be a place of its own (`README.md`), which stays part
  of its neighbour. A gap whose two sides are connected only through another passage counts too, such
  as each of the two doors of one room. The gap at an object labelled `door` is reported once: such
  an object brings its own gap, where it separates the free space, only when it is a leaf of no
  other passage (`leaves[]` below).
  Each has:
  * `jambs_m`, the two end points of the free gap at floor level;
  * `centre_m`, the midpoint of the free gap between the jambs;
  * `width_m`, the clear width between the jambs: the free width at the narrowest point within
    the height band, with open leaves counted as obstacles. An isolated obstacle in the gap does
    not end the gap, but the width is then the longest free run across it;
  * `normal_deg`, the crossing direction: perpendicular to the jamb line, from `regions[0]` to
    `regions[1]` (or toward the unobserved side);
  * `regions [a, b]`, or `[a, null]` for a doorway whose far side was never observed;
  * `frontier`: when `regions[1]` is null, the id of the frontier (below) on the unobserved
    side; otherwise null;
  * `leaves[]`: the objects labelled `door` (§5, Two labels) whose `centre_m` is, seen from above,
    within 0.6 m of the segment between the jambs. Each is `{polygon_m, intrudes, object_id}`: the
    leaf's footprint, whether it intrudes into the gap, and its object id (§5). Empty when none;
  * `leaf`: `leaves[0]`, or null when there is none;
  * `kind`: `door` when `leaves` is not empty; else `opening`;
  * `narrow`: true when `width_m` is below 2 × `footprint_radius_m`, false when not, null when
    that parameter is not given;
  * `sigma_centre_m`, `sigma_jambs_m` and `sigma_width_m`, the one-sigma uncertainties of the
    estimates, the errors of the grid's cells, the camera poses, the depth and the map's scale
    included: of `centre_m` and of the less certain of the two jambs as a horizontal 2-D RMS
    (`sqrt(trace Σ_xy)`), and of `width_m` along the gap.
* `frontiers[]` — boundaries between free and unknown cells, longer than a minimum length. Each
  has `id`, `centre_m`, `length_m` and `region`. `region` is the region it borders, null
  when it borders none.

**Identifiers.** Region and passage ids are stable across updates where the geometry did not
change.

## 7. Points near a place (O6)

`GET /api/maps/{name}/points?min=x,y,z&max=x,y,z&voxel_m=&max_points=` returns the map's points
inside an axis-aligned box of the map frame [`Points`]:
* `xyz`, `object_id` and `rgb` as base64 arrays, as in frame analysis;
* thinned to `voxel_m` (default 0.01);
* capped at `max_points` (default 200 000), with `truncated` stating whether the cap applied.

There is no whole-map cloud read.

## 8. Bird's-eye image (O1)

`GET /api/maps/{name}/birdseye.png` draws the map seen from above:
* the cloud, and the footprints of the present objects (`confirmed` or `moved`) with their ids.
  `struck` objects are not drawn;
* no camera. The image covers the cloud and those footprints, nothing else (the origin when there
  are none), and a ceiling is left out (`README.md`);
* the PNG's text metadata (`tEXt` entries of these names) records `updated_at`, and
  `pixel_to_map` as the JSON of the same field of [`Birdseye`], an affine map from pixel to
  map x, y: (u, v) are integer column and row indices, and `pixel_to_map` maps them to the
  centre of pixel (u, v).

`GET /api/maps/{name}/birdseye` returns the same metadata as JSON, with the map's
`scale_sigma_rel`.
