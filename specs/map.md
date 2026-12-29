# Map model

Part of the [high-level specification](../high_level_spec.md) (§5). Field names refer to
[api.schema.json](api.schema.json).

## 1. Anchored map frame (O1)

* **Fixed once.** The map frame is fixed by the first committed update. It never moves, turns or
  changes scale afterwards, and no update moves a camera the map already holds, also when its images
  close a loop.
* **How it is fixed.** By one image of that update: the first, in name order, that can be used (api.md
  §4) and is not `rejected` `rotation_inconsistent`. It is `registered` whether or not another image
  overlaps it.
  * On a `camera_height` map (Scale, below), when that image has a sent height, z = 0 is the floor
    and the origin is the floor point straight below its optical centre. Otherwise the origin is its
    optical centre.
  * +z is up.
  * +x is that camera's heading (high_level_spec.md §3).
* **Name order** is the natural order of the names: a run of digits compares as a number and comes
  before any other character, and other characters compare by their code, so `f2` comes before
  `f10`. Names alike in this order (`f2`, `f02`) go by the codes of all their characters.
* **One connected map.** Only its images decide whether a frame is in the map, and where; on a
  `camera_height` map (Scale, below) a height sent with its sigma may correct the height of its
  camera above the floor. A frame is in the map only when its images tie it, directly or through
  other registered frames, to the frame that fixed the map frame. Any other frame is `rejected` and
  nothing of it is stored: the service never guesses a place and never keeps two unconnected parts.
  * A camera that turns on the spot is placed like any other, in a first update too.
  * What stays fixed in the image while the camera turns, such as the robot's own body, does not
    decide where a frame is placed.
  * Which frames are placed, and where, does not depend on their order in the request, two frames of
    the same name apart (api.md §4, `duplicate`).
  * **Repeated floor texture** (planks, tiles, carpet) alone never places a frame, in an update or a
    locate: the frame is `rejected` `no_overlap`. A pose that rests mostly on such texture is not
    given as sure: its sigmas, or in a locate its `rivals`, cover the other places that fit.
  * **Limit.** Other repeated or symmetric content (a patterned wall, rooms alike) can make images
    agree on a wrong place, or contradict a right one. This is not always detected: a frame can then
    be committed at a wrong position, or a correct update refused.
* **Scale.** A map's first update fixes its metres for good, with `scale_source` and
  `scale_sigma_rel`. They come from the first available of:
  1. `camera_height`: the camera heights above the floor sent for the frames which that update
     registers and which show the floor, when there is at least one. A frame whose height disagrees
     with the scale that the others give (`floor_not_judged`, §2) does not count;
  2. `monocular`: the service's own estimate from the images. On such a map a sent height changes
     nothing: only `quality.scale_check` (api.md §4) compares it.
* **`scale_sigma_rel`** is one sigma: the relative error of any horizontal distance, in every
  direction, stays within 3 × `scale_sigma_rel`.
  * For `camera_height`, neither more images nor more cameras bring it below the relative sigma of
    the height known best.
  * For `monocular` it is a constant, measured against truth and recorded in `README.md`. It does
    not shrink with the number of frames.
* **Maps in an earlier format.** A map whose format the service no longer reads is not opened,
  converted or rebuilt: every read, update, dry run, locate and frame analysis on it answers
  `map_unreadable` (api.md §9). It stays listed and can be deleted.

## 2. Map state (O2)

* **State.** A map has one current state, which each commit replaces as a whole: its registered
  frames (its **keyframes**), points, objects, grid, scale and label vocabulary. The camera poses of
  its frames are internal (high_level_spec.md §5, Camera poses). Nothing of a rejected frame is kept.
* **Content withheld.** A registered frame adds points, grid evidence and objects to the map, except
  in two cases, both on a `camera_height` map only and for a frame with a sent height. Its status,
  pose and sigmas are then unchanged, it still ties other images to the map, and it still counts for
  the cells that are free by rule (§6). A frame can be in both cases:
  * **`quality.height_inconsistent`** names the frames whose place is wrong for their height, among
    those whose height was sent with its sigma: where the images alone place it, the camera stands at
    a height above the map's floor that differs from the sent one by more than three times the
    combined sigma of the two.
  * **`detail` `floor_not_judged`** marks a frame that disagrees with the map's scale: in the map's
    metres, the floor it shows lies below its camera at a distance that differs from the sent height
    by more than a relative limit (`README.md`).
* **Ignored pixels.** A pixel in the union of the camera's ignore mask and the frame's own mask
  contributes nothing anywhere: not to where a frame is placed, to the points, the grid, the floor or
  the scale, to an object, its votes or its extent, nor to a check of the frame.
  * A detection that lies mostly in ignored pixels (a share in `README.md`) is dropped.
  * A view where an object lies mostly in ignored pixels, by the same share, is not a view of it.
* **Glass.** The scene beyond a pane may appear on the pane itself in the points and the grid.
  Neither glass detection nor reliable geometry behind glass is guaranteed.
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
  * A job cancelled while `queued` or `registering` commits nothing. A job that commits once has no
    other case.
  * A job cancelled during fusion keeps what it has committed. Its frames stay provisional, and
    the next job fuses them.
* **Progress.** Each job reports `progress` (0–1) for its current phase and `eta_s`.
* **What ends a job.** A client disconnect never ends a job; a cancel, an error or a stop of
  the service does. A job still running when the service stops is `failed` on restart.
* **A later observation wins** (C13). A later job wins over an earlier one, and within one job a
  later frame over an earlier one, in request order. Capture timestamps are not used.
  * Where a later image shows a change, the map shows what the later image shows: an object seen gone
    is `struck` or `moved` (§5), what the image sees through is removed from the points and the
    grid, and the surface behind it takes its place. Nothing stays in the map only because it was
    there once.
  * Where the images of a new frame tie it to the map but contradict other stored frames, on where
    things are or on how the cameras are turned, the new frame is placed all the same, and the map
    shows what it shows. Where the stored frames it ties to contradict each other, those that
    agree go together, and the group with the newest frame gives its place; a stored frame that no
    other agrees with comes after every group, the newest first.
  * A difference within the uncertainty of the two observations is no change, and more observations
    that agree make the map less noisy.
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
    cameras. Both read about 0, since nothing the map holds moves (§1): they are the check of it;
  * `max_displacement_m` and `max_displacement_deg`: the largest distance and angle, over the
    update's registered frames, between the committed pose and the one the frame's images alone give.
    A frame whose images do not fix its distance counts only in the angle; null when there is no
    frame to count;
  * `height_inconsistent` (§2, Content withheld): empty when none;
  * `rejected_share`: inputs rejected over inputs sent;
  * `low_confidence_share`: the share of the registered inputs whose pose sigma exceeds the
    threshold in `README.md`;
  * `scale_check` (api.md §4);
  * `accepted`, and `failed_checks`, the checks that failed.
* **The gate.** The request option `accept_if {max_residual_m, max_gauge_shift_m,
  max_displacement_m, max_displacement_deg, max_rejected_share}` is evaluated before anything is
  committed:
  * `max_residual_m` gates `previous_residuals.max_m`, `max_gauge_shift_m` the translation of
    `gauge_shift`, and each other option the field of its name;
  * a null value passes, and a field left out applies no check;
  * a job that fails a check is `rejected`, with `accepted` false and the check in `failed_checks`.
* **Hard limits** apply with or without `accept_if`. An update is refused for one of these,
  and `failed_checks` says why:
  * `hard_limit`: it registers no frame;
  * `rotation_inconsistent`: its images contradict each other on how the cameras are turned, by
    more than a limit in `README.md`. When leaving out at most half of the new frames that
    were placed resolves the contradiction, only these are `rejected`, with this
    `reason`, and the update goes on with the others.

## 5. Objects (O8)

Each object record [`MapObject`] has the fields below; frame analysis returns the subset
[`AnalysisObject`] (api.md §7). Every field is present in an objects read, except `label_scores`,
where its row allows omission.

| Field | Meaning |
| --- | --- |
| `id` | Positive integer (§2, Ids). |
| `label`, `detected_as[]`, `score` | Label chosen (Label choice, below), labels it was detected as, and confidence. |
| `label_scores[]` | Up to the 3 best label candidates of the record, `{label, score}`: the first is `label`, the rest follow by score, highest first. `score` is the label's `detection_votes[].share`. A label without a share is no candidate, and the list is empty when `label` has no share. Present whenever the map's label vocabulary holds client labels; otherwise it may be omitted. Map objects only. |
| `detection_votes[]` | `{label, share}`, highest share first: `share` is the number of frames that gave that label over the number of registered frames that had the object in view, detected or not. The shares sum to at most 1. Map objects only. |
| `centre_m`, `size_m`, `yaw_deg` | Upright oriented box in the map frame: z is up, x is the longer horizontal side. |
| `sigma_centre_m` | One-sigma uncertainty of the centre. |
| `extent_seen {x, y, z}` | `full` or `partial` per box axis, from the views that bound it. A view of the object's top seen uncut makes `z` `full` when the surface under it was measured, from any view. |
| `mean_rgb` | Observed colour: robust mean of the object's pixels in sRGB 0–255, from the views that saw it best. |
| `color` | Display colour only: a pure function of `id`. |
| `state` | `confirmed` (seen again where it was), `moved` (seen elsewhere: `moved_from_m` gives the earlier centre), or `struck` (seen gone). See Movement and removal, below. |
| `region` | The grid region (§6) of the object, or null. It is set when its centre or footprint lies in a region or on its boundary; the region chosen is the one its footprint overlaps most. An object on a wall, such as a door or a shelf, belongs to the region it was seen from. Null only when it touches no region. |
| `supported_by` | `{kind: surface \| object, id}` for the support surface or object it rests on, or null. |
| `inside_of` | `{id}` when its centre lies within another object's concave interior (a bowl, a drawer, a box), or null. |

**Movement and removal.** The state says what the images showed, and no two records share an id.
* An object is seen gone when, of the images added after the last one that detected it, more show
  its place without it than still show it there, and at least two do. These images may belong to
  different updates. A see-through object (glass) is judged by its detection alone. An object that is
  only out of view, or hidden, keeps its state.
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

`Objects` also lists `surfaces[]`: the horizontal support planes, such as the floor, table tops,
counters and shelves. Each has `id`, `height_m`, `polygon_m`, `area_m2`, `sigma_height_m` and
`sigma_polygon_m`. A surface `id` is a positive integer (§2, Ids). An arm descends to and places on
these heights.
* `sigma_height_m` is the one-sigma uncertainty of `height_m` in map metres, the errors common to all
  its points included: it does not fall to zero because many points were averaged.
* `polygon_m` bounds the **observed** surface: nothing is claimed about what was not seen. `area_m2`
  is the polygon's.
* `sigma_polygon_m` is the horizontal position sigma of the polygon's vertices, a 2-D RMS
  (`sqrt(trace Σ_xy)`), the largest over them: it holds for every vertex.

* **Label vocabulary.** An update request's `labels` (api.md §3) are added to the map's
  vocabulary, which is part of its state: the union of the labels of all its updates,
  equal labels kept once, in their first form.
  * The objects of the map are looked for by the default vocabulary (`README.md`) and the map's.
  * Two labels are equal when their Unicode case-folded forms are equal after trimming, reading `_`
    as a space and collapsing whitespace runs to one space. A label equal to a default stays in the
    map's vocabulary.
  * The map summary reports the map's vocabulary read-only, and a dry run the vocabulary it would
    use.
* **Label choice.** `label` is one of the labels in the record's `detection_votes`, if it has any; it
  need not be the one with the highest share.
  * A **client label** is one equal to a label of the map's vocabulary. A default label is not chosen
    while a client label's share is within a margin (`README.md`, an absolute difference of shares) of
    the highest share.
* **Floor.** Objects and grid share one floor estimate, `floor_z_m` with `floor_sigma_m`, and one
  floor band (§6): what lies within the band never makes a floor-standing object. An object resting
  on any other support surface is kept whatever its height (a 16 mm plate or an egg on a worktop is
  still an object), and a surface of `surfaces[]` is not itself an object.

## 6. Navigation grid (O6)

`GET /api/maps/{name}/grid` returns a 2-D grid of what the images showed:
* cells seen through are **free**;
* cells holding surfaces within the height band are **occupied**, except floor;
* everything else is **unknown**.

**Where the robot stood is free.** The cell the robot stood on at each image (the image's
**stand**: the cell below its camera) is free, whatever the image saw. So is the ring around it
that the image could not see: the near blind zone on the floor, from the camera's height and its
lower field-of-view edge. Every registered frame makes these cells free by rule, one whose content is
withheld (§2) included.
* **Blind disc extent.** The request's `blind_disc` chooses the disc: `full` (default)
  as above; `footprint`, the disc limited to `footprint_radius_m` around the stand (a request
  with `footprint` and no `footprint_radius_m` is `invalid_request`); `none`, the stand's own
  cell only. Whatever the extent, a disc cell is free by rule only when the straight segment
  from the stand to it crosses no drop cell (Drops, below), and a drop cell is never free by
  rule.

**The band applies as asked.** `occupied` uses the requested `z_min`–`z_max`, whatever its
height. A request whose `z_max` is the robot's height plus a margin marks everything the robot
could hit.

A cell under an overhang that lies wholly above the band's `z_max`, such as a table top above
the band, is free if it was seen through below the overhang, and unknown otherwise. Only surfaces
inside the band make a cell occupied. `floor_observed` (below) says whether the floor itself was
seen there.

**After a commit.** The first read of the default grid, and of the grids of the last two distinct
parameter sets asked for on the map since the service started, meets `reads.latency` (evaluation.md)
like any later one.

**Parameters.**
* `cell_m`: the cell size, default 0.05 m (its range is in `README.md`).
* `z_min`, `z_max`: the height band, relative to the floor estimate `floor_z_m` (default
  0.05–1.8 m).
* Optional `footprint_radius_m`: the robot's radius.
* Optional `blind_disc`: `full` (default), `footprint` or `none` (Blind disc extent
  above). Echoed in the header.
* `height_cap_m`: the ceiling of the `height_m` layer, relative to `floor_z_m`. Default 2.0 m,
  or the band's `z_max` when the request gives one. Echoed in the header.

**Floor.** `floor_z_m` is the height of the surface the robot stands on.
* When a camera height fixed z = 0 (§1), it is the floor that height defines, about 0, adjusted to
  the floor the images show there.
* Otherwise it is the lowest of the large horizontal planes seen below every camera that lies at
  most the **furniture step** (a constant in `README.md`) below the nearest of them. So under a
  table or a worktop that the cameras look at, the room floor is the floor when it is seen; a
  river below a square, a street below a balcony or a lower storey is not, while a large plane is
  seen nearer the cameras. A plane is large when it makes up at least a share (`README.md`) of what
  the images show.
* Without such a plane it is the lowest surface the images show below the cameras. When they show
  none, the map summary's `floor_z_m` is null, and the grid's is an assumed one (`README.md`).
* An update keeps the map's `floor_z_m` unless its new estimate differs from it by more than
  max(0.06 m, 3 × the new `floor_sigma_m`).
* `floor_sigma_m` is a robust standard deviation of the heights of the floor's points, not the
  uncertainty of their mean.
* Other planes, such as the room floor seen past a worktop's edge, are support surfaces
  (`surfaces[]`), not the floor.

**Floor band.** A surface within max(0.06 m, 3 × `floor_sigma_m`) of `floor_z_m`, on either
side of it, is floor: it never makes an occupied cell or defines a passage, whatever `z_min`
is. What counts is the height of the surface itself, not that of the cell that holds it.

**Drops.** A cell whose floor was not observed and that holds a surface below the floor band is a
**drop**: a worktop's edge, a stair down, a hole. Its `state` is occupied (2), whatever the band, its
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
  `z_band_m`, `floor_z_m`, `floor_sigma_m` and `height_cap_m`. `z_band_m` and `height_cap_m`
  are relative to `floor_z_m`, as the request's `z_min` and `z_max` are; `floor_z_m` is the
  floor's absolute map-frame z;
* `scale_source` and `scale_sigma_rel`.

**Layers.** Each layer is a little-endian array, base64, row-major:
* `state`: uint8, 0 unknown, 1 free, 2 occupied;
* `observations`: uint16, the number of distinct frames that observed the place, at the map's own
  resolution (`README.md`): a coarser cell has the largest count within it, a finer one the count of
  the place it lies in;
* `height_m`: float32, the highest surface in the cell at or below `height_cap_m`, relative to
  `floor_z_m`, NaN if none; in a drop cell, the drop's surface, negative. Surfaces
  above the cap, such as a ceiling, are left out;
* `floor_observed`: uint8:
  * 1 — a floor surface was observed in the cell at the floor height;
  * 2 — not observed, but free by rule: the robot stood here, or the cell lies in the near blind
    disc around a stand;
  * 3 — a drop (Drops above): no floor observed, a surface below the floor band;
    `state` is occupied;
  * 0 — not observed.
  A cell that is free but whose floor was not observed means the camera saw through it above a
  floor nobody saw: there may be a low obstacle or a step, so the planner looks first.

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
  * `centre_m`, the midpoint of the free gap between the jambs. It is not the midpoint of the
    door frame, nor of the open leaves' free ends;
  * `width_m`, the clear width between the jambs: the free width at the narrowest point within
    the height band, with open leaves counted as obstacles. An isolated obstacle in the gap (a
    chair leg perhaps) does not end the gap, but the width is then the longest free run across it;
  * `normal_deg`, the crossing direction: perpendicular to the jamb line, from `regions[0]` to
    `regions[1]` (or toward the unobserved side);
  * `regions [a, b]`, or `[a, null]` for a doorway whose far side was never observed;
  * `frontier`: when `regions[1]` is null, the id of the frontier (below) on the unobserved
    side; otherwise null;
  * `leaves[]`: the door leaves of the passage, which are the objects labelled `door` whose
    `centre_m` is, seen from above, within 0.6 m of the segment between the jambs. Each is
    `{polygon_m, intrudes, object_id}`: the leaf's footprint, whether it intrudes into the gap, and
    its object id (§5). Empty when none;
  * `leaf`: `leaves[0]`, or null when there is none;
  * `kind`: `door` when `leaves` is not empty; else `opening`;
  * `narrow`: true when `width_m` is below 2 × `footprint_radius_m`, false when not, null when
    that parameter is not given;
  * `sigma_centre_m`, `sigma_jambs_m` and `sigma_width_m`, the one-sigma uncertainties of the
    estimates, the errors of the grid's cells, the camera poses, the depth and the map's scale
    included: of `centre_m` and of the less certain of the two jambs as a horizontal 2-D RMS
    (`sqrt(trace Σ_xy)`), and of `width_m` along the gap.
* `frontiers[]` — boundaries between free and unknown cells, longer than a minimum length. Each
  has `id`, `centre_m`, `length_m` and `region`. `region` is set whenever the frontier borders a
  region, and is null only for a frontier that touches none.

**Identifiers.** Region and passage ids are stable across updates where the geometry did not
change, so the skill can refer to "the kitchen" across updates.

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
`scale_source` and `scale_sigma_rel`.
