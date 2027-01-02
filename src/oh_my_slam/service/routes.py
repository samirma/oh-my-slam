"""The endpoint definitions: ``app`` routes them, ``openapi`` documents them, both from here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Param:
    name: str
    where: str  # "path" | "query"
    type: str  # JSON Schema type
    description: str
    required: bool = False
    minimum: float | None = None
    maximum: float | None = None
    enum: tuple[str, ...] | None = None  # the words a string parameter takes
    above: float | None = None  # an exclusive minimum
    default: float | str | None = None  # what it is when it is not sent (None: see its text)
    pattern: str | None = None


@dataclass(frozen=True)
class Endpoint:
    method: str
    path: str
    handler: str  # the ``app.Api`` method
    summary: str
    responses: dict[int, str | None]  # status -> $defs name (None: no body)
    errors: tuple[str, ...] = ()
    request: str | None = None  # $defs name of the body, a multipart upload's ``request`` part
    json_body: bool = False  # the body is that JSON alone, without files
    params: tuple[Param, ...] = field(default_factory=tuple)
    media: str | None = None  # the media type of a body that is not JSON
    # an operator read (O11, api.md §10): in /api/openapi.json, not among SKILL.md's endpoints
    operator: bool = False
    # the capability groups (high_level_spec.md §12) api.md §2 names for it; () for the base
    # endpoints every implementation serves (health, this API's description)
    groups: tuple[str, ...] = ()
    example: dict[str, Any] | None = None  # a body, in /api/openapi.json and SKILL.md
    # what an answer is, by status, where the summary does not tell its answers apart
    answers: dict[int, str] = field(default_factory=dict)


UPLOAD_CAP_BYTES = 512 * 1024 * 1024  # one request's body
# The capability groups (high_level_spec.md §12), the tags of /api/openapi.json.
GROUPS = {
    "base": "Always served, in no group.",
    "O1": "Updates that build the map, its summary and its bird's-eye image.",
    "O2": "Deleting a map.",
    "O3": "Update jobs with provisional frames and commits during fusion.",
    "O3-jobs": "Update jobs, polled and cancelled, each with one commit: the part of O3 without "
               "provisional frames.",
    "O4": "The status of each frame of an update.",
    "O5": "Locate.",
    "O6": "Navigation grid and points.",
    "O7": "Frame analysis.",
    "O8": "Objects and support surfaces.",
    "O9": "Quality report and gate of an update (accept_if).",
    "O10": "Dry run of an update.",
    "O11": "The operator console and its reads.",
    "O12": "Places.",
    "O13": "The client's label of an object.",
}
MAP_NAME = "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
MAP = Param("name", "path", "string", "Map name: 1-64 of letters, digits, '.', '_', '-', matched "
            "exactly; a new map's name may not differ from another's in case alone.",
            required=True, pattern=MAP_NAME)
PLACE = Param("id", "path", "string", "Place id, chosen by the client that writes it: of the "
              "form of a map name.", required=True, pattern=MAP_NAME)
OBJECT = Param("id", "path", "integer", "Object id.", required=True, minimum=1)

ENDPOINTS: tuple[Endpoint, ...] = (
    Endpoint("GET", "/api/health", "health", "Service, inference server and lane states",
             {200: "Health"}),
    Endpoint("GET", "/api/openapi.json", "openapi", "This API (OpenAPI 3.1)", {200: None}),
    Endpoint("GET", "/api/maps", "get_maps", "The maps of the data folder (O11, the operator "
             "console's map list): each map that has a commit, ascending by name, with "
             "its updated_at, counts and active jobs; read from the store's index",
             {200: "Maps"}, operator=True, groups=("O11",)),
    Endpoint("GET", "/api/jobs", "get_jobs", "The jobs still kept (O11, the operator console's "
             "job list), queued and running ones included, newest first, each without its "
             "inputs, quality and timings", {200: "Jobs"}, ("invalid_request",),
             params=(Param("map", "query", "string", "Keep one map's jobs (a valid map name; "
                           "an unknown map answers an empty list).", pattern=MAP_NAME),
                     Param("limit", "query", "integer", "At most this many jobs (default 50); "
                           "truncated says whether it applied.", minimum=1, maximum=500,
                           default=50)),
             operator=True, groups=("O11",)),
    Endpoint("POST", "/api/maps/{name}/updates", "post_update",
             "Start an update job (creates the map); with dry_run=1, check the frames and write "
             "nothing", {202: "Job", 200: "DryRun"},
             ("invalid_request", "camera_conflict", "map_unreadable", "inference_unavailable",
              "out_of_memory", "payload_too_large"), request="UpdateRequest",
             params=(MAP, Param("dry_run", "query", "integer", "1: answer a DryRun "
                                "synchronously, write nothing (O10).", minimum=0, maximum=1,
                                default=0)),
             groups=("O1", "O4", "O10"),
             answers={202: "The queued job: poll it until its state is final",
                      200: "With dry_run=1: what the update would answer"},
             example={"cameras": {"head": {"fx": 525, "fy": 525, "cx": 320, "cy": 240,
                                           "width": 640, "height": 480}},
                      "frames": [{"name": "f0", "image": "f0", "camera_id": "head"},
                                 {"name": "f1", "image": "f1", "camera_id": "head"}]}),
    Endpoint("GET", "/api/jobs/{id}", "get_job", "Job state and result", {200: "Job"},
             ("job_not_found", "invalid_request"),
             params=(Param("id", "path", "string", "Job id.", required=True),
                     Param("wait_s", "query", "number", "Hold the answer until the state "
                           "changes or this many seconds pass (at most 30).", minimum=0,
                           maximum=30, default=0)), groups=("O3", "O3-jobs")),
    Endpoint("DELETE", "/api/jobs/{id}", "delete_job",
             "Cancel a job and answer it: a queued one ends cancelled at once, a registering "
             "one at its next checkpoint, committing nothing; once it commits, or after it "
             "ended, a cancel changes nothing", {200: "Job"}, ("job_not_found",),
             params=(Param("id", "path", "string", "Job id.", required=True),),
             groups=("O3", "O3-jobs")),
    Endpoint("GET", "/api/maps/{name}", "get_map", "Map summary; updated_at, the instant of "
             "its last commit, names the state every read answers from", {200: "MapSummary"},
             ("map_not_found", "map_unreadable", "invalid_request"), params=(MAP,),
             groups=("O1",)),
    Endpoint("GET", "/api/maps/{name}/objects", "get_objects", "Object records and support "
             "surfaces", {200: "Objects"}, ("map_not_found", "map_unreadable", "invalid_request"),
             params=(MAP,), groups=("O8",)),
    Endpoint("GET", "/api/maps/{name}/grid", "get_grid", "Navigation grid", {200: "Grid"},
             ("map_not_found", "map_unreadable", "invalid_request"),
             params=(MAP,
                     Param("cell_m", "query", "number", "Cell size in metres (default 0.05). "
                           "A grid of more than 16,000,000 cells is invalid_request.",
                           minimum=0.01, maximum=1.0, default=0.05),
                     Param("z_min", "query", "number", "Bottom of the height band, metres above "
                           "the floor estimate floor_z_m (default 0.05).", default=0.05),
                     Param("z_max", "query", "number", "Top of the height band, metres above "
                           "the floor estimate (default 1.8), above z_min: the robot's height "
                           "plus a margin marks everything it could hit.", default=1.8),
                     Param("footprint_radius_m", "query", "number", "The robot's radius: its "
                           "footprint is free where it stood, and a passage narrower than "
                           "twice it has narrow: true (null without it).", minimum=0),
                     Param("blind_disc", "query", "string", "The near blind disc that is free "
                           "by rule around each cell the robot stood on: full (default), "
                           "footprint (limited to footprint_radius_m, which it then needs) or "
                           "none (only the cells it stood on); never over or past a drop cell; "
                           "echoed in the header.", enum=("full", "footprint", "none"),
                           default="full"),
                     Param("height_cap_m", "query", "number", "Ceiling of the height_m layer, "
                           "metres above the floor estimate: surfaces above it are left out "
                           "(default: z_max when given, else 2.0); echoed in the header.",
                           above=0)),
             groups=("O6",)),
    Endpoint("GET", "/api/maps/{name}/points", "get_points", "Fused points inside a box",
             {200: "Points"}, ("map_not_found", "map_unreadable", "invalid_request"),
             params=(MAP,
                     Param("min", "query", "string", "Box corner x,y,z (metres, map frame).",
                           required=True),
                     Param("max", "query", "string", "Opposite box corner x,y,z, at least min "
                           "on every axis.",
                           required=True),
                     Param("voxel_m", "query", "number", "Thinning voxel in metres (default "
                           "0.01).", minimum=0.001, maximum=1.0, default=0.01),
                     Param("max_points", "query", "integer", "Cap on the points returned "
                           "(default 200000); truncated says whether it applied.", minimum=1,
                           maximum=2000000, default=200000)), groups=("O6",)),
    Endpoint("GET", "/api/maps/{name}/birdseye.png", "get_birdseye_png",
             "Bird's-eye image: the cloud and the objects' footprints with their ids, seen from "
             "above, no camera drawn; its text metadata records updated_at and pixel_to_map",
             {200: None}, ("map_not_found", "map_unreadable", "invalid_request"),
             params=(MAP,), media="image/png", groups=("O1",)),
    Endpoint("GET", "/api/maps/{name}/birdseye", "get_birdseye",
             "The bird's-eye image's metadata: size, pixel_to_map and the map's "
             "scale_sigma_rel", {200: "Birdseye"},
             ("map_not_found", "map_unreadable", "invalid_request"), params=(MAP,),
             groups=("O1",)),
    Endpoint("POST", "/api/maps/{name}/locate", "post_locate", "Locate frames in the map; "
             "the map does not change, unless update_map is true: then an ordinary update with "
             "the same frames is queued too, and the answer carries its job",
             {200: "Locate"}, ("invalid_request", "camera_conflict", "map_not_found",
                               "map_unreadable", "inference_unavailable", "out_of_memory",
                               "payload_too_large"),
             request="LocateRequest", params=(MAP,), groups=("O5",),
             example={"frames": [{"name": "q1", "image": "q1", "camera_id": "head"},
                                 {"name": "q2", "image": "q2", "camera_id": "head"}]}),
    Endpoint("DELETE", "/api/maps/{name}", "delete_map", "Delete the map; "
             "map_busy while a job of the map is queued or running (never cancels a job)",
             {204: None}, ("map_not_found", "map_busy", "invalid_request"), params=(MAP,),
             groups=("O2",)),
    Endpoint("PUT", "/api/maps/{name}/objects/{id}/label", "put_label", "Give an object a label "
             "of the client's own (client_label), in place of the one it had; the model's label "
             "stays. It waits for no job and makes a new updated_at",
             {200: "ObjectLabels"}, ("invalid_request", "map_not_found", "object_not_found",
                                     "map_replaced", "map_unreadable", "payload_too_large"),
             request="ObjectLabelWrite", json_body=True, params=(MAP, OBJECT), groups=("O13",),
             example={"map_created_at": "2026-12-28T10:00:00.000Z", "label": "blue mug"}),
    Endpoint("GET", "/api/maps/{name}/places", "get_places", "The map's places: the things and "
             "rooms clients wrote on it for each other, each as it was sent",
             {200: "Places"}, ("map_not_found", "map_unreadable", "invalid_request"),
             params=(MAP,), groups=("O12",)),
    Endpoint("PUT", "/api/maps/{name}/places/{id}", "put_place", "Write a place, or replace it "
             "whole (a field left out is empty afterwards); no job, and updated_at stays. A map "
             "holds at most 1000",
             {200: "Place"}, ("invalid_request", "map_not_found", "map_replaced",
                              "map_unreadable", "payload_too_large"),
             request="PlaceWrite", json_body=True, params=(MAP, PLACE), groups=("O12",),
             example={"map_created_at": "2026-12-28T10:00:00.000Z", "name": "freezer",
                      "kind": "thing", "position_m": [2.1, 0.4, 0.9],
                      "stand": {"position_m": [1.2, 0.4], "yaw_deg": 0}}),
    Endpoint("DELETE", "/api/maps/{name}/places/{id}", "delete_place", "Delete a place",
             {204: None}, ("map_not_found", "place_not_found", "map_unreadable",
                           "invalid_request"), params=(MAP, PLACE), groups=("O12",)),
    Endpoint("POST", "/api/frames/analyse", "post_analyse",
             "Analyse one frame, no map change (O7): objects (with labels, the best match per "
             "client label), image masks, points, a range scan, depth and its sigma, in the "
             "level camera frame (T_level_cam)", {200: "Analysis"},
             ("invalid_request", "map_not_found", "map_unreadable", "inference_unavailable",
              "out_of_memory", "payload_too_large"), request="AnalyseRequest", groups=("O7",),
             example={"image": "f0", "camera_id": "head", "map": "home",
                      "outputs": ["objects", "range_scan"], "labels": ["red mug"]}),
)
