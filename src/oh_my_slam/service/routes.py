"""The endpoint definitions: ``app`` routes them, ``openapi`` documents them, both from here."""

from __future__ import annotations

from dataclasses import dataclass, field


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


MAP_NAME = "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
MAP = Param("name", "path", "string", "Map name: 1-64 of letters, digits, '.', '_', '-'.",
            required=True, pattern=MAP_NAME)
PLACE = Param("id", "path", "string", "Place id, chosen by the client that writes it: of the "
              "form of a map name.", required=True, pattern=MAP_NAME)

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
             groups=("O1", "O4", "O10")),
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
                     Param("cell_m", "query", "number", "Cell size in metres (default 0.05).",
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
                           "by rule around each cell the robot stood on (oms/2.9): full (default), "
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
                     Param("max", "query", "string", "Opposite box corner x,y,z.",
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
             "scale_source and scale_sigma_rel", {200: "Birdseye"},
             ("map_not_found", "map_unreadable", "invalid_request"), params=(MAP,),
             groups=("O1",)),
    Endpoint("POST", "/api/maps/{name}/locate", "post_locate", "Locate frames in the map; "
             "the map does not change, unless update_map is true: then an ordinary update with "
             "the same frames is queued too, and the answer carries its job",
             {200: "Locate"}, ("invalid_request", "camera_conflict", "map_not_found",
                               "map_unreadable", "inference_unavailable", "payload_too_large"),
             request="LocateRequest", params=(MAP,), groups=("O5",)),
    Endpoint("DELETE", "/api/maps/{name}", "delete_map", "Delete the map; "
             "map_busy while a job of the map is queued or running (never cancels a job)",
             {204: None}, ("map_not_found", "map_busy", "invalid_request"), params=(MAP,),
             groups=("O2",)),
    Endpoint("GET", "/api/maps/{name}/places", "get_places", "The map's places: the things and "
             "rooms clients wrote on it for each other, moved with the map",
             {200: "Places"}, ("map_not_found", "map_unreadable", "invalid_request"),
             params=(MAP,), groups=("O12",)),
    Endpoint("PUT", "/api/maps/{name}/places/{id}", "put_place", "Write a place, or replace it "
             "whole (a field left out is empty afterwards); no job, and updated_at stays",
             {200: "Place"}, ("invalid_request", "map_not_found", "map_replaced",
                              "map_unreadable", "payload_too_large"),
             request="PlaceWrite", json_body=True, params=(MAP, PLACE), groups=("O12",)),
    Endpoint("DELETE", "/api/maps/{name}/places/{id}", "delete_place", "Delete a place",
             {204: None}, ("map_not_found", "place_not_found", "map_unreadable",
                           "invalid_request"), params=(MAP, PLACE), groups=("O12",)),
    Endpoint("POST", "/api/frames/analyse", "post_analyse",
             "Analyse one frame, no map change (O7): objects (with labels, the best match per "
             "client label), image masks, points, a range scan, depth and its sigma, in the map "
             "frame (map and T_map_cam), the pose's own frame (T_map_cam alone) or a "
             "gravity-aligned camera frame; frames[] adds motion stereo (baseline scale)", {200: "Analysis"},
             ("invalid_request", "map_not_found", "map_unreadable", "inference_unavailable",
              "out_of_memory", "payload_too_large"), request="AnalyseRequest", groups=("O7",)),
)
