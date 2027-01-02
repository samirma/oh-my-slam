"""``SKILL.md``: a short API reference for the robot-guide client, generated from the endpoint
definitions (``routes.ENDPOINTS``), the error table and the schema, as ``/api/openapi.json`` is.

    python -m oh_my_slam.service.skill      # rewrite SKILL.md at the checkout's root

``tests/unit/test_service_skill.py`` fails while the file is stale."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from oh_my_slam.service.app import CAPABILITIES
from oh_my_slam.service.errors import ERRORS
from oh_my_slam.service.routes import ENDPOINTS
from oh_my_slam.service.schema import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[3]
FILE = ROOT / "SKILL.md"


def _example(handler: str) -> str:
    """The example body of an endpoint, as a curl line sends it."""
    (e,) = (e for e in ENDPOINTS if e.handler == handler)
    return json.dumps(e.example, separators=(",", ":"))


def render() -> str:
    rows = []
    for e in ENDPOINTS:
        if e.operator:  # the console's reads (api.md §10): the skill reads none of them
            continue
        how = "JSON" if e.json_body else "multipart: part `request` + file parts"
        body = f"[`{e.request}`] ({how})" if e.request else ""
        ok = ", ".join(f"{s} [`{n}`]" if n else f"{s} `{e.media}`" if e.media else str(s)
                       for s, n in e.responses.items())
        params = ", ".join(f"`{p.name}`" for p in e.params if p.where == "query")
        groups = ", ".join(e.groups) or "base"
        rows.append(f"| `{e.method} {e.path}` | {groups} | {e.summary} | {body} | {ok} | "
                    f"{params} |")
    errors = [f"| `{code}` | {status} | {'yes' if retry else 'no'} |"
              for code, (status, retry) in ERRORS.items()]
    return "\n".join([
        "---",
        "name: oh-my-slam",
        f'description: "Short reference of the oh-my-slam HTTP API (schema {SCHEMA_VERSION}) for '
        "the robot-guide skill's client: update jobs (and dry runs) that build a map "
        "from camera images alone, per-frame status and pose and the quality gate; the map "
        "summary, objects and support surfaces, navigation grid, points near a place "
        "and bird's-eye image, each from the map's current state; locating frames with uncertainty and "
        "ambiguity, and adding them to the map when asked; analysing one frame without changing "
        "a map (objects, the best match per label, image masks, points, a range scan); "
        "the places robots leave on a map for each other by name (things, rooms); a label of the "
        "client's own on an object; health "
        'and timings."',
        "---",
        "",
        "# oh-my-slam API",
        "",
        "Generated from the API definitions (`python -m oh_my_slam.service.skill`); never edit it "
        "by hand. The full contract is `GET /api/openapi.json` (OpenAPI 3.1, its schemas those of "
        "`specs/api.schema.json`) and `specs/api.md`.",
        "",
        "* Service: `server.sh` on port 9091, every route under `/api/`, reachable from the LAN.",
        f"* Every JSON body carries `schema` (`{SCHEMA_VERSION}`); units are metres, degrees and "
        "seconds; `T_a_b` is the 4x4 row-major pose of b in a; the map frame has z up.",
        f"* Implemented groups (`GET /api/health` → `capabilities`): {', '.join(CAPABILITIES)}. "
        "Refuse what is missing instead of calling it.",
        "* Errors answer `{schema, error: {code, message, retryable, details}}`; a frame that "
        "cannot be used is an input status, never an error; but locate and frame analysis answer "
        "`invalid_request` for an image that does not decode or is not its camera's size, and "
        "locate for a repeated frame name.",
        "* A map has one current state, which each commit replaces as a whole; every "
        "read answers from the state current as it arrives. `updated_at` names it: two answers "
        "with the same one come from the same state, another one tells that the map changed (a "
        "committed job gives the one it made). Another `created_at` tells that the map was "
        "deleted and made again: positions and ids kept from the old one are void.",
        "* Operator console (O11): a person can look at a map at "
        "`http://HOST:9091/ui/#map=<name>`; "
        "give your user that link to show what the robot acts on. The operator can also create, "
        "update and delete maps and cancel jobs there, so a map or a job of yours may be gone "
        "(`map_not_found`, `cancelled`).",
        "",
        "## Endpoints",
        "",
        "| Route | Groups | Purpose | Body | Response | Query |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        "Groups are those of `capabilities` (base: always served). A non-dry update is O1 and "
        "answers O4 statuses in `inputs[]`; its job, polled and cancelled through "
        "`/api/jobs/{id}`, is O3, which O3-jobs serves in full; `accept_if` is O9 and "
        "`?dry_run=1` O10. Locate's `update_map` needs the update's groups too.",
        "",
        "An update answers `202` with a job (`Location: /api/jobs/{id}`); poll it with "
        "`?wait_s=30` until `state` is `committed`, `rejected`, `cancelled` or `failed`. "
        "`inputs[]` gives each frame's `status`, `reason`, `T_map_cam` and sigmas; `quality` the "
        "residuals and the gate. Every image sent has its own entry, in the order sent, and "
        "its camera's pose unless it is `rejected`. Send the images of one camera in the order they "
        "were taken: in the map a later one wins, and the operator's console draws each camera at "
        "the last of its placed images.",
        "",
        "The latest images win. An object they show gone from its place (two of them at least, in "
        "one update or several) is `struck` in "
        "`GET /api/maps/{name}/objects`: it is no longer in the map, its points and its obstacle "
        "are gone, `objects` in the map's summary does not count it, and the next update drops "
        "the record. Do not act on a `struck` object.",
        "",
        "No request says where a camera or the robot is, nor how it moved: such a field is "
        "`invalid_request`. The images alone place each frame in the map's own frame, which is not "
        "your odometry's; `T_map_cam` in `inputs[]` and in a locate's answer tells where the "
        "camera stood. An image that shares nothing with the map is `rejected` with `no_overlap` "
        "and nothing of it is stored: go back to what the map holds, send images that overlap from "
        "there on, then send it again. A map's first update keeps its first image in name order "
        "and those tied to it: give the first name to the image that most others overlap. It also "
        "fixes the map's size for good, which is an estimate from the images: "
        "`scale_sigma_rel` says how rough its metres are. z = 0 is the height of the first image's "
        "camera; the floor is at `floor_z_m`.",
        "",
        "`GET /api/maps/{name}/grid`: free means free at the map's floor, `floor_z_m`. A robot "
        "that stands on something higher, such as a table, must not take it as safe to drive, and "
        "the edge of what it stands on may not be marked as a drop.",
        "",
        "```sh",
        "curl -s http://HOST:9091/api/maps/home/updates \\",
        f"  -F 'request={_example('post_update')};type=application/json' \\",
        "  -F f0=@f0.jpg -F f1=@f1.jpg",
        "curl -s 'http://HOST:9091/api/jobs/JOB_ID?wait_s=30'",
        "```",
        "",
        "`POST /api/maps/{name}/locate` gives each frame's pose in the map (`frames[]`, with its "
        "sigmas and `ambiguity`), one entry per image in the order sent, and leaves the map as it "
        "is: use it to ask where one or several images were taken. `update_map` is for you and for the "
        "operator's console alike; you need not use it. With `update_map: true` "
        "locate also queues an ordinary update with the same frames, those it rejected "
        "included: the answer's `job` is that update, to poll as any other; its `inputs[]` give "
        "each frame's status and committed pose.",
        "",
        "```sh",
        "# where two images were taken, the map unchanged (cameras the map knows need not be sent)",
        "curl -s http://HOST:9091/api/maps/home/locate \\",
        f"  -F 'request={_example('post_locate')};type=application/json' \\",
        "  -F q1=@q1.jpg -F q2=@q2.jpg",
        "```",
        "",
        "`POST /api/frames/analyse` analyses one frame and changes nothing: `outputs` chooses "
        "`objects`, `masks`, `points`, `range_scan`, `depth` and `depth_sigma`; `labels` are "
        "text prompts, and "
        "`matches` then names the best object of each (`object_id` null when none). Outputs are "
        "in the level camera frame: the camera at the origin, z up, +x its heading; "
        "`T_level_cam` is the camera's pose in it. To bring an output into the map, locate the "
        "same image and apply `T_map_cam` x inverse(`T_level_cam`). `map` gives the camera of a "
        "`camera_id` and its labels, nothing else; the object ids (from 1 000 000) name no object "
        "of a map. Every object also has `centre_cam_m`. A depth "
        "image gives true metres (`scale_source: depth`); without one they are an estimate. Each "
        "range-scan beam has `support`, its pixels; one that no supported pixel holds is "
        "`unseen`, and so is every beam when the image shows no floor. "
        "`depth_sigma` is sigma(ln z) per pixel (x 0.001).",
        "",
        "```sh",
        "curl -s http://HOST:9091/api/frames/analyse \\",
        f"  -F 'request={_example('post_analyse')};type=application/json' \\",
        "  -F f0=@f0.jpg",
        "```",
        "",
        "`PUT /api/maps/{name}/objects/{id}/label` gives an object a label of your own, "
        "`client_label`, beside the model's `label`: every client reads it, an object it calls a "
        "door is a passage's leaf, and the next updates look for it. It waits for no job; "
        "`map_created_at` works as in the write of a place (below).",
        "",
        "```sh",
        "curl -s -X PUT http://HOST:9091/api/maps/home/objects/7/label \\",
        "  -H 'content-type: application/json' \\",
        f"  -d '{_example('put_label')}'",
        "```",
        "",
        "`GET /api/maps/{name}/places` lists what robots left on the map for each other: things "
        "they confirmed and rooms, by name, each with its position and, when given, where the "
        "robot stood (`stand`) and how it got there (`route_m`). Read it before you search for a "
        "thing. `PUT /api/maps/{name}/places/{id}` writes one, replacing the whole place of that "
        "id; `map_created_at` is the map's `created_at` your positions belong to, and "
        "`map_replaced` tells that the map was made again since: they are void. The service keeps "
        "a place as it was sent and judges none: whether a thing is still there is yours to check, "
        "and yours to delete.",
        "",
        "```sh",
        "curl -s -X PUT http://HOST:9091/api/maps/home/places/freezer \\",
        "  -H 'content-type: application/json' \\",
        f"  -d '{_example('put_place')}'",
        "```",
        "",
        "## Errors",
        "",
        "| `code` | HTTP | Retryable |",
        "| --- | --- | --- |",
        *errors,
        "",
    ])


def main(argv: list[str]) -> int:
    FILE.write_text(render(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
