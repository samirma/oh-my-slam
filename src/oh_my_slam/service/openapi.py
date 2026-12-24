"""``GET /api/openapi.json``: OpenAPI 3.1 generated from ``routes.ENDPOINTS``, its schemas the
``$defs`` of ``api.schema.json`` (references rewritten to ``#/components/schemas``)."""

from __future__ import annotations

import json
from typing import Any

from oh_my_slam.service.errors import ERRORS
from oh_my_slam.service.routes import ENDPOINTS, Param
from oh_my_slam.service.schema import SCHEMA_VERSION, defs, document

UPLOAD_NOTE = ("multipart/form-data: the part named `request` holds the JSON body; every other "
               "part is a file, referenced from the JSON by its part name (an `image`, `depth` "
               "or `ignore_mask` field). A part no such field names is `invalid_request` with "
               "`details.field` its name (the first one in multipart order). Parts are keyed by "
               "their multipart `name`; a `filename` is optional and need not equal it.")


NOT_MODIFIED = "Not modified: the ETag sent in If-None-Match still names the body; no body."


def _ref(name: str) -> dict[str, str]:
    return {"$ref": f"#/components/schemas/{name}"}


def _components() -> dict[str, Any]:
    text = json.dumps(defs()).replace('"#/$defs/', '"#/components/schemas/')
    out: dict[str, Any] = json.loads(text)
    return out


def _param(p: Param) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": p.type}
    if p.minimum is not None:
        schema["minimum"] = p.minimum
    if p.maximum is not None:
        schema["maximum"] = p.maximum
    if p.above is not None:
        schema["exclusiveMinimum"] = p.above
    if p.enum is not None:
        schema["enum"] = list(p.enum)
    if p.pattern is not None:
        schema["pattern"] = p.pattern
    if p.default is not None:
        schema["default"] = p.default
    return {"name": p.name, "in": p.where, "required": p.required, "description": p.description,
            "schema": schema}


def build(version: str) -> dict[str, Any]:
    paths: dict[str, Any] = {}
    for e in ENDPOINTS:
        op: dict[str, Any] = {"operationId": e.handler, "summary": e.summary,
                              # its capability groups (api.md §2); "base" when in none
                              "tags": list(e.groups) or ["base"],
                              "parameters": [_param(p) for p in e.params], "responses": {}}
        if e.request and not e.multipart:
            op["requestBody"] = {"required": True,
                                 "content": {"application/json": {"schema": _ref(e.request)}}}
        elif e.request:  # a body that carries images: multipart
            op["description"] = UPLOAD_NOTE
            op["requestBody"] = {"required": True, "content": {"multipart/form-data": {
                "schema": {"type": "object", "required": ["request"],
                           "properties": {"request": _ref(e.request)},
                           "additionalProperties": {"type": "string", "format": "binary"}},
                "encoding": {"request": {"contentType": "application/json"}}}}}
        for status, body in e.responses.items():
            resp: dict[str, Any] = {"description": NOT_MODIFIED if status == 304 else e.summary}
            if body is not None:
                resp["content"] = {"application/json": {"schema": _ref(body)}}
            elif e.media is not None and status != 304:
                resp["content"] = {m: {"schema": {"type": "string", "format": "binary"}}
                                   for m in e.media.split(", ")}
            elif e.handler == "openapi":
                resp["content"] = {"application/json": {"schema": {"type": "object"}}}
            if 304 in e.responses and status in (200, 304):  # a conditional read: its ETag
                resp["headers"] = {"ETag": {"schema": {"type": "string"},
                                            "description": "The body's entity tag"}}
            if status == 202:
                resp["headers"] = {"Location": {"schema": {"type": "string"},
                                                "description": "/api/jobs/{job_id}"}}
            op["responses"][str(status)] = resp
        for status in sorted({ERRORS[c][0] for c in (*e.errors, "internal")}):
            codes = [c for c in (*e.errors, "internal") if ERRORS[c][0] == status]
            op["responses"][str(status)] = {
                "description": "Error: " + ", ".join(codes),
                "content": {"application/json": {"schema": _ref("ErrorBody")}}}
        paths.setdefault(e.path, {})[e.method.lower()] = op
    return {
        "openapi": "3.1.0",
        "info": {"title": "oh-my-slam", "version": version,
                 "description": f"Schema {SCHEMA_VERSION}. {document()['description']} Every "
                 "response carries per-stage timings in a Server-Timing header. A GET endpoint also "
                 "answers HEAD: the same status and headers, no body."},
        "jsonSchemaDialect": "https://json-schema.org/draft/2020-12/schema",
        "paths": paths,
        "components": {"schemas": _components()},
    }
