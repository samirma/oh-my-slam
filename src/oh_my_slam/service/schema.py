"""The API's JSON Schema (``api.schema.json``, a copy of ``specs/api.schema.json``) and its
validators: every request body is validated against it, and the tests check every response body
against it."""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from oh_my_slam.service.errors import ApiError, invalid

SCHEMA_FILE = Path(__file__).with_name("api.schema.json")
SCHEMA_VERSION = "oms/5.0"
MAX_DEPTH = 32  # of a request's JSON: the deepest body of the API nests far less


def same_major(stored: dict[str, Any]) -> bool:
    """Whether a stored job names a schema version of this service's major: it reads no other."""
    return str(stored.get("schema")).partition(".")[0] == SCHEMA_VERSION.partition(".")[0]


def readable(stored: dict[str, Any]) -> bool:
    """Whether a stored map names a schema version that the service reads: since oms/4.0
    (map.md §1)."""
    return str(stored.get("schema")).partition(".")[0] in ("oms/4", "oms/5")


@cache
def document() -> dict[str, Any]:
    doc: dict[str, Any] = json.loads(SCHEMA_FILE.read_text("utf-8"))
    return doc


def defs() -> dict[str, Any]:
    out: dict[str, Any] = document()["$defs"]
    return out


@cache
def _validator(name: str) -> Draft202012Validator:
    doc = document()
    if name not in doc["$defs"]:
        raise KeyError(f"no $defs/{name} in {SCHEMA_FILE.name}")
    registry: Registry[Any] = Registry().with_resource(doc["$id"], Resource.from_contents(doc))
    return Draft202012Validator({"$ref": f"{doc['$id']}#/$defs/{name}"}, registry=registry)


def field_path(path: Any) -> str:
    """A JSON path as ``frames[0].camera_id`` (``body`` for the body itself)."""
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "body"


def problems(name: str, body: Any) -> list[str]:
    """Every way ``body`` fails ``$defs/name``, as ``path: message`` (empty when it is valid)."""
    return [f"{field_path(e.absolute_path)}: {e.message}"
            for e in sorted(_validator(name).iter_errors(body), key=lambda e: list(e.path))]


def _text(s: str) -> bool:
    """Whether ``s`` can be written as UTF-8 (JSON escapes can spell half a surrogate pair)."""
    try:
        s.encode()
    except UnicodeEncodeError:
        return False
    return True


def parse(data: bytes, what: str, field: str) -> Any:
    """The JSON of a request (``what`` names it in messages); ``invalid_request`` on ``field``
    when it is not JSON or nests too deep, and on the value's own field for a number that is
    not finite (Python writes and reads ``NaN``; JSON has none, and an answer that holds one
    cannot be written) or a text that is not Unicode."""
    try:
        out = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise invalid(field, f"{what} is not JSON ({exc})") from exc
    todo: list[tuple[tuple[Any, ...], Any]] = [((), out)]
    while todo:
        path, v = todo.pop()
        bad = None
        if len(path) > MAX_DEPTH:
            raise invalid(field, f"{what} nests deeper than {MAX_DEPTH} levels")
        if isinstance(v, dict):
            if not all(map(_text, v)):
                bad = "a key is not valid Unicode text"
            todo.extend(reversed([((*path, k), x) for k, x in v.items()]))
        elif isinstance(v, list):
            todo.extend(reversed([((*path, i), x) for i, x in enumerate(v)]))
        elif isinstance(v, str) and not _text(v):
            bad = "not valid Unicode text"
        elif isinstance(v, int | float) and not abs(v) <= sys.float_info.max:
            bad = "not a finite number"
        if bad is not None:
            at = field_path(path) if path else field
            raise invalid(at, f"{at}: {bad}")
    return out


def _failing(e: Any) -> list[Any]:
    """The path of the field an error is about: a missing or unknown field itself, not the
    object it is missing from or was sent in."""
    path = list(e.absolute_path)
    if e.validator == "required":
        path.append(next(k for k in e.validator_value if k not in e.instance))
    elif e.validator == "additionalProperties":
        path.append(next(k for k in e.instance if k not in e.schema.get("properties", {})))
    return path


def validate(name: str, body: Any) -> None:
    """``invalid_request`` naming the first failing field when ``body`` fails ``$defs/name``."""
    errors = sorted(_validator(name).iter_errors(body), key=lambda e: list(e.absolute_path))
    if errors:
        # the deepest error of the first failing path: oneOf/if-then report their branches
        e = errors[0]
        while e.context:
            e = sorted(e.context, key=lambda c: -len(c.absolute_path))[0]
        raise invalid(field_path(_failing(e)), f"{field_path(e.absolute_path)}: {e.message}",
                      schema=name)


def label_error(exc: ApiError) -> ApiError:
    """A request's validation error, a label's as the field ``labels`` (api.md §3, §7), never
    the label's own index."""
    field = str(exc.details.get("field", ""))
    if field == "labels" or field.startswith("labels["):
        return invalid("labels", exc.message, **{k: v for k, v in exc.details.items()
                                                 if k != "field"})
    return exc
