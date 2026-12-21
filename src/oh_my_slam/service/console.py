"""The operator console's files (O11, specs/ui.md §2): static files of the package under
``service/ui/``, served at ``/ui/`` of the same service; ``GET /`` redirects there.

The console is not part of the API: its answers are files, with no ``schema``, and
``/api/openapi.json`` does not describe them. Every answer carries the console's
``Content-Security-Policy``, an ``ETag`` (a conditional request answers 304) and
``Cache-Control: no-cache``. An unknown file, or a path that leaves the folder, answers 404 and
another method 405, as the API's (api.md §2), with the same ``Content-Security-Policy``, an
``ETag`` of their body and ``Cache-Control: no-cache`` (``stamp``); a conditional request is
answered 304 only where the answer would be the file (RFC 9110 §13.1.2)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import RedirectResponse, Response
from starlette.routing import Route

UI_DIR = Path(__file__).with_name("ui")
CSP = ("default-src 'self'; img-src 'self' blob: data:; object-src 'none'; "
       "base-uri 'none'")
MEDIA = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".mjs": "text/javascript; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".json": "application/json", ".png": "image/png", ".svg": "image/svg+xml",
         ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8"}
INDEX = "index.html"


def resolve(rel: str, root: Path | None = None) -> Path | None:
    """The console file a path under ``/ui/`` names (``index.html`` for the folder), None when
    it names no file of the folder: an unknown name, a hidden one, or a path that leaves it."""
    root = UI_DIR if root is None else root
    parts = [p for p in rel.split("/") if p]
    if any(p.startswith(".") or "\\" in p or "\0" in p for p in parts):
        return None  # ``..``, hidden files, other separators
    path = root.joinpath(*parts) if parts else root
    if path.is_dir():
        path = path / INDEX
    inside = path.resolve().is_relative_to(root.resolve())
    return path if inside and path.is_file() else None


def under_ui(path: str) -> bool:
    """Whether a request path is the console's (``/ui`` or under ``/ui/``): its answers, the
    typed 404 and 405 included, carry the console's ``Content-Security-Policy``."""
    return path == "/ui" or path.startswith("/ui/")


def headers(etag: str) -> dict[str, str]:
    return {"Content-Security-Policy": CSP, "ETag": etag, "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff"}


def etag_of(data: bytes) -> str:
    return f'"{hashlib.sha256(data).hexdigest()[:32]}"'


def stamp(resp: Response) -> Response:
    """A console error answer (the typed 404 and 405 under ``/ui/``) with the headers every
    ``/ui/`` answer carries (ui.md §2): the policy, an ``ETag`` of its body, ``no-cache``."""
    resp.headers.update(headers(etag_of(bytes(resp.body))))
    return resp


async def serve(request: Request) -> Response:
    """``GET /ui/<path>``: one of the console's files."""
    path = resolve(request.path_params.get("path", ""))
    if path is None:
        raise HTTPException(404)
    data = path.read_bytes()
    etag = etag_of(data)
    if etag in request.headers.get("if-none-match", ""):
        return Response(status_code=304, headers=headers(etag))
    return Response(data, media_type=MEDIA.get(path.suffix, "application/octet-stream"),
                    headers=headers(etag))


async def home(request: Request) -> Response:
    """``GET /``: to the console, so the address ``server.sh`` prints opens it."""
    return RedirectResponse("/ui/", status_code=307)


def routes() -> list[Route]:
    return [Route("/", home, methods=["GET"]), Route("/ui", home, methods=["GET"]),
            Route("/ui/", serve, methods=["GET"]),
            Route("/ui/{path:path}", serve, methods=["GET"])]
