"""``SKILL.md`` is generated from the API definitions and never stale."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from oh_my_slam.service import skill
from oh_my_slam.service.routes import ENDPOINTS


def test_skill_md_is_current() -> None:
    text = skill.FILE.read_text("utf-8")
    assert text == skill.render(), "SKILL.md is stale: run python -m oh_my_slam.service.skill"
    for e in ENDPOINTS:
        # the operator reads (O11) are not the skill's: SKILL.md lists the console's link only
        assert (f"`{e.method} {e.path}`" in text) is not e.operator
    assert "http://HOST:9091/ui/#map=<name>" in text and "version=<n>" not in text


def test_the_generator_writes_the_file(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(skill, "FILE", tmp_path / "SKILL.md")
    assert skill.main([]) == 0 and (tmp_path / "SKILL.md").read_text() == skill.render()
    r = subprocess.run([sys.executable, "-m", "oh_my_slam.service.skill"], capture_output=True,
                       timeout=60)
    assert r.returncode == 0


def test_every_endpoint_carries_the_groups_api_md_names() -> None:
    """api.md §2 names each endpoint's capability group or groups (base: in none); the endpoint
    definitions carry the same, so SKILL.md's Groups column and the OpenAPI tags show them, and
    every endpoint served belongs to a group ``capabilities`` lists (or is base)."""
    import re

    from oh_my_slam.service.app import CAPABILITIES
    from oh_my_slam.service.openapi import build

    text = (Path(__file__).resolve().parents[2] / "specs" / "api.md").read_text("utf-8")
    section = text.split("\n## 2. Endpoints\n", 1)[1].split("\n## 3.", 1)[0]
    named: dict[tuple[str, str], set[str]] = {}
    for m in re.finditer(r"^\| `(GET|POST|PUT|DELETE) ([^`?]+)(?:\?[^`]*)?` \| ([^|]+) \|", section,
                         re.MULTILINE):
        groups = set(re.findall(r"\bO\d+(?:-jobs)?\b", m.group(3)))
        named.setdefault((m.group(1), m.group(2)), set()).update(groups)
    assert {(e.method, e.path): set(e.groups) for e in ENDPOINTS} == named
    for e in ENDPOINTS:
        assert not e.groups or set(e.groups) & set(CAPABILITIES), e.path
    doc = build("test")
    assert doc["paths"]["/api/health"]["get"]["tags"] == ["base"]
    assert doc["paths"]["/api/jobs/{id}"]["delete"]["tags"] == ["O3", "O3-jobs"]
    assert "| `GET /api/maps/{name}/objects` | O8 |" in skill.render()


def test_every_body_has_an_example_its_schema_accepts() -> None:
    from oh_my_slam.service import schema
    from oh_my_slam.service.app import CAPABILITIES
    from oh_my_slam.service.openapi import build
    from oh_my_slam.service.routes import GROUPS

    for e in ENDPOINTS:
        assert (e.request is None) is (e.example is None), e.path
        if e.request is not None and e.example is not None:
            schema.validate(e.request, e.example)
    doc = build("test")
    post = doc["paths"]["/api/maps/{name}/updates"]["post"]
    sent = post["requestBody"]["content"]["multipart/form-data"]["example"]["request"]
    assert sent["frames"][0]["name"] == "f0"
    assert post["responses"]["200"]["description"] != post["responses"]["202"]["description"]
    assert "inference_unavailable (retryable)" in post["responses"]["503"]["description"]
    # every tag is explained, and every group the service claims is a tag
    assert {t["name"] for t in doc["tags"]} == set(GROUPS) >= {*CAPABILITIES, "base"}
    assert {t for ops in doc["paths"].values() for op in ops.values()
            for t in op["tags"]} <= set(GROUPS)
