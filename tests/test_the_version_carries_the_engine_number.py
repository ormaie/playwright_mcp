"""The first number of this package's version is the engine's number.

The version is `<engine>.<part>.<fix>`: the first number is that of the engine
(`firefox-N`), the same for every public part; the second is this package's own
and only goes up; the third is for a small fix of the same version. Four things
have to hold:

1. the first number of the version equals that of the engine the installed core
   declares, read from the core's public `BINARY_VERSION`, never typed here;
2. it equals that of the dependency the engine comes from (invisible-playwright);
3. no invisible dependency, extras included, can resolve to another first
   number: it is exact (`==`), or it has a floor `>=N.x` and a ceiling `<N+1`;
4. a failure says which number is wrong, which one is wanted and why.

Every manifest of the repository that declares a version, of the server or of a
plugin, says the same number as `pyproject.toml`, and a manifest that declares
one without being listed here is a failure.

The publish gate (`publish.yml`, job `gate`) runs this with the rest of the
suite, so a wrong number never reaches the index.
"""
from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
from invisible_core import BINARY_VERSION

#: The dependency this package takes the engine from.
ENGINE_DEPENDENCY = "invisible-playwright"

ROOT = Path(__file__).resolve().parents[1]

#: Every manifest that declares a version, with how many times it does.
MANIFESTS = {
    "server.json": 2,
    "manifest.json": 1,
    "gemini-extension.json": 1,
    ".claude-plugin/plugin.json": 1,
    ".codex-plugin/plugin.json": 1,
}


def _numbers(version: str) -> tuple:
    return tuple(int(p) for p in version.split(".") if p.isdigit())


def _engine_number(tag: str) -> int:
    found = re.fullmatch(r"firefox-(\d+)", tag)
    assert found, "the core's BINARY_VERSION is %r, not firefox-N" % tag
    return int(found.group(1))


def _invisible(requirement: str):
    """(name, clauses) when the requirement names a part of invisible, else None."""
    found = re.match(r"\s*(invisible[A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?([^;]*)", requirement)
    if not found:
        return None
    name = re.sub(r"[-_.]+", "-", found.group(1)).lower()
    clauses = [re.match(r"\s*(==|>=|<=|!=|~=|<|>)\s*(\S+)", c)
               for c in found.group(2).split(",") if c.strip()]
    return name, [(m.group(1), m.group(2)) for m in clauses if m]


def findings(version: str, requirements: list, engine: int) -> list:
    """Every way `version` and `requirements` disagree with engine `engine`."""
    out = []
    major = _numbers(version)[0]
    if major != engine:
        out.append("version %s starts with %d: it must start with %d, the number of "
                   "the engine the installed core declares (firefox-%d)"
                   % (version, major, engine, engine))
    parts = [p for p in map(_invisible, requirements) if p]
    if ENGINE_DEPENDENCY not in [name for name, _ in parts]:
        out.append("no dependency on %s: it is where the engine comes from" % ENGINE_DEPENDENCY)
    for name, clauses in parts:
        said = "%s%s" % (name, ",".join(op + v for op, v in clauses))
        exact = [v for op, v in clauses if op == "=="]
        floors = exact or [v for op, v in clauses if op == ">="]
        if not floors:
            out.append("%s has no floor: it needs >=%d.x, or an exact ==, to stay on "
                       "engine %d" % (said, engine, engine))
            continue
        if any(_numbers(v)[0] != engine for v in floors):
            out.append("%s starts on another engine: the floor or pin must start with %d, "
                       "like the version %s of this package" % (said, engine, version))
        ceilings = [_numbers(v) for op, v in clauses if op == "<"]
        closed = any(c[0] == engine + 1 and not any(c[1:]) for c in ceilings)
        if not exact and not closed:
            out.append("%s can resolve to a later engine: it needs <%d, or an exact =="
                       % (said, engine + 1))
    return out


def _json_versions(node) -> list:
    """Every value under a key named `version`, at any depth."""
    if isinstance(node, dict):
        return [v for k, value in node.items()
                for v in ([value] if k == "version" else _json_versions(value))]
    if isinstance(node, list):
        return [v for value in node for v in _json_versions(value)]
    return []


def _declared_versions() -> dict:
    """{path: versions} for every tracked file that declares one: JSON keys, and
    a top-level `version:` line in YAML or in a Markdown front matter."""
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True,
                             capture_output=True, text=True, encoding="utf-8").stdout
    out = {}
    for rel in filter(None, tracked.split("\0")):
        if rel.endswith(".json"):
            found = _json_versions(json.loads((ROOT / rel).read_text(encoding="utf-8")))
        elif rel.endswith((".yml", ".yaml", ".md")):
            text = (ROOT / rel).read_text(encoding="utf-8")
            if rel.endswith(".md"):
                front = re.match(r"---\n(.*?)\n---", text, re.S)
                text = front.group(1) if front else ""
            found = re.findall(r"^version:\s*[\"']?([^\s\"']+)", text, re.M)
        else:
            continue
        if found:
            out[rel] = found
    return out


def manifest_findings(version: str, declared: dict) -> list:
    """Every way the manifests disagree with the package's `version`."""
    out = []
    for rel in sorted(set(declared) - set(MANIFESTS)):
        out.append("%s declares a version (%s) and is not in MANIFESTS: list it, and "
                   "give it %s, the number of pyproject.toml" % (rel, declared[rel], version))
    for rel, count in MANIFESTS.items():
        found = declared.get(rel, [])
        if len(found) != count:
            out.append("%s declares %d version(s), not %d" % (rel, len(found), count))
        for v in found:
            if v != version:
                out.append("%s says %s: it must say %s, the number of pyproject.toml, one "
                           "number for every public version" % (rel, v, version))
    return out


def _project() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)["project"]


def test_the_version_and_every_invisible_dependency_are_on_the_engine_s_number():
    project = _project()
    requirements = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        requirements += extra
    wrong = findings(project["version"], requirements, _engine_number(BINARY_VERSION))
    assert not wrong, "\n  ".join([""] + wrong)


GOOD = ["invisible-playwright>=77.65.0,<78", "invisible-core>=77.91.0,<78", "mcp>=1.19.0,<2"]


@pytest.mark.parametrize("version, requirements", [
    ("77.75.0", GOOD),
    ("77.75.1", ["invisible_playwright == 77.65.0"]),
])
def test_a_right_declaration_has_no_findings(version, requirements):
    assert findings(version, requirements, 77) == []


@pytest.mark.parametrize("version, requirements, said", [
    ("0.74.0", GOOD, "version 0.74.0 starts with 0"),
    ("78.75.0", GOOD, "version 78.75.0 starts with 78"),
    ("77.75.0", ["invisible-playwright>=0.41.0,<78"], "starts on another engine"),
    ("77.75.0", ["invisible-playwright==76.65.0"], "starts on another engine"),
    ("77.75.0", ["invisible-playwright>=77.65.0"], "it needs <78"),
    ("77.75.0", ["invisible-playwright>=77.65.0,<79"], "it needs <78"),
    ("77.75.0", ["invisible-playwright>=77.65.0,<78.1"], "it needs <78"),
    ("77.75.0", ["invisible-playwright"], "has no floor"),
    ("77.75.0", GOOD[:1] + ["invisible-core>=34.31.0"], "invisible-core>=34.31.0 starts"),
    ("77.75.0", ["mcp>=1.19.0,<2"], "no dependency on invisible-playwright"),
])
def test_a_wrong_number_or_limit_is_found(version, requirements, said):
    wrong = findings(version, requirements, 77)
    assert any(said in line for line in wrong), wrong


def test_every_manifest_says_the_version_of_the_package():
    wrong = manifest_findings(_project()["version"], _declared_versions())
    assert not wrong, "\n  ".join([""] + wrong)


def _all_at(version: str) -> dict:
    return {rel: [version] * count for rel, count in MANIFESTS.items()}


@pytest.mark.parametrize("change, said", [
    ({".claude-plugin/plugin.json": ["1.0.1"]}, ".claude-plugin/plugin.json says 1.0.1"),
    ({"server.json": ["77.75.0", "0.74.0"]}, "server.json says 0.74.0"),
    ({"gemini-extension.json": []}, "gemini-extension.json declares 0 version(s)"),
    ({"new/plugin.json": ["77.75.0"]}, "new/plugin.json declares a version"),
])
def test_a_wrong_or_unlisted_manifest_is_found(change, said):
    assert manifest_findings("77.75.0", _all_at("77.75.0")) == []
    wrong = manifest_findings("77.75.0", {**_all_at("77.75.0"), **change})
    assert any(said in line for line in wrong), wrong
