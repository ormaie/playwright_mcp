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

The publish gate (`publish.yml`, job `gate`) runs this with the rest of the
suite, so a wrong number never reaches the index.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from invisible_core import BINARY_VERSION

#: The dependency this package takes the engine from.
ENGINE_DEPENDENCY = "invisible-playwright"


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


def _project() -> dict:
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as f:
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
