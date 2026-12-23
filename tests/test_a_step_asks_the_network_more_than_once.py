"""One failed request is not a red run: every step that goes to the network
asks more than once.

A curl carries ``--retry``, or sits in a loop that asks again; a git clone,
fetch or push sits in such a loop. A curl piped straight into another program
is refused too: a retried transfer would hand it the same bytes twice.
"""
import re
from pathlib import Path

import pytest

WORKFLOWS = sorted((Path(__file__).resolve().parent.parent / ".github" / "workflows").glob("*.yml"))

CURL = re.compile(r"(?:^|\$\(|\"\$\(|\|\s*)\s*curl\s")
GIT = re.compile(r"^\s*git\s+(?:clone|fetch|push|pull|ls-remote)\s")
LOOP_OPENS = re.compile(r"^\s*(?:for|while|until)\s.*;\s*do\s*$")
LOOP_CLOSES = re.compile(r"^\s*done\b")


def asked_once(text):
    """The lines that go to the network and give up at the first failure."""
    bad, depth = [], 0
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        if LOOP_OPENS.match(line):
            depth += 1
        elif LOOP_CLOSES.match(line):
            depth -= 1
        elif CURL.search(line):
            piped = re.search(r"curl\s.*[\"']\s*\|\s*(?:sh|tar|bash|python|jq)\b|\.sh\s*\|\s*sh\b", line)
            if piped or (not depth and "--retry" not in line):
                bad.append((number, line.strip()))
        elif GIT.match(line) and not depth:
            bad.append((number, line.strip()))
    return bad


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_no_step_asks_the_network_once(path):
    assert asked_once(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("step", [
    "          curl -LsSf https://astral.sh/uv/install.sh | sh",
    "          CODE=$(curl -s -o /dev/null https://example.test/x)",
    "          git clone https://example.test/x.git wiki",
    "          curl --retry 4 -sL \"https://example.test/x.tar.gz\" | tar xz x",
])
def test_a_step_that_asks_once_is_found(step):
    assert len(asked_once(step)) == 1


def test_a_step_that_asks_again_is_accepted():
    assert asked_once(
        "          for attempt in 1 2; do\n"
        "            git push origin HEAD && break\n"
        "          done\n"
        "          curl -s --retry 4 -o out https://example.test/x\n") == []
