"""`browser_pass_cloudflare`: detect, click the checkbox, wait, retry.

No browser starts here. The page is a recorder of what the pointer was told and
a scripted sequence of challenge states, so what is under test is the decision
logic: the click point, the retry, tolerating navigation, and honest statuses.
"""
from __future__ import annotations

import asyncio
import json

from invisible_playwright_mcp.mcp import actions, server


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class _Mouse:
    def __init__(self, page):
        self.page = page

    async def move(self, x, y, steps=1):
        self.page.log.append(("move", x, y, steps))

    async def down(self):
        self.page.log.append(("down",))

    async def up(self):
        self.page.log.append(("up",))


class _Page:
    def __init__(self, states, throws_after_click=0):
        self.states = list(states)
        self.throws_after_click = throws_after_click
        self.log = []
        self.mouse = _Mouse(self)
        self.clock = _Clock()
        self.url = "https://example.test/"

    async def wait_for_timeout(self, ms):
        self.clock.now += ms / 1000.0
        await asyncio.sleep(0)

    async def evaluate(self, _js):
        if self.throws_after_click:
            self.throws_after_click -= 1
            raise RuntimeError("Execution context was destroyed")
        state = self.states[0] if len(self.states) == 1 else self.states.pop(0)
        return state


class _Session:
    def __init__(self, page):
        self._page = page

    def page(self):
        return self._page


CHALLENGE = {
    "challenge": True,
    "interstitial": True,
    "box": {"x": 512.0, "y": 304.0, "width": 896.0, "height": 68.0},
    "token": False,
    "url": "https://example.test/",
    "title": "Just a moment...",
}
CLEAR = {
    "challenge": False,
    "interstitial": False,
    "box": None,
    "token": False,
    "url": "https://example.test/home",
    "title": "Example",
}


def _run(monkeypatch, page, **kwargs):
    monkeypatch.setattr(actions, "time", page.clock)
    return asyncio.run(actions.pass_cloudflare(_Session(page), **kwargs))


def test_a_challenge_is_clicked_at_the_checkbox_centre_and_reported_passed(monkeypatch):
    page = _Page([CHALLENGE, CHALLENGE, CLEAR])
    out = json.loads(_run(monkeypatch, page))
    assert out["status"] == "passed"
    assert out["attempts"] == 1
    assert out["url"] == "https://example.test/home"
    moves = [e for e in page.log if e[0] == "move"]
    assert len(moves) == 1
    # Mount box x=512, y=304, h=68: checkbox centre is +28 from the left and
    # vertically centred, with a small jitter.
    assert 512 + 26.5 <= moves[0][1] <= 512 + 29.5
    assert 304 + 32.5 <= moves[0][2] <= 304 + 35.5
    assert moves[0][3] == 12
    assert ("down",) in page.log and ("up",) in page.log


def test_no_challenge_answers_without_moving_the_pointer(monkeypatch):
    page = _Page([CLEAR])
    out = json.loads(_run(monkeypatch, page))
    assert out["status"] == "no_challenge"
    assert out["attempts"] == 0
    assert page.log == []


def test_a_challenge_that_never_clears_is_retried_and_reported_failed(monkeypatch):
    page = _Page([CHALLENGE])
    out = json.loads(_run(monkeypatch, page, max_attempts=2, timeout_ms=1000))
    assert out["status"] == "failed"
    assert out["attempts"] == 2
    assert out["reason"] == "challenge_still_visible"
    # Each attempt presses, waits, and presses once more while the box is
    # still there: four presses, every one released.
    assert [e[0] for e in page.log].count("down") == 4
    assert [e[0] for e in page.log].count("up") == 4


def test_a_navigation_destroying_the_context_is_waited_out_not_failed(monkeypatch):
    page = _Page([CHALLENGE], throws_after_click=2)

    async def evaluate(_js):
        if "up" not in [e[0] for e in page.log]:
            return CHALLENGE
        if page.throws_after_click:
            page.throws_after_click -= 1
            raise RuntimeError("Execution context was destroyed")
        return CLEAR

    page.evaluate = evaluate
    out = json.loads(_run(monkeypatch, page, max_attempts=1, timeout_ms=3000))
    assert out["status"] == "passed"
    assert out["attempts"] == 1


def test_the_registered_tool_exists():
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert "browser_pass_cloudflare" in names
