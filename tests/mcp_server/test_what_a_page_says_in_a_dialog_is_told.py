"""What a page says in a dialog of the browser's own reaches the caller, and a
question gets OK only from the same call made again after it was told in words,
before any other action.

Nobody listened, and the client closed each dialog by itself: a form that asks
`confirm("Send your application?")` was clicked and never sent, and one that
says "Thank you" in an `alert` was sent and looked as if it had not been
(measured 2026-12-22, firefox-77). The rules are in `dialogs.py`.

The first tests start no browser: a stand-in dialog is handed to the listener
that `attach` registers, and the SERVER'S TOOLS are what is asked. The e2e ones
hold the outcome against a real engine, on pages served from this computer.
"""
from __future__ import annotations

import asyncio
import http.server
import json
import threading
from types import SimpleNamespace

import pytest

from invisible_playwright_mcp.link import text_of
from invisible_playwright_mcp.mcp import actions, dialogs, server
from invisible_playwright_mcp.mcp import work as work_module
from invisible_playwright_mcp.mcp.work import Work

SEND = "Send your application?"
FORM = "https://jobs.example/apply"


class _Dialog:
    """A dialog as the client hands it over, and what it was answered."""

    def __init__(self, type_, message, url=FORM, closes_under=False):
        self.type = type_
        self.message = message
        self.page = SimpleNamespace(url=url)
        self.answers = []
        self.closes_under = closes_under

    async def accept(self):
        await self._answer("accept")

    async def dismiss(self):
        await self._answer("dismiss")

    async def _answer(self, how):
        self.answers.append(how)
        await asyncio.sleep(0.01)
        if self.closes_under:
            raise RuntimeError("Target page, context or browser has been closed")


class _Context:
    def __init__(self):
        self.listeners = {}

    def on(self, event, listener):
        self.listeners[event] = listener


class _Page:
    async def evaluate(self, expression):
        return {"title": "Apply", "fields": 3}

    def locator(self, selector):
        async def input_value(timeout=None):
            return ""
        return SimpleNamespace(first=SimpleNamespace(input_value=input_value))


class _Site:
    """A session that launches nothing, with the real `Dialogs` on a stand-in
    context. `asks` is what a click or a key on its page raises, in this order,
    going on only past a question that got OK, as `confirm(a) && confirm(b)`."""

    def __init__(self, **kwargs):
        self.context = _Context()
        self.dialogs = dialogs.Dialogs()
        self.dialogs.attach(self.context)
        self.asks = []

    async def start(self):
        pass

    async def close(self):
        pass

    def is_usable(self):
        return True

    def page(self):
        return _Page()

    async def describe_pages(self):
        return [{"url": FORM, "active": True}]

    async def says(self, type_="confirm", message=SEND, url=FORM, **kwargs):
        """The page opens a dialog; the listener `attach` registered hears it."""
        dialog = _Dialog(type_, message, url, **kwargs)
        await self.context.listeners["dialog"](dialog)
        return dialog


@pytest.fixture
def site(monkeypatch):
    """`main` open on a stand-in, its actions replaced by ones that only raise
    what `asks` holds. `site.raised` is what came of those."""
    w = Work("default", factory=_Site)
    s = _Site()
    w._open["main"] = s
    w._launched["main"] = {"seed": 1}
    monkeypatch.setattr(server, "work", w)
    s.raised = []

    def replace(name, result):
        async def act(session, *args, **kwargs):
            # A click takes a while: a call sent with it has come in by then.
            await asyncio.sleep(0.01)
            for what in list(s.asks):
                dialog = await s.says(*what)
                s.raised.append(dialog)
                if dialog.answers != ["accept"]:
                    break
            return result
        # A call is known by its action's name and arguments.
        act.__name__ = name
        monkeypatch.setattr(actions, name, act)

    replace("click", "clicked")
    replace("press_key", "pressed")
    replace("click_at", b"png")

    async def documents(session):
        return [SimpleNamespace(target=None)]

    async def snapshot_document(target):
        return {"title": "Apply", "interactive_elements": []}

    monkeypatch.setattr(actions, "documents", documents)
    monkeypatch.setattr(actions, "_snapshot_document", snapshot_document)
    return s


async def _click(selector="#send"):
    return await server.browser_click(selector)


async def _click_that_asks(site, *what):
    """A click during which the page raises one dialog; what it was answered."""
    site.asks = [what or ("confirm", SEND)]
    await _click()
    site.asks = []
    return site.raised[-1].answers


async def test_an_alert_is_accepted_and_told_by_the_next_sentence_only(site):
    alert = await site.says("alert", "Thank you,\n  we have it")
    assert alert.answers == ["accept"]
    assert await _click() == (
        '(the page said in a dialog: "Thank you, we have it")\nclicked')
    assert await _click() == "clicked"


async def _by_the_answer_of_the_click(site):
    """The dialog opens while the click runs, so its own answer says it."""
    site.asks = [("confirm", SEND)]
    assert SEND in await _click()
    site.asks = []


async def _by_snapshot(site):
    """The dialog opens after the click has answered, as some do."""
    await _click()
    await site.says()
    told = json.loads(await server.browser_snapshot())["dialogs"]
    assert told == ['the page asked in a dialog: "%s" and got Cancel. To answer OK, '
                    'do again what made it ask, before any other action' % SEND]


@pytest.mark.parametrize("told", [_by_the_answer_of_the_click, _by_snapshot])
async def test_the_same_call_made_again_after_the_telling_gets_ok_every_time(site, told):
    await told(site)
    assert await _click_that_asks(site) == ["accept"]
    assert await _click_that_asks(site) == ["accept"]


async def test_reading_a_question_in_browser_status_gives_no_yes(site):
    """A program reads the data on its own, and the caller may never see it.
    Known-bad: `recent` counts what it shows as told."""
    await _click()
    assert (await site.says()).answers == ["dismiss"]
    data = (await server.browser_status()).structuredContent["dialogs"]
    assert data == [{"id": 1, "kind": "confirm", "message": SEND, "answered": "cancel"}]
    assert await _click_that_asks(site) == ["dismiss"]


@pytest.mark.parametrize("other", [
    lambda: server.browser_click("#other"), lambda: server.browser_press_key("Enter"),
], ids=["another_button", "a_key"])
async def test_another_call_that_raises_the_same_words_is_asked_anew(site, other):
    """"Delete this row?" told for one row says nothing of the next one."""
    await _click_that_asks(site)

    site.asks = [("confirm", SEND)]
    answer = await other()

    assert site.raised[-1].answers == ["dismiss"]
    assert SEND in answer, "and it is told again"


async def test_a_click_that_asks_two_things_gets_through_at_the_third_call(site):
    """Known-bad: one telling, one yes, which answers the first question only
    every other time and never reaches the end."""
    site.asks = [("confirm", SEND), ("confirm", "Are you sure?")]
    calls = []
    for _ in range(3):
        start = len(site.raised)
        await _click()
        calls.append([d.answers[0] for d in site.raised[start:]])
    assert calls == [["dismiss"], ["accept", "dismiss"], ["accept", "accept"]]


def _a_typing(monkeypatch):
    async def type_text(session, selector, text):
        return actions.Typed("typed into %s" % selector, len(text))

    monkeypatch.setattr(actions, "type_text", type_text)
    return server.browser_type("#name", "Ada")


@pytest.mark.parametrize("between", ["a_typing", "a_key"])
async def test_another_action_in_between_is_a_no_and_the_question_is_told_again(
        site, monkeypatch, between):
    """Told "Overwrite?", a caller that types another name has answered."""
    await _click_that_asks(site)
    await (_a_typing(monkeypatch) if between == "a_typing"
           else server.browser_press_key("Tab"))

    site.asks = [("confirm", SEND)]
    answer = await _click()

    assert site.raised[-1].answers == ["dismiss"]
    assert SEND in answer
    assert await _click_that_asks(site) == ["accept"]


@pytest.mark.parametrize("between", ["a_typing", "a_key"])
async def test_an_action_sent_together_with_the_click_and_before_it_is_a_no_too(
        site, monkeypatch, between):
    """A script holds the queue, so the click has the telling when it comes in;
    the other action was sent first, runs first, and is the no."""
    await _click_that_asks(site)

    async def slow(page, expression):
        await asyncio.sleep(0.05)

    monkeypatch.setattr(_Page, "evaluate", slow)
    script = server.browser_evaluate("document.title")
    other = (_a_typing(monkeypatch) if between == "a_typing"
             else server.browser_press_key("Tab"))

    site.asks = [("confirm", SEND)]

    await asyncio.gather(script, other, _click())

    assert site.raised[-1].answers == ["dismiss"]


async def test_looking_at_the_page_is_not_an_action(site, monkeypatch):
    async def read_text(session, selector, frame=None):
        return "page text"

    monkeypatch.setattr(actions, "read_text", read_text)
    await _click_that_asks(site)

    await server.browser_snapshot()
    await server.browser_read_text()
    await server.browser_evaluate("document.title")
    await server.browser_status()

    assert await _click_that_asks(site) == ["accept"]


async def test_a_late_question_told_by_the_next_click_still_gets_its_ok(site):
    """The answer that tells it is another action's, which ran before the caller
    had read anything: it is no answer to the question."""
    await _click()
    await site.says()
    assert SEND in await _click("#other")

    assert await _click_that_asks(site) == ["accept"]
    assert await _click_that_asks(site) == ["accept"]


@pytest.mark.parametrize("message,url,answered", [
    ("Delete 7 items?", FORM, "accept"),
    ("Delete 7 items?", FORM + "?t=99#top", "accept"),
    ("Delete 12 items?", FORM, "dismiss"),
    ("Delete 7 items?", "https://other.example/apply", "dismiss"),
    ("Delete 7 files?", FORM, "dismiss"),
])
async def test_which_question_is_the_same_one(site, message, url, answered):
    await _click_that_asks(site, "confirm", "Delete 7 items?")
    assert await _click_that_asks(site, "confirm", message, url) == [answered]


async def test_leaving_a_page_is_accepted_and_not_told(site):
    leaving = await site.says("beforeunload", "")
    assert leaving.answers == ["accept"]
    assert (await server.browser_status()).structuredContent["dialogs"] == []
    assert await _click() == "clicked"


async def test_a_script_keeps_its_json_and_uses_up_no_news(site, monkeypatch):
    monkeypatch.setattr(work_module, "ANSWER_WITHIN_S", 0.05)
    gate = asyncio.Event()

    async def type_text(session, selector, text):
        await gate.wait()
        return actions.Typed("typed into %s" % selector, len(text))

    monkeypatch.setattr(actions, "type_text", type_text)
    await server.browser_type("#msg", "y" * 200)
    gate.set()
    await asyncio.sleep(0.05)
    await site.says("alert", "Saved")

    assert json.loads(await server.browser_evaluate("document.title")) == {
        "title": "Apply", "fields": 3}
    said = await server.browser_press_key("Tab")
    assert "has finished: typed into #msg" in said and "Saved" in said


def _a_script_that_asks(site, monkeypatch):
    async def evaluate(page, expression):
        site.raised.append(await site.says())

    monkeypatch.setattr(_Page, "evaluate", evaluate)
    return server.browser_evaluate("window.title")


async def test_a_script_after_another_action_is_not_the_yes(site, monkeypatch):
    await _click_that_asks(site)
    assert await _click_that_asks(site) == ["accept"]
    await server.browser_press_key("Tab")

    await _a_script_that_asks(site, monkeypatch)

    assert site.raised[-1].answers == ["dismiss"]


async def test_a_script_is_not_an_action_so_a_late_question_stays_the_clicks(
        site, monkeypatch):
    """Known-bad: `scripting` begins an action, and what the click raises late
    is taken for the script's, so the click made again never gets its OK."""
    await _click()
    await server.browser_evaluate("document.title")
    await site.says()
    await server.browser_snapshot()
    assert await _click_that_asks(site) == ["accept"]


async def test_an_answer_that_is_a_picture_leaves_the_news_for_the_next_sentence(site):
    await site.says("alert", "Saved")
    picture = await server.browser_click_at(1, 1)
    assert picture.data == b"png"
    assert (await _click()).startswith('(the page said in a dialog: "Saved")\n')


async def test_two_calls_sent_together_do_not_answer_the_question_the_first_raises(site):
    """The answer of the first tells it, and the second was asked for before
    that. Known-bad: take what was told after the input queue, not before."""
    site.asks = [("confirm", SEND)]
    first, second = await asyncio.gather(_click(), _click())
    assert [d.answers for d in site.raised] == [["dismiss"], ["dismiss"]]
    assert SEND in first and SEND in second


async def test_a_typing_that_fails_leaves_the_words_for_the_next_answer(site, monkeypatch):
    """Its answer is the error, so nobody read what the page asked during it.
    Known-bad: take the news before the typing's result."""
    failing = [True]

    async def type_text(session, selector, text):
        site.raised.append(await site.says())
        if failing.pop() if failing else False:
            raise RuntimeError("no such field")
        return actions.Typed("typed into %s" % selector, len(text))

    monkeypatch.setattr(actions, "type_text", type_text)
    with pytest.raises(RuntimeError, match="no such field"):
        await server.browser_type("#msg", "hi")

    answer = text_of(await server.browser_type("#msg", "hi"))

    assert site.raised[-1].answers == ["dismiss"], "OK to words no answer had said"
    assert answer.count(SEND) == 2, "the words of the failed typing were lost"


async def test_a_click_asked_for_before_the_question_was_told_does_not_say_yes(site):
    """The order that matters most: a dialog can reach the process after the
    answer of the click that opened it. Known-bad: decide on what has been told
    when the dialog arrives, not when the call came in."""
    await _click()
    first = await site.says()
    second_answer = await _click()
    second = await site.says()

    assert SEND in second_answer
    assert first.answers == ["dismiss"]
    assert second.answers == ["dismiss"], "OK to a question nobody had read when it clicked"


async def test_a_page_that_closes_under_its_dialog_raises_nothing(site):
    gone = await site.says("alert", "Bye", closes_under=True)
    assert gone.answers == ["accept"]


async def test_a_dialog_is_dismissed_even_when_deciding_fails(site):
    """With a listener there the client closes nothing by itself: a dialog
    left unanswered freezes its page for ever."""
    class Unreadable(_Dialog):
        @property
        def message(self):
            raise LookupError("no words")

        @message.setter
        def message(self, value):
            pass

    dialog = Unreadable("confirm", "")
    with pytest.raises(LookupError):
        await site.context.listeners["dialog"](dialog)
    assert dialog.answers == ["dismiss"]


async def test_status_shows_the_latest_twenty_oldest_first_with_ids_that_go_on(site):
    for n in range(25):
        await site.says("alert", "note %d" % n)
    shown = (await server.browser_status()).structuredContent["dialogs"]
    assert [d["id"] for d in shown] == list(range(6, 26))
    assert shown[0]["message"] == "note 5" and shown[-1]["message"] == "note 24"

    await site.says("alert", "one more")
    shown = (await server.browser_status()).structuredContent["dialogs"]
    assert [d["id"] for d in shown] == list(range(7, 27))


# --- a real engine --------------------------------------------------------------

PAGES = {
    "/form": """<form method="post" action="/apply"
  onsubmit="return confirm('Send your application?')">
  <input name="who" value="Ada"><button id="send">Send</button></form>""",
    "/apply": "<script>alert('Thank you, received')</script><p id=done>sent</p>",
    "/asks-twice": """<form method="post" action="/apply"
  onsubmit="return confirm('Send your application?') && confirm('Are you sure?')">
  <button id="send">Send</button></form>""",
    "/frames": """<iframe src="/inner"></iframe>
<a id="tab" target="_blank" href="/hello">open</a>""",
    "/inner": "<script>document.title = String(confirm('Inside the frame?'))</script>",
    "/hello": "<script>alert('Hello from the new tab')</script>",
    "/twice": """<button id="go" onclick="alert('first'); alert('second');
  document.getElementById('out').textContent += 'done;'">go</button><p id="out"></p>""",
}


@pytest.fixture
def local():
    """The pages above on 127.0.0.1, and the path of every POST."""
    posts = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = ("<!doctype html><meta charset=utf-8>"
                    + PAGES.get(self.path, "")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            posts.append(self.path)
            self.do_GET()

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % httpd.server_port, posts
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.fixture
async def browser(monkeypatch, tmp_path):
    for name in ("STEALTHFOX_PROFILE_DIR", "STEALTHFOX_PROXY", "STEALTHFOX_SEED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STEALTHFOX_HEADLESS", "1")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    work = Work("dialogs-e2e")
    monkeypatch.setattr(server, "work", work)
    opened = await server.browser_open()
    assert not opened.isError, text_of(opened)
    try:
        yield work
    finally:
        await work.close_all()


async def _until(true, what):
    """Wait for something the page does in its own time. It reads nothing
    through the tools: reading a dialog there is telling it."""
    for _ in range(300):
        if true():
            return
        await asyncio.sleep(0.05)
    pytest.fail("never happened: " + what)


def _heard(work, count):
    return lambda: work._open["main"].dialogs._count >= count


@pytest.mark.e2e
async def test_a_form_that_asks_first_is_sent_by_the_second_click_once(browser, local):
    url, posts = local
    await server.browser_navigate(url + "/form")

    first = await server.browser_click("#send")
    await _until(_heard(browser, 1), "the question")
    await asyncio.sleep(0.5)
    assert posts == [], "the first click said yes"

    # The click's own answer says it when the dialog got here first, and the
    # snapshot when it did not: one of the two, once.
    told = first + await server.browser_snapshot()
    assert told.count("Send your application?") == 1 and "got Cancel" in told

    second = await server.browser_click("#send")
    await _until(lambda: posts, "the post")
    await _until(_heard(browser, 3), "the alert after the post")
    await asyncio.sleep(0.5)
    assert posts == ["/apply"]
    said = [d["message"] for d in (await server.browser_status()).structuredContent["dialogs"]]
    assert said == ["Send your application?"] * 2 + ["Thank you, received"]
    later = second + await server.browser_press_key("Tab")
    assert later.count("Thank you, received") == 1


@pytest.mark.e2e
async def test_two_clicks_sent_together_do_not_send_the_form(browser, local):
    url, posts = local
    await server.browser_navigate(url + "/form")

    await asyncio.gather(server.browser_click("#send"), server.browser_click("#send"))
    await _until(_heard(browser, 2), "both questions")
    await asyncio.sleep(1)

    assert posts == [], "sent by a click asked for before the question was told"
    shown = (await server.browser_status()).structuredContent["dialogs"]
    assert [d["answered"] for d in shown] == ["cancel", "cancel"]


@pytest.mark.e2e
async def test_a_form_that_asks_twice_is_sent_once_at_the_third_click(browser, local):
    url, posts = local
    await server.browser_navigate(url + "/asks-twice")

    await server.browser_click("#send")
    await _until(_heard(browser, 1), "the first question")
    await server.browser_snapshot()
    await server.browser_click("#send")
    await _until(_heard(browser, 3), "both questions")
    await asyncio.sleep(0.5)
    assert posts == [], "OK to a question nobody had read"
    await server.browser_snapshot()

    await server.browser_click("#send")
    await _until(lambda: posts, "the post")
    await asyncio.sleep(0.5)
    assert posts == ["/apply"]


@pytest.mark.e2e
async def test_a_frame_and_a_new_tab_are_heard(browser, local):
    url, _ = local
    said = await server.browser_navigate(url + "/frames")
    await _until(_heard(browser, 1), "the confirm in the frame")
    said += await server.browser_click("#tab")
    await _until(_heard(browser, 2), "the alert of the new tab")
    said += await server.browser_press_key("Tab")
    assert 'asked in a dialog: "Inside the frame?" and got Cancel' in said
    assert 'said in a dialog: "Hello from the new tab"' in said


@pytest.mark.e2e
async def test_two_alerts_in_a_row_leave_the_page_usable(browser, local):
    url, _ = local
    await server.browser_navigate(url + "/twice")
    said = await server.browser_click("#go")
    await _until(_heard(browser, 2), "both alerts")
    said += await server.browser_click("#go")
    await _until(_heard(browser, 4), "both alerts again")
    said += await server.browser_press_key("Tab")
    assert said.count('dialog: "first")') == 2 and said.count('dialog: "second")') == 2
    assert "done;done;" in await server.browser_read_text("#out")
