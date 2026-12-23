"""What a page says in a dialog of the browser's own (`alert`, `confirm`,
`prompt`), and what it is answered.

⛔ NOBODY HEARD THEM. With nothing listening, the engine's client closes every
dialog by itself: an `alert` goes and a `confirm` gets Cancel, in silence.
Measured 2026-12-22 on firefox-77, on local forms: one that asks
`confirm("Send your application?")` before it sends was clicked and never sent,
and one that says "Thank you" in an `alert` was sent and looked as if it had not
been. The page had answered both times, and the caller, the only one who could
act on it, was never told.

So the answers stay what they were, and what the page said is told:

  an alert       closed, as before; there is nothing else to answer.
  a question     Cancel, as before, and its words are told to the caller. The
                 same call made again, before any other action, gets OK: doing
                 the same thing again, knowing what it asks, is the yes.
  leaving        `beforeunload` is accepted, as before, and not told: the
                 navigation that raises it is the caller's own.

⛔ NEVER OK TO A QUESTION THE CALLER HAD NOT READ WHEN IT ASKED FOR THE ACTION.
The other design, OK to everything, sends the form at the first click and also
deletes the account. What follows from it:

  the yes belongs to the call. "Delete this row?" told for one row says nothing
  of the next one, whose button is another selector. And a click that makes the
  page ask two things, one after the other, gets there: each time it is made
  again it says yes to all it had been told.

  another action in between is a no. Told "Overwrite the file?", a caller that
  types another name and saves again has answered; asked once more, about the
  other name, it is told once more. Looking at the page is not an action.

  told is in words. The answer of an action and `browser_snapshot` say what the
  page said, once (`news`). `browser_status` has it as data (`recent`), which a
  program reads on its own, so that gives no yes.

  what counts is what had been told when the call came in (`told`), not when its
  question arrives: of two clicks sent together the answer of the first tells
  the question, and the second was asked for before that. A dialog can also come
  after the answer of the click that opened it: 2 clicks of 32, measured the
  same day, all on a page that asks once a request has come back. It is taken
  for the last action's, which is why a script (`Work.scripting`) is not one.

  the same words are the same question, at the same address without its query.
  "Pay 5?" is not "Pay 5000?".
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from ..quiet import swallow

#: How many of the latest dialogs are kept, to be told and for `browser_status`.
KEPT = 20

#: What makes two questions the same one: the address of the page (the engine's
#: client does not say which frame asked), the kind, and the words.
Question = tuple[str, str, str]


@dataclass
class Dialog:
    id: int
    kind: str      # alert, confirm or prompt
    message: str   # the page's own words: untrusted, like any text of the page
    answered: str  # ok or cancel
    question: Optional[Question]  # None for an alert, which asks nothing
    action: str    # the call that made the page ask: the last one begun
    said: bool = False  # an answer has said it in words

    def sentence(self) -> str:
        quoted = '"%s"' % " ".join(self.message.split())
        if self.question is None:
            return "the page said in a dialog: %s" % quoted
        if self.answered == "ok":
            return "the page asked in a dialog: %s and got OK" % quoted
        return ("the page asked in a dialog: %s and got Cancel. To answer OK, do "
                "again what made it ask, before any other action" % quoted)


class Dialogs:
    """The dialogs of one browser: every page of its context, their frames too."""

    def __init__(self) -> None:
        self._recent: deque[Dialog] = deque(maxlen=KEPT)
        self._count = 0
        #: What the caller has been told, and has not said no to: which call
        #: makes the page ask what.
        self._told: set[tuple[str, Question]] = set()
        #: The last action begun, and the questions it says yes to.
        self._action = ""
        self._agreed: frozenset[Question] = frozenset()

    def attach(self, context: Any) -> None:
        # On the context: one listener hears the page, its frames and every tab
        # a site opens, from the tab's first script on.
        context.on("dialog", self._answer)

    async def _answer(self, dialog: Any) -> None:
        """⛔ EVERY PATH ENDS IN AN ANSWER: with a listener there the client
        closes nothing by itself, and a page waits for its dialog for ever."""
        yes = False
        try:
            yes = self._heard(dialog)
        finally:
            with swallow("a page that closes takes its dialog with it"):
                await (dialog.accept() if yes else dialog.dismiss())

    def _heard(self, dialog: Any) -> bool:
        """Keep what the page said, and decide: True is OK."""
        if dialog.type == "beforeunload":
            return True
        question = None
        if dialog.type in ("confirm", "prompt"):
            page = getattr(dialog, "page", None)
            address = re.split(r"[?#]", page.url if page else "", maxsplit=1)[0]
            question = (address, dialog.type, dialog.message)
        yes = question is None or question in self._agreed
        self._count += 1
        self._recent.append(Dialog(self._count, dialog.type, dialog.message,
                                   "ok" if yes else "cancel", question, self._action))
        return yes

    def told(self, action: str) -> frozenset[Question]:
        """What the caller knows by now that this call makes the page ask: taken
        when the call comes in, for `starting`."""
        return frozenset(question for made, question in self._told if made == action)

    def starting(self, action: str, known: frozenset[Question]) -> None:
        """An action begins. It says yes to what its caller knew it makes the
        page ask, and no to what was told of any other."""
        self._told = {(made, question) for made, question in self._told if made == action}
        self._action, self._agreed = action, known & self.told(action)

    def news(self) -> list[str]:
        """What the page said that no answer has said yet; once."""
        fresh = [dialog for dialog in self._recent if not dialog.said]
        for dialog in fresh:
            dialog.said = True
            if dialog.question is not None:
                self._told.add((dialog.action, dialog.question))
        return [dialog.sentence() for dialog in fresh]

    def recent(self) -> list[Dialog]:
        """The latest dialogs, oldest first. Looking changes nothing."""
        return list(self._recent)


def of(session: Any) -> Dialogs:
    """The dialogs of a browser; none for one that is not there."""
    return getattr(session, "dialogs", None) or Dialogs()
