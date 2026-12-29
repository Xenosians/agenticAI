"""Automatic intake for the owner's ticket auto-work queue (owner decision, 15 December 2026, 22:3x WIB:
"Tickets with a label (e.g. janus) are picked up; tickets created from Janus can get it automatically").

One pass reads the open tickets carrying the label with one bounded JQL search (trusted code: no model, no
routing), and for each ticket the queue has never held drafts the work plan with the same trusted read the
browser's "Work on it" uses (``api/work_overview.draft_work_plan_for``), then enqueues its exact request. From
there the queue, Phoenix's dispatcher and the normal job path take over, with every approval unchanged.

Rules:

* nothing is read while the queue is off, paused or has no owner;
* a ticket is taken once: any entry for its key, even a cancelled or finished one, means "already taken", so a
  ticket the owner cancelled is never taken again on its own (the queue keeps its newest 500 entries);
* the one exception is a ticket whose requester Janus asked for something: a comment written after that question, by
  anyone but Janus, brings it back with a new draft (at most ``MAX_QUESTIONS`` questions for one ticket);
* a ticket without a usable draft is not queued. It is tried again after 1, 2, 4 ... up to 60 passes, or at once when
  the ticket changed; one that nothing Janus can do resolves is tried again only after it changed;
* at most ``per_pass`` tickets are drafted per pass (each draft is a model turn); the rest wait for the next pass.
"""
from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime
from typing import Any, Awaitable, Callable

INTAKE_LABEL = "janus"
SEARCH_LIMIT = 25
PER_PASS = 3
LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}")
ANSWER_COMMENTS = 20
SLOWEST_PASSES = 60


def intake_jql(label: str) -> str:
    """The open tickets carrying ``label``, oldest first; the label is checked, never pasted as free text."""
    if not isinstance(label, str) or not LABEL.fullmatch(label):
        raise ValueError("A ticket label is 1-64 letters, digits, dots, dashes or underscores.")
    return f'labels = "{label}" AND statusCategory != Done ORDER BY created ASC'


def _moment(value: Any) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return at if at.tzinfo is not None else None


def _plain(text: Any) -> str:
    return " ".join(str(text or "").split()).strip(' "\u201c\u201d').casefold()


def has_answer(comments: list, question: dict) -> bool:
    """Whether someone wrote after Janus's newest question on the ticket.

    Janus's own comments are known by their ids or by the question's words, and the ticket system's own order decides.
    When the question is not among the comments read, the time the queue finished asking decides.
    """
    own = [number for number, comment in enumerate(comments)
           if comment.id in question["own"] or _plain(comment.body) == _plain(question["text"])]
    if own:
        return own[-1] + 1 < len(comments)
    asked = _moment(question["since"])
    written = [_moment(comment.created_at) for comment in comments]
    return asked is not None and any(at is not None and at > asked for at in written)


class TicketIntake:
    def __init__(
        self,
        queue,
        *,
        tickets: Callable[[], Any],
        draft: Callable[[str, str], Awaitable[dict]],
        label: str = INTAKE_LABEL,
        per_pass: int = PER_PASS,
    ) -> None:
        self.queue = queue
        self._tickets = tickets
        self._draft = draft
        self.jql = intake_jql(label)
        self.per_pass = max(1, int(per_pass))
        self._passes = 0
        # Tickets that gave no work: the version seen, how often it was tried, and the pass from which to try again.
        self._tried: dict[str, tuple[Any, int, float]] = {}
        # Tickets waiting for an answer: the version whose comments held none.
        self._unanswered: dict[str, Any] = {}

    async def run_once(self) -> dict | None:
        """One intake pass; None while the queue may not run (nothing is read then)."""
        if not self.queue.running():
            return None
        owner = self.queue.owner
        result = await asyncio.to_thread(self._search)
        if result is None:
            return {"seen": 0, "queued": [], "skipped": {}, "error": "tickets_not_configured"}
        if not result.ok:
            return {"seen": 0, "queued": [], "skipped": {}, "error": "tickets_read_failed"}

        self._passes += 1
        listed = {ticket.key for ticket in result.tickets}
        self._tried = {key: seen for key, seen in self._tried.items() if key in listed}
        self._unanswered = {key: seen for key, seen in self._unanswered.items() if key in listed}
        taken = self.queue.taken_keys()
        waiting = self.queue.waiting_for_answer()
        queued: list[str] = []
        skipped: dict[str, str] = {}
        for ticket in result.tickets:
            key = ticket.key
            if key in taken and key not in waiting:
                skipped[key] = "already_taken"
                continue
            if len(queued) >= self.per_pass:
                break
            version, tries, again = self._tried.get(key, (None, 0, 0))
            unchanged = version == ticket.updated_at
            if unchanged and self._passes < again:
                skipped[key] = "waiting_for_change"
                continue
            if key in waiting and not await self._answered(ticket, waiting[key]):
                skipped[key] = "waiting_for_answer"
                continue
            reason = await self._take(owner, key)
            if reason is None:
                queued.append(key)
                self._tried.pop(key, None)
            else:
                skipped[key] = reason
                tries = tries + 1 if unchanged else 1
                pause = math.inf if reason == "no_capability" else min(2 ** (tries - 1), SLOWEST_PASSES)
                self._tried[key] = (ticket.updated_at, tries, self._passes + pause)
        return {"seen": len(result.tickets), "queued": queued, "skipped": skipped}

    async def _answered(self, ticket, question: dict) -> bool:
        """Whether the requester answered; the comments are read again only after the ticket changed."""
        if ticket.updated_at and self._unanswered.get(ticket.key) == ticket.updated_at:
            return False
        read = await asyncio.to_thread(
            self._read, lambda service: service.get_ticket_comments(ticket.key, limit=ANSWER_COMMENTS, newest=True))
        if read is None or not read.ok:
            return False
        if has_answer(list(read.comments), question):
            return True
        self._unanswered[ticket.key] = ticket.updated_at
        return False

    def _search(self):
        return self._read(lambda service: service._search_jql(self.jql, limit=SEARCH_LIMIT))

    def _read(self, read: Callable[[Any], Any]):
        service = self._tickets()
        if service is None:
            return None
        try:
            return read(service)
        finally:
            close = getattr(service, "close", None)
            if callable(close):
                close()

    async def _take(self, owner: str, key: str) -> str | None:
        """Draft and enqueue one ticket; None when queued, else a fixed reason name (never provider text)."""
        from services.ticket_queue import TicketQueueError
        from services.work_plan import WorkPlanRefused

        try:
            plan = await self._draft(owner, key)
        except WorkPlanRefused as refused:
            return refused.code
        except Exception as exc:  # noqa: BLE001 - one ticket's failure never stops the pass
            print(f"[TICKET_INTAKE] draft failed ticket={key} error={type(exc).__name__}", flush=True)
            return "draft_failed"
        if not isinstance(plan, dict):
            return "no_usable_draft"
        request = str(plan.get("request") or "").strip()
        if not request:
            return "no_capability" if plan.get("reason") == "no_capability" else "no_usable_draft"
        ticket = plan.get("ticket")
        ticket = ticket if isinstance(ticket, dict) else {}
        changes = plan.get("changes")
        try:
            self.queue.enqueue(owner, key, request=request, plan=str(plan.get("plan") or ""),
                               summary=str(ticket.get("summary") or ""), by="janus", source="label",
                               planned_change=changes if isinstance(changes, bool) else None)
        except TicketQueueError as refused:
            return refused.code
        return None
