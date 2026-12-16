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
* a ticket without a usable draft is not queued and is tried again on the next pass (it may have been clarified);
* at most ``per_pass`` tickets are drafted per pass (each draft is a model turn); the rest wait for the next pass.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Awaitable, Callable

INTAKE_LABEL = "janus"
SEARCH_LIMIT = 25
PER_PASS = 3
LABEL = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def intake_jql(label: str) -> str:
    """The open tickets carrying ``label``, oldest first; the label is checked, never pasted as free text."""
    if not isinstance(label, str) or not LABEL.fullmatch(label):
        raise ValueError("A ticket label is 1-64 letters, digits, dots, dashes or underscores.")
    return f'labels = "{label}" AND statusCategory != Done ORDER BY created ASC'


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

        taken = self.queue.taken_keys()
        queued: list[str] = []
        skipped: dict[str, str] = {}
        for ticket in result.tickets:
            key = ticket.key
            if key in taken:
                skipped[key] = "already_taken"
                continue
            if len(queued) >= self.per_pass:
                break
            reason = await self._take(owner, key)
            if reason is None:
                queued.append(key)
            else:
                skipped[key] = reason
        return {"seen": len(result.tickets), "queued": queued, "skipped": skipped}

    def _search(self):
        service = self._tickets()
        if service is None:
            return None
        try:
            return service._search_jql(self.jql, limit=SEARCH_LIMIT)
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
            return "no_usable_draft"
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
