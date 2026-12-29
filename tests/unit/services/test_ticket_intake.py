"""Automatic ticket intake: open tickets carrying the owner's label enter the auto-work queue (owner decision,
15 Dec 2026 22:3x: "Tickets with a label (e.g. janus) are picked up").

The intake reads tickets in trusted code (no model, no routing) and enqueues each new labelled ticket with its
drafted plan. A ticket is taken once per label sighting: a ticket the owner cancelled, or one that is already done,
is never taken again on its own.
"""
import asyncio

import pytest

from services.ticket_intake import INTAKE_LABEL, TicketIntake, intake_jql
from services.ticket_queue import TicketQueue
from services.ticketing.types import TicketRecord, TicketSearchResult


class Clock:
    def __init__(self, value="2026-12-16T08:00:00Z"):
        self.value = value

    def __call__(self):
        return self.value


class Tickets:
    """A ticket service stand-in: answers one JQL search with the given records, and counts searches."""

    def __init__(self, records=(), ok=True):
        self.records = list(records)
        self.ok = ok
        self.searches = []
        self.closed = 0

    def _search_jql(self, jql, *, limit):
        self.searches.append((jql, limit))
        if not self.ok:
            return TicketSearchResult(ok=False, status="error", error="Jira search request failed.")
        return TicketSearchResult(ok=True, status="success", provider="jira", tickets=self.records,
                                  count=len(self.records))

    def close(self):
        self.closed += 1


def record(key, summary="VM 105 is down, please start it", status="Open"):
    return TicketRecord(provider="jira", key=key, summary=summary, status=status, project_key=key.split("-")[0])


def drafter(request="Start VM 105 on node hummingbird.", plan="Start the stopped lab VM."):
    calls = []

    async def draft(owner, key):
        calls.append((owner, key))
        return {"ok": True, "ticket": {"key": key, "summary": "VM 105 is down"}, "plan": plan, "request": request,
                "drafted_by": "model"}

    draft.calls = calls
    return draft


def queue(tmp_path, enabled=True):
    q = TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one", now=Clock())
    if enabled:
        q.configure("owner-one", enabled=True)
    return q


def intake(q, tickets, draft, **options):
    return TicketIntake(q, tickets=lambda: tickets, draft=draft, **options)


def test_the_search_is_the_owners_open_labelled_tickets_and_names_nothing_else():
    jql = intake_jql(INTAKE_LABEL)
    assert INTAKE_LABEL == "janus"
    assert 'labels = "janus"' in jql
    assert "statusCategory != Done" in jql
    assert jql.endswith("ORDER BY created ASC")
    with pytest.raises(ValueError):
        intake_jql('janus" OR project = SECRET')


def test_a_labelled_ticket_enters_the_queue_once_with_its_drafted_request(tmp_path):
    q = queue(tmp_path)
    tickets = Tickets([record("SUP-41")])
    draft = drafter()
    taken = asyncio.run(intake(q, tickets, draft).run_once())

    assert taken == {"seen": 1, "queued": ["SUP-41"], "skipped": {}}
    entry = q.latest_for_ticket("owner-one", "SUP-41")
    assert entry["state"] == "queued"
    assert entry["request"] == "Start VM 105 on node hummingbird."
    assert entry["plan"] == "Start the stopped lab VM."
    assert entry["source"] == "label"
    assert draft.calls == [("owner-one", "SUP-41")]
    assert tickets.closed == 1

    again = asyncio.run(intake(q, tickets, draft).run_once())
    assert again["queued"] == [] and again["skipped"] == {"SUP-41": "already_taken"}
    assert draft.calls == [("owner-one", "SUP-41")]  # never drafted twice


def test_a_ticket_the_owner_cancelled_is_not_taken_again_on_its_own(tmp_path):
    q = queue(tmp_path)
    tickets = Tickets([record("SUP-42")])
    asyncio.run(intake(q, tickets, drafter()).run_once())
    entry = q.latest_for_ticket("owner-one", "SUP-42")
    q.cancel("owner-one", entry["id"], by="owner-one")

    again = asyncio.run(intake(q, tickets, drafter()).run_once())
    assert again["queued"] == [] and again["skipped"] == {"SUP-42": "already_taken"}
    assert q.latest_for_ticket("owner-one", "SUP-42")["state"] == "cancelled"


def test_nothing_is_read_while_the_queue_is_off_paused_or_unowned(tmp_path):
    for configure in ({"enabled": False}, {"enabled": True, "paused": True}):
        q = queue(tmp_path / str(len(configure)), enabled=False)
        q.configure("owner-one", **configure)
        tickets = Tickets([record("SUP-43")])
        assert asyncio.run(intake(q, tickets, drafter()).run_once()) is None
        assert tickets.searches == []

    unowned = TicketQueue(tmp_path / "unowned" / "ticket-queue.json", owner=None, now=Clock())
    tickets = Tickets([record("SUP-43")])
    assert asyncio.run(intake(unowned, tickets, drafter()).run_once()) is None
    assert tickets.searches == []


def test_a_ticket_without_a_usable_draft_waits_for_the_owner_and_is_not_queued(tmp_path):
    q = queue(tmp_path)
    tickets = Tickets([record("SUP-44")])
    taken = asyncio.run(intake(q, tickets, drafter(request="")).run_once())
    assert taken["queued"] == [] and taken["skipped"] == {"SUP-44": "no_usable_draft"}
    assert q.latest_for_ticket("owner-one", "SUP-44") is None

    # The next pass tries again: the ticket may have been clarified since.
    again = asyncio.run(intake(q, tickets, drafter()).run_once())
    assert again["queued"] == ["SUP-44"]


def test_an_undraftable_ticket_is_tried_less_and_less_often_until_it_changes(tmp_path):
    q, ticket, draft = queue(tmp_path), record("SUP-44"), drafter(request="")
    work = intake(q, Tickets([ticket]), draft)
    for _ in range(16):
        asyncio.run(work.run_once())
    assert len(draft.calls) == 5  # passes 1, 2, 4, 8 and 16

    ticket.updated_at = "2026-12-16T09:00:00.000+0700"
    asyncio.run(work.run_once())
    assert len(draft.calls) == 6


def test_a_ticket_nothing_can_resolve_is_drafted_again_only_after_it_changed(tmp_path):
    q, ticket, calls = queue(tmp_path), record("SUP-44"), []

    async def draft(owner, key):
        calls.append(key)
        return {"plan": "Nothing Janus can do resolves it.", "request": "", "reason": "no_capability"}

    work = intake(q, Tickets([ticket]), draft)
    skipped = [asyncio.run(work.run_once())["skipped"]["SUP-44"] for _ in range(70)]
    assert skipped[:2] == ["no_capability", "waiting_for_change"] and calls == ["SUP-44"]
    ticket.updated_at = "2026-12-16T09:00:00.000+0700"
    asyncio.run(work.run_once())
    assert len(calls) == 2


def test_a_failed_jira_search_changes_nothing_and_says_so(tmp_path):
    q = queue(tmp_path)
    tickets = Tickets(ok=False)
    taken = asyncio.run(intake(q, tickets, drafter()).run_once())
    assert taken == {"seen": 0, "queued": [], "skipped": {}, "error": "tickets_read_failed"}
    assert q.status("owner-one")["entries"] == []


def test_a_pass_takes_at_most_its_limit_and_the_rest_wait_for_the_next_pass(tmp_path):
    q = queue(tmp_path)
    tickets = Tickets([record(f"SUP-{number}") for number in range(50, 56)])
    taken = asyncio.run(intake(q, tickets, drafter(), per_pass=2).run_once())
    assert taken["queued"] == ["SUP-50", "SUP-51"]
    assert tickets.searches[0][1] == 25
    nxt = asyncio.run(intake(q, tickets, drafter(), per_pass=2).run_once())
    assert nxt["queued"] == ["SUP-52", "SUP-53"]


def test_a_drafting_refusal_for_one_ticket_does_not_stop_the_others(tmp_path):
    q = queue(tmp_path)
    tickets = Tickets([record("SUP-60"), record("SUP-61")])

    async def draft(owner, key):
        if key == "SUP-60":
            from services.work_plan import WorkPlanRefused
            raise WorkPlanRefused("ticket_not_found", "Ticket SUP-60 was not found.", status=404)
        return {"ok": True, "ticket": {"key": key, "summary": "x"}, "plan": "p", "request": "Start VM 105.",
                "drafted_by": "model"}

    taken = asyncio.run(intake(q, tickets, draft).run_once())
    assert taken["queued"] == ["SUP-61"]
    assert taken["skipped"] == {"SUP-60": "ticket_not_found"}
