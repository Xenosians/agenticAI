"""A ticket that asks for a change is never closed after Janus only read (live, 16 Dec 2026, SUP-34).

Live: the ticket "lab VM 103 (janus-network-dash) on node hummingbird is down, please start it" was drafted as plan
"Check the current state of VM 103 ..., then start it with the user's approval and confirm it is running." with the
request "Look up the current status of VM 103 ...": the prompt asked for "the ONE concrete action the agent should
send you next", so the model gave the first step. The job read the VM ("reported stopped"), its intent was a read, so
the queue counted read + evidence as finished work, commented and moved SUP-34 to Done. VM 103 never started.

Owner rules (15 Dec 2026): "Reads and ticket comments run on their own; any change waits for my approval" and
"Janus comments what it did, with evidence, and moves the ticket to Done". So:
* the draft's request is the action that RESOLVES the ticket (a change when the ticket asks for one; it then waits
  for the owner's approval), and the draft says whether resolving it changes something (`changes`, a JSON boolean);
* the queue keeps that on the entry (`planned_change`), and a change ticket whose job made no verified change is
  commented and left open for the owner (`no_change_made`), whatever the job's own intent was.
"""
import asyncio

from services.ticket_intake import TicketIntake
from services.ticket_queue import TicketQueue
from services.ticketing.types import TicketCommentsResult, TicketLookupResult, TicketRecord, TicketSearchResult
from services.work_plan import build_work_plan, work_plan_messages

START = "Janus demo rehearsal: lab VM 103 (janus-network-dash) on node hummingbird is down, please start it"
READ_ONLY = ["proxmox_guest_status: QEMU VM 103 (janus-network-dash) on node hummingbird is reported stopped."]


def record(key="SUP-34", summary=START, status="Open"):
    return TicketRecord(provider="jira", key=key, summary=summary, status=status, ticket_type="Task",
                        priority="Medium", assignee=None, reporter="Dana", project_key="SUP", project_name="Support",
                        created_at=None, updated_at=None)


class Tickets:
    def __init__(self, ticket=None):
        self.ticket = ticket or record()

    def get_ticket(self, key):
        return TicketLookupResult(ok=True, status="success", ticket=self.ticket)

    def get_ticket_comments(self, key, *, limit=20, newest=False):
        return TicketCommentsResult(ok=True, status="success", provider="jira", ticket_key=key, comments=[], count=0)


def model(reply):
    async def draft(messages):
        return reply

    return draft


def plan_for(reply, ticket=None):
    return asyncio.run(build_work_plan(Tickets(ticket), "SUP-34", model(reply)))


class Clock:
    def __call__(self):
        return "2026-12-16T08:00:00Z"


class Calls:
    def __init__(self):
        self.calls = []

    def __call__(self, entry, *rest):
        self.calls.append((entry["ticket_key"], *rest))
        return {"ok": True, "comment_id": "1", "previous_status": "Open", "status": "Done"}


def queue(tmp_path, commenter=None, completer=None):
    q = TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one", commenter=commenter,
                    completer=completer, now=Clock())
    q.configure("owner-one", enabled=True, auto_complete=True)
    return q


# ---------------------------------------------------------------- the draft


def test_the_prompt_asks_for_the_action_that_resolves_the_ticket_and_whether_it_changes_something():
    system = work_plan_messages(record(), [])[0]["content"]
    assert "resolves the ticket" in system and "not a first look" in system
    # The flag is about the ticket's need, so a first look drafted for a change ticket still says true.
    assert '"changes" is true when resolving the ticket changes something' in system
    # A change is proposed, never skipped: it still waits for approval downstream.
    assert "approves every change" in system


def test_a_first_look_drafted_for_a_change_ticket_still_keeps_it_open(tmp_path):
    """The live SUP-34 draft shape: the request is a read, but the ticket needs a start."""
    reply = ('{"plan": "Check VM 103, then start it with approval.", '
             '"request": "Look up the current status of VM 103 (janus-network-dash) on node hummingbird.", '
             '"changes": true}')
    plan = plan_for(reply)
    assert plan["changes"] is True
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter, completer)
    q.enqueue("owner-one", "SUP-34", request=plan["request"], plan=plan["plan"], source="label",
              planned_change=plan["changes"])
    claim = q.claim()
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ_ONLY, changed=False,
                      planned_change=False)
    assert entry["state"] == "needs_owner" and entry["last_error"] == "no_change_made"
    assert completer.calls == []


def test_a_change_ticket_is_drafted_as_the_change_and_says_so():
    reply = ('{"plan": "Start the stopped lab VM 103, with approval.", '
             '"request": "Start VM 103 (janus-network-dash) on node hummingbird.", "changes": true}')
    plan = plan_for(reply)
    assert plan["drafted_by"] == "model" and plan["changes"] is True
    assert plan["request"] == "Start VM 103 (janus-network-dash) on node hummingbird."


def test_a_read_only_ticket_says_it_changes_nothing():
    reply = '{"plan": "Read the guest status.", "request": "Is guest 101 on node hummingbird running?", "changes": false}'
    plan = plan_for(reply, record(summary="Is guest 101 on node hummingbird running?"))
    assert plan["drafted_by"] == "model" and plan["changes"] is False


def test_a_draft_without_a_boolean_changes_counts_as_a_change():
    """Unknown is treated as a change: the ticket then stays open after a read instead of closing wrongly."""
    for value in ("", ', "changes": "no"', ', "changes": null', ', "changes": 0'):
        reply = '{"plan": "Read it.", "request": "Is guest 101 on node hummingbird running?"' + value + "}"
        plan = plan_for(reply)
        assert plan["drafted_by"] == "model", value
        assert plan["changes"] is True, value


def test_a_reply_to_the_requester_changes_nothing_on_the_systems():
    reply = ('{"plan": "Ask which VPN client fails.", "request": "Add a comment to SUP-34: \\"Which VPN client and '
             'version do you use?\\"", "changes": true}')
    plan = plan_for(reply)
    # A comment asking the requester is the queue's information request; it never closes the ticket either way.
    assert plan["drafted_by"] == "model" and plan["changes"] is False


def test_no_usable_draft_carries_no_change_flag_to_act_on():
    plan = plan_for("not json")
    assert plan["drafted_by"] == "janus" and plan["request"] == "" and plan["changes"] is None


# ---------------------------------------------------------------- the queue


def test_a_change_ticket_whose_job_only_read_is_commented_and_left_open(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter, completer)
    q.enqueue("owner-one", "SUP-34", request="Look up the current status of VM 103.", plan="Start VM 103.",
              source="label", planned_change=True)
    claim = q.claim()
    # The job itself only planned and ran a read: planned_change from the job is False.
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ_ONLY, changed=False,
                      planned_change=False)
    assert entry["state"] == "needs_owner" and entry["last_error"] == "no_change_made"
    assert len(commenter.calls) == 1 and completer.calls == []


def test_a_change_ticket_whose_change_was_verified_completes(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter, completer)
    q.enqueue("owner-one", "SUP-34", request="Start VM 103.", source="label", planned_change=True)
    claim = q.claim()
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ_ONLY, changed=True,
                      planned_change=True)
    assert entry["state"] == "completed" and completer.calls == [("SUP-34",)]


def test_a_read_ticket_with_evidence_still_completes(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter, completer)
    q.enqueue("owner-one", "SUP-32", request="Is guest 101 on node hummingbird running?", source="label",
              planned_change=False)
    claim = q.claim()
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ_ONLY, changed=False,
                      planned_change=False)
    assert entry["state"] == "completed" and completer.calls == [("SUP-32",)]


def test_an_entry_queued_before_this_change_keeps_the_earlier_rule(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter, completer)
    q.enqueue("owner-one", "SUP-32", request="Is guest 101 on node hummingbird running?", source="label")
    claim = q.claim()
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ_ONLY, changed=False,
                      planned_change=False)
    assert entry["state"] == "completed"


def test_the_label_intake_carries_the_drafts_change_flag_onto_the_entry(tmp_path):
    q = queue(tmp_path)

    class Search:
        def _search_jql(self, jql, *, limit):
            return TicketSearchResult(ok=True, status="success", provider="jira", tickets=[record()], count=1)

        def close(self):
            pass

    async def draft(owner, key):
        return {"ok": True, "ticket": {"key": key, "summary": START}, "plan": "Start VM 103.",
                "request": "Start VM 103 (janus-network-dash) on node hummingbird.", "changes": True,
                "drafted_by": "model"}

    asyncio.run(TicketIntake(q, tickets=lambda: Search(), draft=draft).run_once())
    assert q.latest_for_ticket("owner-one", "SUP-34")["planned_change"] is True
