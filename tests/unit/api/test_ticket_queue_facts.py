"""What a finished job tells the ticket queue (api/ticket_queue.queue_job_facts): its evidence, whether a governed
change was verified, and whether its plan held a change at all. Read only from trusted fields of the job result:
each step's status, the trusted tool result, and the Hub's validated semantic effect.
"""
import asyncio
from types import SimpleNamespace

from api.app import record_queue_outcome
from api.ticket_queue import queue_job_facts
from services.ticket_queue import TicketQueue


def step(tool, answer, *, effect="read", status="success", result=None):
    return {"status": status, "proposed_tool": tool, "answer": answer,
            "semantic_intent": {"effect": effect},
            "tool_result": result if result is not None else {"ok": status == "success", "status": status}}


def test_a_read_job_is_evidence_without_a_change_or_a_planned_change():
    job = {"status": "success", "results": [step("proxmox_guest_status", "VM 101 is reported running.")]}
    status, error, retryable, evidence, changed, planned = queue_job_facts(job)
    assert (status, changed, planned) == ("completed", False, False)
    assert evidence == ["proxmox_guest_status: VM 101 is reported running."]


def test_a_verified_change_is_a_change():
    job = {"status": "success", "results": [step("proxmox_guest_start", "Started VM 105.", effect="mutation",
                                                 result={"ok": True, "status": "success",
                                                         "mutation_performed": True, "verification_ok": True})]}
    status, _error, _retryable, evidence, changed, planned = queue_job_facts(job)
    assert (status, changed, planned) == ("completed", True, True)
    assert evidence == ["proxmox_guest_start: Started VM 105."]


def test_a_planned_change_that_only_read_is_a_planned_change_without_a_change():
    job = {"status": "success", "results": [
        step("proxmox_guest_status", "VM 105 is reported running."),
        step("proxmox_guest_start", "It is already running.", effect="mutation", status="denied",
             result={"ok": False, "status": "denied"}),
    ]}
    _status, _error, _retryable, evidence, changed, planned = queue_job_facts(job)
    assert (changed, planned) == (False, True)
    assert evidence == ["proxmox_guest_status: VM 105 is reported running."]


def test_waiting_for_an_approval_keeps_the_reads_as_evidence():
    job = {"status": "approval_required", "results": [
        step("proxmox_guest_status", "VM 105 is reported stopped."),
        step("proxmox_guest_start", "Starting VM 105 requires approval.", effect="mutation",
             status="approval_required", result={}),
    ]}
    status, _error, retryable, evidence, changed, planned = queue_job_facts(job)
    assert status == "waiting_approval" and retryable is False
    assert evidence == ["proxmox_guest_status: VM 105 is reported stopped."]
    assert (changed, planned) == (False, True)


def test_a_failed_job_keeps_its_error_and_retries():
    status, error, retryable, evidence, _changed, _planned = queue_job_facts(
        {"status": "error", "error": "model_timeout", "results": []})
    assert (status, error, retryable, evidence) == ("failed", "model_timeout", True, [])


OWN_TICKET = [
    step("ticket_comments", "SUP-33 has 1 comment.", result={"ok": True, "status": "success", "ticket_key": "SUP-33"}),
    step("ticket_get", "SUP-33 is Open.", result={"ok": True, "status": "success", "ticket": {"key": "SUP-33"}}),
]


def test_reading_the_queued_ticket_itself_is_not_evidence():
    """Live 29 Dec 2026, SUP-33 ("the VPN does not work for me"): the draft was "Read all comments on SUP-33". Such a job
    only looked at the question."""
    job = {"status": "success", "results": OWN_TICKET}
    assert queue_job_facts(job, "SUP-33")[3] == []
    # Another ticket's reading can be what was asked for, and a comment on the ticket is an action.
    assert len(queue_job_facts(job, "SUP-41")[3]) == 2
    asked = step("ticket_add_comment", "Commented on SUP-33.", effect="mutation",
                 result={"ok": True, "status": "success", "ticket_key": "SUP-33"})
    assert queue_job_facts({"status": "success", "results": [asked]}, "SUP-33")[3] == [
        "ticket_add_comment: Commented on SUP-33."]


def test_a_job_that_only_read_its_own_ticket_never_closes_it(tmp_path):
    closed = []
    queue = TicketQueue(tmp_path / "ticket-queue.json", owner="owner-one",
                        commenter=lambda entry, *rest: {"ok": True, "comment_id": "1"},
                        completer=lambda entry, *rest: closed.append(entry["ticket_key"]) or {"ok": True, "status": "Done"})
    queue.configure("owner-one", enabled=True, auto_complete=True)
    queue.enqueue("owner-one", "SUP-33", request="Read all comments on SUP-33.", planned_change=False)
    job = SimpleNamespace(submission_id=queue.claim()["submission_id"], job_id="0123abcd")
    asyncio.run(record_queue_outcome(SimpleNamespace(ticket_queue=queue), job,
                                     result_dict={"status": "success", "results": OWN_TICKET}))
    entry = queue.latest_for_ticket("owner-one", "SUP-33")
    assert (entry["state"], entry["last_error"], closed) == ("needs_owner", "no_action", [])


def comment_step(allowed=("ticket_add_comment",), status="clarification_required"):
    """A step the router planned and that never ran: it asked for the comment's exact words."""
    return {"status": status, "proposed_tool": None, "answer": "Please provide the required comment before I continue.",
            "semantic_intent": {"effect": "mutation", "allowed_tools": list(allowed)}, "tool_result": None}


def test_a_comment_step_is_not_a_planned_change():
    """Live 17 Dec 2026, SUP-37 ("is guest 101 on node hummingbird running?"): the draft's request ended "... and report
    its status in a comment on SUP-37", the read succeeded, the comment step asked for its exact words, and the read
    ticket was left open as a change that never happened. Ticket comments are not changes (owner, 15 Dec 2026:
    "Reads and ticket comments run on their own"), and the queue posts its own result comment anyway."""
    read = "QEMU VM 101 (janus-ai-server) on node hummingbird is reported running."
    job = {"status": "success", "results": [step("proxmox_guest_status", read), comment_step()]}
    status, _error, _retryable, evidence, changed, planned = queue_job_facts(job)
    assert (status, changed, planned) == ("completed", False, False)
    assert evidence == [f"proxmox_guest_status: {read}"]


def test_every_other_change_step_is_still_a_planned_change():
    job = {"status": "success", "results": [step("proxmox_guest_status", "VM 105 is reported stopped."),
                                            comment_step(allowed=("proxmox_guest_start",))]}
    assert queue_job_facts(job)[5] is True
    # A step that may be a comment or something else is a change.
    job["results"][1] = comment_step(allowed=("ticket_add_comment", "ticket_transition"))
    assert queue_job_facts(job)[5] is True
    # A change step that names no capability is never assumed harmless.
    job["results"][1] = comment_step(allowed=())
    assert queue_job_facts(job)[5] is True
