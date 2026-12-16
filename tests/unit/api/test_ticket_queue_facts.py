"""What a finished job tells the ticket queue (api/ticket_queue.queue_job_facts): its evidence, whether a governed
change was verified, and whether its plan held a change at all. Read only from trusted fields of the job result:
each step's status, the trusted tool result, and the Hub's validated semantic effect.
"""
from api.ticket_queue import queue_job_facts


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
