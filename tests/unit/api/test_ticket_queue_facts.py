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
