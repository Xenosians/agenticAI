"""The owner-controlled ticket auto-work queue: durable state, bounded retries, claims and auto-complete.

The queue never calls Jira itself; tests inject the completion callback and the ledger, exactly as the API layer
does, so every assertion is about durable queue behaviour rather than a provider fixture.
"""
import json
from pathlib import Path

import pytest

from services.ticket_queue import TicketQueue, TicketQueueError, _uuid_from


class Clock:
    def __init__(self, value="2026-12-15T08:00:00Z"):
        self.value = value

    def __call__(self):
        return self.value

    def add(self, seconds):
        from datetime import datetime, timedelta, timezone
        moment = datetime.strptime(self.value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        self.value = (moment + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


class Completer:
    def __init__(self, result=None):
        self.calls = []
        self.result = result or {"ok": True, "previous_status": "Waiting for support", "status": "Done"}

    def __call__(self, entry):
        self.calls.append(entry["ticket_key"])
        return self.result


class Ledger:
    def __init__(self):
        self.rows = []

    def record(self, action, *, subject, reason, details=None):
        self.rows.append({"action": action, "subject": subject, "reason": reason, "details": details or {}})
        return self.rows[-1]


def queue(tmp_path, *, completer=None, ledger=None, clock=None, **options):
    clock = clock or Clock()
    return TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one",
                       completer=completer, ledger=ledger, now=clock, **options)


def added(q, key="SUP-31", request='Add a comment to SUP-31: "Please confirm the exact host."', **options):
    return q.enqueue("owner-one", key, request=request, plan="Ask for the missing host.", summary="Matrix",
                     **options)


def test_the_queue_starts_off_and_survives_a_restart(tmp_path):
    path = tmp_path / "automation" / "ticket-queue.json"
    first = TicketQueue(path, owner="owner-one")
    assert first.status("owner-one")["enabled"] is False
    assert first.status("owner-one")["auto_complete"] is False
    first.configure("owner-one", enabled=True, auto_complete=True, max_attempts=4)

    second = TicketQueue(path, owner="owner-one")
    public = second.status("owner-one")
    assert public["enabled"] is True and public["auto_complete"] is True
    assert public["max_attempts"] == 4
    assert public["running"] is True


def test_a_damaged_state_file_is_moved_aside_and_the_queue_starts_off(tmp_path):
    path = tmp_path / "automation" / "ticket-queue.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    q = TicketQueue(path, owner="owner-one")

    assert q.status("owner-one")["enabled"] is False
    assert not path.exists()
    assert list(path.parent.glob("ticket-queue.json.corrupt-*"))


def test_another_account_cannot_read_or_change_the_queue(tmp_path):
    q = queue(tmp_path)
    with pytest.raises(TicketQueueError) as refused:
        q.status("someone-else")
    assert refused.value.code == "ticket_queue_owner_only"
    with pytest.raises(TicketQueueError):
        q.configure("someone-else", enabled=True)
    with pytest.raises(TicketQueueError):
        q.enqueue("someone-else", "SUP-31", request="Update SUP-31 priority to High")


def test_the_owner_switches_the_queue_and_auto_complete_with_an_audit_row(tmp_path):
    q = queue(tmp_path)
    state = q.configure("owner-one", enabled=True, auto_complete=True, by="owner-one")
    assert state["enabled"] and state["auto_complete"] and state["running"]

    audit = q._state["audit"]
    assert audit[-1]["action"] == "owner_configured"
    assert audit[-1]["details"] == {"enabled": True, "auto_complete": True}


def test_enqueue_checks_the_key_and_the_exact_request_and_refuses_a_duplicate(tmp_path):
    q = queue(tmp_path)
    with pytest.raises(TicketQueueError) as key:
        q.enqueue("owner-one", "not a key", request="x")
    assert key.value.code == "ticket_key_invalid"
    with pytest.raises(TicketQueueError) as request:
        q.enqueue("owner-one", "SUP-31", request="  ")
    assert request.value.code == "request_required"

    first = added(q)
    assert first["state"] == "queued" and first["attempts"] == 0
    assert first["information_request"] is True
    with pytest.raises(TicketQueueError) as duplicate:
        added(q)
    assert duplicate.value.code == "ticket_already_queued"


def test_a_claim_is_leased_and_bound_to_one_idempotent_job(tmp_path):
    q = queue(tmp_path)
    added(q)
    assert q.claim() is None  # off by default

    q.configure("owner-one", enabled=True)
    claim = q.claim()
    assert claim["ticket_key"] == "SUP-31"
    assert claim["attempt"] == 1 and claim["max_attempts"] == 3
    assert claim["owner"] == "owner-one"
    assert claim["message"].startswith("Add a comment to SUP-31")
    assert len(claim["submission_id"]) == 36 and claim["submission_id"][14] == "4"
    assert len(claim["chat_id"]) == 32
    assert q.claim() is None  # one claim at a time

    bound = q.bind(claim["claim_token"], job_id="job-one")
    assert bound["state"] == "dispatched" and bound["job_id"] == "job-one"
    assert bound["attempts"] == 1
    status = q.status("owner-one")
    assert status["counts"] == {"dispatched": 1}


def test_releasing_a_claim_does_not_consume_an_attempt_and_waits_a_delay(tmp_path):
    clock = Clock()
    q = queue(tmp_path, clock=clock)
    added(q)
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    released = q.release(claim["claim_token"], reason="phoenix_unavailable")

    assert released["state"] == "queued" and released["attempts"] == 0
    assert released["last_error"] == "phoenix_unavailable"
    assert q.claim() is None  # inside the retry delay
    clock.add(31)
    second = q.claim()
    assert second is not None and second["attempt"] == 1
    assert second["submission_id"] == claim["submission_id"]  # same attempt, same idempotent job


def test_success_with_auto_complete_off_leaves_the_ticket_alone(tmp_path):
    completer = Completer()
    q = queue(tmp_path, completer=completer)
    added(q, request="Update SUP-31 priority to High")
    q.configure("owner-one", enabled=True)
    claim = q.claim()

    entry = q.outcome(submission_id=claim["submission_id"], status="completed")
    assert entry["state"] == "completed"
    assert entry["auto_completed"] is False
    assert entry["completion_note"] == "auto_complete_off"
    assert completer.calls == []
    assert any(row["action"] == "ticket_not_closed" for row in q._state["audit"])


def test_success_with_auto_complete_on_closes_the_ticket_and_audits_the_standing_authorization(tmp_path):
    completer = Completer({"ok": True, "previous_status": "Waiting for support", "status": "Done"})
    ledger = Ledger()
    q = queue(tmp_path, completer=completer, ledger=ledger)
    added(q, request="Update SUP-31 priority to High")
    q.configure("owner-one", enabled=True, auto_complete=True)
    claim = q.claim()

    entry = q.outcome(submission_id=claim["submission_id"], status="completed")
    assert entry["state"] == "completed"
    assert entry["auto_completed"] is True
    assert entry["ticket_status_before"] == "Waiting for support"
    assert entry["ticket_status_after"] == "Done"
    assert completer.calls == ["SUP-31"]
    assert ledger.rows[-1]["action"] == "ticket_completed_automatically"
    assert ledger.rows[-1]["details"]["status"] == "Done"


def test_an_information_request_never_closes_the_ticket_even_with_auto_complete_on(tmp_path):
    completer = Completer()
    q = queue(tmp_path, completer=completer)
    added(q)  # the request asks the requester for the missing host
    q.configure("owner-one", enabled=True, auto_complete=True)
    claim = q.claim()

    entry = q.outcome(submission_id=claim["submission_id"], status="completed")
    assert entry["state"] == "completed" and entry["auto_completed"] is False
    assert entry["completion_note"] == "information_request"
    assert completer.calls == []


def test_a_failed_completion_becomes_the_owners_decision_not_a_silent_close(tmp_path):
    completer = Completer({"ok": False, "error": "transition_unavailable"})
    q = queue(tmp_path, completer=completer)
    added(q, request="Update SUP-31 priority to High")
    q.configure("owner-one", enabled=True, auto_complete=True)
    claim = q.claim()

    entry = q.outcome(submission_id=claim["submission_id"], status="completed")
    assert entry["state"] == "needs_owner"
    assert entry["last_error"] == "transition_unavailable"
    assert entry["auto_completed"] is False


def test_a_retryable_failure_waits_with_backoff_then_fails_at_the_bound(tmp_path):
    clock = Clock()
    q = queue(tmp_path, clock=clock)
    added(q, max_attempts=2)
    q.configure("owner-one", enabled=True)

    first = q.claim()
    entry = q.outcome(submission_id=first["submission_id"], status="failed", error="model_timeout")
    assert entry["state"] == "retry_wait" and entry["attempts"] == 1
    assert q.claim() is None
    clock.add(31)

    second = q.claim()
    assert second is not None and second["attempt"] == 2
    entry = q.outcome(submission_id=second["submission_id"], status="failed", error="model_timeout")
    assert entry["state"] == "failed" and entry["last_error"] == "model_timeout"
    assert entry["attempts"] == 2
    assert q.claim() is None


def test_a_non_retryable_failure_needs_the_owner_and_a_manual_retry_is_audited(tmp_path):
    q = queue(tmp_path)
    added(q)
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    entry = q.outcome(submission_id=claim["submission_id"], status="denied")
    assert entry["state"] == "needs_owner" and entry["outcome"] == "denied"

    retried = q.retry("owner-one", entry["id"], by="owner-one")
    assert retried["state"] == "queued" and retried["attempts"] == 0
    assert any(row["action"] == "owner_retried" for row in q._state["audit"])


def test_an_owner_retry_runs_as_a_new_job_not_the_finished_one(tmp_path):
    """Live 17 Dec 2026 (SUP-37): a retry restarts the attempt count, so the retried attempt 1 carried the first
    attempt 1's submission id; Phoenix's idempotent job create answered with that finished job, and the entry waited
    for an outcome that never came. Every run of an entry has its own identity."""
    clock = Clock()
    q = queue(tmp_path, clock=clock)
    added(q)
    q.configure("owner-one", enabled=True)
    first = q.claim()
    assert first["submission_id"] == _uuid_from(first["entry_id"], 1)  # an entry never retried keeps its identity
    q.outcome(submission_id=first["submission_id"], status="denied")
    q.retry("owner-one", first["entry_id"], by="owner-one")

    second = q.claim()
    assert second["attempt"] == 1
    assert second["submission_id"] != first["submission_id"] and second["chat_id"] != first["chat_id"]
    # A late outcome of the first job never settles the retried run.
    assert q.outcome(submission_id=first["submission_id"], status="completed") is None
    # Inside the retried run a lost dispatch still reuses its own identity (one idempotent job).
    q.release(second["claim_token"], reason="phoenix_unavailable")
    clock.add(31)
    again = q.claim()
    assert again["submission_id"] == second["submission_id"]
    q.outcome(submission_id=again["submission_id"], status="denied")
    q.retry("owner-one", first["entry_id"], by="owner-one")
    third = q.claim()
    assert third["submission_id"] not in {first["submission_id"], second["submission_id"]}


def test_an_entry_retried_before_runs_had_their_own_identity_still_gets_a_new_job(tmp_path):
    """A queue file written before 17 Dec 2026 has no retry count: an entry retried then and still waiting would
    reuse its first run's identity. The count is taken from the entry's history when the file is read."""
    path = tmp_path / "automation" / "ticket-queue.json"
    q = queue(tmp_path)
    added(q)
    q.configure("owner-one", enabled=True)
    first = q.claim()
    q.outcome(submission_id=first["submission_id"], status="denied")
    q.retry("owner-one", first["entry_id"], by="owner-one")
    stored = json.loads(path.read_text(encoding="utf-8"))
    for row in stored["entries"]:
        row.pop("owner_retries", None)
    path.write_text(json.dumps(stored), encoding="utf-8")

    again = TicketQueue(path, owner="owner-one", now=Clock()).claim()
    assert again is not None
    assert again["attempt"] == 1 and again["submission_id"] != first["submission_id"]


def test_a_denied_or_unknown_outcome_is_not_retried_automatically(tmp_path):
    q = queue(tmp_path)
    added(q, key="SUP-31")
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    assert q.outcome(submission_id=claim["submission_id"], status="outcome_unknown")["state"] == "needs_owner"

    added(q, key="SUP-32")
    claim = q.claim()
    assert q.outcome(submission_id=claim["submission_id"], status="denied")["state"] == "needs_owner"


def test_an_approved_action_finishes_the_work_and_auto_completes_only_when_allowed(tmp_path):
    completer = Completer()
    q = queue(tmp_path, completer=completer)
    added(q, request="Update SUP-31 priority to High")
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    waiting = q.outcome(submission_id=claim["submission_id"], status="waiting_approval")
    assert waiting["state"] == "awaiting_approval"

    entry = q.approval(claim["submission_id"], execution_status="succeeded")
    assert entry["state"] == "completed" and entry["auto_completed"] is False
    assert entry["outcome"] == "succeeded"
    assert completer.calls == []


def test_a_rejected_approval_needs_the_owner_and_never_retries(tmp_path):
    q = queue(tmp_path)
    added(q, request="Update SUP-31 priority to High")
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    q.outcome(submission_id=claim["submission_id"], status="waiting_approval")
    entry = q.approval(claim["submission_id"], execution_status="rejected")
    assert entry["state"] == "needs_owner" and entry["last_error"] == "approval_rejected"


def test_the_owner_can_complete_finished_work_manually(tmp_path):
    completer = Completer()
    q = queue(tmp_path, completer=completer)
    added(q, request="Update SUP-31 priority to High")
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    entry = q.outcome(submission_id=claim["submission_id"], status="completed")
    assert entry["state"] == "completed"

    with pytest.raises(TicketQueueError) as refused:
        q.complete("owner-one", "000000000000")
    assert refused.value.code == "entry_not_found"

    completed = q.complete("owner-one", entry["id"], by="owner-one")
    assert completed["auto_completed"] is True
    assert completed["completed_by"] == "owner-one"
    assert completed["ticket_status_after"] == "Done"
    assert completer.calls == ["SUP-31"]


def test_only_finished_work_can_be_completed_manually(tmp_path):
    q = queue(tmp_path, completer=Completer())
    added(q)
    with pytest.raises(TicketQueueError) as refused:
        q.complete("owner-one", q.status("owner-one")["entries"][0]["id"], by="owner-one")
    assert refused.value.code == "entry_not_completed"


def test_cancel_refuses_a_running_job_and_allows_a_queued_one(tmp_path):
    q = queue(tmp_path)
    entry = added(q)
    cancelled = q.cancel("owner-one", entry["id"], by="owner-one")
    assert cancelled["state"] == "cancelled"

    added(q, key="SUP-32")
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    with pytest.raises(TicketQueueError) as refused:
        q.cancel("owner-one", claim["entry_id"], by="owner-one")
    assert refused.value.code == "entry_running"
    assert q.bind(claim["claim_token"], job_id="job-two")["state"] == "dispatched"


def test_claims_run_in_queue_order(tmp_path):
    q = queue(tmp_path)
    added(q, key="SUP-31")
    added(q, key="SUP-32")
    q.configure("owner-one", enabled=True)
    first = q.claim()
    assert first["ticket_key"] == "SUP-31"
    q.bind(first["claim_token"], job_id="job-one")
    second = q.claim()
    assert second["ticket_key"] == "SUP-32"


def test_a_lost_claim_lease_is_recovered_without_consuming_an_attempt(tmp_path):
    clock = Clock()
    q = queue(tmp_path, clock=clock)
    added(q)
    q.configure("owner-one", enabled=True)
    first = q.claim()
    clock.add(601)
    recovered = q.claim()
    assert recovered is not None
    assert recovered["entry_id"] == first["entry_id"]
    assert recovered["attempt"] == 1
    assert any(row["action"] == "claim_expired" for row in q._state["audit"])


def test_a_stale_dispatch_is_handed_to_the_owner_as_unknown(tmp_path):
    clock = Clock()
    q = queue(tmp_path, clock=clock, stale_dispatch_seconds=300)
    added(q)
    q.configure("owner-one", enabled=True)
    claim = q.claim()
    q.bind(claim["claim_token"], job_id="job-one")
    clock.add(301)
    entries = q.status("owner-one")["entries"]
    assert entries[0]["state"] == "needs_owner"
    assert entries[0]["last_error"] == "outcome_unknown"


def test_entries_and_audit_never_publish_a_claim_token_or_secret(tmp_path):
    q = queue(tmp_path)
    added(q)
    q.configure("owner-one", enabled=True)
    q.claim()
    body = json.dumps(q.status("owner-one"))
    assert "claim_token" not in body
    assert "submission_id" not in body
    assert "secret" not in body.casefold()
