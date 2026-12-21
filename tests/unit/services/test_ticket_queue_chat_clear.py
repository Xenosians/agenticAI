"""Clearing the auto-work chat of a ticket Janus finished entirely on its own (owner, 21 Dec 2026: "if janus succeed
then clear the chat on auto ticketing (what i meant by auto is janus auto delegate everything) and also the jira
ticket").

The ticket itself is closed by the queue's auto-complete (its evidence comment stays in Jira). Here only the chat
side: the queue lists the chats of such tickets for Phoenix, Phoenix archives each one and reports back once, and
anything that needed a person (an approval, a question to the requester, a failure, the owner's own completion)
keeps its chat.
"""
import pytest

from services.ticket_queue import TicketQueue, TicketQueueError


class Clock:
    def __init__(self, value="2026-12-21T05:00:00Z"):
        self.value = value

    def __call__(self):
        return self.value

    def add(self, seconds):
        from datetime import datetime, timedelta, timezone
        moment = datetime.strptime(self.value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        self.value = (moment + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def completer(entry):
    return {"ok": True, "previous_status": "Open", "status": "Done"}


def queue(tmp_path, *, clock=None, done=completer):
    return TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one", completer=done,
                       now=clock or Clock())


def run_to_dispatch(q, key="SUP-60", request="Check whether guest 101 on node hummingbird is running"):
    q.enqueue("owner-one", key, request=request, plan="Read the guest status.", summary="Guest check")
    q.configure("owner-one", enabled=True, auto_complete=True)
    claim = q.claim()
    q.bind(claim["claim_token"], job_id="job-" + key.lower(), chat_id=claim["chat_id"])
    return claim


def test_a_ticket_janus_finished_on_its_own_lists_its_chat_for_clearing(tmp_path):
    q = queue(tmp_path)
    claim = run_to_dispatch(q)
    assert q.chats_to_clear() == []

    entry = q.outcome(submission_id=claim["submission_id"], status="completed",
                      evidence=["proxmox_guest_status: VM 101 is running"])
    assert entry["state"] == "completed" and entry["auto_completed"] is True
    assert entry["chat_clear"] == "pending"
    assert q.chats_to_clear() == [{"entry_id": entry["id"], "chat_id": claim["chat_id"], "owner": "owner-one",
                                   "ticket_key": "SUP-60"}]


def test_phoenix_reports_each_chat_once_and_the_clearing_ends(tmp_path):
    q = queue(tmp_path)
    claim = run_to_dispatch(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: fine"])

    cleared = q.chat_cleared(entry["id"], claim["chat_id"], "cleared")
    assert cleared["chat_clear"] == "done"
    assert q.chats_to_clear() == []
    assert any(row["action"] == "chat_cleared" for row in q._state["audit"])
    with pytest.raises(TicketQueueError) as again:
        q.chat_cleared(entry["id"], claim["chat_id"], "cleared")
    assert again.value.code == "chat_not_listed"


def test_every_attempt_chat_of_the_entry_is_cleared(tmp_path):
    clock = Clock()
    q = queue(tmp_path, clock=clock)
    first = run_to_dispatch(q)
    q.outcome(submission_id=first["submission_id"], status="failed", error="model_timeout")
    clock.add(31)
    second = q.claim()
    q.bind(second["claim_token"], job_id="job-two", chat_id=second["chat_id"])
    entry = q.outcome(submission_id=second["submission_id"], status="completed", evidence=["read: fine"])

    assert {row["chat_id"] for row in q.chats_to_clear()} == {first["chat_id"], second["chat_id"]}
    assert entry["chat_clear"] == "pending"


@pytest.mark.parametrize("finish", ["approval", "information_request", "auto_complete_off", "failed",
                                    "completion_failed"])
def test_work_that_needed_a_person_or_did_not_finish_keeps_its_chat(tmp_path, finish):
    q = queue(tmp_path, done=(lambda entry: {"ok": False, "error": "transition_unavailable"})
              if finish == "completion_failed" else completer)
    request = 'Add a comment to SUP-60: "Which host do you mean?"' if finish == "information_request" \
        else "Check whether guest 101 on node hummingbird is running"
    claim = run_to_dispatch(q, request=request)
    if finish == "auto_complete_off":
        q.configure("owner-one", enabled=True, auto_complete=False)
    if finish == "approval":
        q.outcome(submission_id=claim["submission_id"], status="waiting_approval")
        q.approval(claim["submission_id"], execution_status="succeeded", evidence=["started VM 101"])
    elif finish == "failed":
        q.outcome(submission_id=claim["submission_id"], status="failed", error="denied", retryable=False)
    else:
        q.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: fine"])

    assert q.chats_to_clear() == []
    assert q._state["entries"][0].get("chat_clear") is None


def test_the_owner_completing_finished_work_keeps_its_chat(tmp_path):
    q = queue(tmp_path)
    claim = run_to_dispatch(q)
    q.configure("owner-one", enabled=True, auto_complete=False)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: fine"])
    q.complete("owner-one", entry["id"], by="owner-one")
    assert q.chats_to_clear() == []


@pytest.mark.parametrize("chat_id, outcome", [("not-a-chat", "cleared"), ("a" * 32, "deleted"), ("b" * 32, "")])
def test_a_malformed_report_is_refused(tmp_path, chat_id, outcome):
    q = queue(tmp_path)
    claim = run_to_dispatch(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: fine"])
    with pytest.raises(TicketQueueError) as refused:
        q.chat_cleared(entry["id"], chat_id, outcome)
    assert refused.value.code == "chat_clear_invalid"


def test_a_chat_not_listed_for_the_entry_is_refused(tmp_path):
    q = queue(tmp_path)
    claim = run_to_dispatch(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: fine"])
    with pytest.raises(TicketQueueError) as refused:
        q.chat_cleared(entry["id"], "c" * 32, "cleared")
    assert refused.value.code == "chat_not_listed"
    assert q.chats_to_clear()[0]["chat_id"] == claim["chat_id"]


def test_the_list_and_the_outcomes_survive_a_restart(tmp_path):
    q = queue(tmp_path)
    claim = run_to_dispatch(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: fine"])
    again = TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one", now=Clock())
    assert [row["chat_id"] for row in again.chats_to_clear()] == [claim["chat_id"]]
    again.chat_cleared(entry["id"], claim["chat_id"], "gone")
    assert TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one",
                       now=Clock()).chats_to_clear() == []
