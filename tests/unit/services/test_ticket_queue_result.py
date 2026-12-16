"""Finishing a queued ticket the way the owner chose (15 Dec 2026, 22:3x WIB): "Reads and ticket comments run on
their own; any change waits for my approval" and "Janus comments what it did, with evidence, and moves the ticket to
Done".

* A finished job's evidence (each successful tool step's trusted answer) is kept on the entry.
* Work that succeeded with evidence gets one result comment on the ticket, posted by trusted code without an
  approval card; only then, with auto-complete on, does the ticket move to Done.
* A comment that fails or whose outcome is unknown stops there: the ticket stays open for the owner, and nothing is
  posted twice.
* An information request (the job's own comment asks the requester for something) gets no second comment and is
  never closed.
"""
from services.ticket_queue import TicketQueue


class Clock:
    def __init__(self, value="2026-12-16T08:00:00Z"):
        self.value = value

    def __call__(self):
        return self.value


class Calls:
    def __init__(self, result=None, error=None):
        self.calls = []
        self.result = result or {"ok": True, "comment_id": "20001", "previous_status": "Open", "status": "Done"}
        self.error = error

    def __call__(self, entry, *rest):
        self.calls.append((entry["ticket_key"], *rest))
        if self.error is not None:
            raise self.error
        return self.result


class Ledger:
    def __init__(self):
        self.rows = []

    def record(self, action, *, subject, reason, details=None):
        self.rows.append({"action": action, "subject": subject, "details": details or {}})


READ = ["proxmox_guest_status: QEMU VM 101 (janus-ai-server) on node hummingbird is reported running."]


def queue(tmp_path, *, commenter=None, completer=None, ledger=None, auto_complete=False):
    q = TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one", commenter=commenter,
                    completer=completer, ledger=ledger, now=Clock())
    q.configure("owner-one", enabled=True, auto_complete=auto_complete)
    return q


def claimed(q, request="Is guest 101 on node hummingbird running?"):
    q.enqueue("owner-one", "SUP-41", request=request, plan="Read the guest status.", source="label")
    return q.claim()


def test_a_read_with_evidence_is_finished_work_commented_on_the_ticket(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer)
    claim = claimed(q)
    q.bind(claim["claim_token"], job_id="0123abcd")

    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ)
    assert entry["state"] == "completed" and entry["outcome"] == "succeeded"
    assert entry["result_commented"] is True and entry["result_comment_id"] == "20001"
    assert entry["completion_note"] == "auto_complete_off"
    assert completer.calls == []  # auto-complete is off: the ticket stays open
    (key, text), = commenter.calls
    assert key == "SUP-41"
    assert text.startswith("Janus worked on SUP-41 automatically.")
    assert READ[0] in text and "(Janus job 0123abcd)" in text


def test_with_auto_complete_on_the_comment_comes_first_then_done(tmp_path):
    order = []
    commenter = Calls()
    completer = Calls()
    ledger = Ledger()

    def comment(entry, text):
        order.append("comment")
        return commenter(entry, text)

    def complete(entry):
        order.append("done")
        return completer(entry)

    q = queue(tmp_path, commenter=comment, completer=complete, ledger=ledger, auto_complete=True)
    claim = claimed(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ)
    assert order == ["comment", "done"]
    assert entry["state"] == "completed" and entry["auto_completed"] is True
    actions = [row["action"] for row in ledger.rows]
    assert actions == ["ticket_commented_automatically", "ticket_completed_automatically"]
    assert ledger.rows[0]["details"]["comment_id"] == "20001"


def test_a_failed_comment_keeps_the_ticket_open_for_the_owner_and_is_never_retried(tmp_path):
    for result, error, reason in (
        ({"ok": False, "error": "ticket_comment_outcome_unknown"}, None, "ticket_comment_outcome_unknown"),
        (None, RuntimeError("boom"), "ticket_comment_failed"),
    ):
        commenter, completer = Calls(result=result, error=error), Calls()
        q = queue(tmp_path / reason, commenter=commenter, completer=completer, auto_complete=True)
        claim = claimed(q)
        entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ)
        assert entry["state"] == "needs_owner" and entry["last_error"] == reason
        assert entry["result_commented"] is False
        assert completer.calls == []
        assert len(commenter.calls) == 1


def test_an_information_request_gets_no_second_comment_and_stays_open(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer, auto_complete=True)
    claim = claimed(q, request='Add a comment to SUP-41: "Which host do you mean?"')
    entry = q.outcome(submission_id=claim["submission_id"], status="completed",
                      evidence=["ticket_add_comment: Comment 20009 added to SUP-41."])
    assert entry["state"] == "completed" and entry["completion_note"] == "information_request"
    assert commenter.calls == [] and completer.calls == []


def test_an_approved_change_is_commented_with_the_earlier_reads_and_its_own_result(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer, auto_complete=True)
    claim = claimed(q, request="Start VM 105 on node hummingbird.")
    waiting = q.outcome(submission_id=claim["submission_id"], status="waiting_approval",
                        evidence=["proxmox_guest_status: QEMU VM 105 (lab-web) is reported stopped."])
    assert waiting["state"] == "awaiting_approval" and commenter.calls == []

    entry = q.approval(claim["submission_id"], execution_status="succeeded",
                       evidence=["proxmox_guest_start: Started QEMU VM 105 (lab-web); it is running."])
    assert entry["state"] == "completed" and entry["auto_completed"] is True
    (_key, text), = commenter.calls
    assert "reported stopped" in text and "Started QEMU VM 105" in text
    assert text.index("reported stopped") < text.index("Started QEMU VM 105")


def test_an_owner_retry_is_a_fresh_run_with_its_own_evidence_and_result_comment(tmp_path):
    """After the owner retries, the entry describes the new run only. Before 17 Dec 2026 the comment marker was the
    attempt number, which a retry restarts at 1: a retried change was closed without its own comment, and earlier
    evidence would have been posted under the new job's id. The first run's comment stays on the ticket."""
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer, auto_complete=True)
    claim = claimed(q, request="Start VM 105 on node hummingbird.")
    first = q.outcome(submission_id=claim["submission_id"], status="completed", changed=False, planned_change=True,
                      evidence=["proxmox_guest_status: QEMU VM 105 (lab-web) is reported stopped."])
    assert first["state"] == "needs_owner" and first["outcome"] == "no_change_made"
    assert len(commenter.calls) == 1

    q.retry("owner-one", first["id"], by="owner-one")
    again = q.claim()
    waiting = q.outcome(submission_id=again["submission_id"], status="waiting_approval")
    assert waiting["state"] == "awaiting_approval" and waiting["evidence"] == []
    entry = q.approval(again["submission_id"], execution_status="succeeded",
                       evidence=["proxmox_guest_start: Started QEMU VM 105 (lab-web); it is running."])
    assert entry["state"] == "completed" and entry["auto_completed"] is True
    assert len(commenter.calls) == 2
    _key, text = commenter.calls[1]
    assert "Started QEMU VM 105" in text and "reported stopped" not in text
    assert entry["result_commented"] is True


def test_success_without_evidence_still_completes_but_posts_nothing(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer)
    claim = claimed(q, request="Update SUP-41 priority to High")
    entry = q.outcome(submission_id=claim["submission_id"], status="completed")
    assert entry["state"] == "completed" and commenter.calls == []
    assert entry["result_commented"] is False


def test_a_question_answered_by_reads_is_finished_work_and_closes(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer, auto_complete=True)
    claim = claimed(q, request="Read the status of guest 101 on node hummingbird.")
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ, changed=False,
                      planned_change=False)
    assert entry["state"] == "completed" and entry["auto_completed"] is True
    assert len(commenter.calls) == 1 and completer.calls == [("SUP-41",)]


def test_an_action_that_only_read_is_commented_but_left_open_for_the_owner(tmp_path):
    # "VM 105 is down, please start it" must never close after Janus only looked at the VM.
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer, auto_complete=True)
    claim = claimed(q, request="Start VM 105 on node hummingbird.")
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", changed=False, planned_change=True,
                      evidence=["proxmox_guest_status: QEMU VM 105 (lab-web) is reported running."])
    assert entry["state"] == "needs_owner" and entry["last_error"] == "no_change_made"
    assert len(commenter.calls) == 1  # the evidence is still useful on the ticket
    assert completer.calls == []


def test_a_finished_job_with_no_change_and_no_evidence_needs_the_owner(tmp_path):
    commenter, completer = Calls(), Calls()
    q = queue(tmp_path, commenter=commenter, completer=completer, auto_complete=True)
    claim = claimed(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", changed=False, planned_change=False)
    assert entry["state"] == "needs_owner" and entry["last_error"] == "no_action"
    assert commenter.calls == [] and completer.calls == []


def test_a_comment_is_never_posted_twice_for_one_attempt(tmp_path):
    commenter = Calls(result={"ok": False, "error": "ticket_comment_outcome_unknown"})
    q = queue(tmp_path, commenter=commenter)
    claim = claimed(q)
    q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ)
    # A repeated completion report for the same job (the entry now needs the owner) posts nothing more.
    q.outcome(submission_id=claim["submission_id"], status="completed", evidence=READ)
    assert len(commenter.calls) == 1


def test_evidence_is_bounded_and_kept_with_the_entry_for_the_owner(tmp_path):
    q = queue(tmp_path, commenter=Calls())
    claim = claimed(q)
    lines = [f"proxmox_guest_status: reading {number}" for number in range(40)] + [42, None, "x" * 900]
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=lines)
    assert len(entry["evidence"]) == 12
    assert all(isinstance(line, str) and len(line) <= 400 for line in entry["evidence"])


def test_an_evidence_line_the_comment_module_bounded_is_kept_whole(tmp_path):
    """The queue keeps a formatted evidence line as it is; cutting it again lost the end mark (live SUP-38)."""
    from services.ticket_result_comment import evidence_lines

    fields = " ".join(f"field_{number}=1234567890" for number in range(40))
    job = {"results": [{"status": "success", "proposed_tool": "proxmox_guest_status", "tool_result": {"ok": True},
                        "answer": f"QEMU VM 101 is reported running. Reported fields: {fields}."}]}
    line, = evidence_lines(job)
    q = queue(tmp_path, commenter=Calls())
    claim = claimed(q)
    entry = q.outcome(submission_id=claim["submission_id"], status="completed", evidence=[line])
    assert entry["evidence"] == [line] and line.endswith("…")
