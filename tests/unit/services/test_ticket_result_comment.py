"""The result comment Janus writes on a queued ticket when its work finished (owner decision, 15 Dec 2026 22:3x:
"Janus comments what it did, with evidence, and moves the ticket to Done").

The comment is composed only from trusted evidence: each successful step's tool name and the tool's own formatted
answer (the formatter output Janus already shows in chat). Model prose never enters it, a step that failed or was
refused is not reported as done, and a credential-like line is withheld.
"""
from services.ticket_result_comment import MAX_COMMENT, evidence_lines, result_comment


def step(tool, answer, status="success", outcome="success"):
    return {"status": status, "proposed_tool": tool, "outcome_code": outcome, "answer": answer,
            "tool_result": {"ok": status == "success", "status": status}}


def test_a_read_job_becomes_a_comment_with_the_tool_and_its_reading():
    job = {"status": "success", "results": [
        step("proxmox_guest_status", "QEMU VM 101 (janus-ai-server) on node hummingbird is reported running."),
    ]}
    comment = result_comment("SUP-41", job, job_id="0123abcd")
    assert comment.startswith("Janus worked on SUP-41 automatically.")
    assert "proxmox_guest_status: QEMU VM 101 (janus-ai-server) on node hummingbird is reported running." in comment
    assert "Janus job 0123abcd" in comment
    assert "\n" in comment and len(comment) <= MAX_COMMENT


def test_an_approved_change_is_reported_from_its_execution_result():
    approved = {"answer": "Started QEMU VM 105 (lab-web) on node hummingbird; it is running.",
                "mutation_performed": True, "verification_ok": True}
    comment = result_comment("SUP-42", {"status": "success", "results": []}, approval=("proxmox_guest_start",
                                                                                         approved))
    assert "proxmox_guest_start: Started QEMU VM 105 (lab-web) on node hummingbird; it is running." in comment


def test_only_successful_steps_are_evidence_and_model_prose_never_is():
    job = {"status": "success", "answer": "I think everything is fine, trust me.", "results": [
        step("proxmox_nodes", "Node hummingbird is online."),
        step("proxmox_guest_status", "The read did not complete.", status="error", outcome="tool_execution_error"),
        {"status": "success", "proposed_tool": None, "answer": "Free text from a model."},
    ]}
    lines = evidence_lines(job)
    assert lines == ["proxmox_nodes: Node hummingbird is online."]
    assert "trust me" not in result_comment("SUP-43", job)


def test_nothing_to_report_gives_no_comment():
    assert result_comment("SUP-44", {"status": "success", "results": []}) is None
    assert result_comment("SUP-44", {"status": "success", "results": [step("x", "", status="success")]}) is None


def test_credentials_and_overlong_answers_never_reach_the_ticket():
    job = {"status": "success", "results": [
        step("cli_run", "token=abcdefghijklmnop0123 was printed"),
        step("proxmox_guest_status", "x" * 5000),
    ]}
    comment = result_comment("SUP-45", job)
    assert "abcdefghijklmnop0123" not in comment
    assert "[withheld by Janus: sensitive content]" in comment
    assert len(comment) <= MAX_COMMENT


def test_only_ticket_keys_and_tool_names_janus_checked_are_used():
    import pytest

    with pytest.raises(ValueError):
        result_comment("not a key", {"status": "success", "results": [step("proxmox_nodes", "ok")]})
    job = {"status": "success", "results": [step("proxmox nodes; drop", "ok")]}
    assert result_comment("SUP-46", job) is None


def test_an_approved_changes_answer_becomes_one_evidence_line():
    from services.ticket_result_comment import approval_evidence_line

    assert approval_evidence_line("proxmox_guest_start", {"answer": "Started VM 105; it is running."}) == \
        "proxmox_guest_start: Started VM 105; it is running."
    assert approval_evidence_line("proxmox_guest_start", {"mutation_performed": True}) is None
    assert approval_evidence_line("Bad Tool", {"answer": "x"}) is None
    assert approval_evidence_line("proxmox_guest_start", None) is None


def test_a_long_reading_is_cut_at_a_word_and_marked_within_the_whole_line_bound():
    """Live 17 Dec 2026 (SUP-38): the comment ended "Observed at 2026-12-16T22:" with no mark. The answer was cut to
    MAX_LINE before the tool name was added, so the queue cut the whole line again mid-word, without a mark."""
    from services.ticket_queue import MAX_EVIDENCE_LINE
    from services.ticket_result_comment import MAX_LINE

    fields = " ".join(f"field_{number}=1234567890" for number in range(40))
    answer = f"QEMU VM 101 (janus-ai-server) on node hummingbird is reported running. Reported fields: {fields}."
    line, = evidence_lines({"status": "success", "results": [step("proxmox_guest_status", answer)]})
    assert MAX_LINE <= MAX_EVIDENCE_LINE
    assert len(line) <= MAX_LINE and line.endswith("…")
    prefix = "proxmox_guest_status: "
    assert line.startswith(prefix)
    kept = line[len(prefix): -len("…")].rstrip()
    assert answer.startswith(kept)
    assert kept.split()[-1] in answer.split()  # cut between words, never inside one
    short = "QEMU VM 101 is reported running."
    assert evidence_lines({"status": "success", "results": [step("proxmox_guest_status", short)]}) == \
        [f"proxmox_guest_status: {short}"]
