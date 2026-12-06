from types import SimpleNamespace

import pytest

from api.app import (
    build_approval_protocol_payload,
    valid_completion_ack,
)


def test_success_is_protocol_success_and_execution_success():
    payload = build_approval_protocol_payload(
        "approval-1",
        {
            "ok": True,
            "approval": {"status": "approved"},
            "result": {"ok": True, "status": "success"},
            "replayed": False,
        },
    )

    assert payload["protocol_status"] == "processed"
    assert payload["execution_status"] == "succeeded"
    assert payload["approval_status"] == "approved"
    assert payload["error"] is None


def test_failed_execution_is_still_a_processed_protocol_response():
    payload = build_approval_protocol_payload(
        "approval-2",
        {
            "ok": False,
            "approval": {"status": "failed"},
            "result": {
                "ok": False,
                "status": "error",
                "error": "tests failed",
            },
            "replayed": False,
        },
    )

    assert payload["protocol_status"] == "processed"
    assert payload["execution_status"] == "failed"
    assert payload["error"] == "tests failed"


def test_unresolved_execution_is_distinct_from_failure():
    payload = build_approval_protocol_payload(
        "approval-3",
        {
            "ok": False,
            "approval": {"status": "executing"},
            "result": {"ok": False, "status": "outcome_unknown"},
            "error": "provider outcome could not be confirmed",
            "replayed": True,
        },
    )

    assert payload["execution_status"] == "unresolved"
    assert payload["approval_status"] == "executing"
    assert payload["replayed"] is True


def test_a_succeeded_change_carries_its_tools_own_answer_for_the_chat():
    # Phoenix writes result.answer into the chat; without it every approved change read "Approved action
    # executed successfully." whatever the tool returned (6 Dec 2026, a sandboxed gzip run).
    evidence = {"ok": True, "status": "success", "program": "date", "args": ["-u", "+%Y"], "exit_code": 0,
                "stdout": "2026\n", "stderr": ""}
    payload = build_approval_protocol_payload(
        "approval-5",
        {"ok": True, "approval": {"status": "approved", "tool": "cli_run"}, "result": evidence, "replayed": False},
    )

    assert payload["result"]["answer"] == "date ran (exit code 0).\nOutput:\n2026"
    assert {key: payload["result"][key] for key in evidence} == evidence
    assert "answer" not in evidence


def test_an_approved_folder_creation_says_which_folder_was_created_and_where():
    # The last change tool without its own answer (6 Dec 2026): workspace_mkdir still read "Approved action
    # executed successfully." The answer names the folder and the workspace directory from the runner's evidence.
    evidence = {"ok": True, "status": "success", "executable": "mkdir", "args": ["reports-2026"],
                "cwd": "/srv/workspace", "exit_code": 0, "stdout": "", "stderr": "", "timed_out": False,
                "duration_ms": 3}
    payload = build_approval_protocol_payload(
        "approval-9",
        {"ok": True, "approval": {"status": "approved", "tool": "workspace_mkdir"}, "result": evidence,
         "replayed": False},
    )

    assert payload["result"]["answer"] == "Created the folder reports-2026 in /srv/workspace."
    assert {key: payload["result"][key] for key in evidence} == evidence


def test_an_answer_the_tool_already_gave_is_kept():
    payload = build_approval_protocol_payload(
        "approval-6",
        {"ok": True, "approval": {"status": "approved", "tool": "cli_run"},
         "result": {"ok": True, "status": "success", "answer": "Provider wording"}, "replayed": False},
    )

    assert payload["result"]["answer"] == "Provider wording"


@pytest.mark.parametrize("approval", [{"status": "failed", "tool": "cli_run"}, {"status": "approved"}])
def test_a_failure_or_an_approval_without_a_tool_name_keeps_its_evidence_unchanged(approval):
    evidence = {"ok": approval["status"] == "approved", "status": "success" if approval["status"] == "approved"
                else "error", "error": None if approval["status"] == "approved" else "tests failed"}
    payload = build_approval_protocol_payload(
        "approval-7", {"ok": evidence["ok"], "approval": approval, "result": evidence, "replayed": False},
    )

    assert payload["result"] == evidence


def test_a_formatter_that_cannot_read_the_result_leaves_the_answer_to_phoenix(monkeypatch):
    import tools.registry as registry

    def broken(_result):
        raise KeyError("shape")

    monkeypatch.setitem(registry.TOOLS["cli_run"], "result_formatter", broken)
    payload = build_approval_protocol_payload(
        "approval-8",
        {"ok": True, "approval": {"status": "approved", "tool": "cli_run"},
         "result": {"ok": True, "status": "success"}, "replayed": False},
    )

    assert payload["result"] == {"ok": True, "status": "success"}


def test_missing_durable_authority_state_is_protocol_failure():
    with pytest.raises(ValueError):
        build_approval_protocol_payload(
            "approval-4",
            {"ok": False, "error": "not found"},
        )


def test_completion_ack_accepts_reconciliation_required_duplicate():
    entry = SimpleNamespace(
        job_id="job-1",
        payload={"status": "waiting_approval"},
    )

    assert valid_completion_ack(
        entry=entry,
        body={
            "job_id": "job-1",
            "acknowledgement": "duplicate",
            "status": "reconciliation_required",
        },
    ) is True
