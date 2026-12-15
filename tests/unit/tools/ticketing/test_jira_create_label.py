"""Tickets created from Janus carry the machine's intake label (owner decision, 15 Dec 2026, 22:3x WIB: "Tickets
with a label (e.g. janus) are picked up; tickets created from Janus can get it automatically").

The label is deployment configuration (``JIRA_CREATE_LABEL``; unset = nothing added, so a product install adds no
label of its own). Trusted policy freezes it into the approval as ``labels`` (the owner sees it on the card), the
create request sends exactly those labels, and the read-back must show every one of them or the outcome is unknown.
"""
import json

import httpx
import pytest

from services.ticketing import JiraTicketService, build_ticket_mutation_service
from services.ticketing.jira_create_policy import create_labels, prepare_jira_ticket_create
from tools.ticketing.catalog import format_ticket_create_approval

APPROVED = {
    "project_key": "KAN",
    "summary": "VPN login failure",
    "expected_project_id": "10001",
    "expected_project_key": "KAN",
    "expected_project_name": "Kanban",
    "expected_ticket_type_id": "10010",
    "expected_ticket_type_name": "Task",
}


def service(handler):
    return JiraTicketService(base_url="https://example.atlassian.net", email="agent@example.com",
                             api_token="test-token", transport=httpx.MockTransport(handler))


def snapshot_handler(created_labels=("janus",), posted=None):
    def handler(request):
        path = request.url.path
        if request.method == "GET" and path in {"/rest/api/3/project/KAN", "/rest/api/3/project/10001"}:
            return httpx.Response(200, json={"id": "10001", "key": "KAN", "name": "Kanban"})
        if request.method == "GET" and path == "/rest/api/3/issue/createmeta/10001/issuetypes":
            return httpx.Response(200, json={"issueTypes": [{"id": "10010", "name": "Task", "subtask": False}],
                                             "startAt": 0, "maxResults": 50, "total": 1})
        if request.method == "POST" and path == "/rest/api/3/issue":
            if posted is not None:
                posted.append(json.loads(request.content))
            return httpx.Response(201, json={"id": "20001", "key": "KAN-4"})
        if request.method == "GET" and path == "/rest/api/3/issue/KAN-4":
            assert "labels" in request.url.params["fields"].split(",")
            return httpx.Response(200, json={"key": "KAN-4", "fields": {
                "summary": "VPN login failure", "project": {"id": "10001", "key": "KAN", "name": "Kanban"},
                "issuetype": {"id": "10010", "name": "Task"}, "labels": list(created_labels)}})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    return handler


def test_the_label_setting_is_checked_and_unset_means_none(monkeypatch):
    monkeypatch.delenv("JIRA_CREATE_LABEL", raising=False)
    assert create_labels() == []
    monkeypatch.setenv("JIRA_CREATE_LABEL", "janus")
    assert create_labels() == ["janus"]
    for bad in ("two words", "x" * 300, "janus,other"):
        monkeypatch.setenv("JIRA_CREATE_LABEL", bad)
        assert create_labels() == []


def test_prepare_freezes_the_label_into_the_approved_arguments(monkeypatch):
    monkeypatch.setenv("JIRA_CREATE_LABEL", "janus")
    result = prepare_jira_ticket_create(service(snapshot_handler()), project_key="KAN", summary="VPN login failure")
    assert result["ok"] is True
    assert result["execution_arguments"]["labels"] == ["janus"]
    assert "Labels: janus" in format_ticket_create_approval(result["execution_arguments"])


def test_without_the_setting_nothing_is_added(monkeypatch):
    monkeypatch.delenv("JIRA_CREATE_LABEL", raising=False)
    result = prepare_jira_ticket_create(service(snapshot_handler()), project_key="KAN", summary="VPN login failure")
    assert "labels" not in result["execution_arguments"]


def test_the_create_sends_the_frozen_labels_and_verifies_them_on_read_back():
    posted = []
    result = build_ticket_mutation_service(service(snapshot_handler(posted=posted))).create_ticket(
        **APPROVED, labels=["janus"])
    assert result.ok is True and result.verification_ok is True
    assert posted[0]["fields"]["labels"] == ["janus"]


def test_a_created_ticket_without_its_label_is_an_unknown_outcome():
    result = build_ticket_mutation_service(service(snapshot_handler(created_labels=()))).create_ticket(
        **APPROVED, labels=["janus"])
    assert result.ok is False and result.status == "outcome_unknown"
    assert result.mutation_performed is True and result.ticket_key == "KAN-4"


@pytest.mark.parametrize("labels", [["two words"], ["janus"] * 6, [""], "janus", [42]])
def test_malformed_frozen_labels_are_refused_before_any_post(labels):
    posted = []
    result = build_ticket_mutation_service(service(snapshot_handler(posted=posted))).create_ticket(
        **APPROVED, labels=labels)
    assert result.ok is False and posted == []
