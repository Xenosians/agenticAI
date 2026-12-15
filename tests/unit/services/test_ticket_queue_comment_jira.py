"""The queue's result comment is a real, verified Jira comment (services/ticket_queue_completion.py).

Driven through the production Jira service with Jira's HTTP answered in-process: the issue is read (prepare), read
again right before the POST (revalidate), the comment is posted exactly once and read back for its exact body. An
ambiguous POST is reported as ``ticket_comment_outcome_unknown`` and never retried.
"""
import json
from contextlib import contextmanager

import httpx
import pytest

from services.ticketing import JiraTicketService
from services.ticket_queue_completion import comment_ticket_with_jira

COMMENT = "Janus worked on KAN-4 automatically. What it did, from the tools' own results:\n- proxmox_nodes: ok"


def adf(text):
    return {"type": "doc", "version": 1, "content": [
        {"type": "paragraph", "content": [{"type": "text", "text": line}] if line else []}
        for line in text.split("\n")]}


def issue():
    return httpx.Response(200, json={"id": "10004", "key": "KAN-4", "fields": {
        "summary": "Executive onboarding", "project": {"id": "10001", "key": "KAN", "name": "My Software Team"}}})


@pytest.fixture
def jira(monkeypatch):
    calls = {"posts": 0, "gets": 0, "post_error": None}

    def handler(request):
        if request.method == "GET" and request.url.path == "/rest/api/3/issue/KAN-4":
            calls["gets"] += 1
            return issue()
        if request.method == "POST" and request.url.path == "/rest/api/3/issue/KAN-4/comment":
            calls["posts"] += 1
            if calls["post_error"] is not None:
                raise calls["post_error"]
            assert json.loads(request.content) == {"body": adf(COMMENT)}
            return httpx.Response(201, json={"id": "20001"})
        if request.method == "GET" and request.url.path == "/rest/api/3/issue/KAN-4/comment/20001":
            return httpx.Response(200, json={"id": "20001", "body": adf(COMMENT)})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    service = JiraTicketService(base_url="https://example.atlassian.net", email="agent@example.test",
                                api_token="synthetic-jira-token", transport=httpx.MockTransport(handler))
    owners = []

    @contextmanager
    def as_owner(owner):
        owners.append(owner)
        yield

    monkeypatch.setattr("services.provider_links.as_owner", as_owner)
    monkeypatch.setattr("services.ticketing.factory.build_ticket_service", lambda settings: service)
    calls["owners"] = owners
    return calls


def test_the_result_comment_is_prepared_posted_once_and_read_back(jira):
    outcome = comment_ticket_with_jira(object(), "owner-one", "KAN-4", COMMENT)
    assert outcome == {"ok": True, "comment_id": "20001"}
    assert jira["posts"] == 1 and jira["gets"] == 2
    assert jira["owners"] == ["owner-one"]


def test_an_ambiguous_post_is_reported_as_unknown_and_never_retried(jira):
    jira["post_error"] = httpx.ReadTimeout("ambiguous")
    outcome = comment_ticket_with_jira(object(), "owner-one", "KAN-4", COMMENT)
    assert outcome == {"ok": False, "error": "ticket_comment_outcome_unknown"}
    assert jira["posts"] == 1


def test_no_owner_means_no_request_at_all(jira):
    assert comment_ticket_with_jira(object(), None, "KAN-4", COMMENT) == {
        "ok": False, "error": "ticket_owner_unconfigured"}
    assert jira["posts"] == 0 and jira["gets"] == 0


def test_an_invalid_key_is_refused_before_any_post(jira):
    outcome = comment_ticket_with_jira(object(), "owner-one", "kan 4; drop", COMMENT)
    assert outcome["ok"] is False and jira["posts"] == 0
