"""The two internal routes Phoenix uses to clear the auto-work chats of tickets Janus finished on its own (owner, 21
Dec 2026: "if janus succeed then clear the chat on auto ticketing ... and also the jira ticket"). Internal token
only; a malformed report is refused before the queue sees it.
"""
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.extensions as extensions
import api.ticket_queue as routes
from services.ticket_queue import TicketQueue

TOKEN = "test-internal-token"


def client_for(tmp_path, monkeypatch):
    monkeypatch.setattr(extensions, "get_settings", lambda: SimpleNamespace(
        require_internal_job_token=lambda: TOKEN))
    queue = TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one",
                        completer=lambda entry: {"ok": True, "previous_status": "Open", "status": "Done"},
                        now=lambda: "2026-12-21T05:00:00Z")
    queue.enqueue("owner-one", "SUP-60", request="Check whether guest 101 on node hummingbird is running")
    queue.configure("owner-one", enabled=True, auto_complete=True)
    claim = queue.claim()
    queue.bind(claim["claim_token"], job_id="0123abcd", chat_id=claim["chat_id"])
    entry = queue.outcome(submission_id=claim["submission_id"], status="completed", evidence=["read: running"])
    runtime = SimpleNamespace(ticket_queue=queue)
    monkeypatch.setattr(routes, "require_ready_runtime", lambda request: runtime)
    application = FastAPI()
    application.include_router(routes.router)
    return TestClient(application), entry, claim["chat_id"]


def test_the_routes_need_the_internal_token(tmp_path, monkeypatch):
    client, entry, chat_id = client_for(tmp_path, monkeypatch)
    assert client.post("/internal/v1/ticket-queue/chats-to-clear").status_code == 401
    assert client.post("/internal/v1/ticket-queue/chat-cleared", json={
        "entry_id": entry["id"], "chat_id": chat_id, "outcome": "cleared"}).status_code == 401


def test_phoenix_lists_the_chat_and_reports_it_cleared_once(tmp_path, monkeypatch):
    client, entry, chat_id = client_for(tmp_path, monkeypatch)
    headers = {"x-internal-token": TOKEN}
    listed = client.post("/internal/v1/ticket-queue/chats-to-clear", headers=headers).json()
    assert listed == {"chats": [{"entry_id": entry["id"], "chat_id": chat_id, "owner": "owner-one",
                                 "ticket_key": "SUP-60"}]}

    reported = client.post("/internal/v1/ticket-queue/chat-cleared", headers=headers, json={
        "entry_id": entry["id"], "chat_id": chat_id, "outcome": "cleared"})
    assert reported.status_code == 200 and reported.json()["chat_clear"] == "done"
    assert client.post("/internal/v1/ticket-queue/chats-to-clear", headers=headers).json() == {"chats": []}
    again = client.post("/internal/v1/ticket-queue/chat-cleared", headers=headers, json={
        "entry_id": entry["id"], "chat_id": chat_id, "outcome": "cleared"})
    assert again.status_code == 409 and again.json()["error"] == "chat_not_listed"


def test_a_malformed_report_is_refused(tmp_path, monkeypatch):
    client, entry, chat_id = client_for(tmp_path, monkeypatch)
    headers = {"x-internal-token": TOKEN}
    for body in ({"entry_id": entry["id"], "chat_id": "Z" * 32, "outcome": "cleared"},
                 {"entry_id": "nothexnothex", "chat_id": chat_id, "outcome": "cleared"},
                 {"entry_id": entry["id"], "chat_id": chat_id, "outcome": "deleted"},
                 {"entry_id": entry["id"], "chat_id": chat_id, "outcome": "cleared", "extra": 1}):
        response = client.post("/internal/v1/ticket-queue/chat-cleared", headers=headers, json=body)
        assert response.status_code == 422, body
    assert client.post("/internal/v1/ticket-queue/chats-to-clear", headers=headers).json()["chats"]
