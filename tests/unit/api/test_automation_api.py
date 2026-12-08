"""The owner's view of Janus's automatic actions over the internal API (only Phoenix may call it): what Janus
did on its own, pause and resume every automatic action, and undo a promotion Janus made itself."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import automation, extensions
from learning.continual.automation.ledger import AutomationLedger

TOKEN = "test-internal-secret"
HEADERS = {"x-internal-token": TOKEN}


class Service:
    def __init__(self, ledger, owner="alice"):
        self.ledger = ledger
        self.owner = owner
        self.undone = []

    def automation_owner(self):
        return self.owner

    def board(self):
        return {"schedule": [{"kind": "qa", "every_seconds": 1200.0, "due_in_seconds": 30.0}],
                "qa_user": {"enabled": True, "latest": {"outcome": "done"}}}

    def undo_automatic_action(self, action_id, *, by):
        self.undone.append((action_id, by))
        return {"ok": True, "undone": action_id, "serving": "hub-main"}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    settings = SimpleNamespace(require_internal_job_token=lambda: TOKEN)
    monkeypatch.setattr(extensions, "get_settings", lambda: settings)
    service = Service(AutomationLedger(tmp_path / "automation"))
    runtime = SimpleNamespace(ready=True, continual_automation_service=service)
    monkeypatch.setattr(automation, "require_ready_runtime", lambda request: runtime)
    app = FastAPI()
    app.include_router(automation.router)
    return TestClient(app), service


def test_only_phoenix_reads_the_ledger(setup):
    client, _service = setup
    assert client.get("/internal/v1/automation").status_code == 401
    assert client.post("/internal/v1/automation/pause", json={"owner": "a", "reason": "r"}).status_code == 401


def test_the_owner_sees_what_janus_did_and_pauses_and_resumes_it(setup):
    client, service = setup
    service.ledger.record("specialist_promoted", subject="proxmox", reason="held-out 42/43",
                          undo={"kind": "roll_back", "agent": "proxmox-specialist", "model_key": "k"})
    body = client.get("/internal/v1/automation", headers=HEADERS, params={"owner": "alice"}).json()
    assert body["paused"] is None
    assert [(row["action"], row["undoable"]) for row in body["recent"]] == [("specialist_promoted", True)]
    assert "undo" not in body["recent"][0]                       # the undo's internals stay on the AI
    paused = client.post("/internal/v1/automation/pause", headers=HEADERS,
                         json={"owner": "alice", "reason": "maintenance"})
    assert paused.status_code == 200 and paused.json()["paused"]["by"] == "alice"
    assert client.get("/internal/v1/automation", headers=HEADERS,
                      params={"owner": "alice"}).json()["paused"]["reason"] == "maintenance"
    assert client.post("/internal/v1/automation/resume", headers=HEADERS, json={"owner": "alice"}).json() == {
        "paused": None}


def test_the_owner_undoes_one_action(setup):
    client, service = setup
    response = client.post("/internal/v1/automation/undo", headers=HEADERS,
                           json={"owner": "alice", "action_id": "abc123def456"})
    assert response.status_code == 200 and response.json()["serving"] == "hub-main"
    assert service.undone == [("abc123def456", "alice")]


def test_a_refused_undo_is_a_conflict(setup, monkeypatch):
    client, service = setup
    monkeypatch.setattr(service, "undo_automatic_action",
                        lambda action_id, *, by: {"ok": False, "error": "not_serving"})
    response = client.post("/internal/v1/automation/undo", headers=HEADERS,
                           json={"owner": "alice", "action_id": "abc123def456"})
    assert response.status_code == 409 and response.json()["detail"] == "not_serving"


def test_without_the_continual_service_the_ledger_is_unavailable(setup, monkeypatch):
    client, _service = setup
    monkeypatch.setattr(automation, "require_ready_runtime",
                        lambda request: SimpleNamespace(ready=True, continual_automation_service=None))
    assert client.get("/internal/v1/automation", headers=HEADERS, params={"owner": "alice"}).status_code == 503


# ---- the owner's board (FR-141, slice 1): only the automation's own owner sees or steers it ----------------------

def test_the_board_shows_the_owner_the_ledger_and_what_runs_next(setup):
    client, service = setup
    service.ledger.record("ci_passed", subject="ai abc", reason="full suite passed")
    body = client.get("/internal/v1/automation/board", headers=HEADERS, params={"owner": "alice"})
    assert body.status_code == 200
    data = body.json()
    assert data["owner"] is True and data["paused"] is None
    assert [row["action"] for row in data["recent"]] == ["ci_passed"]
    assert data["schedule"] == [{"kind": "qa", "every_seconds": 1200.0, "due_in_seconds": 30.0}]
    assert data["qa_user"]["latest"]["outcome"] == "done"


def test_another_account_never_sees_or_steers_the_owners_automation(setup):
    client, service = setup
    service.ledger.record("ci_passed", subject="ai abc", reason="full suite passed")
    for method, path, body in (("get", "/internal/v1/automation/board", None),
                               ("get", "/internal/v1/automation", None),
                               ("post", "/internal/v1/automation/pause", {"owner": "mallory", "reason": "r"}),
                               ("post", "/internal/v1/automation/resume", {"owner": "mallory"}),
                               ("post", "/internal/v1/automation/undo", {"owner": "mallory",
                                                                        "action_id": "abc123def456"})):
        if method == "get":
            response = client.get(path, headers=HEADERS, params={"owner": "mallory"})
        else:
            response = client.post(path, headers=HEADERS, json=body)
        assert response.status_code == 403, path
        assert response.json()["detail"] == "automation_owner_only"
    assert service.ledger.paused() is None and service.undone == []


def test_without_a_configured_owner_nobody_steers_the_automation(setup):
    client, service = setup
    service.owner = None
    assert client.get("/internal/v1/automation/board", headers=HEADERS, params={"owner": "alice"}).status_code == 403
    assert client.post("/internal/v1/automation/pause", headers=HEADERS,
                       json={"owner": "alice", "reason": "r"}).status_code == 403
