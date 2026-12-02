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
    def __init__(self, ledger):
        self.ledger = ledger
        self.undone = []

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
    body = client.get("/internal/v1/automation", headers=HEADERS).json()
    assert body["paused"] is None
    assert [(row["action"], row["undoable"]) for row in body["recent"]] == [("specialist_promoted", True)]
    assert "undo" not in body["recent"][0]                       # the undo's internals stay on the AI
    paused = client.post("/internal/v1/automation/pause", headers=HEADERS,
                         json={"owner": "alice", "reason": "maintenance"})
    assert paused.status_code == 200 and paused.json()["paused"]["by"] == "alice"
    assert client.get("/internal/v1/automation", headers=HEADERS).json()["paused"]["reason"] == "maintenance"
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
    assert client.get("/internal/v1/automation", headers=HEADERS).status_code == 503
