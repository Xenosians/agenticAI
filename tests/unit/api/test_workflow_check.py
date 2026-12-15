"""Phoenix asks the AI whether a reviewed workflow can run before saving it (owner decision 8 Dec 2026: offer only
chains Janus can run). The answer comes from the same admission a run uses, so a saved workflow and its run agree."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import extensions, workflow_check
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentDefinition

TOKEN = "test-internal-secret"
HEADERS = {"x-internal-token": TOKEN}


def step(capability, step_id, *, arguments=None, after=None):
    return {"id": step_id, "capability": capability, "grounded_arguments": arguments or {},
            "after_success_of": after}


def definition(*steps):
    return {"version": 1, "steps": list(steps)}


ACCOUNT = step("account_create", "account", arguments={"given_name": ["Reviewed"]})
TICKET = step("ticket_create", "ticket", arguments={"project_key": ["SUP"]}, after="account")


@pytest.fixture
def client(monkeypatch):
    from mcp_server import register_capability_signatures

    register_capability_signatures()
    registry = AgentRegistry()
    for name, tools in (("account-specialist", ["account_create"]),
                        ("jira-specialist", ["ticket_create", "ticket_get"]),
                        ("operations-specialist", ["service_health"])):
        registry.register(AgentDefinition(name=name, description=name, model="fixture", tools=tools))
    runtime = SimpleNamespace(ready=True, hub=SimpleNamespace(runtime=SimpleNamespace(agent_registry=registry)))
    monkeypatch.setattr(extensions, "get_settings", lambda: SimpleNamespace(require_internal_job_token=lambda: TOKEN))
    monkeypatch.setattr(workflow_check, "require_ready_runtime", lambda request: runtime)
    app = FastAPI()
    app.include_router(workflow_check.router)
    return TestClient(app)


def check(client, value, headers=HEADERS):
    return client.post("/internal/v1/workflows/check", json={"definition": value}, headers=headers)


def test_only_phoenix_may_ask(client):
    assert check(client, definition(ACCOUNT), headers={}).status_code == 401


def test_a_declared_chain_and_independent_steps_can_run(client):
    assert check(client, definition(ACCOUNT, TICKET)).json() == {"runnable": True}
    independent = definition(step("service_health", "health"), step("ticket_get", "read", arguments={"ticket_key": ["SUP-1"]}))
    assert check(client, independent).json() == {"runnable": True}


def test_independent_steps_on_one_specialist_can_run(client):
    same_specialist = definition(
        step("ticket_create", "a", arguments={"project_key": ["SUP"]}),
        step("ticket_get", "b", arguments={"ticket_key": ["SUP-1"]}),
    )
    assert check(client, same_specialist).json() == {"runnable": True}


def test_a_dependency_the_capability_does_not_declare_is_refused_with_a_fixed_code(client):
    response = check(client, definition(step("service_health", "health"),
                                        step("ticket_get", "read", arguments={"ticket_key": ["SUP-1"]}, after="health")))
    assert response.status_code == 422
    assert response.json() == {"detail": {
        "code": "workflow_dependency_not_supported",
        "message": "This step can't wait for that one: Janus runs it only after a step it is declared to follow.",
    }}


@pytest.mark.parametrize(("value", "code"), [
    (definition(step("not_a_capability", "x")), "workflow_capability_unavailable"),
    (definition(step("ticket_get", "read", arguments={"summary": ["typed by hand"]})), "workflow_argument_not_allowed"),
    (definition(ACCOUNT, TICKET, step("service_health", "health")), "workflow_dependency_not_supported"),
    ({"version": 1, "steps": [{"id": "x"}]}, "workflow_invalid"),
])
def test_every_refusal_names_a_fixed_code_never_the_internal_reason(client, value, code):
    response = check(client, value)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == code
    assert "capability" not in response.json()["detail"]["message"].lower() or code == "workflow_capability_unavailable"


def test_an_ai_that_is_not_ready_cannot_say_a_workflow_runs(client, monkeypatch):
    from fastapi import HTTPException

    def not_ready(request):
        raise HTTPException(503, "not ready")

    monkeypatch.setattr(workflow_check, "require_ready_runtime", not_ready)
    assert check(client, definition(ACCOUNT)).status_code == 503


def test_every_refusal_the_admission_raises_has_its_own_public_code():
    """The public codes are keyed to the admission's wording: a reworded refusal must fail here, not silently
    become the generic code."""
    import re
    from pathlib import Path

    source = (Path(__file__).resolve().parents[3] / "agent/requested_workflow.py").read_text(encoding="utf-8")
    body = source.split("def admit_requested_workflow", 1)[1].split("\ndef ", 1)[0]
    raised = re.findall(r'raise ValueError\(\s*"([^"]+)"', body)
    assert len(raised) >= 4
    for reason in raised:
        assert any(words in reason for words, _code, _message in workflow_check.REFUSALS), reason


def test_the_app_serves_the_check():
    from api.app import app

    assert "/internal/v1/workflows/check" in app.openapi()["paths"]
