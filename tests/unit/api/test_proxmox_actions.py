"""Dashboard power actions go through the same governed gateway as chat, for the authenticated owner."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import extensions
from api import proxmox_actions
from subagents.core.definitions.types import AgentDefinition
from tools.registry import get_tool

HEADERS = {"x-internal-token": "test-internal-token"}
SPECIALIST = AgentDefinition(name="proxmox-specialist", description="", model="hub-main",
                             tools=list(proxmox_actions.ACTION_TOOLS.values()), max_steps=3, system_prompt="")


class Gateway:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def execute(self, agent, user_input, tool_name, arguments):
        from services.extensions.context import disabled_tools, request_owner
        self.calls.append((agent.name, user_input, tool_name, dict(arguments), request_owner.get(),
                           frozenset(disabled_tools.get())))
        return self.result


class Registry:
    def get(self, name):
        assert name == "proxmox-specialist"
        return SPECIALIST


def client_for(monkeypatch, gateway, disabled=frozenset()):
    runtime = SimpleNamespace(tool_gateway=gateway, hub=SimpleNamespace(runtime=SimpleNamespace(
        agent_registry=Registry())), settings=SimpleNamespace())
    monkeypatch.setattr(proxmox_actions, "require_ready_runtime", lambda request: runtime)
    monkeypatch.setattr(proxmox_actions, "owner_disabled_tools", lambda owner: disabled)
    monkeypatch.setattr(extensions, "get_settings", lambda: SimpleNamespace(
        require_internal_job_token=lambda: "test-internal-token"))
    application = FastAPI()
    application.include_router(proxmox_actions.router)
    return TestClient(application)


APPROVAL = {"ok": True, "status": "approval_required", "decision_code": "approval_required",
            "tool": "proxmox_guest_start", "risk": "medium", "approval_id": "a1b2c3d4",
            "approval_arguments": {"node": "fixture-node", "vmid": 990, "expected_type": "lxc",
                                   "expected_name": "test-lab-guest"}}


def test_proposal_requires_internal_authentication(monkeypatch):
    client = client_for(monkeypatch, Gateway(APPROVAL))
    response = client.post("/internal/v1/proxmox/actions/propose",
                           json={"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "start"})
    assert response.status_code == 401


def test_a_proposal_creates_one_governed_approval_for_the_exact_target(monkeypatch):
    gateway = Gateway(APPROVAL)
    client = client_for(monkeypatch, gateway, disabled=frozenset({"ticket_create"}))
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                           json={"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "start"})
    assert response.status_code == 200
    body = response.json()
    assert body == {"status": "approval_required", "approval_id": "a1b2c3d4", "tool": "proxmox_guest_start",
                    "action": "start", "risk": "medium", "node": "fixture-node", "vmid": 990, "type": "lxc",
                    "name": "test-lab-guest", "approval_text": body["approval_text"]}
    assert body["approval_text"].startswith("Start LXC 990 (test-lab-guest) on Proxmox node fixture-node.")
    agent, user_input, tool, arguments, owner, disabled = gateway.calls[0]
    assert (agent, tool, arguments, owner) == ("proxmox-specialist", "proxmox_guest_start",
                                               {"node": "fixture-node", "vmid": 990}, "user-1")
    assert "990" in user_input and "fixture-node" in user_input
    assert disabled == frozenset({"ticket_create"})


@pytest.mark.parametrize("result,status,code", [
    ({"ok": False, "status": "denied", "decision_code": "policy_denied",
      "error": "LXC 990 (test-lab-guest) is already running."}, 409, "proxmox_action_refused"),
    ({"ok": False, "status": "denied", "decision_code": "tool_disabled_by_owner",
      "error": "The tool 'proxmox_guest_start' is turned off in your MCP Tool Store."}, 403, "proxmox_action_disabled"),
    ({"ok": False, "status": "error", "decision_code": "policy_denied",
      "error": "Proxmox VE is not set up on this Janus host."}, 503, "proxmox_action_unavailable"),
])
def test_a_refused_proposal_says_why_and_creates_nothing(monkeypatch, result, status, code):
    client = client_for(monkeypatch, Gateway(result))
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                           json={"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "start"})
    assert response.status_code == status
    assert response.json()["detail"] == {"code": code, "message": result["error"]}


@pytest.mark.parametrize("payload", [
    {"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "migrate"},
    {"owner": "user-1", "node": "fixture-node", "vmid": "990", "action": "start"},
    {"owner": "user-1", "node": "../x", "vmid": 990, "action": "start"},
    {"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "start", "expected_type": "qemu"},
])
def test_only_an_exact_node_vmid_and_a_registered_action_are_accepted(monkeypatch, payload):
    gateway = Gateway(APPROVAL)
    client = client_for(monkeypatch, gateway)
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS, json=payload)
    assert response.status_code == 422
    assert gateway.calls == []


def test_every_dashboard_action_maps_to_a_registered_proxmox_capability():
    assert len(proxmox_actions.ACTION_TOOLS) == len(set(proxmox_actions.ACTION_TOOLS.values()))
    assert all(get_tool(tool_name) is not None for tool_name in proxmox_actions.ACTION_TOOLS.values())


def test_dashboard_routes_a_guest_change_through_its_registered_capability(monkeypatch):
    approval = {
        **APPROVAL,
        "tool": "proxmox_guest_set_options",
        "approval_arguments": {"node": "fixture-node", "vmid": 990, "tags": "db, prod",
                               "on_boot": True, "expected_type": "lxc", "expected_name": "test-lab-guest"},
    }
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post(
        "/internal/v1/proxmox/actions/propose",
        headers=HEADERS,
        json={"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "set_options",
              "params": {"tags": "db, prod", "on_boot": True}},
    )

    assert response.status_code == 200
    assert response.json()["tool"] == "proxmox_guest_set_options"
    assert gateway.calls[0][2:4] == (
        "proxmox_guest_set_options",
        {"node": "fixture-node", "vmid": 990, "tags": "db, prod", "on_boot": True},
    )
    assert "tags=db, prod" in gateway.calls[0][1]
    assert "vmid=990" in gateway.calls[0][1]


def test_create_without_vmid_returns_the_value_allocated_by_the_approval_policy(monkeypatch):
    approval = {
        **APPROVAL,
        "tool": "proxmox_guest_create",
        "risk": "medium",
        "approval_arguments": {"node": "fixture-node", "allocated_vmid": 134, "hostname": "lab-2",
                               "template": "local:vztmpl/alpine.tar.xz", "cores": 1, "memory_mib": 128,
                               "disk_gib": 2, "storage": "fixture-storage"},
    }
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post(
        "/internal/v1/proxmox/actions/propose",
        headers=HEADERS,
        json={"owner": "user-1", "node": "fixture-node", "action": "create",
              "params": {"hostname": "lab-2", "template": "local:vztmpl/alpine.tar.xz", "cores": 1,
                         "memory_mib": 128, "disk_gib": 2, "storage": "fixture-storage"}},
    )

    assert response.status_code == 200
    assert response.json()["vmid"] == 134
    assert response.json()["new_vmid"] == 134
    assert response.json()["name"] == "lab-2"
    assert gateway.calls[0][2:4] == (
        "proxmox_guest_create",
        {"node": "fixture-node", "hostname": "lab-2", "template": "local:vztmpl/alpine.tar.xz",
         "cores": 1, "memory_mib": 128, "disk_gib": 2, "storage": "fixture-storage"},
    )
    assert "leave the new VMID for Proxmox to allocate" in gateway.calls[0][1]


def test_a_database_guest_is_proposed_from_the_dashboard_with_its_frozen_plan(monkeypatch):
    # 23 Nov 2026: the AI catalog had proxmox_database_create but the dashboard could not propose it.
    approval = {
        **APPROVAL,
        "tool": "proxmox_database_create",
        "risk": "medium",
        "approval_arguments": {"node": "fixture-node", "engine": "postgresql", "version": "17-alpine",
                               "hostname": "db-orders", "allocated_vmid": 136,
                               "plan": {"vmid": 136, "hostname": "db-orders", "address": "10.250.0.21"}},
    }
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post(
        "/internal/v1/proxmox/actions/propose",
        headers=HEADERS,
        json={"owner": "user-1", "node": "fixture-node", "action": "database_create",
              "params": {"engine": "postgresql", "version": "17-alpine", "hostname": "db-orders"}},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tool"] == "proxmox_database_create" and body["vmid"] == 136 and body["new_vmid"] == 136
    assert body["name"] == "db-orders"
    assert gateway.calls[0][2:4] == (
        "proxmox_database_create",
        {"node": "fixture-node", "engine": "postgresql", "version": "17-alpine", "hostname": "db-orders"},
    )
    assert "leave the new VMID for Proxmox to allocate" in gateway.calls[0][1]


@pytest.mark.parametrize("params", [
    {"engine": "postgresql", "version": "17-alpine", "hostname": "db", "plan": {}},  # a trusted argument
    {"engine": "postgresql", "version": "17-alpine", "hostname": "db", "password": "x" * 30},
])
def test_a_database_proposal_takes_only_what_the_owner_names(monkeypatch, params):
    gateway = Gateway(APPROVAL)
    client = client_for(monkeypatch, gateway)
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                           json={"owner": "user-1", "node": "fixture-node", "action": "database_create",
                                 "params": params})
    assert response.status_code == 422 and gateway.calls == []


def test_a_database_proposal_without_a_hostname_reaches_the_gateway_for_the_derived_default(monkeypatch):
    # Owner, 1 Dec 2026 (context bridging): a hostname left out is derived by the trusted policy
    # (db-<engine>-<major>), so a dashboard proposal naming only engine and version is no longer refused.
    gateway = Gateway(APPROVAL)
    client = client_for(monkeypatch, gateway)
    client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                json={"owner": "user-1", "node": "fixture-node", "action": "database_create",
                      "params": {"engine": "postgresql", "version": "17-alpine"}})
    assert gateway.calls and gateway.calls[0][2] == "proxmox_database_create"
    assert "hostname" not in gateway.calls[0][3]



def test_a_profile_vm_is_proposed_from_the_dashboard_with_its_frozen_plan(monkeypatch):
    # Owner, 1 Dec 2026: VM profiles from official images; the dashboard names the profile, the policy the rest.
    approval = {
        **APPROVAL,
        "tool": "proxmox_vm_create",
        "approval_arguments": {"node": "fixture-node", "profile": "network-dash", "allocated_vmid": 101,
                               "plan": {"vmid": 101, "name": "janus-network-dash", "address": "10.250.0.100"}},
    }
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                           json={"owner": "user-1", "node": "fixture-node", "action": "vm_create",
                                 "params": {"profile": "network-dash"}})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tool"] == "proxmox_vm_create" and body["vmid"] == 101 and body["new_vmid"] == 101
    assert body["name"] == "janus-network-dash"
    assert gateway.calls[0][2:4] == ("proxmox_vm_create", {"node": "fixture-node", "profile": "network-dash"})
    assert "leave the new VMID for Proxmox to allocate" in gateway.calls[0][1]


@pytest.mark.parametrize("params", [{"profile": "ai-server", "plan": {}}, {"profile": "ai-server", "allocated_vmid": 5},
                                    {"profile": "ai-server", "address": "10.250.0.120"}, {}])
def test_a_profile_vm_proposal_takes_only_what_the_owner_names(monkeypatch, params):
    gateway = Gateway(APPROVAL)
    client = client_for(monkeypatch, gateway)
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                           json={"owner": "user-1", "node": "fixture-node", "action": "vm_create", "params": params})
    assert response.status_code == 422 and gateway.calls == []


def test_an_image_download_is_proposed_for_the_node_with_no_guest(monkeypatch):
    monkeypatch.setattr("tools.proxmox.catalog._guest_placement", lambda: {"image_storage": "fixture-storage"})
    approval = {**APPROVAL, "tool": "proxmox_image_download", "risk": "low",
                "approval_arguments": {"node": "fixture-node", "image": "opnsense-26.7"}}
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                           json={"owner": "user-1", "node": "fixture-node", "action": "image_download",
                                 "params": {"image": "opnsense-26.7"}})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tool"] == "proxmox_image_download" and body["vmid"] is None and "new_vmid" not in body
    assert body["name"] == "opnsense-26.7"
    assert gateway.calls[0][2:4] == ("proxmox_image_download", {"node": "fixture-node", "image": "opnsense-26.7"})
    refused = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS,
                          json={"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "image_download",
                                "params": {"image": "opnsense-26.7"}})
    assert refused.status_code == 422 and len(gateway.calls) == 1

def test_explicit_new_vmid_is_mapped_to_the_capability_argument(monkeypatch):
    approval = {
        **APPROVAL,
        "tool": "proxmox_guest_create",
        "approval_arguments": {"node": "fixture-node", "vmid": 135, "hostname": "lab-3",
                               "template": "local:vztmpl/alpine.tar.xz", "cores": 1, "memory_mib": 128,
                               "disk_gib": 2, "storage": "fixture-storage"},
    }
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post(
        "/internal/v1/proxmox/actions/propose",
        headers=HEADERS,
        json={"owner": "user-1", "node": "fixture-node", "action": "create",
              "params": {"newid": 135, "hostname": "lab-3", "template": "local:vztmpl/alpine.tar.xz",
                         "cores": 1, "memory_mib": 128, "disk_gib": 2, "storage": "fixture-storage"}},
    )

    assert response.status_code == 200
    assert response.json()["vmid"] == 135
    assert response.json()["new_vmid"] == 135
    assert gateway.calls[0][3]["vmid"] == 135
    assert "newid" not in gateway.calls[0][3]


def test_clone_keeps_source_vmid_separate_from_the_new_vmid(monkeypatch):
    approval = {
        **APPROVAL,
        "tool": "proxmox_guest_clone",
        "approval_arguments": {"node": "fixture-node", "vmid": 990, "newid": 136, "name": "lab-copy",
                               "full": True, "expected_type": "lxc", "expected_name": "test-lab-guest"},
    }
    gateway = Gateway(approval)
    client = client_for(monkeypatch, gateway)
    response = client.post(
        "/internal/v1/proxmox/actions/propose",
        headers=HEADERS,
        json={"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "clone",
              "params": {"newid": 136, "name": "lab-copy", "full": True}},
    )

    assert response.status_code == 200
    assert response.json()["vmid"] == 990
    assert response.json()["new_vmid"] == 136
    assert gateway.calls[0][2:4] == (
        "proxmox_guest_clone",
        {"node": "fixture-node", "vmid": 990, "newid": 136, "name": "lab-copy", "full": True},
    )


@pytest.mark.parametrize("payload", [
    {"owner": "user-1", "node": "fixture-node", "action": "create",
     "params": {"hostname": "lab-2", "template": "local:vztmpl/alpine.tar.xz", "cores": True,
                "memory_mib": 128, "disk_gib": 2, "storage": "fixture-storage"}},
    {"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "set_options",
     "params": {"tags": "db", "unexpected": "value"}},
    {"owner": "user-1", "node": "fixture-node", "vmid": 990, "action": "clone",
     "params": {"newid": 135, "name": "lab-copy"}},
    {"owner": "user-1", "node": "fixture-node", "vmid": 135, "action": "create",
     "params": {"newid": 136, "hostname": "lab-2", "template": "local:vztmpl/alpine.tar.xz",
                "cores": 1, "memory_mib": 128, "disk_gib": 2, "storage": "fixture-storage"}},
])
def test_invalid_generalized_action_payloads_are_rejected_before_gateway(monkeypatch, payload):
    gateway = Gateway(APPROVAL)
    client = client_for(monkeypatch, gateway)
    response = client.post("/internal/v1/proxmox/actions/propose", headers=HEADERS, json=payload)

    assert response.status_code == 422
    assert gateway.calls == []
