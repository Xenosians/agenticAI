"""Only the machine owner and listed accounts use this machine's own provider setup (owner decision, 15 Dec 2026).

Owner, 15 Dec 2026 22:30: "My admin account becomes the machine owner; the test logins keep machine connections for
Playwright". The machine's own Proxmox, Tailscale, Jira, directory, OpenWrt and the local CLI/workspace belong to the
machine owner (``CONTINUAL_SELF_LEARNING_OWNER``) and the accounts listed in ``MACHINE_PROFILE_ACCOUNTS``. Any other
signed-in account uses only the connections it saved itself; with none, its tool call is refused before any provider
is touched, naming the connection it is missing. A call outside a request (start-up checks, automation with no
account) is the machine's own and keeps the machine setup.
"""
import asyncio

import pytest

from config import Settings
from services.extensions.context import request_owner
from services.extensions.links import OwnerLinks
from services.extensions.store import ExtensionStore
from services.machine_profile import machine_profile_allowed, machine_profile_refusal
from services.provider_links import owner_proxmox_service, owner_tailnet_service, proxmox_setup_missing

MACHINE = Settings(_env_file=None, proxmox_base_url="https://machine.example.test",
                   proxmox_api_token_id="machine@pve!default", proxmox_api_token_secret="synthetic-machine-secret",
                   tailscale_client_id="machine-client", tailscale_client_secret="synthetic-machine-tailscale",
                   ticketing_backend="jira", jira_base_url="https://machine.atlassian.net",
                   jira_email="machine@example.test", jira_api_token="synthetic-machine-jira")
PROXMOX = {"url": "https://pve.example.test:8006", "token_id": "janus@pve!dashboard",
           "token_secret": "synthetic-proxmox-secret", "verify_tls": True}
JIRA = {"base_url": "https://alice.atlassian.net", "email": "alice@example.test",
        "api_token": "synthetic-jira-api-token"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = ExtensionStore(tmp_path)
    monkeypatch.setattr("services.extensions.service.extension_store", lambda: store)
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "machine-owner")
    monkeypatch.setenv("MACHINE_PROFILE_ACCOUNTS", " test-login-a , test-login-b ")
    return store


def as_owner(owner, call):
    token = request_owner.set(owner)
    try:
        return call()
    finally:
        request_owner.reset(token)


@pytest.mark.parametrize("owner", ["machine-owner", "test-login-a", "test-login-b", None])
def test_the_machine_owner_listed_accounts_and_the_machine_itself_may_use_the_machine_setup(store, owner):
    assert as_owner(owner, machine_profile_allowed) is True


@pytest.mark.parametrize("owner", ["stranger", "machine-owner2", "test-login", " machine-owner"])
def test_any_other_account_may_not(store, owner):
    assert as_owner(owner, machine_profile_allowed) is False


def test_with_no_machine_owner_configured_no_account_may(store, monkeypatch):
    monkeypatch.delenv("CONTINUAL_SELF_LEARNING_OWNER")
    monkeypatch.delenv("MACHINE_PROFILE_ACCOUNTS")
    assert as_owner("anyone", machine_profile_allowed) is False
    assert as_owner(None, machine_profile_allowed) is True


def test_another_account_without_its_own_link_gets_no_machine_proxmox_or_tailscale(store):
    assert as_owner("stranger", lambda: owner_proxmox_service(MACHINE)) is None
    assert as_owner("stranger", lambda: owner_tailnet_service(MACHINE)) is None
    assert as_owner("stranger", lambda: proxmox_setup_missing(MACHINE)) == ("Proxmox link in Connections",)


def test_another_account_with_its_own_link_still_uses_it(store):
    OwnerLinks(store).save("stranger", "proxmox", PROXMOX)
    service = as_owner("stranger", lambda: owner_proxmox_service(MACHINE))
    try:
        assert service.origin == "https://pve.example.test:8006"
    finally:
        service.close()


def test_the_machine_owner_and_a_listed_account_keep_the_machine_default(store):
    for owner in ("machine-owner", "test-login-a"):
        service = as_owner(owner, lambda: owner_proxmox_service(MACHINE))
        try:
            assert service.origin == "https://machine.example.test"
        finally:
            service.close()


def test_another_account_gets_no_machine_jira(store):
    from services.ticketing.factory import TicketProviderNotConfigured, build_ticket_service

    with pytest.raises(TicketProviderNotConfigured):
        as_owner("stranger", lambda: build_ticket_service(MACHINE))
    OwnerLinks(store).save("stranger", "jira", JIRA)
    service = as_owner("stranger", lambda: build_ticket_service(MACHINE))
    try:
        assert service.base_url == "https://alice.atlassian.net"
    finally:
        service.close()
    service = as_owner("machine-owner", lambda: build_ticket_service(MACHINE))
    try:
        assert service.base_url == "https://machine.atlassian.net"
    finally:
        service.close()


@pytest.mark.parametrize("tool", ["account_status", "network_interfaces", "cli_run", "workspace_list",
                                  "container_status", "jira_project_list", "atlassian_org_list", "asset_search",
                                  "mailbox_status", "queue_list"])
def test_machine_only_providers_are_refused_for_another_account(store, tool):
    refusal = as_owner("stranger", lambda: machine_profile_refusal(tool))
    assert refusal is not None
    assert refusal["ok"] is False and refusal["status"] == "error"
    assert refusal["error_code"] == "not_configured"
    assert "this machine" in refusal["error"]


@pytest.mark.parametrize("tool", ["proxmox_guests", "network_tailnet_devices", "ticket_get", "ticket_create",
                                  "knowledge_search", "network_dns_integrity_check"])
def test_per_account_links_and_machine_free_tools_are_not_refused_here(store, tool):
    """Proxmox, Tailscale and Jira resolve the account's own link per call; knowledge and the public DNS check use
    nothing of this machine's."""
    assert as_owner("stranger", lambda: machine_profile_refusal(tool)) is None


def test_the_machine_owner_is_never_refused(store):
    for tool in ("cli_run", "account_status", "network_interfaces"):
        assert as_owner("machine-owner", lambda: machine_profile_refusal(tool)) is None
        assert as_owner(None, lambda: machine_profile_refusal(tool)) is None


def test_the_gateway_refuses_a_machine_only_tool_before_policy_approval_or_provider(store):
    from subagents.core.definitions.types import AgentDefinition
    from subagents.core.tooling.gateway import ToolGateway

    calls, approvals = [], []

    class MCP:
        async def call_tool(self, name, arguments):
            calls.append(name)
            return {"ok": True, "status": "success"}

    tools = {"cli_run": {"parameters": {"program": {"type": "str"}}, "risk": "high", "requires_approval": True,
                         "effect": "mutation", "grounded_arguments": []}}
    agent = AgentDefinition(name="cli-specialist", description="CLI", model="test-model", tools=["cli_run"])
    gateway = ToolGateway(tool_lookup=tools.get, mcp=MCP(),
                          approval_creator=lambda *a, **k: approvals.append(a) or {"id": "approval-1"})
    result = as_owner("stranger", lambda: asyncio.run(gateway.execute(agent, "run ls", "cli_run", {"program": "ls"})))
    assert result["ok"] is False and result["decision_code"] == "machine_profile_not_allowed"
    assert calls == [] and approvals == []


def test_an_approved_change_for_another_account_is_never_sent_on_the_machine_setup(store, tmp_path, monkeypatch):
    import agent.approvals as approvals_module
    from agent.approval_store import ApprovalStore
    from agent.approvals import ApprovalManager

    sent = []

    class MCP:
        async def call_tool(self, tool, arguments, *, owner=None, submission_id=None):
            sent.append(tool)
            return {"ok": True, "status": "executed", "verification_ok": True}

    def tool(name):
        return {"risk": "high", "requires_approval": True}

    monkeypatch.setattr(approvals_module, "get_tool", tool)
    approval_store = ApprovalStore(tmp_path / "approvals.db")
    approval_store.initialize()
    manager = ApprovalManager(store=approval_store, mcp=MCP(), tool_lookup=tool)
    approval = as_owner("stranger", lambda: manager.create_approval("cli_run", {"program": "ls"}))
    result = asyncio.run(manager.approve_approval(approval["id"]))
    assert result["ok"] is False
    assert result["result"]["error_code"] == "not_configured"
    assert sent == []
