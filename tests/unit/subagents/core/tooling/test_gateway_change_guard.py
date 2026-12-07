"""The change guard judges every change when Janus proposes it (owner decisions 20 and 26 Nov 2026).

A refused proposal is answered with the guard's reason and never becomes an approval; a read is never judged.
The guard runs after grounding and the trusted policy, on the exact arguments the approval would freeze.
"""
import asyncio

from subagents.core.definitions.types import AgentDefinition
from subagents.core.tooling.gateway import ToolGateway

AGENT = AgentDefinition(name="proxmox-specialist", description="Proxmox", model="test-model",
                        tools=["proxmox_guest_start", "proxmox_guests"])
TOOLS = {
    "proxmox_guest_start": {"parameters": {"node": {"type": "str"}, "vmid": {"type": "int"}}, "risk": "medium",
                            "requires_approval": True, "effect": "mutation", "grounded_arguments": ["node"],
                            "policy_resolver": lambda node, vmid: {
                                "ok": True, "status": "ready", "risk": "medium", "requires_approval": True,
                                "execution_arguments": {"node": node, "vmid": vmid, "expected_type": "lxc",
                                                        "expected_name": "fixture-training-guest"}},
                            "trusted_policy_arguments": ["expected_type", "expected_name"]},
    "proxmox_guests": {"parameters": {}, "risk": "read", "requires_approval": False, "effect": "read",
                       "grounded_arguments": []},
}


class Guard:
    def __init__(self, allowed):
        self.allowed, self.calls = allowed, []

    def __call__(self, name, arguments, *, owner, phase, changes_last_hour):
        self.calls.append((name, dict(arguments), owner, phase, changes_last_hour))
        if self.allowed:
            return {"allowed": True, "code": "allowed", "message": "The change guard allows this change.",
                    "policy_sha256": "b" * 64}
        return {"allowed": False, "code": "target_outside_janus",
                "message": "Janus changes only guests in pool janus or tagged janus-<role>; this guest is neither.",
                "policy_sha256": "b" * 64}


class MCP:
    def __init__(self):
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append(name)
        return {"ok": True, "status": "success", "guests": []}


def gateway(guard, approvals, changes=7):
    return ToolGateway(tool_lookup=TOOLS.get, mcp=MCP(), change_guard=guard,
                       changes_last_hour=lambda owner: changes,
                       approval_creator=lambda name, arguments, risk=None: approvals.append((name, arguments))
                       or {"id": "approval-1", "risk": risk})


def run(gate, tool, arguments, user_input):
    from services.extensions.context import request_owner

    token = request_owner.set("owner-a")
    try:
        return asyncio.run(gate.execute(AGENT, user_input, tool, arguments))
    finally:
        request_owner.reset(token)


def test_an_allowed_change_becomes_an_approval_judged_on_the_frozen_arguments():
    guard, approvals = Guard(True), []

    result = run(gateway(guard, approvals), "proxmox_guest_start", {"node": "fixture-node", "vmid": 991},
                 "start guest 991 on fixture-node")

    assert result["status"] == "approval_required"
    assert guard.calls == [("proxmox_guest_start", {"node": "fixture-node", "vmid": 991, "expected_type": "lxc",
                                                    "expected_name": "fixture-training-guest"}, "owner-a", "propose", 7)]
    assert len(approvals) == 1


def test_a_refused_change_never_becomes_an_approval_and_says_why():
    guard, approvals = Guard(False), []

    result = run(gateway(guard, approvals), "proxmox_guest_start", {"node": "fixture-node", "vmid": 990},
                 "start guest 990 on fixture-node")

    assert result["ok"] is False
    assert result["status"] == "denied"
    assert result["decision_code"] == "change_guard_denied"
    assert result["change_guard"] == {"code": "target_outside_janus", "policy_sha256": "b" * 64}
    assert "pool janus" in result["error"]
    assert approvals == []


def test_a_read_is_never_judged():
    guard, approvals = Guard(False), []

    result = run(gateway(guard, approvals), "proxmox_guests", {}, "list the guests")

    assert result["ok"] is True
    assert guard.calls == []


def test_a_guard_that_fails_refuses_the_proposal():
    def broken(*args, **kwargs):
        raise RuntimeError("guard crashed")

    approvals = []
    result = run(gateway(broken, approvals), "proxmox_guest_start", {"node": "fixture-node", "vmid": 991},
                 "start guest 991 on fixture-node")

    assert result["decision_code"] == "change_guard_denied"
    assert result["change_guard"]["code"] == "guard_unavailable"
    assert approvals == []
