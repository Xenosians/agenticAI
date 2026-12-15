"""A standing authorization runs one just-created approval through the approval manager (owner decision,
15 Dec 2026: "Reads and ticket comments run on their own; any change waits for my approval").

The gateway still freezes the arguments, runs the change guard and creates the durable approval; only then may the
authority execute that exact approval. Only a confirmed success is a success. Anything else is reported as refused
and never retried, and without an authority (or when it declines) the approval waits for the owner as before.
"""
import asyncio

from subagents.core.definitions.types import AgentDefinition
from subagents.core.tooling.gateway import ToolGateway

AGENT = AgentDefinition(name="ticket-specialist", description="Tickets", model="test-model",
                        tools=["ticket_add_comment"])
TOOLS = {
    "ticket_add_comment": {
        "parameters": {"ticket_key": {"type": "str"}, "comment": {"type": "str"}}, "risk": "medium",
        "requires_approval": True, "effect": "mutation", "grounded_arguments": ["ticket_key", "comment"],
        "policy_resolver": lambda ticket_key, comment: {
            "ok": True, "status": "ready", "risk": "medium", "requires_approval": True,
            "execution_arguments": {"ticket_key": ticket_key, "comment": comment, "expected_issue_id": "10041"}},
        "trusted_policy_arguments": ["expected_issue_id"],
    },
}
REQUEST = 'Add a comment to SUP-41: "Which host do you mean?"'
ARGUMENTS = {"ticket_key": "SUP-41", "comment": "Which host do you mean?"}


class MCP:
    def __init__(self):
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append(name)
        return {"ok": True, "status": "success"}


def gateway(authority, approvals):
    def guard(name, arguments, *, owner, phase, changes_last_hour):
        return {"allowed": True, "code": "allowed", "message": "ok", "policy_sha256": "b" * 64}

    return ToolGateway(
        tool_lookup=TOOLS.get, mcp=MCP(), change_guard=guard, changes_last_hour=lambda owner: 0,
        approval_creator=lambda name, arguments, risk=None: approvals.append((name, arguments))
        or {"id": "appr0001", "owner": "owner-a", "risk": risk, "status": "pending"},
        standing_approval=authority,
    )


def run(gate):
    from services.extensions.context import request_owner

    token = request_owner.set("owner-a")
    try:
        return asyncio.run(gate.execute(AGENT, REQUEST, "ticket_add_comment", dict(ARGUMENTS)))
    finally:
        request_owner.reset(token)


def test_a_confirmed_standing_execution_is_a_success_with_the_tools_own_result():
    seen, approvals = [], []

    async def authority(tool, arguments, approval):
        seen.append((tool, arguments, approval["id"]))
        return {"ok": True, "result": {"ok": True, "status": "success", "comment_id": "20009",
                                       "verification_ok": True}}

    result = run(gateway(authority, approvals))
    assert result["ok"] is True and result["status"] == "success"
    assert result["decision_code"] == "standing_approval" and result["approval_id"] == "appr0001"
    assert result["result"]["comment_id"] == "20009"
    # The authority saw the frozen arguments (with the trusted snapshot) and the durable approval.
    assert seen == [("ticket_add_comment", {**ARGUMENTS, "expected_issue_id": "10041"}, "appr0001")]
    assert len(approvals) == 1


def test_without_an_authority_or_when_it_declines_the_owner_is_asked():
    approvals = []
    assert run(gateway(None, approvals))["status"] == "approval_required"

    async def declines(tool, arguments, approval):
        return None

    result = run(gateway(declines, approvals))
    assert result["status"] == "approval_required" and result["approval_id"] == "appr0001"


def test_an_unconfirmed_or_failing_authority_is_never_a_success():
    async def unconfirmed(tool, arguments, approval):
        return {"ok": False, "error": "Approval execution outcome could not be confirmed."}

    async def broken(tool, arguments, approval):
        raise RuntimeError("store down")

    for authority in (unconfirmed, broken):
        result = run(gateway(authority, []))
        assert result["ok"] is False and result["status"] == "denied"
        assert result["decision_code"] == "standing_approval_unconfirmed"
        assert result["approval_id"] == "appr0001"
        assert "store down" not in result["error"]
