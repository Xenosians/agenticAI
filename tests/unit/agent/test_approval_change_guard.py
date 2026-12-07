"""The change guard at both choke points: a proposal and an approved change right before it runs.

Owner decisions 20 and 26 Nov 2026: every change is judged when Janus proposes it and again right before it
runs. A refused proposal never becomes an approval; a refused approved change is never sent, and the
approval is recorded as failed with the guard's reason, so it is never sent twice either.
"""
import asyncio
import sqlite3

import pytest

import agent.approvals as approvals_module
from agent.approval_store import ApprovalStore
from agent.approvals import ApprovalManager


class RecordingMCP:
    def __init__(self):
        self.calls = []

    async def call_tool(self, tool, arguments, *, owner=None):
        self.calls.append((tool, arguments, owner))
        return {"ok": True, "status": "executed", "verification_ok": True}


class Guard:
    """Stands in for the Lua policy; records every judgement it was asked for."""

    def __init__(self, allowed=True, code="allowed"):
        self.allowed, self.code, self.calls = allowed, code, []

    def __call__(self, name, arguments, *, owner, phase, changes_last_hour):
        self.calls.append((name, phase, owner, changes_last_hour))
        return {"allowed": self.allowed, "code": self.code,
                "message": "Janus changes only guests in pool janus or tagged janus-<role>; this guest is neither."
                if not self.allowed else "The change guard allows this change.", "policy_sha256": "a" * 64}


@pytest.fixture
def manager(tmp_path, monkeypatch):
    def tool(name):
        return {"risk": "medium", "requires_approval": True}

    monkeypatch.setattr(approvals_module, "get_tool", tool)
    store = ApprovalStore(tmp_path / "approvals.db")
    store.initialize()
    mcp = RecordingMCP()
    guard = Guard()
    return ApprovalManager(store=store, mcp=mcp, tool_lookup=tool, change_guard=guard), store, mcp, guard


def propose(approval_manager, owner="owner-a"):
    from services.extensions.context import request_owner

    token = request_owner.set(owner)
    try:
        return approval_manager.create_approval("proxmox_guest_start", {"node": "fixture-node", "vmid": 991})
    finally:
        request_owner.reset(token)


def test_an_allowed_change_is_judged_again_right_before_it_runs(manager):
    approval_manager, store, mcp, guard = manager
    approval = propose(approval_manager)

    result = asyncio.run(approval_manager.approve_approval(approval["id"]))

    assert result["ok"] is True
    assert [call[:3] for call in guard.calls] == [("proxmox_guest_start", "execute", "owner-a")]
    assert mcp.calls == [("proxmox_guest_start", {"node": "fixture-node", "vmid": 991}, "owner-a")]


def test_a_change_the_guard_refuses_at_run_time_is_never_sent_and_fails_with_the_reason(manager):
    approval_manager, store, mcp, guard = manager
    approval = propose(approval_manager)
    guard.allowed, guard.code = False, "target_outside_janus"

    result = asyncio.run(approval_manager.approve_approval(approval["id"]))

    assert result["ok"] is False
    assert mcp.calls == []
    stored = store.get(approval["id"])
    assert stored.status == "failed"
    assert stored.result["status"] == "denied"
    assert stored.result["error_code"] == "change_guard_target_outside_janus"
    assert "pool janus" in stored.result["error"]
    assert stored.result["change_guard"]["policy_sha256"] == "a" * 64
    # A second decision replays the recorded refusal; nothing is judged or sent again.
    again = asyncio.run(approval_manager.approve_approval(approval["id"]))
    assert again["replayed"] is True and mcp.calls == [] and len(guard.calls) == 1


def test_the_hourly_count_is_the_accounts_own_changes_run_in_the_last_hour(manager, tmp_path):
    approval_manager, store, mcp, guard = manager
    for _ in range(3):
        asyncio.run(approval_manager.approve_approval(propose(approval_manager)["id"]))
    asyncio.run(approval_manager.approve_approval(propose(approval_manager, owner="owner-b")["id"]))
    with sqlite3.connect(store.path) as connection:
        connection.execute("UPDATE approvals SET updated_at = datetime('now', '-2 hours') WHERE rowid = 1")

    asyncio.run(approval_manager.approve_approval(propose(approval_manager)["id"]))

    counts = [call[3] for call in guard.calls if call[2] == "owner-a"]
    assert counts == [0, 1, 2, 2]


def test_a_rejected_or_pending_approval_does_not_count_as_a_change(manager):
    approval_manager, store, mcp, guard = manager
    propose(approval_manager)
    rejected = propose(approval_manager)
    asyncio.run(approval_manager.reject_approval(rejected["id"]))
    assert store.changes_since(owner="owner-a", seconds=3600) == 0


def test_without_a_guard_the_manager_keeps_working_for_scripts_and_old_tests(tmp_path, monkeypatch):
    monkeypatch.setattr(approvals_module, "get_tool", lambda name: {"risk": "medium", "requires_approval": True})
    store = ApprovalStore(tmp_path / "approvals.db")
    store.initialize()
    mcp = RecordingMCP()
    approval_manager = ApprovalManager(store=store, mcp=mcp)
    approval = approval_manager.create_approval("workspace_mkdir", {"path": "reviewed"})

    assert asyncio.run(approval_manager.approve_approval(approval["id"]))["ok"] is True
    assert len(mcp.calls) == 1
