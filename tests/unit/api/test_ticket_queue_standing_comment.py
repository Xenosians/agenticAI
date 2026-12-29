"""The ticket queue's standing authorization for comments (api/ticket_queue.build_standing_approval).

Owner decision, 15 Dec 2026, 22:3x WIB: "Reads and ticket comments run on their own; any change waits for my
approval". Only a comment on the queued ticket itself, made by that entry's own current job, for the queue's owner,
while the queue runs, executes without asking. It executes the exact durable approval through the real approval
manager (execution claim, change guard and machine check on the frozen arguments), once.
"""
import asyncio
from types import SimpleNamespace

import pytest

import agent.approvals as approvals_module
from agent.approval_store import ApprovalStore
from agent.approvals import ApprovalManager
from api.ticket_queue import build_standing_approval
from services.ticket_queue import TicketQueue

ARGUMENTS = {"ticket_key": "SUP-41", "comment": "Which host do you mean?", "expected_issue_id": "10041"}


class MCP:
    def __init__(self):
        self.calls = []

    async def call_tool(self, tool, arguments, *, owner=None, submission_id=None):
        self.calls.append((tool, dict(arguments), owner, submission_id))
        return {"ok": True, "status": "success", "comment_id": "20009", "verification_ok": True}


class Guard:
    def __init__(self):
        self.calls = []

    def __call__(self, name, arguments, *, owner, phase, changes_last_hour):
        self.calls.append((name, phase, owner))
        return {"allowed": True, "code": "allowed", "message": "ok", "policy_sha256": "a" * 64}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "owner-one")

    def tool(name):
        return {"risk": "medium", "requires_approval": True}

    monkeypatch.setattr(approvals_module, "get_tool", tool)
    store = ApprovalStore(tmp_path / "approvals.db")
    store.initialize()
    mcp, guard = MCP(), Guard()
    manager = ApprovalManager(store=store, mcp=mcp, tool_lookup=tool, change_guard=guard)
    queue = TicketQueue(tmp_path / "automation" / "ticket-queue.json", owner="owner-one",
                        now=lambda: "2026-12-16T08:00:00Z")
    queue.configure("owner-one", enabled=True)
    queue.enqueue("owner-one", "SUP-41", request="Read SUP-41.", source="label")
    claim = queue.claim()
    queue.bind(claim["claim_token"], job_id="0123abcd")
    runtime = SimpleNamespace(ticket_queue=queue, approvals=manager)
    return SimpleNamespace(runtime=runtime, queue=queue, manager=manager, store=store, mcp=mcp, guard=guard,
                           submission=claim["submission_id"])


def decide(s, *, owner="owner-one", submission=None, tool="ticket_add_comment", arguments=None):
    from services.extensions.context import owner_execution

    arguments = dict(arguments or ARGUMENTS)

    async def go():
        with owner_execution(owner, "queued ticket work", submission_id=submission or s.submission):
            approval = s.manager.create_approval(tool, arguments)
            return approval, await build_standing_approval(s.runtime)(tool, arguments, approval)

    return asyncio.run(go())


def test_a_comment_on_its_own_ticket_by_its_own_job_runs_once_through_the_approval_manager(setup):
    approval, outcome = decide(setup)
    assert outcome["ok"] is True and outcome["result"]["comment_id"] == "20009"
    assert setup.store.get(approval["id"]).status == "approved"
    assert setup.guard.calls == [("ticket_add_comment", "execute", "owner-one")]
    assert [call[:3] for call in setup.mcp.calls] == [("ticket_add_comment", ARGUMENTS, "owner-one")]
    entry = setup.queue.latest_for_ticket("owner-one", "SUP-41")
    assert [row["action"] for row in entry["history"]][-1] == "standing_comment_executed"
    # The queue knows this comment as its own (never an answer), and the page does not get the list.
    assert setup.queue._state["entries"][-1]["own_comments"] == ["20009"] and "own_comments" not in entry


@pytest.mark.parametrize("case", ["other_ticket", "other_tool", "other_owner", "other_submission", "queue_off",
                                  "queue_paused"])
def test_anything_else_still_waits_for_the_owner(setup, case):
    kwargs = {}
    if case == "other_ticket":
        kwargs["arguments"] = {**ARGUMENTS, "ticket_key": "SUP-99"}
    elif case == "other_tool":
        kwargs["tool"] = "ticket_transition"
    elif case == "other_owner":
        kwargs["owner"] = "owner-two"
    elif case == "other_submission":
        kwargs["submission"] = "f" * 32
    elif case == "queue_off":
        setup.queue.configure("owner-one", enabled=False)
    elif case == "queue_paused":
        setup.queue.configure("owner-one", paused=True)

    approval, outcome = decide(setup, **kwargs)
    assert outcome is None
    assert setup.store.get(approval["id"]).status == "pending"
    assert setup.mcp.calls == []


def test_a_finished_entry_no_longer_authorizes_comments(setup):
    setup.queue.outcome(submission_id=setup.submission, status="denied")
    approval, outcome = decide(setup)
    assert outcome is None and setup.mcp.calls == []
