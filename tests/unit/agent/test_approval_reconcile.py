"""Settling an approval whose outcome was unknown, from the provider's own read-back, never by resending.

Live 1 Dec 2026: approval 63375cf6 (tailnet key revoke) stayed `executing` / outcome_unknown because the read
right after Tailscale's DELETE did not confirm it; a read on 2 Dec answered 404 (the key is gone). A reconcile
reads the provider's current state for each executing approval and finishes the record only when that state
proves the outcome. It never calls the tool again.
"""
import pytest

from agent.approval_reconcile import RECONCILERS, reconcile_executing
from agent.approval_store import ApprovalStore


class Tailnet:
    def __init__(self, keys):
        self.keys, self.reads, self.closed = keys, [], False

    def close(self):
        self.closed = True

    def _get(self, path):
        self.reads.append(path)
        key_id = path.rsplit("/", 1)[-1]
        if key_id not in self.keys:
            from services.tailnet import TailscaleRefused
            raise TailscaleRefused("HTTP 404")
        return self.keys[key_id]


def executing(store, approval_id, key_id):
    store.create(approval_id=approval_id, tool="network_tailnet_key_revoke",
                 arguments={"key_id": key_id, "key_type": "auth", "key_description": "d", "key_tags": []},
                 risk="high", owner="owner@example.com")
    assert store.claim_for_execution(approval_id) is True
    store.record_execution_result(approval_id, {"ok": False, "status": "outcome_unknown", "changed": True})


@pytest.fixture
def store(tmp_path):
    store = ApprovalStore(tmp_path / "approvals.sqlite3")
    store.initialize()
    return store


def test_a_revoke_whose_key_is_gone_is_settled_as_executed_without_resending(store):
    executing(store, "a1", "kGone")
    tailnet = Tailnet({})
    settled = reconcile_executing(store, providers={"tailnet": tailnet})
    assert [(item["approval_id"], item["status"]) for item in settled] == [("a1", "approved")]
    entry = store.get("a1")
    assert entry.status == "approved"
    assert entry.result["status"] == "executed" and entry.result["verification_ok"] is True
    assert entry.result["reconciled"]["evidence"] == "key not found (HTTP 404)"
    assert tailnet.reads == ["/tailnet/-/keys/kGone"]           # one read, no DELETE
    assert tailnet.closed


def test_a_key_that_reads_back_revoked_is_settled_too(store):
    executing(store, "a2", "kRevoked")
    settled = reconcile_executing(store, providers={"tailnet": Tailnet({"kRevoked": {"revoked": "2026-12-01"}})})
    assert store.get("a2").status == "approved" and settled[0]["evidence"] == "key reads back revoked"


def test_a_key_still_valid_stays_executing_for_the_owner(store):
    """Still valid: the DELETE did not take. That is not proof of failure either (a delay), and the owner
    decides; the record stays executing and nothing is resent."""
    executing(store, "a3", "kLive")
    settled = reconcile_executing(store, providers={"tailnet": Tailnet({"kLive": {"invalid": False}})})
    assert settled == [] and store.get("a3").status == "executing"


def test_an_unreadable_provider_or_an_unknown_tool_leaves_the_record_alone(store):
    executing(store, "a4", "kX")

    class Down:
        def _get(self, path):
            import httpx
            raise httpx.ConnectError("down")

    assert reconcile_executing(store, providers={"tailnet": Down()}) == []
    assert reconcile_executing(store, providers={}) == []
    assert store.get("a4").status == "executing"
    assert set(RECONCILERS) == {"network_tailnet_key_revoke"}


def test_each_approval_is_read_back_through_its_own_owners_tailnet(store):
    """A key revoke ran on the approving account's Tailscale link (owner decision 17 Nov: each call serves its
    account). The read-back must use that same account's service, not the machine default."""
    executing(store, "a5", "kOwned")
    seen = []

    def for_owner(owner):
        seen.append(owner)
        return Tailnet({})

    settled = reconcile_executing(store, providers={"tailnet": for_owner})
    assert seen == ["owner@example.com"] and settled[0]["approval_id"] == "a5"


def test_a_key_id_that_is_not_a_tailscale_key_id_is_never_read(store):
    executing(store, "a6", "../../acl")
    tailnet = Tailnet({})
    assert reconcile_executing(store, providers={"tailnet": tailnet}) == []
    assert tailnet.reads == [] and store.get("a6").status == "executing"
