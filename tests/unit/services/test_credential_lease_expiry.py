"""A one-request credential that has expired fails closed (security review, 15 Dec 2026, finding 2).

When the owner supplied a provider credential for one request only, every step of that request (including an
approval decided later) must run on exactly that credential. Once its lease has expired, or was removed, the request
must not silently fall through to the account's saved link or this machine's default: that would run an approved
action against a different connection than the one the owner chose. The step is refused instead, naming the cause.
"""
import time
from uuid import uuid4

import pytest

from config import Settings
from services.extensions.context import request_owner, request_submission_id
from services.extensions.credential_leases import CredentialLeases, LeaseExpired
from services.extensions.links import OwnerLinks
from services.extensions.store import ExtensionStore
from services.provider_links import owner_proxmox_service
from services.ticketing.factory import TicketProviderNotConfigured, build_ticket_service

JIRA = {"base_url": "https://alice.atlassian.net", "email": "alice@example.test",
        "api_token": "synthetic-jira-api-token"}
ONCE = {**JIRA, "base_url": "https://once.atlassian.net", "api_token": "synthetic-one-time-token"}
PROXMOX = {"url": "https://pve.example.test:8006", "token_id": "janus@pve!dashboard",
           "token_secret": "synthetic-proxmox-secret", "verify_tls": True}
MACHINE = Settings(_env_file=None, ticketing_backend="jira", jira_base_url="https://machine.atlassian.net",
                   jira_email="machine@example.test", jira_api_token="synthetic-machine-jira",
                   proxmox_base_url="https://machine.example.test", proxmox_api_token_id="machine@pve!default",
                   proxmox_api_token_secret="synthetic-machine-secret")


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = ExtensionStore(tmp_path)
    monkeypatch.setattr("services.extensions.service.extension_store", lambda: store)
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "alice")
    return store


def in_request(owner, submission_id, call):
    owner_token = request_owner.set(owner)
    submission_token = request_submission_id.set(submission_id)
    try:
        return call()
    finally:
        request_submission_id.reset(submission_token)
        request_owner.reset(owner_token)


def expire(store, owner, submission_id):
    with store.connect() as db:
        db.execute("UPDATE credential_lease SET expires_at=? WHERE owner=? AND submission_id=?",
                   (time.time() - 1, owner, submission_id))


def test_an_expired_lease_is_reported_as_expired_not_as_absent(store):
    leases = CredentialLeases(store)
    submission_id = str(uuid4())
    leases.save("alice", submission_id, "jira", ONCE)
    expire(store, "alice", submission_id)
    with pytest.raises(LeaseExpired):
        leases.get_for_submission("alice", submission_id, "jira")
    with pytest.raises(LeaseExpired):  # the marker outlives the secret
        leases.get_for_submission("alice", submission_id, "jira")
    raw = store.path.read_bytes()
    assert b"synthetic-one-time-token" not in raw
    assert leases.get_for_submission("alice", str(uuid4()), "jira") is None  # a request that never had one


def test_an_expired_jira_lease_never_falls_back_to_the_saved_link_or_the_machine(store):
    OwnerLinks(store).save("alice", "jira", JIRA)
    submission_id = str(uuid4())
    CredentialLeases(store).save("alice", submission_id, "jira", ONCE)
    expire(store, "alice", submission_id)
    with pytest.raises(TicketProviderNotConfigured) as refused:
        in_request("alice", submission_id, lambda: build_ticket_service(MACHINE))
    assert "expired" in str(refused.value)


def test_an_expired_proxmox_lease_gives_no_service(store):
    OwnerLinks(store).save("alice", "proxmox", PROXMOX)
    submission_id = str(uuid4())
    CredentialLeases(store).save("alice", submission_id, "proxmox", PROXMOX)
    expire(store, "alice", submission_id)
    assert in_request("alice", submission_id, lambda: owner_proxmox_service(MACHINE)) is None


def test_a_lease_removed_after_the_job_ended_also_fails_closed(store):
    """The job's end removes the secret; a later approval of the same request must not run on another connection."""
    OwnerLinks(store).save("alice", "jira", JIRA)
    leases = CredentialLeases(store)
    submission_id = str(uuid4())
    leases.save("alice", submission_id, "jira", ONCE)
    assert leases.remove_for_submission("alice", submission_id)
    with pytest.raises(TicketProviderNotConfigured):
        in_request("alice", submission_id, lambda: build_ticket_service(MACHINE))


def test_a_request_without_a_one_time_credential_still_uses_the_saved_link(store):
    OwnerLinks(store).save("alice", "jira", JIRA)
    service = in_request("alice", str(uuid4()), lambda: build_ticket_service(MACHINE))
    try:
        assert service.base_url == "https://alice.atlassian.net"
    finally:
        service.close()


def test_a_lease_for_another_provider_does_not_block_this_one(store):
    """A one-time Jira credential says nothing about Proxmox: Proxmox keeps its own resolution."""
    OwnerLinks(store).save("alice", "proxmox", PROXMOX)
    submission_id = str(uuid4())
    CredentialLeases(store).save("alice", submission_id, "jira", ONCE)
    expire(store, "alice", submission_id)
    service = in_request("alice", submission_id, lambda: owner_proxmox_service(MACHINE))
    try:
        assert service.origin == "https://pve.example.test:8006"
    finally:
        service.close()


def test_spent_markers_are_pruned_after_a_day(store):
    leases = CredentialLeases(store)
    submission_id = str(uuid4())
    leases.save("alice", submission_id, "jira", ONCE)
    assert leases.remove_for_submission("alice", submission_id)
    with store.connect() as db:
        db.execute("UPDATE credential_lease_spent SET spent_at=?", (time.time() - 2 * 24 * 3600,))
    leases.save("alice", str(uuid4()), "jira", ONCE)  # any save prunes old markers
    assert leases.get_for_submission("alice", submission_id, "jira") is None
