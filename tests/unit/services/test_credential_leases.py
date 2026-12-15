from uuid import uuid4

import pytest

from config import Settings
from services.extensions.context import request_owner, request_submission_id
from services.extensions.credential_leases import CredentialLeases, LeaseExpired
from services.extensions.links import OwnerLinks
from services.extensions.store import ExtensionStore
from services.ticketing.factory import (
    RequestScopedTicketService,
    TicketProviderNotConfigured,
    build_ticket_service,
)
from services.ticketing.types import TicketLookupResult


JIRA = {"base_url": "https://alice.atlassian.net", "email": "alice@example.test",
        "api_token": "synthetic-jira-api-token"}


def test_a_one_request_jira_credential_is_encrypted_scoped_and_removed(tmp_path):
    store = ExtensionStore(tmp_path)
    leases = CredentialLeases(store)
    submission_id = str(uuid4())

    assert leases.save("alice", submission_id, "jira", JIRA) == {
        "provider": "jira", "saved": False, "expires_in_seconds": 3600,
    }
    assert leases.get_for_submission("alice", submission_id, "jira") == JIRA
    assert leases.get_for_submission("bob", submission_id, "jira") is None
    assert leases.get_for_submission("alice", submission_id, "proxmox") is None
    assert b"synthetic-jira-api-token" not in store.path.read_bytes()
    assert leases.remove_for_submission("alice", submission_id)
    # Removed is not "never had one": the request fails closed (test_credential_lease_expiry.py).
    with pytest.raises(LeaseExpired):
        leases.get_for_submission("alice", submission_id, "jira")


def test_request_jira_credentials_override_saved_owner_link_but_not_other_accounts(tmp_path, monkeypatch):
    store = ExtensionStore(tmp_path)
    monkeypatch.setattr("services.extensions.service.extension_store", lambda: store)
    OwnerLinks(store).save("alice", "jira", JIRA)
    one_time = {**JIRA, "base_url": "https://once.atlassian.net", "api_token": "synthetic-one-time-token"}
    submission_id = str(uuid4())
    CredentialLeases(store).save("alice", submission_id, "jira", one_time)
    settings = Settings(_env_file=None, ticketing_backend="jira")

    owner_token = request_owner.set("alice")
    submission_token = request_submission_id.set(submission_id)
    try:
        service = build_ticket_service(settings)
        try:
            assert service.base_url == "https://once.atlassian.net"
            assert service.api_token == "synthetic-one-time-token"
        finally:
            service.close()
    finally:
        request_submission_id.reset(submission_token)
        request_owner.reset(owner_token)

    owner_token = request_owner.set("bob")
    submission_token = request_submission_id.set(submission_id)
    try:
        try:
            build_ticket_service(settings)
        except TicketProviderNotConfigured:
            pass
        else:
            raise AssertionError("another owner's one-request credential must not be used")
    finally:
        request_submission_id.reset(submission_token)
        request_owner.reset(owner_token)


def test_mcp_service_resolves_credentials_per_tool_call_and_returns_a_typed_missing_setup():
    service = RequestScopedTicketService(Settings(_env_file=None, ticketing_backend="jira"))
    result = service.get_ticket("SUP-1")
    assert isinstance(result, TicketLookupResult)
    assert result.provider == "jira"
    assert result.error_code == "not_configured"
