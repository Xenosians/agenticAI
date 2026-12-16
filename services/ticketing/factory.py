from __future__ import annotations

from config import Settings

from .base import TicketService
from .jira import JiraTicketService
from .mock import MockTicketService


class TicketProviderNotConfigured(RuntimeError):
    """The selected real ticket provider has no usable credentials."""


class RequestScopedTicketService:
    """Resolve Jira credentials at each tool call, under its trusted request identity."""

    request_scoped = True

    def __init__(self, settings: Settings):
        self.settings = settings

    def resolve(self) -> TicketService:
        return build_ticket_service(self.settings)

    def __getattr__(self, name: str):
        if name == "close":
            return lambda: None

        def call(*args, **kwargs):
            from .types import (
                TicketAssignedResult, TicketCommentsResult, TicketHistoryResult,
                TicketLinksResult, TicketLookupResult, TicketSearchResult,
            )

            try:
                service = self.resolve()
            except TicketProviderNotConfigured:
                common = {
                    "ok": False, "status": "error", "provider": "jira",
                    "error_code": "not_configured",
                    "error": "Connect Jira in Store > IT assets or provide credentials for this request.",
                }
                result_types = {
                    "get_ticket": TicketLookupResult,
                    "search_tickets": TicketSearchResult,
                    "get_ticket_history": TicketHistoryResult,
                    "get_ticket_comments": TicketCommentsResult,
                    "get_ticket_links": TicketLinksResult,
                    "get_assigned_tickets": TicketAssignedResult,
                }
                result_type = result_types.get(name)
                if result_type is None:
                    raise
                if name == "get_ticket_history":
                    common["ticket_key"] = args[0] if args else kwargs.get("ticket_key")
                elif name in {"get_ticket_comments", "get_ticket_links"}:
                    common["ticket_key"] = args[0] if args else kwargs.get("ticket_key")
                return result_type(**common)
            try:
                return getattr(service, name)(*args, **kwargs)
            finally:
                close = getattr(service, "close", None)
                if callable(close):
                    close()

        return call


def build_request_scoped_ticket_service(settings: Settings):
    """Build the MCP server's request-aware ticket adapter without loading credentials at boot."""
    if settings.ticketing_backend == "jira":
        return RequestScopedTicketService(settings)
    return build_ticket_service(settings)


def _owner_jira_link() -> dict | None:
    from services.extensions.context import current_owner, current_submission_id

    owner = current_owner()
    if owner is None:
        return None
    submission_id = current_submission_id()
    if submission_id:
        from services.extensions.credential_leases import CredentialLeases
        from services.extensions.service import extension_store

        lease = CredentialLeases(extension_store()).get_for_submission(owner, submission_id, "jira")
        if lease is not None:
            return lease
    from services.extensions.links import owner_links

    return owner_links().get(owner, "jira")


def build_ticket_service(settings: Settings) -> TicketService:
    """Build the configured ticket service, preferring this request owner's Jira link."""
    backend = settings.ticketing_backend
    if backend == "unconfigured":
        raise RuntimeError(
            "TICKETING_BACKEND is not configured. Select jira for real tickets, "
            "or explicitly select mock for a simulated demo/test."
        )
    if backend == "mock":
        return MockTicketService()
    if backend == "jira":
        from services.extensions.credential_leases import LeaseExpired

        try:
            link = _owner_jira_link()
        except LeaseExpired:
            # The owner chose a one-time credential for this request; it must never run on another connection.
            raise TicketProviderNotConfigured(
                "The one-time Jira credential for this request has expired; provide it again to continue."
            ) from None
        if link is not None:
            from services.extensions.link_addresses import link_transport

            # An account's own Jira: every connection is checked when it opens (never this machine or metadata).
            return JiraTicketService(
                base_url=link["base_url"], email=link["email"], api_token=link["api_token"],
                timeout_seconds=settings.jira_http_timeout_seconds, transport=link_transport(verify=True),
            )
        from services.machine_profile import machine_profile_allowed

        # This machine's own Jira serves only the accounts that may use the machine setup (owner, 15 Dec 2026).
        if not machine_profile_allowed() or not all(
                (settings.jira_base_url, settings.jira_email, settings.jira_api_token)):
            raise TicketProviderNotConfigured(
                "JIRA_BASE_URL, JIRA_EMAIL and JIRA_API_TOKEN are not configured for this account."
            )
        return JiraTicketService(
            base_url=settings.require_jira_base_url(), email=settings.require_jira_email(),
            api_token=settings.require_jira_api_token(), timeout_seconds=settings.jira_http_timeout_seconds,
        )
    raise RuntimeError(f"Unsupported ticketing backend: {backend}")
