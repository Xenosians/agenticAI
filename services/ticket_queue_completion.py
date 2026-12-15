"""Trusted Jira writes for the owner's ticket auto-work queue.

The queue itself never calls a provider (``services/ticket_queue.py``): the API layer injects these callbacks. A
completion is a normal, fully prepared Jira transition, not a bare status write:

* the source issue, project and exact provider transition are read and frozen by
  ``prepare_jira_ticket_transition``;
* the same snapshot and transition are revalidated immediately before the POST by ``transition_ticket``;
* the resulting issue is read back and compared exactly, and only that verified result is reported as success.

The result comment (``comment_ticket_with_jira``; owner decision, 15 Dec 2026, 22:3x WIB: "Reads and ticket
comments run on their own" and "Janus comments what it did, with evidence") is likewise a prepared comment: the
issue snapshot is read by ``prepare_jira_ticket_comment``, revalidated by ``add_comment``, the POST is sent once
and the created comment is read back for its exact body. It is never retried.

Any refusal or ambiguity is returned as ``ok=False`` with a fixed code. The queue turns that into ``needs_owner``:
an automatic close must never happen on an unverified write, and a ticket already in the done status is a verified
no-op rather than a second transition.
"""
from __future__ import annotations

from typing import Any


def complete_ticket_with_jira(
    settings,
    owner: str | None,
    ticket_key: str,
    done_status: str,
) -> dict[str, Any]:
    """Move one finished ticket to ``done_status`` for ``owner``; the exact transition is verified by read-back."""
    if not owner:
        return {"ok": False, "error": "ticket_owner_unconfigured"}

    service = None
    try:
        from services.provider_links import as_owner
        from services.ticketing.factory import TicketProviderNotConfigured, build_ticket_service
        from services.ticketing.jira import JiraTicketService
        from services.ticketing.jira_transition_policy import prepare_jira_ticket_transition
        from services.ticketing.mutations import build_ticket_mutation_service

        with as_owner(owner):
            service = build_ticket_service(settings)

        if not isinstance(service, JiraTicketService):
            return {"ok": False, "error": "ticket_completion_unsupported"}

        prepared = prepare_jira_ticket_transition(service, ticket_key=ticket_key, status=done_status)
        if not prepared.get("ok"):
            print(
                "[TICKET_QUEUE] completion preparation refused "
                f"ticket={ticket_key} status={prepared.get('status')}"
            )
            return {
                "ok": False,
                "error": "ticket_transition_unavailable"
                if prepared.get("status") == "denied"
                else "ticket_completion_failed",
            }

        mutation = build_ticket_mutation_service(service)
        result = mutation.transition_ticket(**prepared["execution_arguments"])
        if not result.ok or not result.verification_ok:
            print(
                "[TICKET_QUEUE] completion not verified "
                f"ticket={ticket_key} result={result.status}"
            )
            if result.status == "outcome_unknown":
                return {"ok": False, "error": "ticket_completion_outcome_unknown"}
            if result.status == "denied":
                return {"ok": False, "error": "ticket_transition_unavailable"}
            return {"ok": False, "error": "ticket_completion_failed"}

        return {
            "ok": True,
            "previous_status": result.previous_value or "",
            "status": result.new_value or done_status,
            "changed": bool(result.changed),
        }

    except TicketProviderNotConfigured:
        return {"ok": False, "error": "tickets_not_configured"}
    except Exception as exc:  # noqa: BLE001 - a provider failure is a queue outcome, never a job crash
        # Never surface provider exception text: it can carry URLs or credentials.
        print(
            "[TICKET_QUEUE] completion failed "
            f"ticket={ticket_key} error={type(exc).__name__}"
        )
        return {"ok": False, "error": "ticket_completion_failed"}
    finally:
        close = getattr(service, "close", None)
        if callable(close):
            close()


def comment_ticket_with_jira(
    settings,
    owner: str | None,
    ticket_key: str,
    comment: str,
) -> dict[str, Any]:
    """Post one result comment on ``ticket_key`` for ``owner``; the created comment is read back exactly."""
    if not owner:
        return {"ok": False, "error": "ticket_owner_unconfigured"}

    service = None
    try:
        from services.provider_links import as_owner
        from services.ticketing.factory import TicketProviderNotConfigured, build_ticket_service
        from services.ticketing.jira import JiraTicketService
        from services.ticketing.jira_comment_policy import prepare_jira_ticket_comment
        from services.ticketing.mutations import build_ticket_mutation_service

        try:
            with as_owner(owner):
                service = build_ticket_service(settings)
        except TicketProviderNotConfigured:
            return {"ok": False, "error": "tickets_not_configured"}

        if not isinstance(service, JiraTicketService):
            return {"ok": False, "error": "ticket_comment_unsupported"}

        prepared = prepare_jira_ticket_comment(service, ticket_key=ticket_key, comment=comment)
        if not prepared.get("ok"):
            print(f"[TICKET_QUEUE] comment preparation refused ticket={ticket_key} status={prepared.get('status')}")
            return {"ok": False, "error": "ticket_comment_unavailable"
                    if prepared.get("status") == "denied" else "ticket_comment_failed"}

        result = build_ticket_mutation_service(service).add_comment(**prepared["execution_arguments"])
        if not result.ok or not result.verification_ok:
            print(f"[TICKET_QUEUE] comment not verified ticket={ticket_key} result={result.status}")
            if result.status == "outcome_unknown":
                return {"ok": False, "error": "ticket_comment_outcome_unknown"}
            if result.status == "denied":
                return {"ok": False, "error": "ticket_comment_unavailable"}
            return {"ok": False, "error": "ticket_comment_failed"}
        return {"ok": True, "comment_id": result.comment_id}

    except Exception as exc:  # noqa: BLE001 - a provider failure is a queue outcome, never a job crash
        # Never surface provider exception text: it can carry URLs or credentials.
        print(f"[TICKET_QUEUE] comment failed ticket={ticket_key} error={type(exc).__name__}")
        return {"ok": False, "error": "ticket_comment_failed"}
    finally:
        close = getattr(service, "close", None)
        if callable(close):
            close()
