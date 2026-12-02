"""Settle approvals whose outcome was unknown, from the provider's own read-back; never by resending.

An approval stays ``executing`` when the provider may have applied a change Janus could not confirm (see
``agent/approvals.py``: AMBIGUOUS REMOTE MUTATION OUTCOME). Live 1 Dec 2026, approval 63375cf6: Tailscale
accepted a key revoke, the read right after it did not confirm it, and a read the next day answered 404.

``reconcile_executing`` reads each such approval's target through the provider of the account it ran for (one
GET, nothing else) and finishes the record only when that read proves the outcome. A state that does not prove
it (still valid, the provider unreachable, a tool with no reconciler) leaves the record alone for the owner.
The tool is never called again.

``providers`` maps a provider name to a callable ``owner -> service | None`` (the account's own link, else the
machine default, as the tool itself resolves it); a service with a ``close()`` is closed after its read.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

import httpx

Proof = tuple[str, str] | None     # (terminal status, evidence) or None when the read proves nothing


def _service(providers: dict[str, Any], name: str, owner: str | None):
    provider = providers.get(name)
    if provider is None:
        return None
    return provider(owner) if callable(provider) and not hasattr(provider, "_get") else provider


def _tailnet_key_revoke(entry, providers: dict[str, Any]) -> Proof:
    from services.tailnet import KEY_ID, TailscaleRefused
    from services.tailnet_changes import _key_revoked

    key_id = entry.arguments.get("key_id")
    if not isinstance(key_id, str) or not KEY_ID.fullmatch(key_id):
        return None
    service = _service(providers, "tailnet", entry.owner)
    if service is None:
        return None
    try:
        key = service._get(f"/tailnet/-/keys/{key_id}")
    except TailscaleRefused as refusal:
        return ("approved", "key not found (HTTP 404)") if "HTTP 404" in str(refusal) else None
    except (httpx.TransportError, RuntimeError):
        return None
    finally:
        close = getattr(service, "close", None)
        if callable(close):
            close()
    if isinstance(key, dict) and _key_revoked(key):
        return "approved", "key reads back revoked"
    return None


RECONCILERS: dict[str, Callable[[Any, dict[str, Any]], Proof]] = {
    "network_tailnet_key_revoke": _tailnet_key_revoke,
}


def reconcile_executing(store, *, providers: dict[str, Any]) -> list[dict[str, str]]:
    """Finish every ``executing`` approval whose provider read proves its outcome; returns what was settled."""
    settled = []
    for entry in store.list_executing():
        reconciler = RECONCILERS.get(entry.tool)
        if reconciler is None:
            continue
        proof = reconciler(entry, providers)
        if proof is None:
            continue
        status, evidence = proof
        previous = dict(entry.result or {})
        result = {**previous, "ok": True, "status": "executed", "verification_ok": True, "error": None,
                  "reconciled": {"at": datetime.now(timezone.utc).isoformat(), "evidence": evidence,
                                 "previous_status": previous.get("status")}}
        try:
            store.mark_approved(entry.approval_id, result)
        except ValueError:
            continue                  # finished by someone else meanwhile: theirs stands
        settled.append({"approval_id": entry.approval_id, "tool": entry.tool, "status": status,
                        "evidence": evidence})
    return settled
