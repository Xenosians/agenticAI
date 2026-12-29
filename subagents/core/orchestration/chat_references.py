"""What "it" may mean: the exact identities in this chat's own verified results.

A user who just read ticket SUP-23 says "close it". The value is not in that message, so the contract refused it, although the
chat's saved result names exactly one ticket. Here trusted code reads the identities from those saved results (Phoenix's durable
record of what a provider returned), never from an answer's wording or from an earlier user message.

A value is taken only when the model itself proposed it AND the newest result that holds such an identity holds exactly that
one. Several stay a question. Nothing else is relaxed: a change still waits for approval of its exact target.
"""
from __future__ import annotations

import re
from typing import Any

# Grounded argument -> (field that holds it, name); None matches the name anywhere in the structured result.
_FIELDS: dict[str, tuple[tuple[str | None, str], ...]] = {
    "ticket_key": ((None, "ticket_key"), ("ticket", "key"), ("tickets", "key")),
    "user_id": ((None, "user_id"), (None, "username")),
    "node": ((None, "node"),),
    "vmid": ((None, "vmid"),),
    "group": ((None, "group"),),
    "asset_id": ((None, "asset_id"),),
    "project_key": (("project", "key"), ("projects", "key")),
    "project_id_or_key": (("project", "key"), ("projects", "key")),
    "request_key": ((None, "request_key"),),
}
_MAX_DEPTH = 5
_MAX_VALUES = 50


def _collect(value: Any, parent: str | None, found: dict[str, list[str]], depth: int = 0) -> None:
    if depth > _MAX_DEPTH:
        return
    if isinstance(value, list):
        for item in value[:_MAX_VALUES]:
            _collect(item, parent, found, depth + 1)
        return
    if not isinstance(value, dict):
        return
    for name, item in value.items():
        if isinstance(item, (dict, list)):
            _collect(item, name, found, depth + 1)
            continue
        if isinstance(item, bool) or not isinstance(item, (str, int)) or not str(item).strip():
            continue
        for argument, places in _FIELDS.items():
            if any(name == field and holder in (None, parent) for holder, field in places):
                values = found.setdefault(argument, [])
                if str(item).strip() not in values and len(values) < _MAX_VALUES:
                    values.append(str(item).strip())


def _turn_values(evidence: dict[str, Any]) -> dict[str, list[str]] | None:
    """The identities of one saved turn; None when a step of it cannot be read (failed, waiting, or cut for size)."""
    approval = evidence.get("approval_execution")
    approved = approval.get("result") if isinstance(approval, dict) else None
    approved = approved if isinstance(approved, dict) and approved.get("ok") is True else None
    found: dict[str, list[str]] = {}
    for item in evidence.get("results") or []:
        status = item.get("status") if isinstance(item, dict) else None
        result = item.get("tool_result") if isinstance(item, dict) else None
        if status == "clarification_required" or (status == "approval_required" and approved is not None):
            continue
        if status != "success" or not isinstance(result, dict) or result.get("ok") is False:
            return None
        _collect(result, None, found)
    if approved is not None:
        _collect(approved, None, found)
    return None if evidence.get("results_truncated") is True else found


def verified_chat_values(context: list[dict[str, Any]] | None) -> dict[str, list[str]]:
    """For each grounded argument, the identities in the newest saved result of this chat that holds any.

    A turn that cannot be read ends the search: "it" may mean what that turn was about, so an older identity is
    never taken in its place.
    """
    values: dict[str, list[str]] = {}
    for turn in reversed(context or []):
        evidence = turn.get("result_evidence") if isinstance(turn, dict) else None
        if not isinstance(evidence, dict):
            continue
        found = _turn_values(evidence)
        if found is None:
            break
        for argument, items in found.items():
            values.setdefault(argument, items)
    return values


# A value shown to a model is a plain identifier, never a sentence a provider field might hold.
_PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,79}")


def reference_message(chat_values: dict[str, list[str]]) -> dict[str, str] | None:
    """The trusted line telling the planner what "it" may be: only what the chat's newest result holds exactly one of."""
    single = [f"{argument} {values[0]}" for argument, values in sorted(chat_values.items())
              if len(values) == 1 and _PLAIN.fullmatch(values[0])]
    if not single:
        return None
    return {"role": "system", "content": (
        "VERIFIED IN THIS CHAT (trusted, from its newest saved results): " + ", ".join(single) + ". When the final user "
        "message refers to one of these without writing it (\"it\", \"that one\", \"the ticket\", in any language), bind that "
        "exact value as if the user had written it. When the user names another, use the user's.")}


def _shape(value: str) -> str:
    return re.sub(r"[0-9]+", "9", re.sub(r"[A-Za-z]+", "a", value))


def _names_another(value: str, user_request: str) -> bool:
    """Whether the request itself writes an identifier of the same form ("SUP-24" when the plan says SUP-23)."""
    shape = _shape(value)
    if "9" not in shape:
        return False
    return any(_shape(word) == shape and (shape != "9" or len(word) >= 3)
               for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]|[A-Za-z0-9]", user_request))


def referenced_values(proposed: dict[str, list[str]], bound: dict[str, list[str]], *, grounded: set[str],
                      chat_values: dict[str, list[str]] | None, user_request: str) -> dict[str, str]:
    """The proposed values the request does not write but the chat's verified results name as the only one."""
    taken: dict[str, str] = {}
    for argument, values in proposed.items():
        if argument not in grounded or bound.get(argument) or len(values) != 1:
            continue
        known = (chat_values or {}).get(argument) or []
        if len(known) == 1 and known[0].casefold() == values[0].strip().casefold() \
                and not _names_another(known[0], user_request):
            taken[argument] = known[0]
    return taken
