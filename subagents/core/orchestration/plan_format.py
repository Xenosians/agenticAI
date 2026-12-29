"""Narrow, observable repair of a routing plan's format, never of its content.

The local Hub sometimes writes a complete plan in a slightly wrong format: the
closing brackets at the very end in the wrong order, an intent without the
fields whose only valid value the contract fixes, or one argument value written
without its list. Each repair here has exactly one possible result and cannot
change an agent, capability, argument value, effect or clarification. Anything else stays malformed and takes the one trusted repair
generation. The caller records every repair in the routing trace.

One content narrowing also has exactly one result (`companion_reads`): an intent whose own effect is "mutation" and
whose capabilities are exactly one approval-gated change plus reads keeps only the change. The effect says a change
was asked for, the runtime runs one call, and the owner still approves the exact proposal; two changes, a read-effect
intent or a change without approval are never narrowed.

A second one (`argument_fit`): a read intent naming several reads keeps the one read whose trusted parameters take
every argument the intent bound, when exactly one does. The bound names and values are unchanged and are still
checked against the message; with nothing bound, or two reads that fit, nothing is narrowed.

A third (`per_call_effect`): a read intent naming only a capability whose own policy decides read or change per call
(trusted `read_decided_per_call`, cli_run) takes "mutation", its only valid effect; the policy still decides.

Recorded by the QA user (6 Dec 2026): the list of delegations closed before its last object ("}]}]"), and a
one-value argument list written inside a string without escaping its quotes ('"group":"["vpn"]"'). Both have one
possible result: the closers are put in the only valid order when there are enough of them, and the unescaped list
becomes that one value, kept only when it lands in an intent's arguments.

A connected model may explain itself before or after a complete plan (29 Dec 2026, two of 45 everyday requests). The one JSON
object is the plan (`surrounding_text`); with a second brace anywhere outside it, nothing is guessed.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

_CLOSER = {"{": "}", "[": "]"}


def _closing_order(text: str) -> str | None:
    """The text with its trailing closers in the only valid order, or None.

    Applies only when everything from the first unmatched closer on is closers
    and there are at least as many of them as the open containers need: every
    key and value was already written inside the container that was open when
    it was written, so only one order (and kind) of the final closers is valid.
    A closer's kind carries no content (live 6 Dec 2026: "}]}]" where "}}]}" was
    needed, the list closed before its last object). Fewer closers could mean a
    cut-off plan; that is never completed here.
    """
    stack: list[str] = []
    in_string = escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in _CLOSER:
            stack.append(char)
        elif char in "}]":
            if stack and _CLOSER[stack[-1]] == char:
                stack.pop()
                continue
            tail = "".join(text[index:].split())
            needed = "".join(_CLOSER[opener] for opener in reversed(stack))
            if set(tail) - set("}]") or len(tail) < len(needed):
                return None
            return text[:index] + needed
    return None


def _plan_inside_text(text: str) -> Any:
    """The one complete plan object of a response that has words around it, or None."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        plan, end = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        return None
    around = text[:start] + text[end:]
    return plan if isinstance(plan, dict) and "delegations" in plan and not set(around) & set("{}") else None


def _intent_constants(plan: Any) -> list[str]:
    """Add only the omitted intent fields that have one valid value.

    max_tool_calls is always 1 in the current one-call runtime. An intent that
    names exactly one capability with a read or mutation effect is, by the
    protocol, not a clarification (a clarification names none and uses effect
    "unknown"); missing required values still force clarification later.
    Present values are never replaced.
    """
    filled: list[str] = []
    delegations = plan.get("delegations") if isinstance(plan, dict) else None
    for delegation in delegations if isinstance(delegations, list) else ():
        intent = delegation.get("intent") if isinstance(delegation, dict) else None
        if not isinstance(intent, dict):
            continue
        if "max_tool_calls" not in intent:
            intent["max_tool_calls"] = 1
            filled.append("max_tool_calls")
        tools, effect = intent.get("allowed_tools"), intent.get("effect")
        if ("clarification_required" not in intent and isinstance(tools, list) and len(tools) == 1
                and isinstance(effect, str) and effect.strip().lower() in {"read", "mutation"}):
            intent["clarification_required"] = False
            filled.append("clarification_required")
    return filled


# One plain value written as a list inside a string: '["hv-west"]' or '[hv-west]' (no comma, quote mix or nesting).
_ONE_VALUE_IN_BRACKETS = re.compile(r'\[\s*(?:"([^"\[\],]+)"|([^"\[\],\s][^"\[\],]*?))\s*\]')
# The same list written inside a string WITHOUT escaping its quotes: "group":"["vpn"]" (live 6 Dec 2026).
_UNESCAPED_ONE_VALUE = re.compile(r'("[A-Za-z_][A-Za-z0-9_]*"\s*:\s*)"\["([^"\\\[\],]+)"\]"(?=\s*[,}])')


def _unescaped_lists(text: str) -> tuple[str, list[tuple[str, str]]] | None:
    """The text with each '"name":"["value"]"' written as '"name":["value"]', and the (name, value) pairs; or None.

    The caller keeps the result only when it parses and every pair is an argument of an intent's allowed or
    forbidden arguments, so the pattern never changes anything else.
    """
    pairs: list[tuple[str, str]] = []

    def unquote(match: re.Match) -> str:
        pairs.append((match.group(1).split('"')[1], match.group(2)))
        return f'{match.group(1)}["{match.group(2)}"]'

    repaired = _UNESCAPED_ONE_VALUE.sub(unquote, text)
    return (repaired, pairs) if pairs else None


def _only_argument_lists(plan: Any, pairs: list[tuple[str, str]]) -> bool:
    """True when every repaired (name, value) is a one-element argument list of some intent."""
    found: list[tuple[str, str]] = []
    delegations = plan.get("delegations") if isinstance(plan, dict) else None
    for delegation in delegations if isinstance(delegations, list) else ():
        intent = delegation.get("intent") if isinstance(delegation, dict) else None
        for field in ("allowed_arguments", "forbidden_arguments"):
            arguments = intent.get(field) if isinstance(intent, dict) else None
            for name, value in (arguments.items() if isinstance(arguments, dict) else ()):
                if isinstance(value, list) and len(value) == 1 and (name, value[0]) in pairs:
                    found.append((name, value[0]))
    return sorted(found) == sorted(pairs)


def _argument_lists(plan: Any) -> list[str]:
    """Wrap a lone non-empty string argument value in its one-element list.

    The contract maps each argument name to a list of exact strings; a single
    string has exactly one list form. The value itself is unchanged and is
    still checked against the user's message. A whole number (not a boolean)
    has exactly one canonical decimal form, the form binding turns back into an
    integer for an integer parameter, so it is wrapped the same way (live 16 Dec
    2026: 9 of 83 routing repairs were "cores must be a list", a ~55 s repair
    each). Any other non-list value is left for the contract to reject.

    A string that is itself ONE plain value in list brackets ('["hv-west"]',
    '[812]') is that one value: the QA user recorded the local Hub writing every
    argument so (5 Dec 2026), and the wrapped '["hv-west"]' could never ground.
    Several values, nesting or broken brackets stay one string, refused later.
    """
    wrapped: list[str] = []
    delegations = plan.get("delegations") if isinstance(plan, dict) else None
    for delegation in delegations if isinstance(delegations, list) else ():
        intent = delegation.get("intent") if isinstance(delegation, dict) else None
        if not isinstance(intent, dict):
            continue
        for field in ("allowed_arguments", "forbidden_arguments"):
            arguments = intent.get(field)
            if not isinstance(arguments, dict):
                continue
            for name, value in arguments.items():
                if isinstance(value, int) and not isinstance(value, bool):
                    arguments[name] = [str(value)]
                    wrapped.append("argument_list")
                elif isinstance(value, str) and value.strip():
                    single = _ONE_VALUE_IN_BRACKETS.fullmatch(value.strip())
                    inner = (single.group(1) or single.group(2)).strip() if single else ""
                    arguments[name] = [inner] if inner else [value]
                    wrapped.append("argument_list")
    return wrapped


def _companion_reads(plan: Any, tool_lookup: Callable[[str], dict | None] | None) -> list[str]:
    """Drop reads listed beside the one approval-gated change of a mutation intent (live 5 Dec 2026).

    The local Hub wrote "create a ticket in project SUP" as ticket_create plus the project get/list reads; the
    one-call contract refused it and the most basic request failed. Only trusted capability metadata decides: the
    risk ("read" or not) and requires_approval. Nothing is dropped unless exactly one listed capability is a change,
    it requires approval, every other listed capability is a read, and the intent's own effect is "mutation".
    """
    if tool_lookup is None:
        return []
    narrowed: list[str] = []
    delegations = plan.get("delegations") if isinstance(plan, dict) else None
    for delegation in delegations if isinstance(delegations, list) else ():
        intent = delegation.get("intent") if isinstance(delegation, dict) else None
        if not isinstance(intent, dict):
            continue
        tools, effect = intent.get("allowed_tools"), intent.get("effect")
        if (not isinstance(tools, list) or len(tools) < 2 or not isinstance(effect, str)
                or effect.strip().lower() != "mutation" or intent.get("clarification_required") is True):
            continue
        if any(not isinstance(name, str) for name in tools) or len(set(tools)) != len(tools):
            continue
        records = [tool_lookup(name) for name in tools]
        if any(not isinstance(record, dict) or not isinstance(record.get("risk"), str) for record in records):
            continue
        changes = [name for name, record in zip(tools, records) if record["risk"].strip().lower() != "read"]
        if len(changes) != 1 or tool_lookup(changes[0]).get("requires_approval") is not True:
            continue
        intent["allowed_tools"] = changes
        narrowed.append("companion_reads")
    return narrowed


def _argument_fit(plan: Any, tool_lookup: Callable[[str], dict | None] | None) -> list[str]:
    """Keep the one listed read that takes every bound argument (cross-feature eval, 5 Dec 2026).

    A two-specialist plan was right except that one read step listed two reads, of which only one accepts the
    value it bound; the one-call contract refused the whole plan and the repair merged both parts into the wrong
    specialist. Only trusted metadata decides: every listed capability is a read, and its declared parameters.
    """
    if tool_lookup is None:
        return []
    narrowed: list[str] = []
    delegations = plan.get("delegations") if isinstance(plan, dict) else None
    for delegation in delegations if isinstance(delegations, list) else ():
        intent = delegation.get("intent") if isinstance(delegation, dict) else None
        if not isinstance(intent, dict):
            continue
        tools, effect, bound = intent.get("allowed_tools"), intent.get("effect"), intent.get("allowed_arguments")
        if (not isinstance(tools, list) or len(tools) < 2 or not isinstance(effect, str)
                or effect.strip().lower() != "read" or intent.get("clarification_required") is True
                or not isinstance(bound, dict) or not bound):
            continue
        if any(not isinstance(name, str) for name in tools) or len(set(tools)) != len(tools):
            continue
        records = [tool_lookup(name) for name in tools]
        if any(not isinstance(record, dict) or not isinstance(record.get("risk"), str)
               or record["risk"].strip().lower() != "read" or not isinstance(record.get("parameters"), dict)
               for record in records):
            continue
        fitting = [name for name, record in zip(tools, records) if set(bound) <= set(record["parameters"])]
        if len(fitting) != 1:
            continue
        intent["allowed_tools"] = fitting
        narrowed.append("argument_fit")
    return narrowed


def _per_call_effect(plan: Any, tool_lookup: Callable[[str], dict | None] | None) -> list[str]:
    """A read intent whose one capability decides read or change per call takes "mutation" (live 6 Dec 2026).

    "Use jq to get the name field" reached cli_run alone, but the hub wrote effect "read": the job reads like a read.
    cli_run's trusted effect is "mutation" and its own policy decides per call whether a run needs approval (a trusted
    read runs without one). "mutation" is then the only valid intent effect, and the stricter one: nothing runs early
    and the policy still decides. Only a capability declaring ``read_decided_per_call`` in trusted metadata, alone in
    its intent, is changed; any other effect mismatch stays for the contract to refuse.
    """
    if tool_lookup is None:
        return []
    changed: list[str] = []
    delegations = plan.get("delegations") if isinstance(plan, dict) else None
    for delegation in delegations if isinstance(delegations, list) else ():
        intent = delegation.get("intent") if isinstance(delegation, dict) else None
        if not isinstance(intent, dict) or intent.get("clarification_required") is True:
            continue
        tools, effect = intent.get("allowed_tools"), intent.get("effect")
        if (not isinstance(tools, list) or len(tools) != 1 or not isinstance(tools[0], str)
                or not isinstance(effect, str) or effect.strip().lower() != "read"):
            continue
        record = tool_lookup(tools[0])
        if (not isinstance(record, dict) or record.get("read_decided_per_call") is not True
                or not isinstance(record.get("risk"), str) or record["risk"].strip().lower() == "read"):
            continue
        intent["effect"] = "mutation"
        changed.append("per_call_effect")
    return changed


def parse_routing_plan(response: str, tool_lookup: Callable[[str], dict | None] | None = None,
                       ) -> tuple[Any, tuple[str, ...]]:
    """Parse a Hub routing response; return the plan and the format repairs made.

    Raises the original JSONDecodeError for anything the narrow repairs do not
    cover, so the trusted one-repair path and its feedback stay unchanged.
    `tool_lookup` (trusted capability metadata) enables the `companion_reads` and `argument_fit` narrowings.
    """
    repairs: list[str] = []
    try:
        plan = json.loads(response)
    except json.JSONDecodeError as original:
        text, pairs = response, []
        unescaped = _unescaped_lists(response)
        if unescaped is not None:
            text, pairs = unescaped
        plan = None
        try:
            plan = json.loads(text)
        except json.JSONDecodeError:
            reordered = _closing_order(text)
            if reordered is not None:
                try:
                    plan = json.loads(reordered)
                    repairs.append("closing_order")
                except json.JSONDecodeError:
                    plan = None
            if plan is None and not pairs:
                plan = _plan_inside_text(response)
                if plan is not None:
                    repairs.append("surrounding_text")
        if plan is None or (pairs and not _only_argument_lists(plan, pairs)):
            raise original from None
        if pairs:
            repairs.insert(0, "unescaped_list")
    repairs.extend(_intent_constants(plan))
    repairs.extend(_argument_lists(plan))
    repairs.extend(_companion_reads(plan, tool_lookup))
    repairs.extend(_argument_fit(plan, tool_lookup))
    repairs.extend(_per_call_effect(plan, tool_lookup))
    return plan, tuple(dict.fromkeys(repairs))
