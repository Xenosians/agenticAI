"""Trusted defaults for empty or omitted optional values (owner decision, 4 Dec 2026, ~12:52 WIB, verbatim choice:
"Optional value: a default from the tool's own schema, filled in by code (always valid JSON). Required value: Janus
asks and offers 'fill it in for me'. ... What to act on (which user, VM or node) is never made up: it comes from you
or a live lookup").

A small worker model often writes an optional value it was not given as ``null``, ``""``, ``[]`` or ``{}``, or
leaves it out. Code, never a model, decides what that means:

- an **optional** argument whose value is empty is treated as not given: the schema's declared ``default`` is filled
  in when the catalog declares one (the executable signature has the same default; the capability contract proves
  that at load), otherwise the argument is left out so the executable signature's own default applies;
- a **required** argument is never filled or removed here: it stays missing, so the existing clarification asks the
  owner for it;
- a **grounded** argument (a target: user, VM, node, project) is never defaulted or invented. An empty grounded
  optional is removed (it names nothing), never replaced;
- a value the user or model did give is never changed.

The result is always a JSON object of the tool's own parameters, so it stays valid against the tool's schema.
"""
from __future__ import annotations

from typing import Any, Mapping

EMPTY_STRINGS = frozenset({"", "null", "none", "n/a", "undefined"})


def is_empty_value(value: Any) -> bool:
    """``None``, a blank string (or a literal "null"/"none"), an empty list or an empty object."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in EMPTY_STRINGS
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return False


def apply_schema_defaults(tool: Mapping[str, Any], arguments: Mapping[str, Any], *,
                          required: frozenset[str] | set[str] = frozenset(),
                          grounded: frozenset[str] | set[str] = frozenset()) -> tuple[dict[str, Any], list[dict]]:
    """The arguments with empty optional values replaced by their schema default or left out.

    Returns (arguments, events). Each event names the argument, what happened (``defaulted`` or ``omitted``) and,
    for a default, the value, so the run is explainable. Arguments that are not parameters of the tool are left
    untouched: the gateway's unknown-argument check refuses them as before.
    """
    parameters = tool.get("parameters") or {}
    result: dict[str, Any] = dict(arguments)
    events: list[dict] = []
    for name, schema in parameters.items():
        if name in required or name not in result or not is_empty_value(result[name]):
            continue
        if name not in grounded and isinstance(schema, Mapping) and "default" in schema:
            result[name] = schema["default"]
            events.append({"argument": name, "action": "defaulted", "value": schema["default"]})
        else:
            del result[name]
            events.append({"argument": name, "action": "omitted"})
    return result, events


def fill_omitted_defaults(tool: Mapping[str, Any], arguments: Mapping[str, Any], *,
                          grounded: frozenset[str] | set[str] = frozenset()) -> tuple[dict[str, Any], list[dict]]:
    """The arguments plus every declared, non-grounded default the proposal left out entirely.

    A default written out explicitly makes the approved action and the executed call identical, and the approval
    card can show the value that will be used.
    """
    parameters = tool.get("parameters") or {}
    result: dict[str, Any] = dict(arguments)
    events: list[dict] = []
    for name, schema in parameters.items():
        if name in result or name in grounded or not isinstance(schema, Mapping) or "default" not in schema:
            continue
        result[name] = schema["default"]
        events.append({"argument": name, "action": "defaulted", "value": schema["default"]})
    return result, events
