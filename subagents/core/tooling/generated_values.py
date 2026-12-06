"""Which values on an approval Janus generated (owner decisions 4 and 5 Dec 2026, empty values slice 2).

The 4 Dec answer: "Required value: Janus asks and offers 'fill it in for me'. If you say yes, it generates the value
... and marks it 'generated' in the approval card. What to act on (which user, VM or node) is never made up".
The approval card is that question: nothing runs until the owner approves, and every value Janus composed is shown
as generated there, so the owner reviews exactly what Janus wrote.

A value is generated when the tool marks its argument *derived* (Janus may compose it) and the value is not in the
owner's own words (the request text, compared without case and extra spaces; a number must appear as that number).
Grounded arguments (targets) are never listed: they must come from the owner or a live lookup, and binding,
SemanticGuard and the gateway refuse anything else. Empty values are not listed (the defaults step handles them).
"""
from __future__ import annotations

import re
from typing import Any

_SPACES = re.compile(r"\s+")


def _plain(text: str) -> str:
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    return _SPACES.sub(" ", text).strip().casefold()


def _in_owner_words(value: Any, request: str) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return re.search(rf"(?<![\d.]){re.escape(str(value))}(?![\d.])", request) is not None
    if isinstance(value, str):
        plain = _plain(value)
        return bool(plain) and plain in _plain(request)
    if isinstance(value, list):
        # A list (a program's arguments) is the owner's words only when every item is.
        return bool(value) and all(_in_owner_words(item, request) for item in value)
    return False


def _names(tool: dict, field: str) -> list[str]:
    value = tool.get(field) or []
    return [name for name in value if isinstance(name, str)]


def generated_arguments(tool: dict, arguments: dict, request: str) -> list[str]:
    """The derived arguments, in catalog order, whose values are not in the owner's own words."""
    if not isinstance(tool, dict) or not isinstance(arguments, dict):
        return []
    grounded = set(_names(tool, "grounded_arguments"))
    request = request if isinstance(request, str) else ""
    listed = []
    for name in _names(tool, "derived_arguments"):
        if name in grounded or name not in arguments:
            continue
        value = arguments[name]
        if value is None or (isinstance(value, str) and not value.strip()) or value == []:
            continue
        if not _in_owner_words(value, request):
            listed.append(name)
    return listed
