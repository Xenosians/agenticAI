"""Owner chat commands for the ticket auto-work queue.

The owner asked for the queue and auto-complete to be switchable "through chat and manually". These are exact,
anchored commands handled in trusted code before model routing; an ordinary message that merely mentions the
queue does not match. The caller still checks that the sender is the machine owner before acting on one.
"""
from __future__ import annotations

import re

TICKET = r"([A-Za-z][A-Za-z0-9_]{0,9}-[1-9][0-9]{0,8})"

_SIMPLE = (
    (re.compile(r"(?:auto[- ]?work|ticket[- ]?(?:auto[- ]?work|queue))(?: status| state)?"), ("status", {})),
    (re.compile(r"(?:auto[- ]?work|ticket[- ]?queue) help|help (?:for )?(?:auto[- ]?work|ticket[- ]?queue)"),
     ("help", {})),
    (re.compile(r"(?:turn on|enable|start) (?:the )?(?:auto[- ]?work|ticket[- ]?queue)"
                r"|(?:auto[- ]?work|ticket[- ]?queue) on"), ("configure", {"enabled": True})),
    (re.compile(r"(?:turn off|disable|stop) (?:the )?(?:auto[- ]?work|ticket[- ]?queue)"
                r"|(?:auto[- ]?work|ticket[- ]?queue) off"), ("configure", {"enabled": False})),
    (re.compile(r"pause (?:the )?(?:auto[- ]?work|ticket[- ]?queue)"
                r"|(?:auto[- ]?work|ticket[- ]?queue) pause"), ("configure", {"paused": True})),
    (re.compile(r"resume (?:the )?(?:auto[- ]?work|ticket[- ]?queue)"
                r"|(?:auto[- ]?work|ticket[- ]?queue) resume"), ("configure", {"paused": False})),
    (re.compile(r"(?:turn on|enable|start) (?:the )?auto[- ]?complete"
                r"|auto[- ]?complete on"), ("configure", {"auto_complete": True})),
    (re.compile(r"(?:turn off|disable|stop) (?:the )?auto[- ]?complete"
                r"|auto[- ]?complete off"), ("configure", {"auto_complete": False})),
)

_MAX_ATTEMPTS = re.compile(r"(?:auto[- ]?work|ticket[- ]?queue) max attempts ([1-5])")

_KEYED = (
    (re.compile(r"(?:add )?" + TICKET + r" to (?:the )?(?:auto[- ]?work |ticket )?queue")
     , "enqueue"),
    (re.compile(r"queue(?: (?:ticket|jira ticket))? " + TICKET), "enqueue"),
    (re.compile(r"(?:auto[- ]?work) " + TICKET), "enqueue"),
    (re.compile(r"(?:retry|requeue) " + TICKET + r"(?: (?:in|from) (?:the )?(?:auto[- ]?work |ticket )?queue)?"),
     "retry"),
    (re.compile(r"(?:cancel|remove) " + TICKET + r"(?: (?:in|from) (?:the )?(?:auto[- ]?work |ticket )?queue)?"),
     "cancel"),
    (re.compile(r"(?:complete|mark) " + TICKET + r"(?: (?:ticket )?(?:complete|done))?"
                r"(?: (?:in|from) (?:the )?(?:auto[- ]?work |ticket )?queue)?"), "complete"),
)


def parse_ticket_queue_command(text: str) -> tuple[str, dict] | None:
    """(action, args) when the message is one exact queue command, else None."""
    value = " ".join(str(text or "").strip().casefold().split())
    if not value or len(value) > 120:
        return None
    match = _MAX_ATTEMPTS.fullmatch(value)
    if match:
        return "max_attempts", {"value": int(match.group(1))}
    for pattern, (action, args) in _SIMPLE:
        if pattern.fullmatch(value):
            return action, dict(args)
    for pattern, action in _KEYED:
        match = pattern.fullmatch(value)
        if match:
            return action, {"ticket_key": match.group(1).upper()}
    return None


HELP_TEXT = (
    "Ticket auto-work commands: \"auto work on|off\", \"auto work pause|resume\", \"auto complete on|off\", "
    "\"auto work max attempts 1-5\", \"queue SUP-31\", \"retry SUP-31\", \"cancel SUP-31\", "
    "\"complete SUP-31\", and \"auto work status\"."
)
