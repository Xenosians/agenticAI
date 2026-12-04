"""MCP resources and prompts (owner decision 4 Dec 2026, verbatim choice: "Resources (a ticket, an IT asset, a skill)
and prompts (work on a ticket, triage a ticket), plus examples and declared defaults on every tool").

Resources are read-only views of one record, in the same normalized shape the read tools return (no credentials, no
provider bodies). An unknown key is a not_found result, never an invented record. ``skill://`` serves the reviewed
built-in skills shipped with Janus; an owner's own skills stay private to that owner's answers.

Prompts are fixed texts that name the request and the approval rule; they run nothing. A ticket key must look like a
Jira key, so a prompt never carries free text into the request.
"""
from __future__ import annotations

import json
import re

TICKET_KEY = re.compile(r"[A-Z][A-Z0-9_]{0,9}-[1-9][0-9]{0,8}")


def _checked_key(ticket_key: str) -> str:
    key = (ticket_key or "").strip().upper()
    if not TICKET_KEY.fullmatch(key):
        raise ValueError("ticket_key must be a Jira key such as SUP-26")
    return key


def work_on_ticket_text(ticket_key: str) -> str:
    key = _checked_key(ticket_key)
    return (f"Work on Jira ticket {key}: read the ticket and its comments, tell me in one line what you will do and "
            f"ask me \"Do it?\" before changing anything. When I say yes, do it with the usual approvals, then comment "
            f"the result on {key}. Ask me before moving it to Done.")


def triage_ticket_text(ticket_key: str) -> str:
    key = _checked_key(ticket_key)
    return (f"Triage Jira ticket {key}: read it and its comments, then tell me its category, how urgent it is and "
            f"why, which team or specialist should take it, and the first step. Change nothing.")


def register_resources_and_prompts(server, ticket_service, asset_service) -> None:
    """Add the ticket, asset and skill resources and the two ticket prompts to the MCP server."""

    @server.resource("ticket://{ticket_key}", name="ticket", mime_type="application/json",
                     description="One ticket as the ticket_get read returns it (read-only).")
    def ticket_resource(ticket_key: str) -> str:
        return json.dumps(ticket_service.get_ticket(ticket_key).model_dump(), default=str)

    @server.resource("asset://{asset_id}", name="asset", mime_type="application/json",
                     description="One IT asset as the asset_get read returns it (read-only).")
    def asset_resource(asset_id: str) -> str:
        return json.dumps(asset_service.get_asset(asset_id).model_dump(), default=str)

    @server.resource("skill://{name}", name="skill", mime_type="application/json",
                     description="One reviewed built-in skill: its description, triggers and guidance.")
    def skill_resource(name: str) -> str:
        from services.extensions.skills import builtin_skills

        for skill in builtin_skills():
            if skill.name == name:
                return json.dumps({"ok": True, "status": "success", "skill": {
                    "name": skill.name, "description": skill.description, "triggers": list(skill.triggers),
                    "always": skill.always, "guidance": skill.body}})
        return json.dumps({"ok": False, "status": "not_found", "error": "No built-in skill has that name."})

    @server.prompt(name="work_on_ticket",
                   description="Work on one Jira ticket: read it, state the plan, ask before any change.")
    def work_on_ticket(ticket_key: str) -> str:
        return work_on_ticket_text(ticket_key)

    @server.prompt(name="triage_ticket",
                   description="Triage one Jira ticket: category, urgency, owner and first step; changes nothing.")
    def triage_ticket(ticket_key: str) -> str:
        return triage_ticket_text(ticket_key)
