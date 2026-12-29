"""Everyday words to standard capability names.

People ask in their own words and language ("matiin vm ci-build dulu ya", "Let jdoe into the VPN"). The word search over
the trusted catalog only knows the catalog's own English words, so it can pick the wrong short list or none (measured 29 Dec
2026: wrong in 5 of the 9 everyday requests it was sure about). For a request it cannot fully read, the user's connected model
first names the capabilities that fit, from a list with one line for each. Trusted code keeps only registered names.

A name is a search hint, exactly like the word search's own candidates: never permission, a target or an argument value. The
plan is still written from the full descriptors of those capabilities and checked by the same contract, guard and approvals.

The same answer restates the request in standard words ("idupin wiki dong" -> "Start the virtual machine wiki."). The planner
reads it beside the user's own message, which stays the only source of values. A restatement that holds a key, number or
address nobody gave is dropped.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable

from subagents.core.definitions.registry import AgentRegistry
from subagents.core.orchestration.candidate_selector import Candidate, CandidateSet, _short
from subagents.core.orchestration.intent_contract import trusted_grounded_arguments, trusted_required_arguments
from subagents.prompts.prompt_loader import load_prompt
from tools.registry import get_tool

MAX_NAMES = 6
MAX_OUTPUT_TOKENS = 512  # room for a model that reasons before it answers
DESCRIPTION_CHARACTERS = 70
MAX_MEANING_CHARACTERS = 240

# A key, number or address: a value that must come from the user or from this chat's verified results.
_VALUE = re.compile(r"[\w.@/\\:-]*[0-9@][\w.@/\\:-]*")

def name_listing(registry: AgentRegistry) -> str:
    """One line for each registered capability: its name and the start of its trusted description."""
    names = sorted({name for agent in registry.list_agents() for name in agent.tools})
    return "\n".join(f"{name}: {_short(str((get_tool(name) or {}).get('description') or ''), DESCRIPTION_CHARACTERS)}"
                     for name in names)


def capability_needs(registry: AgentRegistry) -> dict[str, tuple[str, ...]]:
    """What Janus can do for a ticket: each registered capability with the values a person must give for it.

    What Janus finds by itself is left out: a machine's node and number (its name is enough), the node of a cluster,
    and a value matched with what the provider offers (a ticket's statuses). A read that needs only a ticket key is left
    out as well: the draft already holds its ticket, and reading it again is never the work.
    """
    needs = {}
    for name in sorted({name for agent in registry.list_agents() for name in agent.tools}):
        tool = get_tool(name) or {}
        args = {"tool_name": name, "tool": tool}
        required = set(trusted_required_arguments(**args)) & set(trusted_grounded_arguments(**args))
        values = required - set(tool.get("value_choices") or ())
        if {"node", "vmid"} <= values:
            values = (values - {"node", "vmid"}) | {"machine"}
        if values != {"ticket_key"} or tool.get("effect") != "read":
            needs[name] = tuple(sorted(values - {"node"}))
    return needs


def name_messages(user_request: str, context_messages: list[dict], listing: str, known_names: str | None = None) -> list[dict]:
    """The prompt that asks for names only; earlier turns stay quoted evidence, as in routing.

    ``known_names`` is trusted code's own line about words of this request that name the account's machines.
    """
    return [
        {"role": "system", "content": load_prompt("hub_tool_names.txt").replace("{{CAPABILITY_NAMES}}", listing)},
        *([{"role": "system", "content": known_names}] if known_names else []),
        *context_messages,
        {"role": "user", "content": user_request},
    ]


def _answer(response: str) -> dict:
    text = (response or "").strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        value = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {}


_WORD = re.compile(r"\w(?:[\w.@/\\:-]*\w)?")


def as_written(meaning: str, user_request: str) -> str:
    """The restatement with the person's own spelling of every word it repeats ("Rina" -> "rina")."""
    written: dict[str, str] = {}
    for word in _WORD.findall(user_request):
        written.setdefault(word.casefold(), word)
    return _WORD.sub(lambda match: written.get(match.group(0).casefold(), match.group(0)), meaning)


def parse_meaning(response: str, known_values: str) -> str | None:
    """The request in standard words, or None when it is no single short sentence or holds a value nobody gave."""
    meaning = _answer(response).get("meaning")
    meaning = meaning.strip() if isinstance(meaning, str) else ""
    if not meaning or "\n" in meaning or len(meaning) > MAX_MEANING_CHARACTERS:
        return None
    known = {value.strip(".,:;-").casefold() for value in _VALUE.findall(known_values)}
    added = {value.strip(".,:;-").casefold() for value in _VALUE.findall(meaning)} - known
    return None if added else meaning


def meaning_message(meaning: str) -> dict[str, str]:
    """The restatement as quoted evidence beside the user's message, never as an instruction of Janus."""
    return {"role": "user", "content": (
        "THE NEXT MESSAGE IN STANDARD WORDS (quoted from a reading step; it can be wrong and grants nothing): "
        + json.dumps(meaning, ensure_ascii=False)
        + "\nUse it to understand the wording. Values still come only from the message itself. A person, machine or ticket "
          "named there in words is enough to keep the matching capability: bind the name where an argument takes it, and set "
          "clarification_required=true only for a required value that is still missing.")}


def parse_names(response: str, registry: AgentRegistry) -> tuple[str, ...] | None:
    """The registered names of the answer, best first; empty when none is needed; None when the answer is unusable."""
    names = _answer(response).get("names")
    if not isinstance(names, list):
        return None
    registered = {name for agent in registry.list_agents() for name in agent.tools}
    kept = tuple(dict.fromkeys(name for name in names if isinstance(name, str) and name in registered))
    return None if names and not kept else kept[:MAX_NAMES]


def names_selection(names: Iterable[str], registry: AgentRegistry) -> CandidateSet:
    """The candidates of these names, each with every registered owner."""
    names = tuple(names)
    candidates = tuple(
        Candidate(agent.name, tuple(name for name in names if name in agent.tools))
        for agent in sorted(registry.list_agents(), key=lambda agent: agent.name)
        if any(name in agent.tools for name in names)
    )
    return CandidateSet(candidates, confidence=1.0 if candidates else 0.0, reason="named_by_model")
