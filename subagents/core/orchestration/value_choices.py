"""Everyday words to a value a provider offers right now ("tutup" or "close" -> the status "Done" of that ticket).

Some values are names only the provider knows: the statuses one ticket can move to. A user rarely writes them. A capability that
can list them declares ``value_choices`` in its trusted metadata. Trusted code reads the list, the model picks one entry or none,
and trusted code accepts only an entry of that list. An unsure answer becomes a question that shows the real choices.

The pick is an interpretation, never permission: the change still waits for approval of the exact value, which the user reads.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from subagents.core.definitions.types import SemanticIntent
from subagents.core.orchestration.intent_contract import trusted_grounded_arguments, trusted_required_arguments
from subagents.prompts.prompt_loader import load_prompt

MAX_OUTPUT_TOKENS = 256  # room for a model that reasons before it answers
MAX_OFFERED = 20
MAX_VALUE_CHARACTERS = 80


def open_value(tool_name: str, tool: dict, intent: SemanticIntent) -> tuple[str, Callable, dict[str, str]] | None:
    """The argument whose value the provider can list, its reader, and the bound values the reader needs."""
    choices = tool.get("value_choices")
    if not isinstance(choices, dict):
        return None
    args = {"tool_name": tool_name, "tool": tool}
    needed = set(trusted_required_arguments(**args)) & set(trusted_grounded_arguments(**args))
    for argument, reader in choices.items():
        others = {name: intent.allowed_arguments.get(name) or [] for name in needed - {argument}}
        if all(len(values) == 1 for values in others.values()) and len(intent.allowed_arguments.get(argument) or []) <= 1:
            return argument, reader, {name: values[0] for name, values in others.items()}
    return None


def offered_values(reader: Callable, known: dict[str, str], *, excluded: list[str] | None = None) -> list[str]:
    """What the provider offers now, without the values the user ruled out; empty when it cannot be read."""
    try:
        values = reader(known)
    except Exception as error:  # noqa: BLE001 - the plain question stays; the provider's text is never shown
        print(f"[VALUE_CHOICES] not read error_type={type(error).__name__}", flush=True)
        return []
    ruled_out = {value.casefold() for value in excluded or []}
    kept = [value.strip() for value in values if isinstance(value, str) and value.strip()]
    kept = [value for value in dict.fromkeys(kept) if len(value) <= MAX_VALUE_CHARACTERS and value.casefold() not in ruled_out]
    return kept if len(kept) <= MAX_OFFERED else []


def is_offered(value: str, offered: list[str]) -> bool:
    return value.strip().casefold() in {item.casefold() for item in offered}


def choice_messages(user_request: str, *, argument: str, description: str, offered: list[str]) -> list[dict]:
    system = load_prompt("hub_value_choice.txt").replace("{{ARGUMENT}}", argument).replace("{{DESCRIPTION}}", description)
    return [{"role": "system", "content": system.replace("{{VALUES}}", json.dumps(offered, ensure_ascii=False))},
            {"role": "user", "content": user_request}]


def parse_choice(response: str, offered: list[str]) -> str | None:
    """The offered value the answer names exactly, else None."""
    text = (response or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    picked: Any = value.get("value") if isinstance(value, dict) else None
    return picked if isinstance(picked, str) and picked in offered else None
