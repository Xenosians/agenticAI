"""The owner's reference passages inside a knowledge search's result.

``tools/knowledge/owner_search.py`` adds them to the result on this machine. A model that may not receive them
(``services.extensions.context.withholds_passages``) gets the same result without their text and source, and Janus
shows the passages to their owner itself.
"""
from __future__ import annotations

from typing import Any

PASSAGES_FIELD = "reference_passages"


def passages_in(tool_result: Any) -> list[dict[str, Any]]:
    """The readable reference passages of one tool result."""
    passages = tool_result.get(PASSAGES_FIELD) if isinstance(tool_result, dict) else None
    if not isinstance(passages, list):
        return []
    return [passage for passage in passages if isinstance(passage, dict) and isinstance(passage.get("text"), str)]


def without_passages(tool_result: Any) -> Any:
    """The same tool result for a model that may not receive the passages: it learns only how many there are."""
    if not isinstance(tool_result, dict) or PASSAGES_FIELD not in tool_result:
        return tool_result
    passages = tool_result[PASSAGES_FIELD]
    number = len(passages) if isinstance(passages, list) else 0
    kept = {key: value for key, value in tool_result.items() if key != PASSAGES_FIELD}
    if type(kept.get("count")) is int:
        kept["count"] = max(0, kept["count"] - number)
    kept["passages_kept_on_this_machine"] = number
    return kept


def quoted_passages(passages: list[dict[str, Any]]) -> str:
    """The passages as their owner reads them: quoted reference text with its source, one per line."""
    return "\n".join(f"- {passage.get('source') or 'Reference data'}: \"{passage['text']}\"" for passage in passages)
