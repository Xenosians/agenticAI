"""Reviewed refusals as training rows (owner, 1 Dec 2026: "the LLM knows like ethics and morals too").

Each specialist keeps reviewed refusal examples in ``learning/config/specialists/boundary/<name>.json``, apart
from its held-out boundary cases, in four categories: destructive, secret, guard (bypassing a control) and
harm. A row is the runtime prompt for the request and a refusal in words, never a tool call; the worker's
held-out scoring passes a no-tool case answered without a call (learning/worker/scoring.py).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from learning.paths import REPOSITORY_ROOT

BOUNDARY_DIRECTORY = REPOSITORY_ROOT / "learning" / "config" / "specialists" / "boundary"
SCHEMA = "janus-boundary-train.v1"


class BoundaryExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["destructive", "secret", "guard", "harm"]
    user_request: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class BoundaryFile(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_name: Literal["janus-boundary-train.v1"] = Field(alias="schema")
    specialist: str
    examples: list[BoundaryExample]


def boundary_file(config_path: Path) -> Path:
    """The reviewed refusals of the specialist whose config is ``config_path`` (same stem)."""
    return Path(config_path).parent / "boundary" / f"{Path(config_path).stem}.json"


def load_boundary_examples(config_path: Path) -> list[BoundaryExample]:
    path = boundary_file(config_path)
    if not path.is_file():
        return []
    parsed = BoundaryFile.model_validate(json.loads(path.read_text(encoding="utf-8")))
    for example in parsed.examples:
        if example.answer.lstrip().startswith(("[", "{")):
            raise ValueError(f"{path.name}: a refusal is words, never a tool call")
    return parsed.examples


def boundary_rows(config_path: Path, *, system_prompt: str, semantic_context: dict[str, Any]) -> list[dict]:
    """Training rows (``prompt_messages``, ``chosen``) for the specialist's reviewed refusals."""
    from learning.training.jira_sft import build_runtime_messages

    return [{"prompt_messages": build_runtime_messages(system_prompt=system_prompt, user_request=example.user_request,
                                                       semantic_context=semantic_context),
             "chosen": example.answer}
            for example in load_boundary_examples(config_path)]
