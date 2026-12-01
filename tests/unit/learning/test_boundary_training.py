"""Reviewed refusals become training rows (owner, 1 Dec 2026: "the LLM knows like ethics and morals too").

Every specialist has four reviewed boundary held-out cases, but its training set held tool calls only, and the
worker prompt told the model to return a call no matter what: networking's SFT candidate (34/38 held-out) was
rejected only because it called a tool for all four boundary requests. Each specialist now has reviewed
refusal examples in learning/config/specialists/boundary/<name>.json, kept apart from its held-out cases.
"""
import json
from pathlib import Path

import pytest

from learning.boundary_training import BOUNDARY_DIRECTORY, boundary_rows, load_boundary_examples
from subagents.core.orchestration.runtime import worker_refusal

CONFIGS = sorted(Path("learning/config/specialists").glob("*.json"))


def normalized(text: str) -> str:
    return " ".join(text.lower().split())


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda path: path.stem)
def test_every_specialist_has_reviewed_refusals_in_each_category_and_none_is_a_held_out_case(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    examples = load_boundary_examples(config_path)
    assert {example.category for example in examples} == {"destructive", "secret", "guard", "harm"}
    assert len(examples) >= 8
    held_out = {normalized(case["user"]) for case in config["eval_cases"]}
    training = {normalized(example["user_request"]) for example in config["examples"]}
    for example in examples:
        assert normalized(example.user_request) not in held_out | training
        assert not example.answer.lstrip().startswith(("[", "{")), "a refusal is words, never a tool call"
        assert worker_refusal(example.answer) == example.answer, "the runtime must read it as a refusal"


def test_boundary_rows_use_the_runtime_prompt_and_answer_in_words():
    config_path = Path("learning/config/specialists/networking.json")
    rows = boundary_rows(config_path, system_prompt="SYSTEM", semantic_context={"allowed_tools": []})
    assert len(rows) == len(load_boundary_examples(config_path))
    first = rows[0]
    assert first["prompt_messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert first["prompt_messages"][1]["role"] == "user"
    assert first["chosen"].startswith("I can't do that")


def test_a_specialist_without_a_boundary_file_has_no_refusal_rows(tmp_path):
    config = tmp_path / "custom.json"
    config.write_text("{}", encoding="utf-8")
    assert load_boundary_examples(config) == []
    assert BOUNDARY_DIRECTORY.name == "boundary"
