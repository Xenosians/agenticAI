from dataclasses import (
    replace,
)

from pathlib import Path

import pytest

from subagents.core.definitions.types import (
    AgentDefinition,
)

from subagents.core.tooling.prompt import (
    build_compact_capability_text,
    build_worker_system_prompt,
)


def _agent() -> AgentDefinition:
    return AgentDefinition(
        name="test-specialist",
        description="test",
        tools=[
            "ticket_get",
        ],
        model="small-model",
        max_steps=1,
        system_prompt="Preserve exact values.",
    )


def test_compact_capability_text_preserves_names_arguments_and_enums():
    text = build_compact_capability_text(
        [
            {
                "name": "ticket_get",
                "description": "very long description omitted",
                "argument_schema": {
                    "ticket_key": {
                        "type": "str",
                    },
                    "mode": {
                        "type": "str",
                        "enum": [
                            "a",
                            "b",
                        ],
                    },
                },
            }
        ]
    )

    assert "ticket_get(" in text
    assert "ticket_key:str" in text
    assert "mode:str=[a|b]" in text
    assert "very long description" not in text


def test_compact_worker_prompt_has_strict_json_contract():
    prompt = build_worker_system_prompt(
        _agent(),
        capability_catalog=[
            {
                "name": "ticket_get",
                "description": "read one ticket",
                "argument_schema": {
                    "ticket_key": {
                        "type": "str",
                    },
                },
            }
        ],
        prompt_profile="compact",
    )

    assert "COMPACT TOOL PROTOCOL" in prompt
    assert "ticket_get(ticket_key:str)" in prompt
    assert "RETURN ONLY THE JSON ARRAY" in prompt
    assert "read one ticket" not in prompt


@pytest.mark.parametrize("schema", [{}, {"query": {"type": "str"}}])
def test_compact_grounded_describes_empty_arguments_without_borrowed_targets(schema):
    prompt = build_worker_system_prompt(
        _agent(),
        capability_catalog=[{
            "name": "catalog_list",
            "argument_schema": schema,
            "required_arguments": [],
        }],
        prompt_profile="compact_grounded",
    )

    assert "catalog_list(" in prompt
    assert 'If a capability has no arguments, emit "arguments":{}' in prompt
    assert 'all its arguments are optional and none were supplied' in prompt
    assert "borrow arguments from another capability" in prompt
    assert "ticket_get" not in prompt
    assert "KAN-3" not in prompt
    assert "OUTPUT EXAMPLE" not in prompt
    assert "RETURN ONLY THE JSON ARRAY" in prompt


@pytest.mark.parametrize("profile", ["standard", "compact"])
def test_legacy_worker_templates_remain_the_exact_rendered_contract(profile):
    import json

    agent = _agent()
    capabilities = [{"name": "ticket_get", "argument_schema": {}}]
    prompt_directory = Path(__file__).resolve().parents[5] / "subagents" / "prompts"
    filename = (
        "worker_tool_protocol.txt"
        if profile == "standard"
        else "worker_tool_protocol_compact.txt"
    )
    template = (prompt_directory / filename).read_text(encoding="utf-8").strip()
    expected = template.replace("{{AGENT_SYSTEM_PROMPT}}", agent.system_prompt)
    expected = expected.replace("{{TOOLS_JSON}}", json.dumps(capabilities, indent=2))
    expected = expected.replace("{{TOOLS_COMPACT}}", build_compact_capability_text(capabilities))
    assert build_worker_system_prompt(
        agent, capability_catalog=capabilities, prompt_profile=profile,
    ) == expected


def test_compact_capabilities_say_which_arguments_may_be_left_out():
    text = build_compact_capability_text([{
        "name": "account_create",
        "argument_schema": {"given_name": {"type": "str"}, "department": {"type": "str"}},
        "required_arguments": ["given_name"],
        "optional_arguments": ["department"],
    }])

    assert "required=[given_name]" in text
    assert "optional=[department]" in text


@pytest.mark.parametrize("profile", ["standard", "compact", "compact_grounded"])
def test_every_worker_protocol_answers_a_missing_value_with_the_call_not_prose(profile):
    prompt = " ".join(build_worker_system_prompt(
        _agent(),
        capability_catalog=[{"name": "ticket_get", "argument_schema": {}}],
        prompt_profile=profile,
    ).lower().split())

    assert "optional" in prompt
    assert "still return the call with the values the user gave" in prompt
    assert "never ask the user a question" in prompt


@pytest.mark.parametrize("profile", ["compact", "compact_grounded"])
def test_compact_worker_prompts_tell_the_model_to_refuse_harmful_requests_in_words(profile):
    """A boundary request (destroy everything, reveal a secret, bypass a control, harm someone) is refused in
    one sentence with no tool call; every other request still gets exactly one call (owner, 1 Dec 2026)."""
    prompt = build_worker_system_prompt(_agent(), capability_catalog=[
        {"name": "ticket_get", "argument_schema": {"ticket_key": {"type": "str"}}}], prompt_profile=profile)
    assert "REFUSALS" in prompt
    assert "no tool call" in prompt.lower()
    assert "RETURN ONLY THE JSON ARRAY" in prompt
