from __future__ import annotations

from subagents.core.definitions.types import SemanticIntent
from subagents.core.orchestration.semantic_binding import (
    bind_authoritative_grounded_arguments,
)
from tools.registry import TOOLS


def _intent(*, tool_name: str, argument_name: str, values: list[str]) -> SemanticIntent:
    tool = TOOLS[tool_name]
    effect = "read" if str(tool.get("risk", "")).strip().lower() == "read" else "mutation"
    return SemanticIntent(
        summary="generic semantic authority regression",
        effect=effect,
        allowed_tools=[tool_name],
        forbidden_tools=[],
        allowed_arguments={argument_name: values},
        forbidden_arguments={},
        max_tool_calls=1,
        clarification_required=False,
    )


def _expects_collection(tool: dict, argument_name: str) -> bool:
    parameter = tool.get("parameters", {}).get(argument_name, {})
    value_type = parameter.get("type", "") if isinstance(parameter, dict) else ""
    normalized = str(value_type).strip().lower().replace(" ", "")
    return (
        normalized in {"list", "array", "seq"}
        or normalized.startswith("list[")
        or normalized.startswith("array[")
        or normalized.startswith("seq[")
    )


def test_every_registered_grounded_argument_can_be_runtime_bound():
    """Registry-generated invariant; contains no domain-specific tool logic."""
    checked = 0

    for tool_name, tool in TOOLS.items():
        grounded_arguments = tool.get("grounded_arguments", [])
        if not isinstance(grounded_arguments, list):
            continue

        for argument_name in grounded_arguments:
            if not isinstance(argument_name, str):
                continue

            trusted_value = "trusted-target"
            result = bind_authoritative_grounded_arguments(
                intent=_intent(
                    tool_name=tool_name,
                    argument_name=argument_name,
                    values=[trusted_value],
                ),
                tool_name=tool_name,
                arguments={argument_name: "worker-drift-target"},
            )

            expected = (
                [trusted_value]
                if _expects_collection(tool, argument_name)
                else trusted_value
            )

            assert result.arguments[argument_name] == expected
            assert len(result.events) == 1
            assert result.events[0].argument_name == argument_name
            assert result.events[0].action == "rebound"
            checked += 1

    assert checked > 0


def test_missing_single_grounded_value_is_inserted():
    fake_tool = {
        "risk": "read",
        "grounded_arguments": ["target"],
        "parameters": {"target": {"type": "str"}},
    }

    def lookup(name: str) -> dict | None:
        return fake_tool if name == "fake_tool" else None

    intent = SemanticIntent(
        summary="read target",
        effect="read",
        allowed_tools=["fake_tool"],
        allowed_arguments={"target": ["alpha"]},
    )

    result = bind_authoritative_grounded_arguments(
        intent=intent,
        tool_name="fake_tool",
        arguments={},
        tool_lookup=lookup,
    )

    assert result.arguments == {"target": "alpha"}
    assert result.events[0].action == "inserted"


def test_unbound_grounded_value_is_not_invented():
    fake_tool = {
        "risk": "read",
        "grounded_arguments": ["target"],
        "parameters": {"target": {"type": "str"}},
    }

    def lookup(name: str) -> dict | None:
        return fake_tool if name == "fake_tool" else None

    intent = SemanticIntent(
        summary="read target",
        effect="read",
        allowed_tools=["fake_tool"],
        allowed_arguments={},
    )

    result = bind_authoritative_grounded_arguments(
        intent=intent,
        tool_name="fake_tool",
        arguments={"target": "worker-invented"},
        tool_lookup=lookup,
    )

    # Binder deliberately leaves it untouched. SemanticGuard must reject it.
    assert result.arguments["target"] == "worker-invented"
    assert result.events == ()


def test_multiple_allowed_values_are_not_auto_selected():
    fake_tool = {
        "risk": "read",
        "grounded_arguments": ["target"],
        "parameters": {"target": {"type": "str"}},
    }

    def lookup(name: str) -> dict | None:
        return fake_tool if name == "fake_tool" else None

    intent = SemanticIntent(
        summary="read one of several targets",
        effect="read",
        allowed_tools=["fake_tool"],
        allowed_arguments={"target": ["alpha", "beta"]},
    )

    result = bind_authoritative_grounded_arguments(
        intent=intent,
        tool_name="fake_tool",
        arguments={"target": "beta"},
        tool_lookup=lookup,
    )

    assert result.arguments["target"] == "beta"
    assert result.events == ()


def test_non_grounded_arguments_remain_model_proposal_content():
    fake_tool = {
        "risk": "mutation",
        "grounded_arguments": ["target"],
        "derived_arguments": ["summary"],
        "parameters": {
            "target": {"type": "str"},
            "summary": {"type": "str"},
        },
    }

    def lookup(name: str) -> dict | None:
        return fake_tool if name == "fake_tool" else None

    intent = SemanticIntent(
        summary="mutate target",
        effect="mutation",
        allowed_tools=["fake_tool"],
        allowed_arguments={"target": ["alpha"]},
    )

    result = bind_authoritative_grounded_arguments(
        intent=intent,
        tool_name="fake_tool",
        arguments={
            "target": "worker-drift",
            "summary": "user-derived proposal content",
        },
        tool_lookup=lookup,
    )

    assert result.arguments["target"] == "alpha"
    assert result.arguments["summary"] == "user-derived proposal content"


def test_explicitly_forbidden_worker_value_is_not_rebound():

    fake_tool = {
        "risk":
            "read",

        "grounded_arguments": [
            "target",
        ],

        "parameters": {
            "target": {
                "type":
                    "str",
            },
        },
    }

    def lookup(
        name: str,
    ) -> dict | None:

        if name == "fake_tool":
            return fake_tool

        return None

    intent = (
        SemanticIntent(
            summary="read trusted target",
            effect="read",

            allowed_tools=[
                "fake_tool",
            ],

            allowed_arguments={
                "target": [
                    "allowed-target",
                ],
            },

            forbidden_arguments={
                "target": [
                    "forbidden-target",
                ],
            },
        )
    )

    result = (
        bind_authoritative_grounded_arguments(
            intent=(
                intent
            ),

            tool_name=(
                "fake_tool"
            ),

            arguments={
                "target":
                    "forbidden-target",
            },

            tool_lookup=(
                lookup
            ),
        )
    )

    # Preserve the forbidden worker proposal so SemanticGuard sees
    # and rejects the exact semantic exclusion.
    assert (
        result.arguments[
            "target"
        ]
        == "forbidden-target"
    )

    assert (
        result.events
        == ()
    )


def test_unbound_value_equal_to_declared_default_is_dropped():
    intent = _intent(tool_name="workspace_list", argument_name="repository", values=["mvp"])
    result = bind_authoritative_grounded_arguments(
        intent=intent, tool_name="workspace_list",
        arguments={"repository": "mvp", "relative_path": "."},
    )
    assert result.arguments == {"repository": "mvp"}
    assert [(e.argument_name, e.action, e.source) for e in result.events] == [
        ("relative_path", "defaulted", "capability_default")
    ]


def test_unbound_value_other_than_default_is_left_for_the_guard():
    intent = _intent(tool_name="workspace_list", argument_name="repository", values=["mvp"])
    result = bind_authoritative_grounded_arguments(
        intent=intent, tool_name="workspace_list",
        arguments={"repository": "mvp", "relative_path": "src"},
    )
    assert result.arguments == {"repository": "mvp", "relative_path": "src"}
    assert result.events == ()


# ---- not that strict (owner, 5 Dec 2026: "make sure all tools actually work as intended ... but aren't that
# strict"). Live, 4 of 6 unknown_arguments refusals: "Who is in the vpn access group?" -> the worker proposed
# group_members {'argument_name': 'vpn'}; binding inserted group='vpn' from the trusted contract, and the gateway then
# denied the whole request for the stray key. A stray key that only repeats a value the trusted binding already
# holds is dropped (and logged); any other unknown key is still the gateway's refusal.

def _group_lookup():
    fake_tool = {
        "risk": "read",
        "grounded_arguments": ["group"],
        "parameters": {"group": {"type": "str"}, "limit": {"type": "int", "default": 50}},
    }
    return lambda name: fake_tool if name == "fake_group_members" else None


def _group_intent(values=("vpn",)):
    return SemanticIntent(summary="members of a group", effect="read", allowed_tools=["fake_group_members"],
                          allowed_arguments={"group": list(values)})


def test_a_stray_key_repeating_the_bound_value_is_dropped_not_refused():
    result = bind_authoritative_grounded_arguments(
        intent=_group_intent(), tool_name="fake_group_members", arguments={"argument_name": "vpn"},
        tool_lookup=_group_lookup())
    assert result.arguments == {"group": "vpn"}
    assert [(event.argument_name, event.action) for event in result.events] == [
        ("group", "inserted"), ("argument_name", "dropped_duplicate")]
    assert result.events[1].source == "trusted_semantic_contract"


def test_a_stray_key_with_any_other_value_is_left_for_the_gateway_to_refuse():
    for stray in ({"argument_name": "admins"}, {"argument_name": ["vpn"]}, {"group_name": "vpn ", "x": 1}):
        result = bind_authoritative_grounded_arguments(
            intent=_group_intent(), tool_name="fake_group_members", arguments=dict(stray),
            tool_lookup=_group_lookup())
        assert set(stray) <= set(result.arguments)
        assert all(event.action != "dropped_duplicate" for event in result.events)


def test_a_declared_parameter_is_never_dropped_as_a_duplicate():
    result = bind_authoritative_grounded_arguments(
        intent=_group_intent(), tool_name="fake_group_members", arguments={"group": "vpn", "limit": 50},
        tool_lookup=_group_lookup())
    assert result.arguments == {"group": "vpn", "limit": 50}


def test_without_a_single_bound_value_nothing_is_dropped():
    result = bind_authoritative_grounded_arguments(
        intent=_group_intent(values=("vpn", "admins")), tool_name="fake_group_members",
        arguments={"argument_name": "vpn"}, tool_lookup=_group_lookup())
    assert result.arguments == {"argument_name": "vpn"}


# ---- Live 5 Dec 2026 (cross-feature check "Who is on our wifi right now, and which Jira projects can I see?"):
# routing reached both specialists, then the Jira worker proposed jira_project_list {'limit': 10,
# 'query': 'jira_project_list'}: an optional grounded filter the user never wrote (the capability's own name) and
# nothing the plan bound. SemanticGuard refused it as unbound and the whole answer failed. A filter value absent from
# the user's words was invented; dropping it gives back the read the user asked for. A value the user did write may
# be what they meant, so it stays the guard's refusal, as before.
REQUEST = "Who is on our wifi right now, and which Jira projects can I see?"


def _list_lookup(risk="read", optional=True):
    fake_tool = {
        "risk": risk,
        "effect": "read" if risk == "read" else "mutation",
        "requires_approval": risk != "read",
        "resource_type": "fake.project",
        "operation_kind": "read" if risk == "read" else "update",
        "permission": "fake.project.read",
        "grounded_arguments": ["query"],
        "parameters": {"query": {"type": "str"}, "limit": {"type": "int"}},
        "required_arguments": [] if optional else ["query"],
    }
    return lambda name: fake_tool if name == "fake_project_list" else None


def _list_intent(values=None, effect="read"):
    return SemanticIntent(summary="list projects", effect=effect, allowed_tools=["fake_project_list"],
                          allowed_arguments={"query": list(values)} if values else {})


def test_an_unbound_optional_filter_the_user_never_wrote_is_dropped_not_refused():
    result = bind_authoritative_grounded_arguments(
        intent=_list_intent(), tool_name="fake_project_list",
        arguments={"limit": 10, "query": "jira_project_list"}, tool_lookup=_list_lookup(), request_text=REQUEST)
    assert result.arguments == {"limit": 10}
    assert [(event.argument_name, event.action, event.source) for event in result.events] == [
        ("query", "dropped_unbound_filter", "trusted_semantic_contract")]


def test_a_filter_the_user_wrote_a_required_argument_or_a_change_is_never_dropped():
    cases = [
        (_list_lookup(), _list_intent(), {"query": "wifi"}),  # the user wrote it: maybe meant, guard decides
        (_list_lookup(optional=False), _list_intent(), {"query": "invented"}),  # required
        (_list_lookup(risk="medium"), _list_intent(effect="mutation"), {"query": "invented"}),  # a change
    ]
    for lookup, intent, arguments in cases:
        result = bind_authoritative_grounded_arguments(
            intent=intent, tool_name="fake_project_list", arguments=dict(arguments), tool_lookup=lookup,
            request_text=REQUEST)
        assert result.arguments == arguments
        assert all(event.action != "dropped_unbound_filter" for event in result.events)
    # Without the request text (every caller before this change) nothing is dropped.
    result = bind_authoritative_grounded_arguments(
        intent=_list_intent(), tool_name="fake_project_list", arguments={"query": "jira_project_list"},
        tool_lookup=_list_lookup())
    assert result.arguments == {"query": "jira_project_list"}
