"""A new ticket's description is the user's own words, checked as words (live 21 Dec 2026).

`description` of ticket_create was a GROUNDED argument: an authority-bearing target the routing plan must bind. The
plan never binds it (every completed ticket_create in the job table bound only project_key), so any description the
model wrote was refused as `semantic_argument_unbound`, also when it copied the request word for word (2 live chat
"create a ticket" requests, 21 Dec). A description is free text the model copies from the request: the `quoted` role.
The gateway checks its words against the original request before any approval and refuses changed or invented text
(`grounding_failed`). project_key and an explicit ticket_type stay grounded. service_request_create's description is
the same kind of value and gets the same role.
"""
import asyncio

import pytest

from subagents.core.definitions.types import AgentDefinition, SemanticIntent
from subagents.core.orchestration.semantic_guard import SemanticGuard
from subagents.core.tooling.gateway import ToolGateway
from tools.capability_contract import build_capability_contract
from tools.registry import get_tool

REQUEST = ("Create a ticket in project SUP for Proxmox VM creation: a new lab VM with the ci-build profile "
           "on node hummingbird.")
AGENT = AgentDefinition(name="jira-specialist", description="Jira worker", model="test-model",
                        tools=["ticket_create"])


def intent():
    return SemanticIntent(summary="Create a SUP ticket", effect="mutation", allowed_tools=["ticket_create"],
                          allowed_arguments={"project_key": ["SUP"]}, forbidden_tools=[], forbidden_arguments={},
                          max_tool_calls=1, clarification_required=False)


@pytest.mark.parametrize("tool_name", ["ticket_create", "service_request_create"])
def test_a_description_is_quoted_not_grounded(tool_name):
    contract = build_capability_contract(tool_name, get_tool(tool_name))
    assert "description" in contract.quoted_arguments
    assert "description" not in contract.grounded_arguments


def test_the_scope_and_an_explicit_type_stay_grounded():
    # A type nobody named (live 16 Dec: "VPN") is still refused by SemanticGuard; only the description moved.
    assert {"project_key", "ticket_type"} <= set(
        build_capability_contract("ticket_create", get_tool("ticket_create")).grounded_arguments)
    service = build_capability_contract("service_request_create", get_tool("service_request_create"))
    assert {"service_desk", "request_type"} <= set(service.grounded_arguments)


def test_the_live_refused_call_now_passes_the_guard():
    # The live 21 Dec call: the description is a span of the request, the plan bound only the project.
    arguments = {"project_key": "SUP", "summary": "Proxmox VM creation: new lab VM (ci-build, hummingbird)",
                 "description": "a new lab VM with the ci-build profile on node hummingbird"}
    decision = SemanticGuard().evaluate(agent=AGENT, intent=intent(), tool_name="ticket_create", arguments=arguments)
    assert decision.allowed, decision.decision_code


def test_a_plan_that_bound_the_description_as_a_target_loses_only_that_binding():
    # Until 22 Dec the description was grounded, so a hub (and its training data) may still bind it. The binding is
    # narrowed to absence, as for a derived argument; the gateway checks the words instead.
    from subagents.core.definitions.loader import load_agent_definition
    from subagents.core.orchestration.intent_contract import parse_semantic_intent

    parsed = parse_semantic_intent(
        {"summary": "Create a SUP ticket", "effect": "mutation", "allowed_tools": ["ticket_create"],
         "forbidden_tools": [], "allowed_arguments": {"project_key": ["SUP"],
                                                      "description": ["a new lab VM with the ci-build profile"]},
         "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False},
        agent=load_agent_definition("subagents/agents/jira-specialist.md"), user_request=REQUEST)
    assert parsed is not None
    assert parsed.allowed_arguments == {"project_key": ["SUP"]}


class _Provider:
    def __init__(self):
        self.calls = []

    async def call_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return {"ok": True}


def _gateway_decision(arguments):
    approvals = []

    def approval_creator(*args, **kwargs):
        approvals.append(kwargs or args)
        return {"id": "approval-1"}

    tool = dict(get_tool("ticket_create"))
    tool.pop("policy_resolver", None)   # the provider preflight is not under test here
    provider = _Provider()
    gateway = ToolGateway(approval_creator=approval_creator, mcp=provider,
                          tool_lookup=lambda name: tool if name == "ticket_create" else get_tool(name))
    result = asyncio.run(gateway.execute(AGENT, REQUEST, "ticket_create", arguments))
    return result, approvals, provider.calls


@pytest.mark.parametrize("arguments", [
    {"project_key": "SUP", "summary": "Proxmox VM creation", "description": "a new lab VM with the ci-build profile"},
    {"project_key": "SUP", "summary": "Proxmox VM creation"},
])
def test_the_users_own_words_reach_the_approval(arguments):
    result, approvals, calls = _gateway_decision(arguments)
    assert result["decision_code"] != "grounding_failed", result.get("error")
    assert calls == []   # a change never runs before its approval


@pytest.mark.parametrize("arguments", [
    # Invented content (the live 16 Dec shape) is refused before any approval.
    {"project_key": "SUP", "summary": "Proxmox VM creation",
     "description": "Onboarding follow-up for the janus demo rehearsal"},
    # A description whose words are reordered or changed is not the user's text.
    {"project_key": "SUP", "summary": "Proxmox VM creation", "description": "hummingbird node lab VM"},
])
def test_invented_details_are_refused_before_any_approval(arguments):
    result, approvals, calls = _gateway_decision(arguments)
    assert (result["status"], result["decision_code"]) == ("denied", "grounding_failed")
    assert approvals == [] and calls == []
