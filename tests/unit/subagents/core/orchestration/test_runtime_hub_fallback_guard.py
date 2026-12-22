"""A specialist call the checks refuse for what the model made up gets the same one hub try (FR-148, slice 2).

Live, 16 Dec 2026 09:0x WIB: asked to create a ticket with a quoted summary, the jira specialist wrote valid JSON
but cut the summary short and invented `ticket_type: "VPN"` and a description. SemanticGuard refused it
(`semantic_argument_unbound`), correctly, and the job failed. That day it failed 4 of 5 create proposals (3 loops
that never closed the JSON, now retried on the hub, and this invention).

The second try is the same messages on the hub model, and its call passes binding, defaults and SemanticGuard
again, then the gateway, policy and approval. Only refusals that say the model wrote something the contract did not
allow (the canary's model-attributable codes) are retried; a refusal of the contract itself (a clarification, an
effect mismatch) is not. The specialist's own failure is kept for its canary either way.
"""
import asyncio
import json
from pathlib import Path

from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentTask, SemanticIntent
from subagents.core.orchestration.runtime import AgentRuntime

AGENTS = Path(__file__).resolve().parents[5] / "subagents/agents"
SUMMARY = "Janus demo rehearsal: the VPN does not work for me since this morning"
REQUEST = f'Create a Jira ticket in project SUP with summary "{SUMMARY}".'


def call(**arguments):
    return json.dumps([{"name": "ticket_create", "arguments": arguments}])


# The live shape: summary cut short, a ticket type and a description nobody asked for.
INVENTED = call(project_key="SUP", summary="Janus demo rehearsal", ticket_type="VPN",
                description="Onboarding follow-up for janus demo rehearsal")
VALID = call(project_key="SUP", summary=SUMMARY)
HUB_INVENTS_TOO = call(project_key="SUP", summary=SUMMARY, ticket_type="Bug")


class Inference:
    def __init__(self, answers):
        self.answers, self.calls = dict(answers), []

    async def generate(self, *, model_key, messages, max_new_tokens, priority, stage, repair_of=None):
        self.calls.append(model_key)
        return self.answers[model_key]


class Gateway:
    def __init__(self):
        self.calls = []

    async def execute(self, agent, user_input, tool_name, arguments):
        self.calls.append((tool_name, dict(arguments)))
        return {"ok": False, "status": "approval_required", "decision_code": "approval_required",
                "approval_id": "approval-1", "approval_arguments": dict(arguments)}


def intent(**overrides):
    values = {"summary": "Create a SUP ticket", "effect": "mutation", "allowed_tools": ["ticket_create"],
              "allowed_arguments": {"project_key": ["SUP"]}, "forbidden_tools": [], "forbidden_arguments": {},
              "max_tool_calls": 1, "clarification_required": False}
    values.update(overrides)
    return SemanticIntent(**values)


def run(answers, contract=None, fallback_model_key="hub-main"):
    registry = AgentRegistry()
    registry.register_many(load_agent_directory(AGENTS))
    specialist = registry.get("jira-specialist").model
    inference = Inference({key.replace("<specialist>", specialist): value for key, value in answers.items()})
    gateway = Gateway()
    runtime = AgentRuntime(agent_registry=registry, inference=inference, tool_gateway=gateway,  # type: ignore[arg-type]
                           fallback_model_key=fallback_model_key)
    task = AgentTask(task_id="t-guard-fallback", agent_name="jira-specialist", user_request=REQUEST,
                     semantic_intent=contract or intent())
    return asyncio.run(runtime.run(task)), inference, gateway, specialist


def test_a_call_with_a_value_nobody_asked_for_gets_one_hub_try_checked_again():
    result, inference, gateway, specialist = run({"<specialist>": INVENTED, "hub-main": VALID})
    assert specialist != "hub-main"
    assert inference.calls == [specialist, "hub-main"]
    assert (result.status, result.proposed_tool) == ("approval_required", "ticket_create")
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY})]
    assert result.specialist_fallback == {"model_key": specialist, "outcome_code": "semantic_argument_unbound"}


def test_the_hubs_call_passes_the_same_guard_so_its_own_invention_is_refused_too():
    result, inference, gateway, specialist = run({"<specialist>": INVENTED, "hub-main": HUB_INVENTS_TOO})
    assert inference.calls == [specialist, "hub-main"]
    # The specialist's refusal is the result; nothing reached the gateway.
    assert (result.status, result.outcome_code) == ("error", "semantic_argument_unbound")
    assert result.proposed_arguments["ticket_type"] == "VPN"
    assert result.specialist_fallback is None and gateway.calls == []


def test_a_refusal_of_the_contract_itself_is_not_retried():
    result, inference, gateway, specialist = run({"<specialist>": VALID, "hub-main": VALID},
                                                 contract=intent(clarification_required=True))
    assert inference.calls == [specialist]
    assert result.outcome_code == "semantic_clarification_required" and gateway.calls == []


def test_no_hub_try_without_a_fallback_model():
    result, inference, gateway, specialist = run({"<specialist>": INVENTED}, fallback_model_key=None)
    assert inference.calls == [specialist]
    assert result.outcome_code == "semantic_argument_unbound" and gateway.calls == []


def test_a_good_specialist_call_never_asks_the_hub():
    result, inference, gateway, specialist = run({"<specialist>": VALID, "hub-main": HUB_INVENTS_TOO})
    assert inference.calls == [specialist]
    assert result.status == "approval_required" and result.specialist_fallback is None
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY})]


def test_two_calls_where_one_was_asked_get_the_same_one_hub_try():
    two = json.dumps(json.loads(VALID) * 2)
    result, inference, gateway, specialist = run({"<specialist>": two, "hub-main": VALID})
    assert inference.calls == [specialist, "hub-main"]
    assert result.status == "approval_required"
    assert result.specialist_fallback == {"model_key": specialist, "outcome_code": "invalid_tool_call_count"}
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY})]


def test_only_one_hub_try_per_step_even_when_its_call_is_refused():
    loop = '[{"arguments":{"project_key":"SUP","summary":"Janus (Janus (Janus (Janus'
    result, inference, gateway, specialist = run({"<specialist>": loop, "hub-main": HUB_INVENTS_TOO})
    # The parse failure used the step's one hub try; the hub's refused call is not retried again.
    assert inference.calls == [specialist, "hub-main"]
    assert (result.status, result.outcome_code) == ("error", "semantic_argument_unbound")
    assert gateway.calls == []


# 22 Dec 2026: a ticket's description became quoted free text (the user's own words, checked as words) instead of a
# grounded target. An invented description is still the model making something up, so it is refused before the
# gateway, exactly as the gateway would refuse it, and gets the same one hub try as an invented target.
INVENTS_DESCRIPTION_ONLY = call(project_key="SUP", summary=SUMMARY,
                                description="Onboarding follow-up for janus demo rehearsal")
USERS_WORDS = "the VPN does not work for me since this morning"


def test_an_invented_description_is_refused_before_the_gateway_and_gets_the_same_hub_try():
    result, inference, gateway, specialist = run({"<specialist>": INVENTS_DESCRIPTION_ONLY, "hub-main": VALID})
    assert inference.calls == [specialist, "hub-main"]
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY})]
    assert result.specialist_fallback == {"model_key": specialist, "outcome_code": "grounding_failed"}


def test_a_description_in_the_users_own_words_reaches_the_gateway_without_a_hub_try():
    words = call(project_key="SUP", summary=SUMMARY, description=USERS_WORDS)
    result, inference, gateway, specialist = run({"<specialist>": words, "hub-main": HUB_INVENTS_TOO})
    assert inference.calls == [specialist]
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY, "description": USERS_WORDS})]
    assert result.specialist_fallback is None
