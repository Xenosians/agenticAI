"""Specialist model generations run with the disclosed catalog's call rules in scope (17 Dec 2026).

``AgentRuntime`` opens ``plan_constraint.specialist_call(capability_catalog)`` around every proposal generation:
the specialist's first try and the hub model's second try after a parse failure or a refused call. Outside that scope
no specialist rules are active. The ``hub_specialist_constraint`` setting can turn the rules off.
"""
import asyncio
import json
from pathlib import Path

from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentTask, SemanticIntent
from subagents.core.orchestration.runtime import AgentRuntime
from subagents.llm.runtime.plan_constraint import current_specialist

AGENTS = Path(__file__).resolve().parents[5] / "subagents/agents"
ACCOUNT_VALID = json.dumps([{"name": "account_status", "arguments": {"user_id": "jdoe"}}])
SUMMARY = "Janus demo rehearsal: the VPN does not work for me since this morning"
REQUEST = f'Create a Jira ticket in project SUP with summary "{SUMMARY}".'
JIRA_VALID = json.dumps([{"name": "ticket_create", "arguments": {"project_key": "SUP", "summary": SUMMARY}}])
JIRA_INVENTED = json.dumps([{
    "name": "ticket_create",
    "arguments": {"project_key": "SUP", "summary": SUMMARY, "ticket_type": "VPN"},
}])
JIRA_LOOPING = '[{"arguments":{"project_key":"SUP","summary":"Janus (Janus (Janus'


class Inference:
    def __init__(self, answers):
        self.answers = dict(answers)
        self.model_keys = []
        self.rules = []

    async def generate(self, *, model_key, messages, max_new_tokens, priority, stage, repair_of=None):
        self.model_keys.append(model_key)
        self.rules.append(current_specialist())
        return self.answers[model_key]


class Gateway:
    def __init__(self):
        self.calls = []

    async def execute(self, agent, user_input, tool_name, arguments):
        self.calls.append((tool_name, dict(arguments)))
        return {"ok": True, "status": "success", "decision_code": "success", "result": {}}


def jira_intent():
    return SemanticIntent(
        summary="Create a SUP ticket",
        effect="mutation",
        allowed_tools=["ticket_create"],
        allowed_arguments={"project_key": ["SUP"]},
        forbidden_tools=[],
        forbidden_arguments={},
        max_tool_calls=1,
        clarification_required=False,
    )


def run(agent_name, answers, *, fallback_model_key=None, specialist_constraint=True,
        user_request="Check account status for jdoe.", semantic_intent=None):
    registry = AgentRegistry()
    registry.register_many(load_agent_directory(AGENTS))
    specialist = registry.get(agent_name).model
    inference = Inference({key.replace("<specialist>", specialist): value for key, value in answers.items()})
    gateway = Gateway()
    runtime = AgentRuntime(
        agent_registry=registry,
        inference=inference,
        tool_gateway=gateway,
        fallback_model_key=fallback_model_key,
        specialist_constraint=specialist_constraint,
    )
    task = AgentTask(
        task_id="t-specialist-constraint",
        agent_name=agent_name,
        user_request=user_request,
        semantic_intent=semantic_intent,
    )
    return asyncio.run(runtime.run(task)), inference, gateway, specialist


def test_a_specialist_generation_runs_with_the_disclosed_catalog_rules():
    result, inference, gateway, specialist = run(
        "account-specialist", {"<specialist>": ACCOUNT_VALID},
    )
    assert result.status == "success" and gateway.calls[0][0] == "account_status"
    assert inference.model_keys == [specialist]
    [rules] = inference.rules
    assert rules is not None
    tools = {tool.name: tool for tool in rules.tools}
    assert b"account_status" in tools
    arguments = {argument.name: argument for argument in tools[b"account_status"].arguments}
    assert arguments[b"user_id"].kind == "str"
    assert current_specialist() is None


def test_the_setting_turns_the_specialist_rules_off():
    result, inference, gateway, specialist = run(
        "account-specialist", {"<specialist>": ACCOUNT_VALID}, specialist_constraint=False,
    )
    assert result.status == "success"
    assert inference.rules == [None]
    assert current_specialist() is None


def test_a_runtime_built_without_the_setting_leaves_specialists_unconstrained():
    """Off by default: on the Jira held-out set the rules scored 29/40 against 32/40 without them."""
    registry = AgentRegistry()
    registry.register_many(load_agent_directory(AGENTS))
    specialist = registry.get("account-specialist").model
    inference = Inference({specialist: ACCOUNT_VALID})
    runtime = AgentRuntime(agent_registry=registry, inference=inference, tool_gateway=Gateway())
    task = AgentTask(task_id="t-default-off", agent_name="account-specialist",
                     user_request="Check account status for jdoe.")
    result = asyncio.run(runtime.run(task))
    assert result.status == "success"
    assert inference.rules == [None]


def test_the_parse_failure_hub_try_also_runs_with_the_specialist_rules():
    result, inference, gateway, specialist = run(
        "jira-specialist",
        {"<specialist>": JIRA_LOOPING, "hub-main": JIRA_VALID},
        fallback_model_key="hub-main",
        user_request=REQUEST,
        semantic_intent=jira_intent(),
    )
    assert inference.model_keys == [specialist, "hub-main"]
    assert all(rules is not None for rules in inference.rules)
    assert [rule for rule in inference.rules[0].tools if rule.name == b"ticket_create"]
    assert result.status == "success"
    assert result.specialist_fallback["outcome_code"] == "tool_parse_error"
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY})]
    assert current_specialist() is None


def test_the_refused_call_hub_try_also_runs_with_the_specialist_rules():
    result, inference, gateway, specialist = run(
        "jira-specialist",
        {"<specialist>": JIRA_INVENTED, "hub-main": JIRA_VALID},
        fallback_model_key="hub-main",
        user_request=REQUEST,
        semantic_intent=jira_intent(),
    )
    assert inference.model_keys == [specialist, "hub-main"]
    assert all(rules is not None for rules in inference.rules)
    assert result.status == "success"
    assert result.specialist_fallback["outcome_code"] == "semantic_argument_unbound"
    assert gateway.calls == [("ticket_create", {"project_key": "SUP", "summary": SUMMARY})]
    assert current_specialist() is None
