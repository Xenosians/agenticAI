"""A reviewed workflow runs exactly the owner's plan, never a model re-derivation.

The saved workflow already names every operation, order, dependency and target.
The Hub builds that plan from the contract and trusted metadata; the model still
runs inside each specialist, and every step keeps its semantic guard, policy and
approval. These tests use registered metadata only: no transport, provider or
tool is started.
"""
import asyncio
from copy import deepcopy
import json

import pytest

from agent.requested_workflow import RequestedWorkflowContract, reviewed_workflow_plan
from services.extensions.context import execution_profile
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentDefinition, AgentResult, SemanticIntent, SpecialistRequest
from subagents.core.orchestration.orchestrator import Orchestrator
from subagents.core.orchestration.router import LLMRouter
from subagents.llm.runtime.stages import InferenceStage


REQUEST = (
    "Create account given name Mvp family name Test, then after success create a Jira "
    "ticket in SUP for this account."
)


@pytest.fixture
def registry():
    value = AgentRegistry()
    for agent, tools in (("account-specialist", ["account_create", "account_status"]),
                         ("jira-specialist", ["ticket_create", "ticket_get"])):
        value.register(AgentDefinition(name=agent, description=agent, model="isolated", tools=tools))
    return value


def contract():
    return RequestedWorkflowContract.model_validate({"version": 1, "steps": [
        {"id": "identity", "capability": "account_create", "grounded_arguments": {
            "given_name": ["Mvp"], "family_name": ["Test"],
        }, "after_success_of": None},
        {"id": "issue", "capability": "ticket_create", "grounded_arguments": {
            "project_key": ["SUP"],
        }, "after_success_of": "identity"},
    ]})


class Inference:
    """Fails if routing asks the model to plan a reviewed workflow."""

    def __init__(self, responses=()):
        self.responses, self.calls = list(responses), []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            pytest.fail("A reviewed workflow must not need a routing generation.")
        return self.responses[len(self.calls) - 1]


class Runtime:
    def __init__(self, registry):
        self.agent_registry, self.tasks = registry, []

    async def run(self, task):
        self.tasks.append(task)
        return AgentResult(task_id=task.task_id, agent_name=task.agent_name,
                           status="approval_required", proposed_tool="account_create",
                           approval_id="isolated-exact-proposal")


class Primary:
    async def respond(self, *args, **kwargs):
        pytest.fail("A reviewed workflow must not become a plain chat answer.")


def test_the_plan_is_the_contract_and_no_generation_runs(registry):
    inference = Inference()
    runtime = Runtime(registry)
    hub = Orchestrator(LLMRouter(registry, inference, "isolated", strict_contract=True),
                       runtime, Primary(), require_semantic_intent=True)

    result = asyncio.run(hub.run(REQUEST, workflow_contract=contract()))

    assert result.status == "approval_required"
    assert inference.calls == []
    assert len(runtime.tasks) == 1
    first = runtime.tasks[0]
    assert first.semantic_intent.allowed_tools == ["account_create"]
    assert first.semantic_intent.allowed_arguments == {"given_name": ["Mvp"], "family_name": ["Test"]}
    assert first.context["requested_workflow_step"] == contract().steps[0]
    assert first.semantic_intent.effect == "mutation"
    pending = getattr(result, "_pending_onboarding")["ticket"]
    assert pending["agent_name"] == "jira-specialist"
    assert pending["semantic_intent"]["allowed_tools"] == ["ticket_create"]
    assert pending["semantic_intent"]["allowed_arguments"] == {"project_key": ["SUP"]}
    # The durable continuation names the specialist that carried the source step.
    assert pending["after_success_of"] == "account-specialist"


@pytest.mark.parametrize("bad", [
    # A target field the capability does not declare.
    {"version": 1, "steps": [
        {"id": "identity", "capability": "account_create",
         "grounded_arguments": {"invented": ["x"]}, "after_success_of": None}]},
    # A capability no registered specialist owns.
    {"version": 1, "steps": [
        {"id": "identity", "capability": "not_a_capability",
         "grounded_arguments": {}, "after_success_of": None}]},
    # A dependency the source capability never declared as its successor.
    {"version": 1, "steps": [
        {"id": "issue", "capability": "ticket_create", "grounded_arguments": {"project_key": ["SUP"]},
         "after_success_of": None},
        {"id": "identity", "capability": "account_create",
         "grounded_arguments": {"given_name": ["Mvp"]}, "after_success_of": "issue"}]},
    # Two steps one specialist would have to carry: not supported by the runtime.
    {"version": 1, "steps": [
        {"id": "identity", "capability": "account_create",
         "grounded_arguments": {"given_name": ["Mvp"]}, "after_success_of": None},
        {"id": "status", "capability": "account_status",
         "grounded_arguments": {"user_id": ["Mvp"]}, "after_success_of": None}]},
])
def test_a_contract_the_runtime_cannot_carry_is_refused_before_dispatch(registry, bad):
    inference = Inference()
    runtime = Runtime(registry)
    hub = Orchestrator(LLMRouter(registry, inference, "isolated", strict_contract=True),
                       runtime, Primary(), require_semantic_intent=True)

    result = asyncio.run(hub.run(REQUEST, workflow_contract=bad))

    assert result.status == "error"
    assert result.routes == [] and result.results == []
    assert "No action was executed" in result.answer
    assert runtime.tasks == []
    assert inference.calls == []


def test_custom_router_cannot_bypass_completeness_check(registry):
    class Router:
        async def route(self, *args, **kwargs):
            return [SpecialistRequest(
                agent_name="account-specialist", instructions="Create requested account.",
                semantic_intent=SemanticIntent(summary="Create requested account.", effect="mutation",
                    allowed_tools=["account_create"], allowed_arguments={
                        "given_name": ["Mvp"], "family_name": ["Test"],
                    }),
            )]
    runtime = Runtime(registry)
    result = asyncio.run(Orchestrator(Router(), runtime, Primary()).run(REQUEST, workflow_contract=contract()))
    assert result.status == "error"
    assert not runtime.tasks


def test_legacy_router_cannot_silently_drop_reviewed_contract(registry):
    class Legacy:
        async def route(self, text):
            pytest.fail("A contract-ignorant router must fail before generation.")
    runtime = Runtime(registry)
    result = asyncio.run(Orchestrator(Legacy(), runtime, Primary()).run(REQUEST, workflow_contract=contract()))
    assert result.status == "error"
    assert not runtime.tasks


def test_without_contract_legitimate_account_only_request_remains_compatible(registry):
    rows = [{"agent": "account-specialist", "instructions": "Perform the requested operation.", "intent": {
        "summary": "Perform the requested operation.", "effect": "mutation",
        "allowed_tools": ["account_create"],
        "allowed_arguments": {"given_name": ["Mvp"], "family_name": ["Test"]},
        "forbidden_tools": [], "forbidden_arguments": {},
        "max_tool_calls": 1, "clarification_required": False,
    }}]
    inference = Inference([json.dumps({"delegations": rows})])
    runtime = Runtime(registry)
    hub = Orchestrator(LLMRouter(registry, inference, "isolated", strict_contract=True), runtime, Primary())
    result = asyncio.run(hub.run("Create account given name Mvp family name Test."))
    assert result.status == "approval_required"
    assert len(runtime.tasks) == 1 and len(inference.calls) == 1


def test_one_capability_with_two_owners_uses_the_first_registered_owner(registry):
    registry.register(AgentDefinition(name="ticket-specialist", description="ticket-specialist",
                                      model="isolated", tools=["ticket_create", "ticket_get"]))
    runtime = Runtime(registry)
    hub = Orchestrator(LLMRouter(registry, Inference(), "isolated", strict_contract=True),
                       runtime, Primary(), require_semantic_intent=True)

    result = asyncio.run(hub.run(REQUEST, workflow_contract=contract()))

    assert getattr(result, "_pending_onboarding")["ticket"]["agent_name"] == "jira-specialist"


def test_a_provider_neutral_only_deployment_uses_its_only_owner():
    neutral = AgentRegistry()
    neutral.register(AgentDefinition(name="account-specialist", description="account", model="isolated",
                                     tools=["account_create"]))
    neutral.register(AgentDefinition(name="ticket-specialist", description="ticket", model="isolated",
                                     tools=["ticket_create"]))
    runtime = Runtime(neutral)
    hub = Orchestrator(LLMRouter(neutral, Inference(), "isolated", strict_contract=True),
                       runtime, Primary(), require_semantic_intent=True)

    result = asyncio.run(hub.run(REQUEST, workflow_contract=contract()))

    assert getattr(result, "_pending_onboarding")["ticket"]["agent_name"] == "ticket-specialist"


def test_the_reviewed_plan_keeps_targets_an_ordinary_router_would_lose(registry):
    # The live 6 Dec failure: the run message did not repeat the reviewed target,
    # so the model's plan omitted it and validation refused the whole run.
    plain = RequestedWorkflowContract.model_validate({"version": 1, "steps": [
        {"id": "status", "capability": "account_status", "grounded_arguments": {"user_id": ["jdoe"]},
         "after_success_of": None},
    ]})
    plan, _ = reviewed_workflow_plan(plain, registry)
    assert plan[0].semantic_intent.allowed_arguments == {"user_id": ["jdoe"]}
    assert plan[0].instructions == "Reviewed workflow step status: account status for user id jdoe."


def test_caller_cannot_change_nested_reviewed_scope_during_routing(registry):
    original = contract()

    class Router:
        async def route(self, request, *, workflow_contract, **kwargs):
            original.steps.pop()
            # Return an account-only proposal matching the caller's now-mutated
            # object. The orchestrator must still require its initial snapshot.
            return [SpecialistRequest(
                agent_name="account-specialist", instructions="Create requested account.",
                semantic_intent=SemanticIntent(summary="Create requested account.", effect="mutation",
                    allowed_tools=["account_create"], allowed_arguments={
                        "given_name": ["Mvp"], "family_name": ["Test"],
                    }),
            )]

    runtime = Runtime(registry)
    result = asyncio.run(Orchestrator(Router(), runtime, Primary()).run(REQUEST, workflow_contract=original))
    assert len(original.steps) == 1
    assert result.status == "error"
    assert not runtime.tasks
