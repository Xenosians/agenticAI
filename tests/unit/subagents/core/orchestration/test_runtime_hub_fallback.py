"""A specialist whose output cannot be parsed gets one second try on the hub model.

Live, 16 Dec 2026 07:0x WIB: the jira specialist (a small trained model, greedy decoding) copied a quoted ticket
summary, repeated part of it until its 256-token budget ran out, and never closed the JSON array. The job failed with
`tool_parse_error` and no proposal; the old live logs hold 14 such failures across four specialists. Greedy decoding
repeats the same text on every retry, so a retry on the same model cannot help.

The second try runs the same messages on the hub model. Its call is checked exactly like the specialist's (binding,
SemanticGuard, ToolGateway). The specialist's own failure stays on the result (`specialist_fallback`) and the
canary still sees it, so a regressed promoted model is still rolled back; the step's provenance is cleared because
the hub, not the watched model, wrote the call.
"""
import asyncio

from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentTask
from subagents.core.orchestration.runtime import AgentRuntime

LOOPING = '[{"arguments":{"user_id":"jdoe (jdoe (jdoe (jdoe (jdoe (jdoe'
VALID = '[{"name":"account_status","arguments":{"user_id":"jdoe"}}]'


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
        return {"ok": True, "status": "success", "decision_code": "success",
                "result": {"ok": True, "user_id": "jdoe", "enabled": True, "locked": False}}


def run(answers, fallback_model_key="hub-main"):
    registry = AgentRegistry()
    registry.register_many(load_agent_directory("subagents/agents"))
    specialist = registry.get("account-specialist").model
    inference, gateway = Inference({key.replace("<specialist>", specialist): value for key, value in answers.items()}), Gateway()
    runtime = AgentRuntime(agent_registry=registry, inference=inference, tool_gateway=gateway,
                           fallback_model_key=fallback_model_key)
    task = AgentTask(task_id="t-fallback", agent_name="account-specialist", user_request="Check jdoe.")
    return asyncio.run(runtime.run(task)), inference, gateway, specialist


def test_an_unparseable_specialist_answer_is_retried_once_on_the_hub_and_checked_as_usual():
    result, inference, gateway, specialist = run({"<specialist>": LOOPING, "hub-main": VALID})
    assert specialist != "hub-main"
    assert inference.calls == [specialist, "hub-main"]
    assert (result.status, result.outcome_code, result.proposed_tool) == ("success", "success", "account_status")
    assert gateway.calls == [("account_status", {"user_id": "jdoe"})]
    # The specialist's own failure is kept for its canary; the call came from the hub, not the watched model.
    assert result.specialist_fallback == {"model_key": specialist, "outcome_code": "tool_parse_error"}
    assert result.raw_model_output is None


def test_when_the_hub_fails_too_the_specialists_failure_is_the_result_and_nothing_runs():
    result, inference, gateway, specialist = run({"<specialist>": LOOPING, "hub-main": "not json either"})
    assert inference.calls == [specialist, "hub-main"]
    assert (result.status, result.outcome_code) == ("error", "tool_parse_error")
    assert result.raw_model_output == LOOPING
    assert result.specialist_fallback is None and gateway.calls == []


def test_no_second_try_when_the_specialist_already_runs_on_the_hub_or_no_fallback_is_set():
    result, inference, gateway, specialist = run({"<specialist>": LOOPING, "hub-main": VALID}, fallback_model_key=None)
    assert inference.calls == [specialist]
    assert result.outcome_code == "tool_parse_error" and gateway.calls == []
    result, inference, gateway, specialist = run({"<specialist>": LOOPING}, fallback_model_key=specialist)
    assert inference.calls == [specialist] and result.outcome_code == "tool_parse_error"


def test_a_refusal_in_words_is_never_retried():
    refusal = "I can't do that: passwords are never revealed."
    result, inference, gateway, specialist = run({"<specialist>": refusal, "hub-main": VALID})
    assert inference.calls == [specialist]
    assert (result.status, result.outcome_code) == ("denied", "worker_refused") and gateway.calls == []


def test_the_canary_still_counts_the_specialists_failure_when_the_hub_saved_the_step():
    from learning.continual.automation.service import specialist_step_outcomes
    from subagents.core.definitions.types import AgentResult

    saved = AgentResult(task_id="t", agent_name="account-specialist", status="success", outcome_code="success",
                        execution_provenance=None,
                        specialist_fallback={"model_key": "account-auto-1", "outcome_code": "tool_parse_error"})
    plain = AgentResult(task_id="t", agent_name="account-specialist", status="success", outcome_code="success",
                        execution_provenance={"model_key": "account-auto-1"})
    assert specialist_step_outcomes([saved, plain]) == [
        ("account-specialist", "account-auto-1", "tool_parse_error"),
        ("account-specialist", "account-auto-1", "success"),
    ]
