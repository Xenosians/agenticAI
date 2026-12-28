"""The run graph is fed by the real pipeline (services/run_graph.py): router, orchestrator, specialist runtime, intent
check, gateway, MCP client and the approval routes. Only the model's text and the provider sessions are stand-ins."""
import asyncio
import importlib
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agent.approval_store import ApprovalStore
from agent.approvals import ApprovalManager
from agent.mcp_client import MCPRuntime
from agent.requested_workflow import RequestedWorkflowContract
from api import extensions
from services import run_graph
from services.extensions import anthropic, transport
from services.extensions.context import execution_profile
from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import HubResult, SemanticIntent, SpecialistRequest
from subagents.core.orchestration import orchestrator as orchestrator_module
from subagents.core.orchestration.candidate_selector import Candidate, CandidateSet
from subagents.core.orchestration.orchestrator import Orchestrator
from subagents.core.orchestration.router import LLMRouter, RoutingContractError
from subagents.core.orchestration.runtime import AgentRuntime
from subagents.core.orchestration.target_resolution import GuestRecord
from subagents.core.tooling.gateway import ToolGateway
from subagents.llm.runtime.base import GenerationOutput
from subagents.llm.runtime.inference import InferenceCoordinator
from subagents.llm.runtime.observability import CudaMemorySnapshot
from subagents.llm.runtime.scheduler import GpuScheduler
from subagents.llm.runtime.stages import InferenceStage

ROOT = Path(__file__).resolve().parents[3]
JOB, OWNER, APPROVAL = "a" * 32, "owner-one", "1a2b3c4d"
REQUEST = "Check account status for alice"
ACCOUNT = {"ok": True, "status": "success", "user_id": "alice", "enabled": True, "locked": False}


def traced(tmp_path, work):
    """Run ``work`` as one traced job; its stored row and its result."""
    async def job():
        with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
            return await work()

    result = asyncio.run(job())
    [row] = run_graph.read_traces(tmp_path, OWNER)
    return row, result


def nodes(row):
    return [span["node"] for span in row["spans"]]


def edges(row):
    return {(edge["source"], edge["target"]) for edge in row["edges"]}


class Session:
    """The MCP session behind the real client: one structured answer for every call, or an exception."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def call_tool(self, name, arguments, meta=None):
        self.calls.append((name, arguments))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return SimpleNamespace(is_error=False, structured_content=self.answer)


def mcp(answer):
    runtime = MCPRuntime()
    runtime._client = Session(answer)
    return runtime


class Models:
    """The local model manager: scripted text with exact token counts."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def exists(self, model_key):
        return True

    def is_loaded(self, model_key):
        return True

    def generate_observed(self, *, model_key, messages, max_new_tokens):
        return GenerationOutput(text=self.answers.pop(0), generated_tokens=12, input_tokens=340)


def no_memory():
    return CudaMemorySnapshot(available=False, device_index=None, device_name=None, free_bytes=None,
                              total_bytes=None, allocated_bytes=None, reserved_bytes=None)


def coordinator(*answers):
    return InferenceCoordinator(Models(*answers), GpuScheduler(), no_memory, lambda metric: None)


@pytest.fixture
def registry(monkeypatch):
    from mcp_server import register_capability_signatures
    from tools import runtime_schema
    monkeypatch.setattr(runtime_schema, "_SCHEMAS", {})
    register_capability_signatures()
    agents = AgentRegistry()
    agents.register_many(load_agent_directory(ROOT / "subagents/agents"))
    return agents


class Selector:
    def select(self, request, registry):
        return CandidateSet((Candidate("account-specialist", ("account_status",)),), confidence=1)


class Primary:
    async def respond(self, request, *, context=None):
        return "Hello."

    async def synthesize(self, request, results, *, context=None):
        return "alice is enabled and not locked."


def plan(value="alice", **changes):
    intent = {"summary": "Check account status", "effect": "read", "allowed_tools": ["account_status"],
              "forbidden_tools": [], "allowed_arguments": {"user_id": [value]}, "forbidden_arguments": {},
              "max_tool_calls": 1, "clarification_required": False, **changes}
    return json.dumps({"delegations": [{"agent": "account-specialist", "instructions": REQUEST, "intent": intent}]})


CALL = json.dumps([{"name": "account_status", "arguments": {"user_id": "alice"}}])


def hub(registry, *answers, session=ACCOUNT):
    inference = coordinator(*answers)
    router = LLMRouter(registry, inference, "hub-main", strict_contract=True, max_new_tokens=512,
                       router_prompt_profile="compact", candidate_selector=Selector())
    runtime = AgentRuntime(agent_registry=registry, inference=inference,
                           tool_gateway=ToolGateway(approval_creator=None, mcp=mcp(session)))
    return Orchestrator(router=router, runtime=runtime, primary_assistant=Primary(), require_semantic_intent=True)


def test_a_read_records_every_node_it_passed_and_what_each_decided(tmp_path, registry):
    row, result = traced(tmp_path, lambda: hub(registry, plan(), CALL).run(REQUEST))
    assert (result.status, result.answer) == ("success", "alice is enabled and not locked.")
    assert nodes(row) == ["calculator", "selector", "router", "target_resolution", "specialist", "specialist",
                          "semantic_guard", "gateway", "tool", "synthesis"]
    calculator, selector, router, lookup, specialist, generation, guard, gateway, tool, synthesis = row["spans"]
    assert calculator["outcome"] == "not_a_calculation" and lookup["outcome"] == "not_needed"
    assert (selector["candidates"], selector["capabilities"], selector["fallback"]) == (1, 1, False)
    assert (router["model"], router["provider"], router["input_tokens"], router["output_tokens"]) == (
        "hub-main", "local", 340, 12) and "estimated" not in router
    assert (specialist["agent"], specialist["tool"], specialist["status"]) == (
        "account-specialist", "account_status", "success")
    assert {generation["parent_id"], guard["parent_id"], gateway["parent_id"]} == {specialist["span_id"]}
    assert (gateway["status"], gateway["decision"], gateway["approval_required"]) == ("success", "success", False)
    assert (tool["parent_id"], tool["tool"], tool["status"]) == (gateway["span_id"], "account_status", "success")
    assert synthesis["duration_ms"] is not None and synthesis["status"] == "success"
    assert {("selector", "router"), ("router", "target_resolution"), ("specialist", "semantic_guard"),
            ("gateway", "tool"), ("tool", "synthesis")} <= edges(row)
    assert "alice" not in json.dumps(row)


def test_an_exact_calculation_ends_before_any_model(tmp_path, registry):
    row, result = traced(tmp_path, lambda: hub(registry).run("What is 15% of 64 GB?"))
    assert result.status == "success" and nodes(row) == ["calculator"]
    assert row["spans"][0]["outcome"] == "percentage_of"


@pytest.mark.parametrize("first, reason", [
    ('{"delegations": [{"agent": "nobody"}]}', "trusted_contract_rejected"),
    (plan(allowed_arguments={}), "required_value_unbound"),
    (plan(clarification_required=True), "question_not_needed"),
])
def test_a_repair_says_why_it_was_needed(tmp_path, registry, first, reason):
    row, result = traced(tmp_path, lambda: hub(registry, first, plan(), CALL).run(REQUEST))
    assert result.status == "success"
    repairs = [span for span in row["spans"] if span["node"] == "repair"]
    assert repairs[0]["reason"] == reason and repairs[-1]["model"] == "hub-main"
    assert ("router", "repair") in edges(row) and ("repair", "target_resolution") in edges(row)


class Planned:
    def __init__(self, plan):
        self.plan = plan

    async def route_with_repair(self, request, *, context=None, workflow_contract=None):
        if isinstance(self.plan, Exception):
            raise self.plan
        return list(self.plan)


class NoSpecialist:
    async def run(self, task):
        raise AssertionError("this request ends before any specialist")


def planned(delegations):
    return Orchestrator(router=Planned(delegations), runtime=NoSpecialist(), primary_assistant=Primary(),
                        require_semantic_intent=True)


def test_a_conversation_is_written_without_a_specialist(tmp_path):
    row, result = traced(tmp_path, lambda: planned([]).run("hello there"))
    assert result.answer == "Hello." and nodes(row) == ["calculator", "synthesis"]
    assert row["spans"][1]["outcome"] == "conversation" and row["spans"][1]["duration_ms"] is not None


def test_a_reviewed_workflow_shows_that_no_model_planned_it(tmp_path, registry):
    contract = RequestedWorkflowContract.model_validate({"version": 1, "steps": [
        {"id": "status", "capability": "account_status", "grounded_arguments": {"user_id": ["alice"]},
         "after_success_of": None}]})
    row, result = traced(tmp_path, lambda: hub(registry, CALL).run(REQUEST, workflow_contract=contract))
    assert result.status == "success"
    assert nodes(row)[:3] == ["router", "target_resolution", "specialist"]
    assert row["spans"][0]["outcome"] == "reviewed_workflow" and "model" not in row["spans"][0]


@pytest.mark.parametrize("fails", [False, True])
def test_a_job_is_traced_from_its_request_to_its_answer(tmp_path, monkeypatch, fails):
    app_module = importlib.import_module("api.app")
    from services.extensions.service import extension_store
    monkeypatch.setenv("EXTENSION_STORAGE_ROOT", str(tmp_path / "extensions"))
    extension_store.cache_clear()

    class Hub:
        async def run(self, message, **kwargs):
            run_graph.record("calculator", outcome="not_a_calculation")
            if fails:
                raise RuntimeError("private detail")
            return HubResult(status="success", user_request=message, answer="done", results=[])

    @asynccontextmanager
    async def progress(*args, **kwargs):
        yield

    async def heartbeat(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("services.job_progress.job_progress", progress)
    monkeypatch.setattr(app_module, "job_heartbeat_worker", heartbeat)
    request = app_module.JobExecuteRequest.model_validate({
        "job_id": JOB, "user_id": OWNER, "message": "status of node alpha", "attempt": 2, "context": []})
    completions = []
    asyncio.run(app_module.execute_job(SimpleNamespace(
        settings=SimpleNamespace(run_graph_dir=tmp_path / "traces"), hub=Hub(), active_jobs={JOB: object()},
        trajectory_recorder=SimpleNamespace(record=lambda **kwargs: None), continual_automation_service=None,
        completion_outbox=SimpleNamespace(put=lambda *args: completions.append(args)),
        outbox_wakeup=asyncio.Event()), request))
    [row] = run_graph.read_traces(tmp_path / "traces", OWNER)
    assert len(completions) == 1 and (row["job_id"], row["attempt"]) == (JOB, 2)
    assert (nodes(row), row["status"]) == (
        (["request", "calculator"], "error") if fails else (["request", "calculator", "answer"], "success"))
    assert "alpha" not in json.dumps(row) and "private" not in json.dumps(row)


def test_a_request_without_a_valid_plan_ends_without_an_answer_step(tmp_path):
    row, result = traced(tmp_path, lambda: planned(RoutingContractError("bad plan")).run("do something odd"))
    assert result.status == "error" and nodes(row) == ["calculator"]


@pytest.mark.parametrize("request_text, outcome", [
    ("start the lab container", "ambiguous"), ("start the billing container", "not_found"),
])
def test_a_target_lookup_that_ends_in_a_question_says_what_it_found(tmp_path, monkeypatch, request_text, outcome):
    monkeypatch.setattr(orchestrator_module, "proxmox_inventory", lambda: [
        GuestRecord(vmid=990 + place, node="fixture-node", type="lxc", name=f"janus-lab-{name}", status="stopped",
                    tags=()) for place, name in enumerate(("one", "two"))])
    delegation = SpecialistRequest(
        agent_name="proxmox-specialist", instructions="Start the guest the user named.",
        semantic_intent=SemanticIntent(
            summary="Start the guest.", effect="mutation", allowed_tools=["proxmox_guest_start"], forbidden_tools=[],
            allowed_arguments={}, forbidden_arguments={}, max_tool_calls=1, clarification_required=True,
            missing_required_arguments=["node", "vmid"]))
    row, result = traced(tmp_path, lambda: planned([delegation]).run(request_text))
    assert result.results[0].status == "clarification_required"
    lookup = row["spans"][1]
    assert (lookup["node"], lookup["outcome"]) == ("target_resolution", outcome)
    assert ("target_resolution", "synthesis") in edges(row)
    assert "fixture-node" not in json.dumps(row) and "janus-lab" not in json.dumps(row)


@pytest.mark.parametrize("answer, status, error", [
    ({"ok": True, "status": "success"}, "success", None), ({"ok": True}, "success", None),
    ({"ok": False, "status": "denied", "error_code": "change_guard_untagged"}, "denied", "change_guard_untagged"),
    ({"ok": False, "error": "private detail"}, "error", None),
    (RuntimeError("private detail"), "outcome_unknown", "mcp_call_unconfirmed"),
])
def test_every_real_tool_call_is_a_timed_step(tmp_path, answer, status, error):
    row, result = traced(tmp_path, lambda: mcp(answer).call_tool("ticket_get", {"ticket_id": "SUP-1"}))
    [step] = row["spans"]
    assert (step["node"], step["tool"], step["status"], step.get("error_type")) == ("tool", "ticket_get", status, error)
    assert step["duration_ms"] is not None and result["ok"] is (status == "success")
    assert "private" not in json.dumps(row) and "SUP-1" not in json.dumps(row)


# --- The owner's decision ---------------------------------------------------------------------------------------------


@pytest.fixture
def decisions(tmp_path, monkeypatch):
    """The approve and reject routes over a real approval authority; one proposed change waits in a finished trace."""
    app_module = importlib.import_module("api.app")
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", OWNER)  # This account may use the machine's workspace tools.
    store = ApprovalStore(tmp_path / "approvals.db")
    store.initialize()
    store.create(APPROVAL, "workspace_mkdir", {"path": "reviewed"}, "medium", owner=OWNER)
    traces, client_runtime = tmp_path / "traces", mcp({"ok": True, "status": "success"})
    runtime = SimpleNamespace(
        ready=True, approvals=ApprovalManager(store=store, mcp=client_runtime), learning_hooks=None,
        trajectory_recorder=SimpleNamespace(path=tmp_path / "trajectory.jsonl"),
        settings=SimpleNamespace(run_graph_dir=traces))
    monkeypatch.setattr(app_module, "application_runtime", lambda _: runtime)
    monkeypatch.setattr(app_module, "capture_approval_execution_evidence", lambda **_: [])
    monkeypatch.setattr(extensions, "get_settings", lambda: SimpleNamespace(
        require_internal_job_token=lambda: "test-token"))
    with run_graph.run_trace(traces, JOB, 1, OWNER):
        run_graph.record("gateway", tool="workspace_mkdir", status="approval_required", approval_required=True,
                         approval_id=APPROVAL)
        run_graph.record("answer", status="approval_required")
    client = TestClient(app_module.app, raise_server_exceptions=True)

    def click(decision):
        return client.post(f"/v1/approvals/{APPROVAL}/{decision}", headers={"x-internal-token": "test-token"}).json()

    def trace():
        [row] = run_graph.read_traces(traces, OWNER)
        return row

    yield SimpleNamespace(click=click, trace=trace, calls=client_runtime._client.calls, runtime=runtime)
    client.close()


def steps(part):
    return [(span["node"], span.get("status")) for span in part["spans"]]


def test_an_approved_change_and_its_run_join_the_proposing_jobs_trace_once(decisions):
    assert decisions.click("approve")["execution_status"] == "succeeded"
    row = decisions.trace()
    [part] = row["continuations"]
    assert steps(part) == [("approval", "approved"), ("tool", "success"), ("answer", "succeeded")]
    assert {("gateway", "approval"), ("approval", "tool"), ("tool", "answer")} <= edges(row)
    # A repeated click replays the stored outcome: nothing runs again, and no second decision is drawn.
    assert decisions.click("approve")["replayed"] is True
    assert decisions.trace()["continuations"] == [part] and len(decisions.calls) == 1


def test_a_rejected_change_shows_the_decision_and_no_tool(decisions):
    assert decisions.click("reject")["execution_status"] == "rejected"
    [part] = decisions.trace()["continuations"]
    assert steps(part) == [("approval", "rejected"), ("answer", "rejected")] and decisions.calls == []


def test_a_change_refused_right_before_it_ran_says_so(decisions, monkeypatch):
    monkeypatch.delenv("CONTINUAL_SELF_LEARNING_OWNER")
    assert decisions.click("approve")["execution_status"] == "failed"
    [part] = decisions.trace()["continuations"]
    assert steps(part) == [("approval", "refused"), ("answer", "failed")] and decisions.calls == []
    assert part["spans"][0]["reason"] == "not_configured"


def test_a_decision_works_the_same_with_tracing_off(decisions):
    del decisions.runtime.settings
    assert decisions.click("approve")["execution_status"] == "succeeded" and len(decisions.calls) == 1
    assert decisions.trace()["continuations"] == []


# --- The model that answered ------------------------------------------------------------------------------------------


def generate(tmp_path, profile):
    async def work():
        token = execution_profile.set(profile)
        try:
            return await coordinator().generate(
                model_key="hub-main", messages=[{"role": "user", "content": "Read status"}], max_new_tokens=64,
                priority=20, stage=InferenceStage.SEMANTIC_ROUTING)
        finally:
            execution_profile.reset(token)

    row, result = traced(tmp_path, work)
    [span] = row["spans"]
    return span, result


def test_an_openai_style_connection_is_named_with_the_tokens_it_reported(tmp_path, monkeypatch):
    async def reply(*args, **kwargs):
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2315, "completion_tokens": 212, "total_tokens": 2527}}

    monkeypatch.setattr(transport, "request_json", reply)
    span, result = generate(tmp_path, {"backend": "http", "url": "https://api.groq.com/openai/v1",
                                       "model": "openai/gpt-oss-120b"})
    assert result == "ok" and (span["model"], span["provider"]) == ("openai/gpt-oss-120b", "groq")
    assert (span["input_tokens"], span["output_tokens"]) == (2315, 212) and "estimated" not in span


def test_a_messages_api_connection_counts_cached_input_as_input(tmp_path, monkeypatch):
    async def reply(*args, **kwargs):
        return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 40, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 60,
                          "output_tokens": 9}}

    async def no_thinking(profile, effort):
        return SimpleNamespace(thinking=None, thinking_allowance=0, max_tokens_limit=None)

    monkeypatch.setattr(anthropic, "post_messages", reply)
    monkeypatch.setattr(anthropic, "request_plan", no_thinking)
    span, result = generate(tmp_path, {"backend": "http", "url": "https://api.anthropic.com",
                                       "model": "claude-sonnet-5-5", "api_key": "unit-test"})
    assert result == "ok" and (span["model"], span["provider"]) == ("claude-sonnet-5-5", "anthropic")
    assert (span["input_tokens"], span["output_tokens"]) == (2100, 9)


def test_a_connection_that_reports_no_usage_shows_an_estimate_and_never_a_made_up_output(tmp_path, monkeypatch):
    async def reply(*args, **kwargs):
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(transport, "request_json", reply)
    span, _ = generate(tmp_path, {"backend": "http", "url": "https://models.example/v1", "model": "own-model"})
    assert (span["model"], span["provider"], span["estimated"]) == ("own-model", "custom", True)
    assert span["input_tokens"] > 0 and "output_tokens" not in span
