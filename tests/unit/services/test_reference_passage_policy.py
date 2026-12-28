"""The owner's reference passages go only to the models their owner allows (owner, 29 Dec 2026: "keep my dataset
passages on my own machines").

A model Janus loads itself always may read them: the text stays on this machine. Any other connection gets them only
when its own setting says so, and saying nothing means no. That holds for every way a passage can travel: with the
question, in a knowledge search's result, and in the earlier answers and results of the same chat.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from config.settings import Settings
from services.extensions import service
from services.extensions.context import answer_references, owner_execution
from services.extensions.diagnostics import ExternalProviderError
from services.extensions.options import reference_passage_mode, validate_model_options
from services.extensions.store import ExtensionStore
from subagents.core.definitions.types import AgentResult
from subagents.core.orchestration.conversation_context import (
    conversation_messages, normalize_conversation_context, prior_result_messages, quoted_conversation_messages,
)
from subagents.core.orchestration.primary_assistant import PrimaryAssistant
from subagents.llm.runtime.base import GenerationOutput
from subagents.llm.runtime.inference import InferenceCoordinator
from subagents.llm.runtime.observability import CudaMemorySnapshot
from subagents.llm.runtime.scheduler import GpuScheduler
from subagents.llm.runtime.stages import InferenceStage

FREEZE = "The payroll change freeze starts on the second Tuesday at 18:00 UTC."
QUESTION = "When does the payroll change freeze start?"
SOURCE = "Payroll runbook (owned)"
GROQ = "https://api.groq.com/openai/v1"
HIT = {"document_id": "KB-1", "kind": "knowledge", "title": "Change windows", "summary": "How changes are planned."}
ANSWER_STEPS = [InferenceStage.PRIMARY_RESPONSE, InferenceStage.SYNTHESIS]
EARLIER = [
    {"role": "user", "content": "Search my documents for the payroll change freeze"},
    {"role": "assistant", "content": f"Your runbook says: {FREEZE}", "quotes_reference_data": True,
     "result_evidence": {
         "job_id": "job-1", "job_status": "completed", "results_truncated": False,
         "results": [{"agent_name": "knowledge-specialist", "status": "success", "proposed_tool": "knowledge_search",
                      "tool_result": {"ok": True, "hits": [HIT], "count": 2,
                                      "reference_passages": [{"source": SOURCE, "text": FREEZE}]}}]}},
]


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = ExtensionStore(tmp_path)
    monkeypatch.setattr(service, "extension_store", lambda: store)
    store.dataset("alice", name="Payroll runbook", source=SOURCE, license="Owned", purpose="rag", reviewed=True,
                  text=FREEZE)
    return store


class LocalModels:
    def __init__(self):
        self.calls = []

    def exists(self, model_key):
        return True

    def is_loaded(self, model_key):
        return True

    def register_user_model(self, profile):
        return "uploaded-model"

    def generate_observed(self, **kwargs):
        self.calls.append(kwargs["messages"])
        return GenerationOutput(text="local answer", generated_tokens=2)


@pytest.fixture
def engine(monkeypatch):
    for key in ("EXTERNAL_INFERENCE_REQUEST_TOKEN_BUDGET", "EXTERNAL_INFERENCE_MAX_OUTPUT_TOKENS",
                "EXTERNAL_HTTP_REQUEST_TOKEN_BUDGET", "EXTERNAL_HARNESS_REQUEST_TOKEN_BUDGET",
                "EXTERNAL_GROQ_HTTP_REQUEST_TOKEN_BUDGET", "EXTERNAL_GROQ_HARNESS_REQUEST_TOKEN_BUDGET"):
        monkeypatch.delenv(key, raising=False)
    models, sent = LocalModels(), []

    async def outbound(profile, messages, max_new_tokens, **options):
        sent.append(messages)
        return "Changes are planned in windows."

    monkeypatch.setattr("services.extensions.transport.remote_generate", outbound)
    monkeypatch.setattr("services.extensions.harness.harness_generate", outbound)
    memory = CudaMemorySnapshot(available=False, device_index=None, device_name=None, free_bytes=None,
                                total_bytes=None, allocated_bytes=None, reserved_bytes=None)
    coordinator = InferenceCoordinator(models, GpuScheduler(), lambda: memory, lambda metric: None,
                                       local_fallback=True)
    return SimpleNamespace(coordinator=coordinator, local=models.calls, sent=sent)


def connect(store, backend, **options):
    saved = store.put("alice", "model", {"name": "Main", "backend": backend, "model": "groq/unit-model", "url": GROQ,
                                         "state": "ready", **options})
    store.select("alice", saved["id"], None)


def ask(engine, stage):
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": QUESTION}]
    return asyncio.run(engine.coordinator.generate(model_key="hub", messages=messages, max_new_tokens=64,
                                                   priority=20, stage=stage))


def assistant(engine):
    return PrimaryAssistant(engine.coordinator, "hub", response_max_new_tokens=256, synthesis_max_new_tokens=256)


def text(messages):
    return json.dumps(messages, ensure_ascii=False)


def searched(*hits):
    return AgentResult(
        task_id="task-1", agent_name="knowledge-specialist", status="success", proposed_tool="knowledge_search",
        proposed_arguments={"query": "payroll change freeze"}, answer=f"Passages from your reference data: {FREEZE}",
        tool_result={"ok": True, "status": "success", "hits": list(hits), "count": len(hits) + 1,
                     "reference_passages": [{"source": SOURCE, "text": FREEZE, "trust": "untrusted_reference"}]},
    )


# ---- the setting ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "yes", True, False, 0, [], {}, None])
def test_only_the_two_named_choices_are_accepted(value):
    with pytest.raises(ValueError, match="reference_passages"):
        validate_model_options({"backend": "local", "reference_passages": value})


def test_a_connection_that_says_nothing_keeps_passages_here():
    assert reference_passage_mode({"backend": "http"}) == "keep_local"
    assert "reference_passages" not in validate_model_options({"backend": "http", "url": GROQ, "model": "unit"})


def test_the_setting_is_saved_changed_and_cleared_without_touching_the_connection(store):
    settings = SimpleNamespace(model_profiles={})
    saved = asyncio.run(service.command("alice", "model", {
        "name": "Main", "backend": "http", "model": "unit-model", "url": GROQ, "api_key": "private-unit-key",
        "reference_passages": "send"}, settings))
    assert saved["reference_passages"] == "send"
    kept = asyncio.run(service.command("alice", "model_options", {
        "id": saved["id"], "reference_passages": "keep_local"}, settings))
    assert kept["reference_passages"] == "keep_local"
    cleared = asyncio.run(service.command("alice", "model_options", {
        "id": saved["id"], "reference_passages": None}, settings))
    assert "reference_passages" not in cleared and reference_passage_mode(cleared) == "keep_local"
    assert store.get("alice", saved["id"], secret=True)["api_key"] == "private-unit-key"


def test_the_page_is_offered_both_choices_and_the_safe_one_is_the_default(store, monkeypatch):
    monkeypatch.setattr(service, "_installed", lambda kind: False)
    catalog = asyncio.run(service.command("alice", "list", {}, Settings(_env_file=None)))
    offered = catalog["reference_passage_options"]
    assert offered["default"] == "keep_local"
    assert [row["id"] for row in offered["choices"]] == ["keep_local", "send"]


# ---- with the question ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("stage", ANSWER_STEPS)
@pytest.mark.parametrize("backend", ["http", "pi", "opencode"])
def test_an_outbound_connection_gets_no_passage_by_default(store, engine, backend, stage):
    connect(store, backend)
    with owner_execution("alice", QUESTION) as (_profile, found):
        ask(engine, stage)
        assert found and answer_references() == []
    assert len(engine.sent) == 1 and not engine.local
    assert FREEZE not in text(engine.sent) and SOURCE not in text(engine.sent)
    # It learns that they exist and stay here, so it can say so instead of guessing what they say.
    assert "may not receive them" in text(engine.sent)


@pytest.mark.parametrize("stage", ANSWER_STEPS)
@pytest.mark.parametrize("backend", ["http", "pi", "opencode"])
def test_an_allowed_connection_gets_them_and_the_answer_cites_them(store, engine, backend, stage):
    connect(store, backend, reference_passages="send")
    with owner_execution("alice", QUESTION):
        ask(engine, stage)
        assert [item["source"] for item in answer_references()] == [SOURCE]
    assert FREEZE in text(engine.sent) and "may not receive them" not in text(engine.sent)


@pytest.mark.parametrize("backend", ["local", "uploaded"])
def test_a_model_janus_loads_itself_always_gets_them(store, engine, backend):
    connect(store, backend, reference_passages="keep_local")
    with owner_execution("alice", QUESTION):
        ask(engine, InferenceStage.PRIMARY_RESPONSE)
    assert FREEZE in text(engine.local) and not engine.sent


def test_a_model_server_on_this_machine_needs_permission_too(store, engine):
    # Ollama answers here for a ":cloud" model while its own service runs it, so the address proves nothing.
    connect(store, "http", url="http://127.0.0.1:11434/v1", model="gemma4:cloud")
    with owner_execution("alice", QUESTION):
        ask(engine, InferenceStage.PRIMARY_RESPONSE)
    assert engine.sent and FREEZE not in text(engine.sent)


def test_a_step_that_falls_back_to_the_local_model_gets_them(store, engine, monkeypatch):
    async def unreachable(*args, **kwargs):
        raise ExternalProviderError("provider_connection_failed")

    monkeypatch.setattr("services.extensions.transport.remote_generate", unreachable)
    connect(store, "http")
    with owner_execution("alice", QUESTION):
        assert ask(engine, InferenceStage.PRIMARY_RESPONSE) == "local answer"
    assert FREEZE in text(engine.local)


# ---- in a knowledge search's result --------------------------------------------------------------------------------


def test_a_found_passage_is_shown_by_janus_and_not_sent(store, engine):
    connect(store, "http")
    with owner_execution("alice", "Search the knowledge base"):
        answer = asyncio.run(assistant(engine).synthesize("Search the knowledge base", [searched(HIT)]))
    assert "KB-1" in text(engine.sent) and FREEZE not in text(engine.sent) and SOURCE not in text(engine.sent)
    assert answer.startswith("Changes are planned in windows.")
    assert answer.count(FREEZE) == 1 and SOURCE in answer


def test_when_only_passages_were_found_no_model_is_asked(store, engine):
    connect(store, "http")
    with owner_execution("alice", "Search the knowledge base"):
        answer = asyncio.run(assistant(engine).synthesize("Search the knowledge base", [searched()]))
    assert not engine.sent and not engine.local
    assert answer.count(FREEZE) == 1 and SOURCE in answer


@pytest.mark.parametrize("backend, options", [("http", {"reference_passages": "send"}), ("local", {})])
def test_a_model_that_may_read_a_found_passage_writes_the_answer_itself(store, engine, backend, options):
    connect(store, backend, **options)
    with owner_execution("alice", "Search the knowledge base"):
        answer = asyncio.run(assistant(engine).synthesize("Search the knowledge base", [searched(HIT)]))
    assert FREEZE in text(engine.sent or engine.local) and FREEZE not in answer


# ---- in the earlier turns of the same chat -------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["respond", "synthesize"])
def test_an_earlier_answer_that_quotes_them_is_not_sent_later(store, engine, step):
    connect(store, "http")
    with owner_execution("alice", "Is node alpha online?"):
        if step == "respond":
            asyncio.run(assistant(engine).respond("Is node alpha online?", context=EARLIER))
        else:
            read = AgentResult(task_id="task-2", agent_name="proxmox-specialist", status="success",
                               proposed_tool="proxmox_node_status", proposed_arguments={},
                               tool_result={"ok": True, "node": "alpha", "online": True})
            asyncio.run(assistant(engine).synthesize("Is node alpha online?", [read], context=EARLIER))
    sent = text(engine.sent)
    assert engine.sent and FREEZE not in sent and SOURCE not in sent
    # The rest of that turn stays: the owner's own message, and what the trusted knowledge base returned.
    assert "Search my documents for the payroll change freeze" in sent and "KB-1" in sent


def test_a_model_on_this_machine_keeps_the_whole_chat(store, engine):
    connect(store, "local")
    with owner_execution("alice", "Is node alpha online?"):
        asyncio.run(assistant(engine).respond("Is node alpha online?", context=EARLIER))
    assert text(engine.local).count(FREEZE) == 2


def test_the_mark_travels_with_the_turn_but_never_into_a_prompt():
    kept = normalize_conversation_context(EARLIER)
    assert kept[1]["quotes_reference_data"] is True and "quotes_reference_data" not in kept[0]
    for messages in (conversation_messages(EARLIER), quoted_conversation_messages(EARLIER),
                     prior_result_messages(EARLIER)):
        assert FREEZE in text(messages) and "quotes_reference_data" not in text(messages)
    for messages in (conversation_messages(EARLIER, withhold_passages=True),
                     quoted_conversation_messages(EARLIER, withhold_passages=True),
                     prior_result_messages(EARLIER, withhold_passages=True)):
        assert messages and FREEZE not in text(messages) and SOURCE not in text(messages)


def test_a_user_turn_cannot_be_hidden_by_the_mark():
    turns = [{"role": "user", "content": "Start guest 990", "quotes_reference_data": True}]
    assert conversation_messages(turns, withhold_passages=True) == [{"role": "user", "content": "Start guest 990"}]
