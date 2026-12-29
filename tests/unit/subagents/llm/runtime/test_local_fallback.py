"""Local fallback (owner decision 8 Dec 2026: the external model first, the local model when it cannot be reached).

With LOCAL_MODEL_FALLBACK on, a step whose selected connection cannot be reached (no connection, a timeout, or the
provider turning the request away for now) runs on the local model that step uses without a connection, and the
rest of the request stays local instead of waiting on the same connection again. Each such step is recorded for
the job. A connection that answered and failed (authentication, truncated or malformed output) keeps its error.
"""
import asyncio

import pytest

from services.extensions import context
from services.extensions.context import execution_profile, selected_profile
from services.extensions.diagnostics import ExternalProviderError
from subagents.llm.runtime.base import GenerationOutput
from subagents.llm.runtime.inference import InferenceCoordinator
from subagents.llm.runtime.observability import CudaMemorySnapshot
from subagents.llm.runtime.scheduler import GpuScheduler
from subagents.llm.runtime.stages import InferenceStage

CONNECTION = {"id": "c" * 32, "backend": "http", "url": "https://api.groq.com/openai/v1", "model": "selected"}
ROUTING = [{"role": "system", "content": "Route."}, {"role": "user", "content": "Status of node alpha?"}]


class LocalModels:
    def __init__(self):
        self.calls = []

    def exists(self, model_key):
        return model_key == "hub"

    def is_loaded(self, model_key):
        return True

    def generate_observed(self, **kwargs):
        self.calls.append(kwargs)
        return GenerationOutput(text="local answer", generated_tokens=2)


def no_memory():
    return CudaMemorySnapshot(available=False, device_index=None, device_name=None, free_bytes=None,
                              total_bytes=None, allocated_bytes=None, reserved_bytes=None)


@pytest.fixture
def request_scope(monkeypatch):
    for key in ("EXTERNAL_INFERENCE_REQUEST_TOKEN_BUDGET", "EXTERNAL_INFERENCE_MAX_OUTPUT_TOKENS",
                "EXTERNAL_HTTP_REQUEST_TOKEN_BUDGET", "EXTERNAL_GROQ_HTTP_REQUEST_TOKEN_BUDGET"):
        monkeypatch.delenv(key, raising=False)
    tokens = (execution_profile.set(dict(CONNECTION)), context.unreachable_connections.set(set()),
              context.local_fallbacks.set([]))
    yield
    context.local_fallbacks.reset(tokens[2])
    context.unreachable_connections.reset(tokens[1])
    execution_profile.reset(tokens[0])


def engine(monkeypatch, *, fallback, failure="provider_connection_failed"):
    models, metrics, remote = LocalModels(), [], []

    async def unreachable(profile, messages, max_new_tokens, **options):
        remote.append(messages)
        raise ExternalProviderError(failure)

    monkeypatch.setattr("services.extensions.transport.remote_generate", unreachable)
    coordinator = InferenceCoordinator(models, GpuScheduler(), no_memory, metrics.append, local_fallback=fallback)
    return coordinator, models, metrics, remote


def generate(coordinator, stage, messages=ROUTING, model_key="hub"):
    return asyncio.run(coordinator.generate(model_key=model_key, messages=messages, max_new_tokens=64,
                                            priority=20, stage=stage))


def test_without_the_switch_an_unreachable_connection_fails_the_step(monkeypatch, request_scope):
    coordinator, models, _, remote = engine(monkeypatch, fallback=False)
    with pytest.raises(ExternalProviderError):
        generate(coordinator, InferenceStage.SEMANTIC_ROUTING)
    assert len(remote) == 1 and models.calls == []
    assert selected_profile(stage=InferenceStage.SYNTHESIS) is not None


@pytest.mark.parametrize("failure", ["provider_connection_failed", "provider_timeout", "provider_unavailable",
                                     "provider_overloaded", "provider_rate_limited"])
def test_an_unreachable_connection_runs_the_step_on_the_local_model(monkeypatch, request_scope, failure):
    coordinator, models, metrics, remote = engine(monkeypatch, fallback=True, failure=failure)
    assert generate(coordinator, InferenceStage.SEMANTIC_ROUTING) == "local answer"
    assert len(remote) == 1
    assert models.calls[0]["model_key"] == "hub" and models.calls[0]["messages"] == ROUTING
    # The job's metrics show the connection's failed attempt, then the local step.
    assert [(metric.adapter, metric.outcome) for metric in metrics] == [("http", "error"), ("local", "success")]
    assert context.answer_local_fallbacks() == [
        {"stage": "SEMANTIC_ROUTING", "repair_of": None, "reason": failure}]


@pytest.mark.parametrize("failure", ["provider_authentication_failed", "provider_output_truncated",
                                     "provider_malformed_response", "provider_error"])
def test_a_connection_that_answered_keeps_its_error(monkeypatch, request_scope, failure):
    coordinator, models, _, _ = engine(monkeypatch, fallback=True, failure=failure)
    with pytest.raises(ExternalProviderError):
        generate(coordinator, InferenceStage.SYNTHESIS)
    assert models.calls == [] and context.answer_local_fallbacks() == []
    assert selected_profile(stage=InferenceStage.SYNTHESIS) is not None


def test_the_rest_of_the_request_stays_local_without_waiting_on_the_connection_again(monkeypatch, request_scope):
    coordinator, models, _, remote = engine(monkeypatch, fallback=True)
    generate(coordinator, InferenceStage.SEMANTIC_ROUTING)
    assert selected_profile(stage=InferenceStage.SYNTHESIS) is None
    assert generate(coordinator, InferenceStage.SYNTHESIS) == "local answer"
    assert len(remote) == 1 and len(models.calls) == 2
    assert len(context.answer_local_fallbacks()) == 1


def test_later_system_messages_reach_the_local_model_as_user_messages(monkeypatch, request_scope):
    coordinator, models, _, _ = engine(monkeypatch, fallback=True)
    generate(coordinator, InferenceStage.SPECIALIST_REASONING, messages=[
        {"role": "system", "content": "You are the specialist."},
        {"role": "system", "content": "Exact semantic target context."},
        {"role": "user", "content": "Status of node alpha?"}])
    assert [message["role"] for message in models.calls[0]["messages"]] == ["system", "user", "user"]


def test_reading_everyday_words_never_moves_to_the_local_model(monkeypatch, request_scope):
    # An extra step for a connection: the request goes on without it, and its other steps run locally.
    coordinator, models, _, remote = engine(monkeypatch, fallback=True)
    with pytest.raises(ExternalProviderError):
        generate(coordinator, InferenceStage.CANDIDATE_NARROWING)
    assert len(remote) == 1 and models.calls == []
    assert selected_profile(stage=InferenceStage.SEMANTIC_ROUTING) is None
    assert context.answer_local_fallbacks() == [
        {"stage": "CANDIDATE_NARROWING", "repair_of": None, "reason": "provider_connection_failed"}]


def test_a_step_without_a_local_model_keeps_the_connection_error(monkeypatch, request_scope):
    coordinator, models, _, _ = engine(monkeypatch, fallback=True)
    with pytest.raises(ExternalProviderError):
        generate(coordinator, InferenceStage.SYNTHESIS, model_key="not-installed")
    assert models.calls == [] and selected_profile(stage=InferenceStage.SYNTHESIS) is not None


def test_each_request_starts_with_its_connection_reachable(tmp_path, monkeypatch):
    from services.extensions.store import ExtensionStore
    store = ExtensionStore(tmp_path)
    monkeypatch.setattr("services.extensions.service.extension_store", lambda: store)
    with context.owner_execution("alice", "first question"):
        context.record_local_fallback(CONNECTION, stage=InferenceStage.SYNTHESIS, repair_of=None,
                                      reason="provider_timeout")
        assert len(context.answer_local_fallbacks()) == 1
    with context.owner_execution("alice", "second question"):
        assert context.unreachable_connections.get() == set()
        assert context.answer_local_fallbacks() == []
    assert context.unreachable_connections.get() is None and context.answer_local_fallbacks() == []
