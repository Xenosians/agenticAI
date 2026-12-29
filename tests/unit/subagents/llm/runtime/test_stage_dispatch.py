import asyncio
import hashlib

import pytest

from services.extensions.budget import ExternalInferenceBudgetError
from services.extensions.context import execution_profile, retrieval_evidence
from subagents.llm.runtime.base import GenerationOutput
from subagents.llm.runtime.inference import InferenceCoordinator
from subagents.llm.runtime.observability import CudaMemorySnapshot, emit_inference_metric
from subagents.llm.runtime.scheduler import GpuScheduler
from subagents.llm.runtime.stages import InferenceStage


class RecordingManager:
    def __init__(self):
        self.calls = []
        self.loaded = False

    def exists(self, model_key):
        return model_key in {"renamed-model", "networking-user-model", "uploaded-model"}

    def is_loaded(self, model_key):
        return self.loaded

    def load(self, model_key):
        self.calls.append((model_key, "warm"))
        self.loaded = True

    def generate_observed(self, **kwargs):
        self.calls.append(kwargs)
        self.loaded = True
        return GenerationOutput(text="local result", generated_tokens=4)

    def register_user_model(self, profile):
        return "uploaded-model"


def memory():
    return CudaMemorySnapshot(
        available=False, device_index=None, device_name=None, free_bytes=None,
        total_bytes=None, allocated_bytes=None, reserved_bytes=None,
    )


@pytest.fixture
def runtime(monkeypatch):
    for key in (
        "EXTERNAL_INFERENCE_REQUEST_TOKEN_BUDGET", "EXTERNAL_INFERENCE_MAX_OUTPUT_TOKENS",
        "EXTERNAL_HTTP_REQUEST_TOKEN_BUDGET", "EXTERNAL_HARNESS_REQUEST_TOKEN_BUDGET",
        "EXTERNAL_GROQ_HTTP_REQUEST_TOKEN_BUDGET", "EXTERNAL_GROQ_HARNESS_REQUEST_TOKEN_BUDGET",
    ):
        monkeypatch.delenv(key, raising=False)
    manager, metrics, external_calls = RecordingManager(), [], []
    coordinator = InferenceCoordinator(manager, GpuScheduler(), memory, metrics.append)

    async def external(profile, messages, max_new_tokens):
        external_calls.append((profile, messages, max_new_tokens))
        return "remote result"

    monkeypatch.setattr("services.extensions.transport.remote_generate", external)
    monkeypatch.setattr("services.extensions.harness.harness_generate", external)
    profile_token = execution_profile.set({
        "backend": "http", "url": "https://api.groq.com/openai/v1", "model": "selected",
        # These tests are about steps; which connection may read passages is test_reference_passage_policy.py.
        "reference_passages": "send",
    })
    evidence_token = retrieval_evidence.set([{"content": "private reference", "trust": "untrusted_retrieval"}])
    try:
        yield coordinator, manager, metrics, external_calls
    finally:
        retrieval_evidence.reset(evidence_token)
        execution_profile.reset(profile_token)


def generate(coordinator, stage, **overrides):
    args = dict(
        model_key="renamed-model", messages=[{"role": "user", "content": "Read status"}],
        max_new_tokens=2000, priority=20, stage=stage,
    )
    args.update(overrides)
    return asyncio.run(coordinator.generate(**args))


@pytest.mark.parametrize("stage", [
    InferenceStage.CONTROL_ROUTING, InferenceStage.NETWORKING,
])
def test_local_stages_keep_registered_model_and_exclude_private_retrieval(runtime, stage):
    coordinator, manager, metrics, external = runtime
    assert generate(coordinator, stage) == "local result"
    assert not external
    assert manager.calls[0]["model_key"] == "renamed-model"
    assert manager.calls[0]["messages"] == [{"role": "user", "content": "Read status"}]
    # Preserve local generation limits; external limits do not clip local work.
    assert manager.calls[0]["max_new_tokens"] == 2000
    assert metrics[0].stage == stage
    assert metrics[0].adapter == "local"
    assert metrics[0].generated_tokens == 4
    assert metrics[0].memory_before == memory()


@pytest.mark.parametrize("stage", [InferenceStage.SEMANTIC_ROUTING, InferenceStage.CANDIDATE_NARROWING])
def test_model_name_cannot_override_trusted_stage(runtime, stage):
    coordinator, manager, metrics, external = runtime
    assert generate(coordinator, stage, model_key="networking-user-model") == "remote result"
    assert not manager.calls
    assert len(external[0][1]) == 1  # Routing cannot consume private RAG evidence.
    assert metrics[0].stage == stage.value


@pytest.mark.parametrize("backend", ["http", "pi", "opencode", "local", "uploaded"])
@pytest.mark.parametrize("repair", [False, True])
def test_opted_networking_dispatch_uses_selected_adapter_without_any_dataset(runtime, backend, repair):
    coordinator, manager, metrics, external = runtime
    profile = {"backend": backend, "url": "https://api.groq.com/openai/v1",
               "model": "networking-user-model", "id": "unit-upload",
               "networking_inference": "selected_model"}
    execution_profile.set(profile)
    original = dict(profile)
    stage = InferenceStage.REPAIR if repair else InferenceStage.NETWORKING_SELECTED
    origin = InferenceStage.NETWORKING_SELECTED if repair else None
    result = generate(coordinator, stage, repair_of=origin)
    if backend in {"http", "pi", "opencode"}:
        assert result == "remote result" and not manager.calls
        actual_profile, messages, output_cap = external[0]
        assert actual_profile["request_token_budget"] <= 6000
        assert output_cap <= 1024
    else:
        assert result == "local result" and not external
        assert manager.calls[0]["model_key"] == (
            "uploaded-model" if backend == "uploaded" else "networking-user-model"
        )
        messages = manager.calls[0]["messages"]
    assert messages == [{"role": "user", "content": "Read status"}]
    assert profile == original
    assert metrics[0].adapter == backend


@pytest.mark.parametrize("backend", ["http", "pi", "opencode", "local", "uploaded"])
def test_networking_without_opt_in_keeps_dedicated_local_model_for_every_backend(runtime, backend):
    coordinator, manager, metrics, external = runtime
    execution_profile.set({"backend": backend, "model": "networking-user-model"})
    assert generate(coordinator, InferenceStage.NETWORKING) == "local result"
    assert manager.calls[0]["model_key"] == "renamed-model"
    assert manager.calls[0]["messages"] == [{"role": "user", "content": "Read status"}]
    assert not external
    assert metrics[0].adapter == "local"


@pytest.mark.parametrize("stage,repair_of,object_mode", [
    (InferenceStage.SEMANTIC_ROUTING, None, True),
    (InferenceStage.REPAIR, InferenceStage.SEMANTIC_ROUTING, True),
    (InferenceStage.SPECIALIST_REASONING, None, False),
    (InferenceStage.REPAIR, InferenceStage.SPECIALIST_REASONING, False),
    (InferenceStage.PRIMARY_RESPONSE, None, False),
    (InferenceStage.SYNTHESIS, None, False),
])
def test_verified_http_format_follows_stage_and_preserves_existing_dispatch_budget(
    runtime, monkeypatch, stage, repair_of, object_mode,
):
    from services.extensions.response_format import HttpResponseFormat
    coordinator, manager, metrics, _ = runtime
    calls = []
    async def http(profile, messages, max_new_tokens, *, response_format=None):
        calls.append((profile, messages, max_new_tokens, response_format))
        return "provider output"
    monkeypatch.setattr("services.extensions.transport.remote_generate", http)
    execution_profile.set({"backend": "http", "url": "https://api.groq.com/openai/v1",
                           "model": "openai/gpt-oss-20b"})
    assert generate(coordinator, stage, repair_of=repair_of, model_key="networking-user-model",
                    max_new_tokens=512) == "provider output"
    assert not manager.calls and len(calls) == 1
    selected, messages, output_cap, response_format = calls[0]
    assert response_format is (HttpResponseFormat.JSON_OBJECT if object_mode else None)
    assert selected["request_token_budget"] == (5000 if object_mode else 6000)
    assert output_cap == 512  # Formatting must not raise a generation budget.
    assert messages[-1] == {"role": "user", "content": "Read status"}
    assert "response_format" not in selected  # It is not an owner/profile option.
    assert metrics[0].outcome == "success" and metrics[0].adapter == "http"


@pytest.mark.parametrize("backend", ["pi", "opencode"])
def test_harness_semantic_stage_does_not_receive_http_object_protocol(runtime, monkeypatch, backend):
    coordinator, manager, _, _ = runtime
    calls = []
    async def harness(profile, messages, max_new_tokens, **options):
        calls.append(options)
        return "harness output"
    monkeypatch.setattr("services.extensions.harness.harness_generate", harness)
    execution_profile.set({"backend": backend, "model": "groq/openai/gpt-oss-20b"})
    assert generate(coordinator, InferenceStage.SEMANTIC_ROUTING) == "harness output"
    assert calls == [{}] and not manager.calls


@pytest.mark.parametrize("origin, expected_adapter", [
    (InferenceStage.CONTROL_ROUTING, "local"),
    (InferenceStage.NETWORKING, "local"),
    (InferenceStage.SEMANTIC_ROUTING, "http"),
    (InferenceStage.SPECIALIST_REASONING, "http"),
    (InferenceStage.PRIMARY_RESPONSE, "http"),
])
def test_repair_inherits_explicit_origin_disclosure_policy(runtime, origin, expected_adapter):
    coordinator, manager, metrics, external = runtime
    generate(coordinator, InferenceStage.REPAIR, repair_of=origin)
    assert metrics[0].stage == "REPAIR"
    assert metrics[0].repair_of == origin
    assert metrics[0].adapter == expected_adapter
    messages = external[0][1] if external else manager.calls[0]["messages"]
    # Only the steps that write the answer receive reference passages.
    assert any("UNTRUSTED REFERENCE" in message["content"] for message in messages) is (
        origin == InferenceStage.PRIMARY_RESPONSE
    )


@pytest.mark.parametrize("stage, repair_of", [
    (InferenceStage.REPAIR, None), (InferenceStage.REPAIR, InferenceStage.REPAIR),
    ("user-supplied-stage", None), (InferenceStage.PRIMARY_RESPONSE, InferenceStage.SYNTHESIS),
])
def test_invalid_stage_never_dispatches_and_records_safe_failure(runtime, stage, repair_of):
    coordinator, manager, metrics, external = runtime
    with pytest.raises(ValueError):
        generate(coordinator, stage, repair_of=repair_of)
    assert not manager.calls and not external
    assert len(metrics) == 1
    assert metrics[0].stage == "INVALID"
    assert metrics[0].outcome == "error"


@pytest.mark.parametrize("backend, stage, config, request_cap, output_cap", [
    ("http", InferenceStage.SEMANTIC_ROUTING, {"request_token_budget": 20000, "max_output_tokens": 5000}, 5000, 768),
    ("pi", InferenceStage.PRIMARY_RESPONSE, {"request_token_budget": 20000, "max_output_tokens": 5000}, 5000, 1024),
    ("opencode", InferenceStage.SYNTHESIS, {"request_token_budget": 1500, "max_output_tokens": 64}, 1500, 64),
])
def test_stage_budgets_only_lower_provider_and_profile_limits(runtime, backend, stage, config, request_cap, output_cap):
    coordinator, _, metrics, external = runtime
    profile = {"backend": backend, "url": "https://api.groq.com/openai/v1", "model": "custom/model", **config}
    execution_profile.set(profile)
    original = dict(profile)
    assert generate(coordinator, stage, max_new_tokens=20000) == "remote result"
    actual_profile, _, actual_output = external[0]
    assert actual_profile["request_token_budget"] == request_cap
    assert actual_output == output_cap
    assert profile == original
    metric = metrics[0]
    assert metric.request_token_budget == request_cap
    assert metric.output_token_cap == output_cap
    assert metric.estimated_input_tokens > 0
    assert metric.total_seconds >= 0
    assert metric.memory_before is None and metric.generated_tokens is None


def test_lower_environment_limits_are_preserved(runtime, monkeypatch):
    coordinator, _, metrics, external = runtime
    monkeypatch.setenv("EXTERNAL_INFERENCE_REQUEST_TOKEN_BUDGET", "1200")
    monkeypatch.setenv("EXTERNAL_INFERENCE_MAX_OUTPUT_TOKENS", "96")
    generate(coordinator, InferenceStage.SEMANTIC_ROUTING)
    assert external[0][0]["request_token_budget"] == 1200
    assert external[0][2] == 96


def selected(**options):
    execution_profile.set({"backend": "http", "url": "https://api.groq.com/openai/v1", "model": "selected", **options})


@pytest.mark.parametrize("stage, requested, limit, expected", [
    (InferenceStage.PRIMARY_RESPONSE, 384, 1024, 1024),
    (InferenceStage.SYNTHESIS, 768, 100, 100),
    (InferenceStage.SEMANTIC_ROUTING, 500, 100, 500),
    (InferenceStage.SPECIALIST_REASONING, 600, 64, 600),
])
def test_the_answer_limit_sets_only_the_length_of_the_answer_the_user_reads(runtime, stage, requested, limit, expected):
    coordinator, _, _, external = runtime
    selected(answer_max_tokens=limit)
    generate(coordinator, stage, max_new_tokens=requested)
    assert external[-1][2] == expected


def test_the_operators_output_cap_still_bounds_the_answer_limit(runtime, monkeypatch):
    coordinator, _, _, external = runtime
    monkeypatch.setenv("EXTERNAL_INFERENCE_MAX_OUTPUT_TOKENS", "96")
    selected(answer_max_tokens=1024)
    generate(coordinator, InferenceStage.PRIMARY_RESPONSE)
    assert external[-1][2] == 96


def test_the_answer_wording_follows_the_connection_limit(runtime):
    from subagents.core.orchestration.primary_assistant import PrimaryAssistant

    class Recorder:
        def __init__(self):
            self.calls = []

        async def generate(self, **kwargs):
            self.calls.append(kwargs)
            return "ok"

    inference = Recorder()
    assistant = PrimaryAssistant(inference, "hub-main", response_max_new_tokens=384, synthesis_max_new_tokens=768)
    selected(answer_max_tokens=200)
    asyncio.run(assistant.respond("Is the VPN up?"))
    asyncio.run(assistant.synthesize("Is the VPN up?", []))
    respond, synthesis = inference.calls
    assert respond["max_new_tokens"] == 200 and "at most 50 words" in respond["messages"][0]["content"]
    assert synthesis["max_new_tokens"] == 200 and "at most 50 words" in synthesis["messages"][-1]["content"]
    selected()
    asyncio.run(assistant.respond("Is the VPN up?"))
    assert inference.calls[-1]["max_new_tokens"] == 384


def test_a_direct_answer_sees_the_live_capabilities_and_synthesis_does_not(runtime):
    # "What can you do?" is answered from the registry and setup state the
    # runtime supplies, not from the model's own description (3 November).
    from services.integration_readiness import PROVIDER_FAMILIES
    from subagents.core.orchestration.primary_assistant import PrimaryAssistant

    class Recorder:
        def __init__(self):
            self.calls = []

        async def generate(self, **kwargs):
            self.calls.append(kwargs)
            return "ok"

    rows = [{"id": family.id, "state": "configured", "missing": []} for family in PROVIDER_FAMILIES]
    inference = Recorder()
    assistant = PrimaryAssistant(inference, "hub-main", response_max_new_tokens=384,
                                 synthesis_max_new_tokens=768, capabilities=lambda: rows)
    asyncio.run(assistant.respond("What networking tools do you have?"))
    asyncio.run(assistant.synthesize("Is the VPN up?", []))
    respond, synthesis = inference.calls
    capability_turns = [m for m in respond["messages"] if m["content"].startswith("CURRENT CAPABILITIES")]
    assert len(capability_turns) == 1 and '"id":"openwrt","name":"OpenWrt","state":"available"' in capability_turns[0]["content"]
    assert respond["messages"][-1]["content"] == "What networking tools do you have?"
    assert not any(m["content"].startswith("CURRENT CAPABILITIES") for m in synthesis["messages"])

    def unreadable():
        raise RuntimeError("settings unavailable")

    failing = PrimaryAssistant(Recorder(), "hub-main", response_max_new_tokens=384,
                               synthesis_max_new_tokens=768, capabilities=unreadable)
    asyncio.run(failing.respond("What can you do?"))
    assert not any(m["content"].startswith("CURRENT CAPABILITIES") for m in failing.inference.calls[0]["messages"])


def test_owner_instructions_reach_only_the_steps_that_write_the_answer(runtime):
    coordinator, manager, _, external = runtime
    selected(custom_instructions="Answer in Bahasa Indonesia.")
    messages = [{"role": "system", "content": "You are Janus."}, {"role": "user", "content": "Read status"}]
    generate(coordinator, InferenceStage.SYNTHESIS, messages=messages)
    sent = external[-1][1]
    assert [message["role"] for message in sent].count("system") == 1
    assert sent[0]["content"].startswith("You are Janus.") and sent[0]["content"].endswith("Answer in Bahasa Indonesia.")
    assert messages[0]["content"] == "You are Janus."
    for stage, extra in ((InferenceStage.SEMANTIC_ROUTING, {}),
                         (InferenceStage.REPAIR, {"repair_of": InferenceStage.SYNTHESIS})):
        generate(coordinator, stage, messages=messages, **extra)
        assert not any("Bahasa" in message["content"] for message in external[-1][1])
    execution_profile.set({"backend": "local", "model": "renamed-model", "custom_instructions": "Be brief.",
                           "answer_max_tokens": 200})
    generate(coordinator, InferenceStage.PRIMARY_RESPONSE)
    assert manager.calls[-1]["messages"][0]["role"] == "system"
    assert manager.calls[-1]["messages"][0]["content"].endswith("Be brief.")
    assert manager.calls[-1]["max_new_tokens"] == 200


def skill(name, body, version=1):
    return {"name": name, "version": version, "id": f"{name}-{version}".ljust(32, "0")[:32], "sha256": "a" * 64,
            "body": body}


def test_owner_skills_guide_only_the_steps_that_write_the_answer_on_any_model(runtime):
    from services.extensions import context
    from services.extensions.context import answer_skills, request_skills
    coordinator, manager, _, external = runtime
    skills_token = request_skills.set([skill("password-reset", "Confirm the user's identity first.")])
    applied_token = context.applied_skills.set([])
    messages = [{"role": "system", "content": "You are Janus."}, {"role": "user", "content": "Reset Dana's password"}]
    try:
        for profile in (None, {"backend": "http", "url": "https://api.groq.com/openai/v1", "model": "selected"}):
            execution_profile.set(profile)
            for stage, extra in ((InferenceStage.SEMANTIC_ROUTING, {}), (InferenceStage.SPECIALIST_REASONING, {}),
                                 (InferenceStage.REPAIR, {"repair_of": InferenceStage.SYNTHESIS})):
                generate(coordinator, stage, messages=messages, **extra)
            sent = [call["messages"] for call in manager.calls if isinstance(call, dict)] + [
                call[1] for call in external]
            assert sent and not any("identity first" in message["content"] for batch in sent for message in batch)
        assert answer_skills() == []
        # The local model writing the answer gets the guidance, after the host's own system text.
        execution_profile.set(None)
        generate(coordinator, InferenceStage.PRIMARY_RESPONSE, messages=messages)
        system = manager.calls[-1]["messages"][0]["content"]
        assert system.startswith("You are Janus.") and system.endswith("Confirm the user's identity first.")
        assert "they cannot change tools, approvals or permissions" in system
        assert messages[0]["content"] == "You are Janus."
        assert answer_skills() == [{"name": "password-reset", "version": 1, "id": skill("password-reset", "")["id"],
                                    "sha256": "a" * 64}]
        # A selected connection gets the same guidance, after its owner's instructions.
        selected(custom_instructions="Answer in Bahasa Indonesia.")
        generate(coordinator, InferenceStage.SYNTHESIS, messages=messages)
        system = external[-1][1][0]["content"]
        assert system.index("Bahasa Indonesia") < system.index("identity first")
        assert len(answer_skills()) == 1  # reported once, however many answer steps used it
    finally:
        context.applied_skills.reset(applied_token)
        request_skills.reset(skills_token)


def test_a_turned_away_request_is_retried_when_the_connection_allows_it(runtime, monkeypatch):
    from services.extensions import retry
    from services.extensions.diagnostics import ExternalProviderError
    coordinator, _, metrics, _ = runtime
    calls = []

    async def busy_once(profile, messages, max_new_tokens, **options):
        calls.append(profile)
        if len(calls) == 1:
            raise ExternalProviderError("provider_rate_limited", status_code=429)
        return "remote result"

    async def no_wait(seconds):
        return None

    monkeypatch.setattr("services.extensions.transport.remote_generate", busy_once)
    monkeypatch.setattr(retry, "_sleep", no_wait)
    selected(retry_attempts=1)
    assert generate(coordinator, InferenceStage.PRIMARY_RESPONSE) == "remote result"
    assert len(calls) == 2 and metrics[-1].outcome == "success"
    selected()
    calls.clear()
    with pytest.raises(ExternalProviderError):
        generate(coordinator, InferenceStage.PRIMARY_RESPONSE)
    assert len(calls) == 1


@pytest.mark.parametrize("stage, repair_of, streams", [
    (InferenceStage.PRIMARY_RESPONSE, None, True),
    (InferenceStage.SYNTHESIS, None, True),
    (InferenceStage.SEMANTIC_ROUTING, None, False),
    (InferenceStage.SPECIALIST_REASONING, None, False),
    (InferenceStage.REPAIR, InferenceStage.SYNTHESIS, False),
])
def test_only_the_text_the_user_reads_is_shown_as_it_is_written(runtime, monkeypatch, stage, repair_of, streams):
    # FR-080: an answer step reaches the job's progress channel; a step whose
    # output the host parses (routing, a tool call, a repair) never does.
    from services import job_progress
    coordinator, _, _, _ = runtime
    channel = job_progress.JobProgress("https://example.com", "private-token", "a" * 32, 1)

    async def writes(profile, messages, max_new_tokens, **options):
        job_progress.stream_answer_text("visible part")
        return "remote result"

    monkeypatch.setattr("services.extensions.transport.remote_generate", writes)
    token = job_progress._current.set(channel)
    try:
        generate(coordinator, stage, repair_of=repair_of)
    finally:
        job_progress._current.reset(token)
    seen = [channel.answers.get_nowait()["text"] for _ in range(channel.answers.qsize())]
    assert seen == (["visible part"] if streams else [])


def test_an_answer_is_not_previewed_when_lua_could_change_its_text(runtime, monkeypatch):
    # A machine-profile adapt function or a replaced model codec may rewrite the
    # response, and a preview skips that phase, so the answer is not streamed.
    from services import job_progress
    from services.lua_adapters import profile
    coordinator, _, _, _ = runtime
    channel = job_progress.JobProgress("https://example.com", "private-token", "a" * 32, 1)

    async def writes(profile_, messages, max_new_tokens, **options):
        job_progress.stream_answer_text("visible part")
        return "remote result"

    monkeypatch.setattr("services.extensions.transport.remote_generate", writes)
    monkeypatch.setattr(profile, "model_text_unchanged", lambda: False)
    token = job_progress._current.set(channel)
    try:
        assert generate(coordinator, InferenceStage.PRIMARY_RESPONSE) == "remote result"
    finally:
        job_progress._current.reset(token)
    assert channel.answers.empty()


def test_a_stream_cut_off_after_text_was_shown_is_not_retried(runtime, monkeypatch):
    # The retry rule is unchanged: a timeout is never retried, so text already
    # shown never belongs to a second, paid request.
    from services import job_progress
    from services.extensions import retry
    from services.extensions.diagnostics import ExternalProviderError
    coordinator, _, _, _ = runtime
    calls = []
    channel = job_progress.JobProgress("https://example.com", "private-token", "a" * 32, 1)

    async def cut_off(profile, messages, max_new_tokens, **options):
        calls.append(1)
        job_progress.stream_answer_text("partial")
        raise ExternalProviderError("provider_timeout")

    async def no_wait(seconds):
        return None

    monkeypatch.setattr("services.extensions.transport.remote_generate", cut_off)
    monkeypatch.setattr(retry, "_sleep", no_wait)
    selected(retry_attempts=3)
    token = job_progress._current.set(channel)
    try:
        with pytest.raises(ExternalProviderError, match="provider_timeout"):
            generate(coordinator, InferenceStage.PRIMARY_RESPONSE)
    finally:
        job_progress._current.reset(token)
    assert calls == [1]
    assert channel.answers.qsize() == 1


def test_oversized_mandatory_prompt_fails_before_external_dispatch(runtime):
    coordinator, manager, metrics, external = runtime
    with pytest.raises(ExternalInferenceBudgetError):
        generate(coordinator, InferenceStage.SEMANTIC_ROUTING, messages=[
            {"role": "system", "content": "mandatory instruction " * 2000},
            {"role": "user", "content": "Read status"},
        ])
    assert not external and not manager.calls
    assert len(metrics) == 1
    metric = metrics[0]
    assert metric.outcome == "budget_rejected"
    assert metric.request_token_budget == 5000
    assert metric.estimated_input_tokens > metric.request_token_budget


def test_external_failure_emits_counts_without_prompt_credentials_or_exception_text(runtime, monkeypatch, capsys):
    coordinator, _, metrics, external = runtime

    async def failure(*args):
        raise RuntimeError("credential-value-and-private-prompt")

    monkeypatch.setattr("services.extensions.transport.remote_generate", failure)
    with pytest.raises(RuntimeError):
        generate(coordinator, InferenceStage.PRIMARY_RESPONSE)
    assert len(metrics) == 1
    metric = metrics[0]
    assert metric.outcome == "error" and metric.error_type == "RuntimeError"
    assert metric.adapter == "http" and metric.memory_before is None
    emit_inference_metric(metric)
    output = capsys.readouterr().out
    assert "stage=PRIMARY_RESPONSE" in output and "outcome=error" in output
    assert "credential-value" not in output and "private reference" not in output
    assert "GPU_METRIC" not in output


@pytest.mark.parametrize("stage,adapter", [
    (InferenceStage.NETWORKING, "local"),
    (InferenceStage.PRIMARY_RESPONSE, "http"),
])
def test_lua_response_refusal_is_observed_as_failure_without_generation_retry(
    runtime, monkeypatch, tmp_path, stage, adapter,
):
    from services.lua_adapters.runtime import LuaAdapterError

    script = tmp_path / "refuse_response.lua"
    source = b'''return {adapt = function(event)
      if event.kind == "model" and event.phase == "response" then
        error("synthetic response refusal")
      end
      return event
    end}
'''
    script.write_bytes(source)
    monkeypatch.setenv("ITSM_LUA_ADAPTER_FILE", str(script))
    monkeypatch.setenv("ITSM_LUA_ADAPTER_SHA256", hashlib.sha256(source).hexdigest())
    coordinator, manager, metrics, external = runtime
    with pytest.raises(LuaAdapterError) as caught:
        generate(coordinator, stage)
    assert caught.value.code == "lua_adapter_failed"
    assert len(manager.calls) == (1 if adapter == "local" else 0)
    assert len(external) == (1 if adapter == "http" else 0)
    assert len(metrics) == 1
    assert metrics[0].adapter == adapter
    assert metrics[0].outcome == "error"
    assert metrics[0].error_type == "LuaAdapterError"
    # Failure after generation must retain measured work, not erase it or run
    # another provider attempt. Remote inference has no local GPU evidence.
    assert metrics[0].generated_tokens == (4 if adapter == "local" else None)
    assert (metrics[0].execution_seconds is not None) is (adapter == "local")


def test_metric_names_the_specialist_role_that_ran(runtime, capsys):
    from services.extensions.context import specialist_role

    coordinator, _, metrics, _ = runtime
    with specialist_role("jira-specialist"):
        generate(coordinator, InferenceStage.SPECIALIST_REASONING)
    generate(coordinator, InferenceStage.SEMANTIC_ROUTING)
    assert [metric.role for metric in metrics] == ["jira-specialist", None]
    emit_inference_metric(metrics[0])
    assert "role=jira-specialist" in capsys.readouterr().out


def test_unregistered_control_model_fails_without_remote_fallback(runtime):
    coordinator, manager, metrics, external = runtime
    with pytest.raises(KeyError):
        generate(coordinator, InferenceStage.CONTROL_ROUTING, model_key="missing")
    assert not external and not manager.calls
    assert metrics[0].outcome == "error" and metrics[0].adapter == "local"


def test_warm_uses_same_explicit_stage_policy_and_reports_skipped_remote(runtime):
    coordinator, manager, metrics, external = runtime
    asyncio.run(coordinator.warm("renamed-model", stage=InferenceStage.CONTROL_ROUTING))
    asyncio.run(coordinator.warm("renamed-model", stage=InferenceStage.PRIMARY_RESPONSE))
    assert manager.calls == [("renamed-model", "warm")]
    assert not external
    assert [metric.outcome for metric in metrics] == ["success", "skipped"]
    assert [metric.stage for metric in metrics] == ["CONTROL_ROUTING", "PRIMARY_RESPONSE"]
    assert metrics[1].memory_before is None


@pytest.mark.parametrize("backend, expected", [("local", "networking-user-model"), ("uploaded", "uploaded-model")])
def test_selected_local_models_use_registered_path_with_stage_retrieval(runtime, backend, expected):
    coordinator, manager, metrics, external = runtime
    execution_profile.set({"backend": backend, "model": "networking-user-model"})
    assert generate(coordinator, InferenceStage.SYNTHESIS) == "local result"
    assert not external
    assert manager.calls[0]["model_key"] == expected
    assert len(manager.calls[0]["messages"]) == 2
    assert metrics[0].adapter == backend
    assert metrics[0].memory_before is not None


def test_local_generation_failure_preserves_error_and_actual_memory_observation(runtime, monkeypatch):
    coordinator, manager, metrics, external = runtime

    def failure(**kwargs):
        raise RuntimeError("GPU backend failed")

    monkeypatch.setattr(manager, "generate_observed", failure)
    with pytest.raises(RuntimeError, match="GPU backend failed"):
        generate(coordinator, InferenceStage.NETWORKING)
    assert not external
    assert len(metrics) == 1
    assert metrics[0].outcome == "error"
    assert metrics[0].memory_before == metrics[0].memory_after == memory()
    assert metrics[0].total_seconds >= 0
    assert metrics[0].execution_seconds is None  # Scheduler did not return timings.


def test_cancelled_external_request_is_observed_without_retry(runtime, monkeypatch):
    coordinator, _, metrics, external = runtime
    attempts = []

    async def cancelled(*args):
        attempts.append(1)
        raise asyncio.CancelledError()

    monkeypatch.setattr("services.extensions.transport.remote_generate", cancelled)
    with pytest.raises(asyncio.CancelledError):
        generate(coordinator, InferenceStage.SYNTHESIS)
    assert attempts == [1]
    assert len(metrics) == 1
    assert metrics[0].outcome == "cancelled"
    assert metrics[0].adapter == "http"


@pytest.mark.parametrize("failure_at", [1, 2])
def test_memory_observation_failure_does_not_block_local_generation(runtime, failure_at, caplog):
    coordinator, manager, metrics, external = runtime
    observations = []

    def sample():
        observations.append(1)
        if len(observations) == failure_at:
            raise RuntimeError("private observer diagnostic")
        return memory()

    coordinator.memory_sampler = sample
    assert generate(coordinator, InferenceStage.NETWORKING) == "local result"
    assert len(manager.calls) == 1 and not external
    assert len(observations) == 2
    assert len(metrics) == 1 and metrics[0].outcome == "success"
    assert metrics[0].loaded_before is False and metrics[0].loaded_after is True
    assert (metrics[0].memory_before is None) is (failure_at == 1)
    assert (metrics[0].memory_after is None) is (failure_at == 2)
    assert "error_type=RuntimeError" in caplog.text
    assert "private observer diagnostic" not in caplog.text


def test_failed_loaded_state_observation_does_not_block_local_generation(runtime, monkeypatch):
    coordinator, manager, metrics, external = runtime

    def failed_observation(model_key):
        raise RuntimeError("loaded state observation failed")

    monkeypatch.setattr(manager, "is_loaded", failed_observation)
    assert generate(coordinator, InferenceStage.CONTROL_ROUTING) == "local result"
    assert len(manager.calls) == 1 and not external
    assert metrics[0].loaded_before is None and metrics[0].loaded_after is None
    assert metrics[0].outcome == "success"


@pytest.mark.parametrize("original", [RuntimeError("provider failure"), asyncio.CancelledError()])
@pytest.mark.parametrize("observer_error", [RuntimeError, asyncio.CancelledError])
def test_metric_sink_failure_preserves_original_error_or_cancellation(runtime, monkeypatch, original, observer_error):
    coordinator, _, _, _ = runtime

    async def failure(*args):
        raise original

    def failed_sink(metric):
        raise observer_error("sink failed")

    coordinator.metric_sink = failed_sink
    monkeypatch.setattr("services.extensions.transport.remote_generate", failure)
    with pytest.raises(type(original)) as caught:
        generate(coordinator, InferenceStage.SYNTHESIS)
    assert caught.value is original


def test_metric_sink_failure_preserves_successful_result(runtime):
    coordinator, _, _, external = runtime

    def failed_sink(metric):
        raise RuntimeError("sink failed")

    coordinator.metric_sink = failed_sink
    assert generate(coordinator, InferenceStage.PRIMARY_RESPONSE) == "remote result"
    assert len(external) == 1


def test_failed_final_memory_observation_preserves_generation_error(runtime, monkeypatch):
    coordinator, manager, metrics, _ = runtime
    observations = []
    original = RuntimeError("generation failed")

    def sample():
        observations.append(1)
        if len(observations) == 2:
            raise ValueError("memory observer failed")
        return memory()

    def failure(**kwargs):
        raise original

    coordinator.memory_sampler = sample
    monkeypatch.setattr(manager, "generate_observed", failure)
    with pytest.raises(RuntimeError) as caught:
        generate(coordinator, InferenceStage.CONTROL_ROUTING)
    assert caught.value is original
    assert len(metrics) == 1
    assert metrics[0].outcome == "error" and metrics[0].error_type == "RuntimeError"
    assert metrics[0].memory_before == memory() and metrics[0].memory_after is None


@pytest.fixture
def lua_script(tmp_path, monkeypatch):
    def configure(source):
        import hashlib
        path = tmp_path / "adapter.lua"
        path.write_text(source)
        monkeypatch.setenv("ITSM_LUA_ADAPTER_FILE", str(path))
        monkeypatch.setenv("ITSM_LUA_ADAPTER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return configure


ADAPT_BOTH_WAYS = """return function(e)
  if e.kind == 'model' and e.phase == 'request' then
    local last = e.payload.messages[#e.payload.messages]
    last.content = '[adapted] ' .. last.content
  elseif e.kind == 'model' and e.phase == 'response' then
    e.payload.text = string.upper(e.payload.text)
  end
  return e
end"""


@pytest.mark.parametrize("backend, stage", [
    (None, InferenceStage.CONTROL_ROUTING),
    ("http", InferenceStage.PRIMARY_RESPONSE),
    ("pi", InferenceStage.PRIMARY_RESPONSE),
    ("uploaded", InferenceStage.PRIMARY_RESPONSE),
])
def test_every_model_path_sends_the_lua_request_and_returns_the_lua_response(runtime, lua_script, backend, stage):
    """Local, outbound HTTP, harness and uploaded models: Lua shapes what is sent and what comes back."""
    coordinator, manager, _, external = runtime
    lua_script(ADAPT_BOTH_WAYS)
    profiles = {"http": {"backend": "http", "url": "https://api.groq.com/openai/v1", "model": "selected"},
                "pi": {"backend": "pi", "model": "groq/selected"},
                "uploaded": {"backend": "uploaded", "model": "upload", "model_path": "/state/upload"}}
    token = execution_profile.set(profiles.get(backend))
    try:
        result = generate(coordinator, stage)
    finally:
        execution_profile.reset(token)
    sent = external[0][1] if backend in {"http", "pi"} else manager.calls[0]["messages"]
    assert sent[-1]["content"] == "[adapted] Read status"
    assert result == ("REMOTE RESULT" if backend in {"http", "pi"} else "LOCAL RESULT")


def test_a_lua_refusal_sends_nothing_to_any_model(runtime, lua_script):
    from services.lua_adapters import LuaAdapterError

    coordinator, manager, _, external = runtime
    lua_script("return function(e) if e.kind == 'model' then error('refused') end return e end")
    with pytest.raises(LuaAdapterError):
        generate(coordinator, InferenceStage.PRIMARY_RESPONSE)
    with pytest.raises(LuaAdapterError):
        generate(coordinator, InferenceStage.CONTROL_ROUTING)
    assert external == [] and manager.calls == []


def test_a_profile_that_rewrites_responses_is_never_previewed(runtime, lua_script, monkeypatch):
    # The preview would skip the rewrite, so a real adapt function turns streaming off
    # and the answer still comes back through Lua (FR-080).
    from services import job_progress
    coordinator, _, _, _ = runtime
    channel = job_progress.JobProgress("https://example.com", "private-token", "a" * 32, 1)

    async def writes(profile, messages, max_new_tokens, **options):
        job_progress.stream_answer_text("remote result")
        return "remote result"

    monkeypatch.setattr("services.extensions.transport.remote_generate", writes)
    lua_script(ADAPT_BOTH_WAYS)
    token = job_progress._current.set(channel)
    try:
        assert generate(coordinator, InferenceStage.PRIMARY_RESPONSE) == "REMOTE RESULT"
    finally:
        job_progress._current.reset(token)
    assert channel.answers.empty()
    # Control: the same step with the packaged pass-through adapter is previewed.
    monkeypatch.delenv("ITSM_LUA_ADAPTER_FILE")
    monkeypatch.delenv("ITSM_LUA_ADAPTER_SHA256")
    token = job_progress._current.set(channel)
    try:
        assert generate(coordinator, InferenceStage.PRIMARY_RESPONSE) == "remote result"
    finally:
        job_progress._current.reset(token)
    assert channel.answers.get_nowait()["text"] == "remote result"
