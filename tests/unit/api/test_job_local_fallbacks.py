"""A job's result names the steps that ran on the local model because the selected connection could not be
reached (owner decision 8 Dec 2026), and says nothing when every step ran where it was sent."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from services.extensions import context
from subagents.core.definitions.types import HubResult
from subagents.llm.runtime.stages import InferenceStage


def run_job(monkeypatch, tmp_path, *, falls_back):
    import api.app as api
    from services.extensions.service import extension_store

    monkeypatch.setenv("EXTENSION_STORAGE_ROOT", str(tmp_path / "extensions"))
    extension_store.cache_clear()
    completions = []

    class Hub:
        async def run(self, message, **kwargs):
            if falls_back:
                context.record_local_fallback({"id": "d" * 32}, stage=InferenceStage.SEMANTIC_ROUTING,
                                              repair_of=None, reason="provider_connection_failed")
            return HubResult(status="success", user_request=message, answer="done", results=[])

    @asynccontextmanager
    async def progress(*args, **kwargs):
        yield

    async def heartbeat(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("services.job_progress.job_progress", progress)
    monkeypatch.setattr(api, "job_heartbeat_worker", heartbeat)
    request = api.JobExecuteRequest.model_validate({
        "job_id": "e" * 32, "user_id": "alice", "message": "status of node alpha", "attempt": 1, "context": []})
    runtime = SimpleNamespace(
        settings=SimpleNamespace(), hub=Hub(), active_jobs={request.job_id: object()},
        trajectory_recorder=SimpleNamespace(record=lambda **kwargs: None),
        continual_automation_service=None,
        completion_outbox=SimpleNamespace(put=lambda *args: completions.append(args)),
        outbox_wakeup=asyncio.Event(),
    )
    asyncio.run(api.execute_job(runtime, request))
    return completions[0][2]["result"]


def test_the_result_names_each_step_that_ran_on_the_local_model(monkeypatch, tmp_path):
    result = run_job(monkeypatch, tmp_path, falls_back=True)
    assert result["status"] == "success"
    assert result["local_fallbacks"] == [
        {"stage": "SEMANTIC_ROUTING", "repair_of": None, "reason": "provider_connection_failed"}]


def test_a_job_without_a_fallback_has_no_fallback_field(monkeypatch, tmp_path):
    assert "local_fallbacks" not in run_job(monkeypatch, tmp_path, falls_back=False)
