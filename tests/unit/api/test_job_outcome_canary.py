"""Every finished job reports its specialists' outcome codes to the continual service (owner, 3 Dec 2026:
"Capture outcomes only (agent and result code), no chat text"), whether or not trajectories are captured,
and a failing observer never changes the job's outcome."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from subagents.core.definitions.types import AgentResult, HubResult


def run_job(monkeypatch, observer, tmp_path):
    import api.app as api
    from services.extensions.service import extension_store

    monkeypatch.setenv("EXTENSION_STORAGE_ROOT", str(tmp_path / "extensions"))
    extension_store.cache_clear()

    completions = []

    class Hub:
        async def run(self, message, **kwargs):
            return HubResult(status="success", user_request=message, answer="done", results=[
                AgentResult(task_id="t", agent_name="proxmox-specialist", status="success",
                            execution_provenance={"model_key": "proxmox-auto-1"})])

    @asynccontextmanager
    async def progress(*args, **kwargs):
        yield

    async def heartbeat(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("services.job_progress.job_progress", progress)
    monkeypatch.setattr(api, "job_heartbeat_worker", heartbeat)
    request = api.JobExecuteRequest.model_validate({
        "job_id": "c" * 32, "user_id": "alice", "message": "list my guests", "attempt": 1, "context": []})
    runtime = SimpleNamespace(
        settings=SimpleNamespace(), hub=Hub(), active_jobs={request.job_id: object()},
        trajectory_recorder=SimpleNamespace(record=lambda **kwargs: None),       # capture is off
        continual_automation_service=observer,
        completion_outbox=SimpleNamespace(put=lambda *args: completions.append(args)),
        outbox_wakeup=asyncio.Event(),
    )
    asyncio.run(api.execute_job(runtime, request))
    return completions


def test_a_finished_job_reports_its_outcomes_with_capture_off(monkeypatch, tmp_path):
    seen = []
    observer = SimpleNamespace(observe_job_outcome=lambda result: seen.append(result))
    completions = run_job(monkeypatch, observer, tmp_path)
    assert [[(step.agent_name, step.outcome_code) for step in result.results] for result in seen] == [
        [("proxmox-specialist", None)]]
    assert completions[0][2]["result"]["status"] == "success"


def test_a_failing_observer_never_changes_the_jobs_outcome(monkeypatch, tmp_path):
    def broken(result):
        raise RuntimeError("canary file unreadable")

    completions = run_job(monkeypatch, SimpleNamespace(observe_job_outcome=broken), tmp_path)
    assert completions[0][2]["result"]["status"] == "success"
