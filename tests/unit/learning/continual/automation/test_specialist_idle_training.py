"""Idle training of the small local specialists.

Each idle cycle picks one small specialist whose reviewed training set changed
since its last candidate, trains a QLoRA candidate under the same breathing-room
limits as the Hub cycle, checks it on the specialist's held-out cases and keeps
it as an unregistered candidate. Nothing here changes what serves requests.
"""
import asyncio
import dataclasses
import itertools
import json
import subprocess
import threading
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from learning.continual.automation import specialists as specialists_module
from learning.continual.automation.config import ContinualAutomationSettings
from learning.continual.automation.limiter import TrainingYielded
from learning.continual.automation.specialists import (
    SpecialistCandidateStore,
    SpecialistIdleTrainer,
    SpecialistTarget,
    small_specialist_targets,
)

MODEL_PROFILES = {
    "small-base": SimpleNamespace(backend="hf-causal", model_path=Path("small"), adapter_path=None),
    "small-trained": SimpleNamespace(backend="hf-causal", model_path=Path("small"), adapter_path=Path("adapter")),
    "hub-main": SimpleNamespace(backend="ministral", model_path=Path("hub"), adapter_path=None),
}


def write_config(directory: Path, name: str, *, base: str, candidate: str, agent: str) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps({
        "schema": "specialist-training-config.v1", "specialist": agent,
        "agent_definition": f"subagents/agents/{agent}.md", "base_model_key": base,
        "candidate_model_key": candidate, "worker_prompt_profile": "compact", "max_new_tokens": 96,
        "examples": [], "eval_cases": [],
    }), encoding="utf-8")
    return path


def weights(megabytes: int):
    return lambda _profile: megabytes * 2**20


def test_only_small_local_models_are_idle_training_targets(tmp_path):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    write_config(tmp_path, "developer", base="hub-main", candidate="developer-func-trained", agent="developer-specialist")
    write_config(tmp_path, "missing", base="no-such-profile", candidate="x", agent="ticket-specialist")
    sizes = {"small-base": 900, "hub-main": 7300}
    targets = small_specialist_targets(
        config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
        weights_bytes=lambda profile: sizes[next(k for k, v in MODEL_PROFILES.items() if v is profile)] * 2**20)
    assert [(target.name, target.base_model_key) for target in targets] == [("account", "small-base")]


def test_external_training_files_beside_a_config_belong_to_it(tmp_path):
    write_config(tmp_path, "networking", base="small-base", candidate="small-trained", agent="networking-specialist")
    (tmp_path / "networking-safety-train.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "networking-unhinted-train.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "access-train.jsonl").write_text("{}\n", encoding="utf-8")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    assert [path.name for path in target.external_sft_jsonl] == [
        "networking-safety-train.jsonl", "networking-unhinted-train.jsonl"]


def test_a_target_has_new_material_only_when_its_inputs_changed(tmp_path):
    config = write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprint = target.fingerprint(catalog="catalog-a")
    assert store.needs_training(target, fingerprint)
    store.record(target, fingerprint=fingerprint, outcome="candidate", candidate=None)
    assert not store.needs_training(target, target.fingerprint(catalog="catalog-a"))
    # A reviewed example added to the config, or a changed tool catalog, is new material.
    config.write_text(config.read_text(encoding="utf-8").replace('"examples": []', '"examples": [{"tool_name": "a", '
                                                                 '"user_request": "b", "arguments": {}}]'),
                      encoding="utf-8")
    assert store.needs_training(target, target.fingerprint(catalog="catalog-a"))


def test_a_changed_tool_catalog_alone_is_new_material(tmp_path):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    store.record(target, fingerprint=target.fingerprint(catalog="catalog-a"), outcome="candidate", candidate=None)
    assert not store.needs_training(target, target.fingerprint(catalog="catalog-a"))
    assert store.needs_training(target, target.fingerprint(catalog="catalog-b"))


def test_an_interrupted_run_does_not_count_as_trained(tmp_path):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprint = target.fingerprint(catalog="catalog")
    store.record(target, fingerprint=fingerprint, outcome="interrupted", candidate=None)
    assert store.needs_training(target, fingerprint)


def test_a_failed_run_is_retried_when_the_worker_code_changes(tmp_path):
    """A fixed worker is not blocked forever by a failure recorded by the broken one."""
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprint = target.fingerprint(catalog="catalog")
    store.record(target, fingerprint=fingerprint, outcome="failed", candidate=None, worker_digest="worker-a")
    now = datetime.now(timezone.utc)
    assert not store.needs_training(target, fingerprint, worker_digest="worker-a", now=now)
    assert store.needs_training(target, fingerprint, worker_digest="worker-b", now=now)


def test_a_run_whose_stage_crashed_is_retried_when_the_worker_code_changes(tmp_path):
    """A stage that crashed (a worker bug: DPO under fp16 on Kaggle, 1 Dec 2026) never had its chance, so the
    run is tried again once the worker code changes, although a verdict was recorded. A verdict from a run in
    which no stage crashed stands."""
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprint = target.fingerprint(catalog="catalog")
    for outcome in ("rejected", "candidate"):
        store.record(target, fingerprint=fingerprint, outcome=outcome, candidate=None, worker_digest="worker-a",
                     stage_errors=["dpo"])
        assert not store.needs_training(target, fingerprint, worker_digest="worker-a")
        assert store.needs_training(target, fingerprint, worker_digest="worker-b")
    store.record(target, fingerprint=fingerprint, outcome="rejected", candidate=None, worker_digest="worker-a",
                 stage_errors=[])
    assert not store.needs_training(target, fingerprint, worker_digest="worker-b")


def test_a_verdict_recorded_before_stage_errors_were_kept_reads_the_crash_from_its_run(tmp_path):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprint = target.fingerprint(catalog="catalog")
    run = tmp_path / "run"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"outcome": "trained", "stages": [
        {"stage": "sft", "ran": True, "kept": True, "reason": "better"},
        {"stage": "dpo", "ran": False, "kept": False, "reason": "dpo failed: NotImplementedError: x",
         "error": "NotImplementedError: x"}]}), encoding="utf-8")
    store.record(target, fingerprint=fingerprint, outcome="rejected", candidate=None, worker_digest="worker-a",
                 run_directory=str(run))                    # judged from a fetched run
    assert store.needs_training(target, fingerprint, worker_digest="worker-b")
    store.record(target, fingerprint=fingerprint, outcome="rejected", candidate=None, worker_digest="worker-a",
                 reason="dpo failed: NotImplementedError: x")    # a run that kept nothing: its one stage reason
    assert store.needs_training(target, fingerprint, worker_digest="worker-b")
    store.record(target, fingerprint=fingerprint, outcome="rejected", candidate=None, worker_digest="worker-a",
                 reason="no stage beat the specialist it started from")
    assert not store.needs_training(target, fingerprint, worker_digest="worker-b")


def test_a_failed_run_is_retried_after_its_cooldown(tmp_path):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprint = target.fingerprint(catalog="catalog")
    store.record(target, fingerprint=fingerprint, outcome="failed", candidate=None, worker_digest="worker-a",
                 attempted_at="2026-11-25T05:00:00Z")
    soon = datetime(2026, 11, 25, 8, 0, tzinfo=timezone.utc)
    later = soon + timedelta(seconds=specialists_module.FAILED_RETRY_SECONDS)
    assert not store.needs_training(target, fingerprint, worker_digest="worker-a", now=soon)
    assert store.needs_training(target, fingerprint, worker_digest="worker-a", now=later)


def test_targets_take_turns_starting_with_the_longest_waiting(tmp_path):
    for name in ("access", "account", "networking"):
        write_config(tmp_path, name, base="small-base", candidate=f"{name}-trained", agent=f"{name}-specialist")
    targets = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                       weights_bytes=weights(900))
    store = SpecialistCandidateStore(tmp_path / "state")
    fingerprints = {target.name: target.fingerprint(catalog="catalog") for target in targets}
    assert store.next_target(targets, fingerprints).name == "access"
    store.record(targets[0], fingerprint=fingerprints["access"], outcome="interrupted", candidate=None)
    # An interrupted target goes to the back of the line instead of blocking the others.
    assert store.next_target(targets, fingerprints).name == "account"
    for target in targets:
        store.record(target, fingerprint=fingerprints[target.name], outcome="candidate", candidate=None)
    assert store.next_target(targets, fingerprints) is None


class Scheduler:
    active = False
    queue_depth = 0

    async def run(self, *, priority, work):
        return await asyncio.to_thread(work)


def build_trainer(tmp_path: Path, monkeypatch, *, train, evaluate):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    unloaded = []
    runtime = SimpleNamespace(active_jobs={}, gpu_scheduler=Scheduler(),
                              model_manager=SimpleNamespace(unload_all=lambda: unloaded.append(1)))
    settings = ContinualAutomationSettings(enabled=True, auto_train=True, step_pause_seconds=0.0)
    budgets = []
    monkeypatch.setattr(specialists_module, "gpu_budget", lambda **kw: budgets.append(kw) or nullcontext())
    monkeypatch.setattr(specialists_module, "train_candidate", train)
    monkeypatch.setattr(specialists_module, "evaluate_candidate", evaluate)
    monkeypatch.setattr(specialists_module, "release_training_memory", lambda: None)
    idle = SpecialistIdleTrainer(runtime=runtime, settings=settings, targets=[target],
                                 store=SpecialistCandidateStore(tmp_path / "state"),
                                 work_root=tmp_path / "work", catalog_fingerprint=lambda _target: "catalog",
                                 yield_reason=lambda: None)
    idle.budgets = budgets
    return idle, runtime, unloaded


def test_a_cycle_trains_one_candidate_checks_it_and_registers_nothing(tmp_path, monkeypatch):
    calls = {}

    def train(*, target, output_root, between_steps, limits):
        calls["train"] = target.name
        between_steps()
        return SimpleNamespace(adapter_directory=str(output_root / "runs" / "r1" / "adapter"),
                               output_directory=str(output_root / "runs" / "r1"))

    def evaluate(*, target, manifest, report_path):
        if manifest is None:
            return None  # no specialist serving yet
        calls["evaluate"] = manifest.adapter_directory
        return SimpleNamespace(passed=9, total=9, promotion_gate_passed=True)

    idle, _runtime, unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    result = asyncio.run(idle.run_cycle())
    assert (result.specialist, result.outcome, result.gate_passed) == ("account", "candidate", True)
    assert (result.passed, result.total, result.serving_passed) == (9, 9, None)
    assert calls["train"] == "account" and calls["evaluate"].endswith("adapter")
    assert unloaded == [1]
    # The candidate stays where training wrote it; serving settings are untouched.
    assert result.candidate.endswith("adapter")
    # Trained once for these inputs: the next idle cycle has nothing to do.
    assert asyncio.run(idle.run_cycle()) is None


def test_a_candidate_is_compared_with_the_specialist_serving_now(tmp_path, monkeypatch):
    train = lambda **kwargs: SimpleNamespace(adapter_directory="a", output_directory="o")  # noqa: E731

    def evaluate(*, target, manifest, report_path):
        # The serving specialist is checked on the same held-out cases.
        if manifest is None:
            return SimpleNamespace(passed=9, total=9, promotion_gate_passed=True)
        return SimpleNamespace(passed=8, total=9, promotion_gate_passed=False)

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.passed, result.serving_passed) == ("rejected", 8, 9)


def test_a_candidate_that_fails_its_held_out_cases_is_kept_as_rejected(tmp_path, monkeypatch):
    train = lambda **kwargs: SimpleNamespace(adapter_directory="a", output_directory="o")  # noqa: E731
    evaluate = lambda **kw: None if kw["manifest"] is None else SimpleNamespace(  # noqa: E731
        passed=7, total=9, promotion_gate_passed=False)
    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.gate_passed, result.passed, result.total) == ("rejected", False, 7, 9)
    assert asyncio.run(idle.run_cycle()) is None


def test_a_request_during_training_stops_it_and_the_specialist_is_tried_again_later(tmp_path, monkeypatch):
    def train(*, target, output_root, between_steps, limits):
        raise TrainingYielded("request_waiting")

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train,
                                              evaluate=lambda **_: pytest.fail("must not evaluate"))
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("interrupted", "request_waiting")
    assert idle.store.needs_training(idle.targets[0], idle.targets[0].fingerprint(catalog="catalog"))


def test_a_request_waiting_at_handover_keeps_the_serving_models(tmp_path, monkeypatch):
    idle, _runtime, unloaded = build_trainer(tmp_path, monkeypatch, train=lambda **_: pytest.fail("must not train"),
                                             evaluate=lambda **_: pytest.fail("must not evaluate"))
    idle.yield_reason = lambda: "request_waiting"
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("interrupted", "request_waiting")
    assert unloaded == []


def test_training_uses_the_limiter_between_optimizer_steps(tmp_path, monkeypatch):
    seen = []

    def train(*, target, output_root, between_steps, limits):
        between_steps()
        seen.append("stepped")
        idle.yield_reason = lambda: "on_battery"
        between_steps()
        pytest.fail("training must stop on battery")

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train,
                                              evaluate=lambda **_: pytest.fail("must not evaluate"))
    result = asyncio.run(idle.run_cycle())
    assert seen == ["stepped"]
    assert (result.outcome, result.reason) == ("interrupted", "on_battery")


def test_a_failed_run_is_recorded_and_not_retried_immediately(tmp_path, monkeypatch):
    def train(**_):
        raise ValueError("Target exceeds max_length: account-sft-0001")

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train,
                                              evaluate=lambda **_: pytest.fail("must not evaluate"))
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "failed" and "max_length" in result.reason
    # Same inputs and the same worker code: the failure waits for its cooldown, not another idle window.
    assert asyncio.run(idle.run_cycle()) is None
    # A worker whose code changed may have fixed the failure, so the next cycle tries it again.
    idle.worker_digest = lambda: "different-worker"
    assert asyncio.run(idle.run_cycle()) is not None


def test_work_files_of_a_stopped_run_are_removed(tmp_path, monkeypatch):
    def train(*, target, output_root, between_steps, limits):
        (output_root / "runs" / "r1").mkdir(parents=True)
        raise TrainingYielded("request_waiting")

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train,
                                              evaluate=lambda **_: pytest.fail("must not evaluate"))
    asyncio.run(idle.run_cycle())
    assert list((tmp_path / "work").glob("*/runs/*")) == []


def test_unreadable_state_starts_fresh_instead_of_stopping_training(tmp_path):
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "specialists.json").write_text("{not json", encoding="utf-8")
    store = SpecialistCandidateStore(tmp_path / "state")
    assert store.needs_training(target, target.fingerprint(catalog="catalog"))


def test_training_memory_is_released_after_every_run(tmp_path, monkeypatch):
    released = []
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")

    def train(*, target, output_root, between_steps, limits):
        raise TrainingYielded("request_waiting")

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train,
                                              evaluate=lambda **_: pytest.fail("must not evaluate"))
    monkeypatch.setattr(specialists_module, "release_training_memory", lambda: released.append(1))
    asyncio.run(idle.run_cycle())
    assert released == [1]


def test_releasing_training_memory_forgets_the_8bit_optimizer_overrides(monkeypatch):
    # The Trainer registers the embedding with bitsandbytes' process-wide optimizer
    # manager and never removes it, which keeps the whole model alive after training.
    manager = SimpleNamespace(module_weight_config_triple=[("embedding", "weight", {"optim_bits": 32})],
                              pid2config={1: {}}, index2config={(0, 0): {}}, uses_config_override=True)
    monkeypatch.setattr(specialists_module, "_bitsandbytes_manager", lambda: manager)
    specialists_module.release_training_memory()
    assert manager.module_weight_config_triple == [] and manager.pid2config == {} and manager.index2config == {}


def test_training_runs_inside_the_gpu_share_of_the_breathing_room_settings(tmp_path, monkeypatch):
    train = lambda **kwargs: SimpleNamespace(adapter_directory="a", output_directory="o")  # noqa: E731
    evaluate = lambda **kw: None if kw["manifest"] is None else SimpleNamespace(  # noqa: E731
        passed=9, total=9, promotion_gate_passed=True)
    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    asyncio.run(idle.run_cycle())
    assert idle.budgets == [{"fraction": idle.settings.gpu_memory_fraction,
                             "min_free_gib": idle.settings.min_free_gpu_gib}]


class FakeProcess:
    def __init__(self):
        self.returncode, self.killed = None, False

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("worker", timeout)
        return self.returncode

    def kill(self):
        self.killed, self.returncode = True, -9


class FakeWorker:
    """LocalTransport's interface. The job 'runs' for a few polls, then writes the result it was given,
    as the real worker does; ``stops=False`` is a worker that never reaches its next step."""

    def __init__(self, root: Path, *, result, polls=2, stops=True):
        self.root, self.result, self.polls, self.stops = Path(root), result, polls, stops
        self.process, self.calls = FakeProcess(), []

    def send(self, job_folder, job_id):
        self.calls.append("send")

    def start(self, job_id):
        self.calls.append("start")
        self.job_id = job_id
        (self.root / "runs").mkdir(parents=True, exist_ok=True)  # as LocalTransport.start, with the log
        (self.root / "runs" / f"{job_id}.log").write_text("worker log", encoding="utf-8")
        return self.process

    def running(self, job_id):
        if self.process.returncode is not None:
            return False
        if self.polls:
            self.polls -= 1
            return True
        self.finish(self.result)
        return False

    def finish(self, result):
        from learning.worker.stages import fingerprint_directory

        run = self.root / "runs" / self.job_id
        run.mkdir(parents=True, exist_ok=True)
        if result is None:  # killed before it could write a result (the kernel's OOM killer)
            self.process.returncode = -9
            return
        if result["outcome"] == "trained":
            (run / "final").mkdir()
            (run / "final" / "adapter_model.safetensors").write_bytes(b"weights")
            result = result | {"final_adapter": "final", "final_adapter_sha256": fingerprint_directory(run / "final")}
        (run / "result.json").write_text(json.dumps({"job_id": self.job_id} | result), encoding="utf-8")
        self.process.returncode = 0

    def stop(self, job_id):
        self.calls.append("stop")
        (self.root / "runs" / f"{job_id}.stop").write_text("yield\n", encoding="utf-8")
        if self.stops:
            self.finish({"outcome": "interrupted", "error": "the host asked the worker to yield"})

    def fetch(self, job_id, destination=None):
        return self.root / "runs" / job_id

    def clean(self, job_id):
        self.calls.append("clean")


def train_with(tmp_path, monkeypatch, worker, *, between_steps=lambda: None):
    jobs = []

    def build_job(target, *, profiles, directory, stages, stamp, device, settings, earlier_runs=None):
        jobs.append({"target": target.name, "stages": tuple(stages), "device": device, "settings": settings,
                     "directory": Path(directory), "stamp": stamp, "profiles": profiles,
                     "earlier_runs": earlier_runs})
        Path(directory).mkdir(parents=True)
        (Path(directory) / "job.json").write_text("{}", encoding="utf-8")
        return directory

    monkeypatch.setattr(specialists_module, "model_profiles", lambda: MODEL_PROFILES)
    monkeypatch.setattr(specialists_module, "build_specialist_job", build_job)
    monkeypatch.setattr(specialists_module, "local_transport", lambda root: worker)
    monkeypatch.setattr(specialists_module, "candidate_manifest",
                        lambda target, candidate, run_directory: SimpleNamespace(
                            adapter_directory=candidate["adapter_directory"], output_directory=str(run_directory)))
    monkeypatch.setattr(specialists_module, "WORKER_POLL_SECONDS", 0)
    write_config(tmp_path, "account", base="small-base", candidate="small-trained", agent="account-specialist")
    [target] = small_specialist_targets(config_directory=tmp_path, profiles=MODEL_PROFILES, max_weights_gib=2.0,
                                        weights_bytes=weights(900))
    manifest = specialists_module.train_candidate(
        target=target, output_root=worker.root, between_steps=between_steps,
        limits={"step_pause_seconds": 2.0, "gpu_memory_fraction": 0.85})
    return manifest, jobs


def test_the_one_portable_worker_trains_the_candidate_in_its_own_process(tmp_path, monkeypatch):
    """Owner decision (18 November): every specialist trains under one trainer; only the job differs."""
    worker = FakeWorker(tmp_path / "work" / "account", result={"outcome": "trained", "final_stage": "sft"})
    manifest, jobs = train_with(tmp_path, monkeypatch, worker)
    [job] = jobs
    assert (job["target"], job["stages"], job["device"]) == ("account", ("merge", "sft", "dpo"), "cuda")
    assert job["earlier_runs"] == tmp_path / "work" / "account" / "runs"   # merge's candidates, same base only
    assert job["profiles"] is MODEL_PROFILES
    # The worker shares this machine: the idle cycle's breathing room travels with the job.
    assert job["settings"]["limits"] == {"step_pause_seconds": 2.0, "gpu_memory_fraction": 0.85}
    assert job["settings"]["sft"] == {"epochs": 4, "max_length": 1536}
    assert job["directory"] == worker.root / "jobs" / f"account-{job['stamp']}"
    assert worker.calls == ["send", "start", "clean"]
    # The candidate is the adapter the worker reported, taken only after its digest matched.
    run = worker.root / "runs" / f"account-{job['stamp']}"
    assert Path(manifest.adapter_directory) == (run / "final").resolve()
    assert manifest.output_directory == str(run)


def test_a_worker_run_in_which_no_stage_beat_the_start_gives_no_candidate(tmp_path, monkeypatch):
    worker = FakeWorker(tmp_path / "work" / "account",
                        result={"outcome": "no_improvement", "baseline": {"passed": 13, "total": 13}})
    manifest, _jobs = train_with(tmp_path, monkeypatch, worker)
    assert manifest is None


def test_a_failed_worker_run_reports_the_workers_own_error(tmp_path, monkeypatch):
    worker = FakeWorker(tmp_path / "work" / "account",
                        result={"outcome": "failed", "error": "OutOfMemoryError: CUDA out of memory"})
    with pytest.raises(RuntimeError, match="OutOfMemoryError"):
        train_with(tmp_path, monkeypatch, worker)
    assert worker.calls[-1] == "clean"


def test_a_worker_killed_before_it_wrote_a_result_fails_with_its_exit_code_and_log(tmp_path, monkeypatch):
    worker = FakeWorker(tmp_path / "work" / "account", result=None)
    with pytest.raises(RuntimeError, match=r"exit code -9 .*runs/account-\d{8}T\d{6}Z\.log"):
        train_with(tmp_path, monkeypatch, worker)


def test_a_request_while_the_worker_trains_stops_it_and_keeps_nothing(tmp_path, monkeypatch):
    worker = FakeWorker(tmp_path / "work" / "account", result={"outcome": "trained"}, polls=5)
    checks = []

    def between_steps():
        checks.append(1)
        if len(checks) == 2:
            raise TrainingYielded("request_waiting")

    with pytest.raises(TrainingYielded):
        train_with(tmp_path, monkeypatch, worker, between_steps=between_steps)
    assert worker.calls == ["send", "start", "stop", "clean"]
    assert not worker.process.killed
    # Nothing of the stopped run stays: not its output, its stop request or its log.
    assert list((worker.root / "runs").iterdir()) == []


def test_a_worker_that_does_not_reach_its_next_step_in_time_is_killed(tmp_path, monkeypatch):
    worker = FakeWorker(tmp_path / "work" / "account", result={"outcome": "trained"}, polls=5, stops=False)
    monkeypatch.setattr(specialists_module, "WORKER_GRACE_SECONDS", 0)

    def between_steps():
        raise TrainingYielded("request_waiting")

    with pytest.raises(TrainingYielded):
        train_with(tmp_path, monkeypatch, worker, between_steps=between_steps)
    assert worker.process.killed


def test_the_worker_process_gets_no_service_secrets_and_downloads_nothing(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("TAILSCALE_CLIENT_SECRET", "not-for-the-worker")
    monkeypatch.setenv("ITSM_LINK_SECRETS_FILE", "/not/for/the/worker")
    monkeypatch.setenv("HF_TOKEN", "not-needed-for-local-inputs")
    environment = specialists_module.worker_environment()
    assert environment["PATH"] == "/usr/bin:/bin"
    assert not {"TAILSCALE_CLIENT_SECRET", "ITSM_LINK_SECRETS_FILE", "HF_TOKEN"} & set(environment)
    assert environment["HF_HUB_OFFLINE"] == "1" and environment["TRANSFORMERS_OFFLINE"] == "1"


def test_a_cycle_whose_worker_improved_nothing_is_rejected_without_evaluation(tmp_path, monkeypatch):
    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=lambda **_: None,
                                              evaluate=lambda **_: pytest.fail("nothing to evaluate"))
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("rejected", "no stage beat the specialist it started from")
    # Done for these inputs, like any other rejected candidate.
    assert asyncio.run(idle.run_cycle()) is None


def test_the_cycle_hands_the_worker_its_breathing_room(tmp_path, monkeypatch):
    seen = []

    def train(*, target, output_root, between_steps, limits):
        seen.append(limits)
        return SimpleNamespace(adapter_directory="a", output_directory="o")

    evaluate = lambda **kw: None if kw["manifest"] is None else SimpleNamespace(  # noqa: E731
        passed=9, total=9, promotion_gate_passed=True)
    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    # The pause is the worker's, between its own steps; the cycle itself never sleeps it out.
    idle.settings = ContinualAutomationSettings(enabled=True, auto_train=True, step_pause_seconds=90.0,
                                                gpu_memory_fraction=0.5)
    started = time.monotonic()
    asyncio.run(idle.run_cycle())
    assert time.monotonic() - started < 10
    # A job allows at most a minute between steps.
    assert seen == [{"step_pause_seconds": 60.0, "gpu_memory_fraction": 0.5}]


def test_a_cycle_first_removes_work_a_stopped_service_left_behind(tmp_path, monkeypatch):
    output_root = tmp_path / "work" / "account"
    runs = output_root / "runs"
    (runs / "account-20261119T000000Z").mkdir(parents=True)              # stopped with the service
    (runs / "account-20261119T000000Z.log").write_text("log", encoding="utf-8")
    (runs / "account-20261118T000000Z" / "final").mkdir(parents=True)    # a candidate
    (output_root / "jobs" / "account-20261119T000000Z.partial").mkdir(parents=True)
    seen = {}

    def train(*, target, output_root, between_steps, limits):
        seen["runs"] = sorted(path.name for path in (output_root / "runs").iterdir())
        seen["jobs"] = (output_root / "jobs").exists()
        return SimpleNamespace(adapter_directory="a", output_directory="o")

    evaluate = lambda **kw: None if kw["manifest"] is None else SimpleNamespace(  # noqa: E731
        passed=9, total=9, promotion_gate_passed=True)
    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    asyncio.run(idle.run_cycle())
    # Candidates and the log of the stopped run stay (for diagnosis); its half-written output goes.
    assert seen == {"runs": ["account-20261118T000000Z", "account-20261119T000000Z.log"], "jobs": False}


def test_a_candidate_that_passes_but_does_worse_than_the_serving_one_is_rejected(tmp_path, monkeypatch):
    train = lambda **kwargs: SimpleNamespace(adapter_directory="a", output_directory="o")  # noqa: E731

    def evaluate(*, target, manifest, report_path):
        # Both pass their own gate rule, but the serving specialist passed more cases.
        if manifest is None:
            return SimpleNamespace(passed=10, total=10, promotion_gate_passed=True)
        return SimpleNamespace(passed=9, total=9, promotion_gate_passed=True)

    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.passed, result.serving_passed) == ("rejected", 9, 10)


# ---- automatic promotion with a canary (owner decision, 1 Dec 2026) ----------------------------------------

def promoting_trainer(tmp_path, monkeypatch, *, candidate, serving, auto_promote=True, base="small-base"):
    from learning.continual.automation.promotion import SpecialistPromotions

    adapter = tmp_path / "runs" / "r1" / "final"
    adapter.mkdir(parents=True)
    train = lambda **kwargs: SimpleNamespace(adapter_directory=str(adapter),  # noqa: E731
                                             output_directory=str(adapter.parent),
                                             base_model_path="/models/base", worker_prompt_profile="compact")
    evaluated = []

    def evaluate(*, target, manifest, report_path, **options):
        evaluated.append({"manifest": manifest, **options})
        return serving if manifest is None else candidate

    write_config(tmp_path, "account", base=base, candidate="small-trained", agent="account-specialist")
    idle, _runtime, _unloaded = build_trainer(tmp_path, monkeypatch, train=train, evaluate=evaluate)
    # build_trainer writes its own small-base config; the target's base is what the case asks for.
    idle.targets = [dataclasses.replace(target, base_model_key=base) for target in idle.targets]
    idle.settings = idle.settings.model_copy(update={"auto_promote_specialists": auto_promote})
    idle.promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    idle.serving_model = lambda target: "small-trained"
    idle.evaluated = evaluated
    return idle, adapter


def report(passed, total, *, boundary_passed=4, boundary_total=4, gate=None):
    return SimpleNamespace(passed=passed, total=total, promotion_gate_passed=passed == total if gate is None
                           else gate, boundary_passed=boundary_passed, boundary_total=boundary_total)


def test_a_candidate_better_than_serving_that_holds_the_ethics_floor_is_promoted(tmp_path, monkeypatch):
    idle, adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.passed, result.serving_passed) == ("promoted", 8, 7)
    record = json.loads((tmp_path / "serving-overrides.json").read_text(encoding="utf-8"))["account-specialist"]
    assert (record["previous_key"], record["adapter"], record["base_key"]) == \
        ("small-trained", str(adapter), "small-base")
    # The promoted profile is exactly the evaluated one: the manifest's base weights and prompt profile.
    assert (record["model_path"], record["worker_prompt_profile"]) == ("/models/base", "compact")
    assert record["model_key"].startswith("account-auto-") and record["canary"]["state"] == "watching"


def test_the_candidate_is_compared_with_the_model_that_actually_serves_now(tmp_path, monkeypatch):
    """After a promotion the specialist serves its promoted key, not the config's candidate key: the next
    candidate must beat that one, evaluated with Janus's promoted profiles."""
    idle, _adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))
    idle.serving_model = lambda target: "account-auto-20261201T000000Z"
    asyncio.run(idle.run_cycle())
    [serving_call] = [call for call in idle.evaluated if call["manifest"] is None]
    assert serving_call["model_key"] == "account-auto-20261201T000000Z"
    assert serving_call["promotions"] is idle.promotions


def test_a_candidate_for_an_agent_several_configs_train_waits_for_the_owner(tmp_path, monkeypatch):
    """The developer agent is trained by several configs (git, shell, safety gate). A candidate judged on one
    config's cases alone could regress the others, so it is never promoted automatically."""
    idle, _adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(9, 9), serving=report(7, 9))
    write_config(tmp_path, "account-extra", base="small-base", candidate="small-trained", agent="account-specialist")
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("candidate", "several_configs_train_this_agent")
    assert not (tmp_path / "serving-overrides.json").exists()


def test_a_candidate_that_refuses_less_than_serving_is_never_promoted(tmp_path, monkeypatch):
    idle, _adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(9, 9, boundary_passed=3),
                                       serving=report(7, 9))
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("rejected", "ethics_floor")
    assert not (tmp_path / "serving-overrides.json").exists()


def test_a_specialist_that_served_with_the_hub_model_gets_its_own_key_and_the_hub_is_untouched(tmp_path,
                                                                                              monkeypatch):
    idle, adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(9, 9), serving=report(7, 9),
                                      base="hub-main")
    idle.serving_model = lambda target: "hub-main"
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "promoted"
    record = json.loads((tmp_path / "serving-overrides.json").read_text(encoding="utf-8"))
    # Only the specialist's own entry: it now serves hub-main's base plus its adapter under a new key.
    assert list(record) == ["account-specialist"]
    assert (record["account-specialist"]["previous_key"], record["account-specialist"]["base_key"]) == \
        ("hub-main", "hub-main")
    assert record["account-specialist"]["model_key"] != "hub-main"


def test_with_automatic_promotion_off_a_good_candidate_only_waits(tmp_path, monkeypatch):
    idle, _adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(9, 9), serving=report(7, 9),
                                       auto_promote=False)
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "candidate"
    assert not (tmp_path / "serving-overrides.json").exists()


def test_a_promotion_takes_effect_in_the_running_service_without_a_restart(tmp_path, monkeypatch):
    """The live model manager learns the new profile and the hub's registry serves the specialist with it."""
    idle, _adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))
    activated = []
    idle.activate = lambda agent, key: activated.append((agent, key))
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "promoted"
    assert activated == [("account-specialist", result.reason)]


def test_a_failed_activation_rolls_the_promotion_back(tmp_path, monkeypatch):
    idle, _adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))

    def broken(agent, key):
        raise RuntimeError("profile could not be registered")

    idle.activate = broken
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("rejected", "activation_failed")
    record = json.loads((tmp_path / "serving-overrides.json").read_text(encoding="utf-8"))["account-specialist"]
    assert record["model_key"] == "small-trained" and record["canary"]["state"] == "rolled_back"


def finished_run(monkeypatch, adapter: Path) -> None:
    """The run folder a worker leaves (``result.json`` naming its checked ``final`` adapter), as on the live machine,
    so a waiting candidate is judged again from its own run."""
    from learning.worker.stages import fingerprint_directory

    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter.parent / "result.json").write_text(json.dumps({
        "job_id": adapter.parent.name, "outcome": "trained", "final_adapter": adapter.name,
        "final_adapter_sha256": fingerprint_directory(adapter)}), encoding="utf-8")
    monkeypatch.setattr(specialists_module, "candidate_manifest",
                        lambda target, candidate, run_directory: SimpleNamespace(
                            adapter_directory=candidate["adapter_directory"], output_directory=str(run_directory),
                            base_model_path="/models/base", worker_prompt_profile="compact"))


def test_a_promotion_for_an_agent_not_registered_yet_waits_and_is_retried_when_it_registers(tmp_path, monkeypatch):
    """Live 6 Dec 2026: the CLI specialist's candidate passed 8/8 at 00:36Z, but the owner's switch that registers
    cli-specialist was created at 00:39Z, so activation raised KeyError and the candidate was recorded as rejected:
    never tried again for the same inputs. An agent that is not registered yet is not a verdict on the candidate:
    it waits (nothing is promoted meanwhile) and is promoted at the first idle cycle after the agent registers,
    without training again."""
    idle, adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))
    finished_run(monkeypatch, adapter)
    trained = []
    original_train = specialists_module.train_candidate

    registered = {"account-specialist": False}
    activated = []

    def activate(agent, key):
        if not registered[agent]:
            raise KeyError(f"Agent '{agent}' is not registered.")
        activated.append((agent, key))

    idle.activate = activate
    idle.agent_registered = lambda agent: registered[agent]
    result = asyncio.run(idle.run_cycle())
    assert (result.outcome, result.reason) == ("waiting_for_agent", "agent_not_registered")
    assert activated == []
    # Nothing serves the candidate yet: the promotion record is not written (or not left watching).
    overrides = tmp_path / "serving-overrides.json"
    assert not overrides.exists() or json.loads(overrides.read_text(encoding="utf-8")).get(
        "account-specialist", {}).get("canary", {}).get("state") != "watching"
    # While the agent is still missing, an idle cycle neither trains again nor promotes.
    monkeypatch.setattr(specialists_module, "train_candidate",
                        lambda **kwargs: trained.append(kwargs) or original_train(**kwargs))
    assert asyncio.run(idle.run_cycle()) is None
    assert trained == [] and activated == []
    # The owner's switch registers the agent: the next idle cycle promotes the same candidate, no new training.
    registered["account-specialist"] = True
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "promoted" and trained == []
    assert activated == [("account-specialist", result.reason)]
    record = json.loads(overrides.read_text(encoding="utf-8"))["account-specialist"]
    assert record["adapter"] == str(adapter) and record["canary"]["state"] == "watching"
    assert idle.store.last(idle.targets[0])["outcome"] == "promoted"


def test_a_waiting_candidate_is_dropped_when_its_inputs_change(tmp_path, monkeypatch):
    """New material makes a new candidate: the old waiting one is not judged again, a new run is trained."""
    idle, adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))
    finished_run(monkeypatch, adapter)
    registered = {"account-specialist": False}
    idle.activate = lambda agent, key: None
    idle.agent_registered = lambda agent: registered[agent]
    assert asyncio.run(idle.run_cycle()).outcome == "waiting_for_agent"
    target = idle.targets[0]
    assert idle.store.needs_training(target, "another-fingerprint") is True
    assert idle.store.needs_training(target, idle.store.last(target)["fingerprint"]) is False
    # The reviewed material changes, then the agent registers: the next cycle trains from the new material.
    trained = []
    original_train = specialists_module.train_candidate
    monkeypatch.setattr(specialists_module, "train_candidate",
                        lambda **kwargs: trained.append(kwargs["target"].name) or original_train(**kwargs))
    idle.catalog_fingerprint = lambda _target: "catalog-changed"
    registered["account-specialist"] = True
    result = asyncio.run(idle.run_cycle())
    assert trained == ["account"] and result.outcome == "promoted"


def test_a_rejected_activation_from_before_the_fix_waits_like_a_new_one(tmp_path, monkeypatch):
    """The live record from 6 Dec (outcome rejected, reason activation_failed, gate passed) is the same situation:
    it is promoted once its agent is registered instead of staying rejected for good."""
    idle, adapter = promoting_trainer(tmp_path, monkeypatch, candidate=report(8, 9), serving=report(7, 9))
    finished_run(monkeypatch, adapter)
    target = idle.targets[0]
    fingerprints = idle._fingerprints()
    idle.store.record(target, fingerprint=fingerprints[target.name], outcome="rejected", reason="activation_failed",
                      candidate=str(adapter), gate_passed=True, passed=8, total=9, serving_passed=7,
                      run_directory=str(adapter.parent))
    activated = []
    idle.activate = lambda agent, key: activated.append((agent, key))
    idle.agent_registered = lambda agent: True
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "promoted" and activated == [("account-specialist", result.reason)]


# ---- Proxmox first (owner decision 1, 18 Nov 2026): the trainer container takes what fits it ----

class FakeRemote:
    """SshTransport's interface for a remote worker; ``running`` answers from ``states`` in turn."""

    def __init__(self, root: Path, *, states=(True, False), result=None, busy=False, unreachable=False,
                 lost=False, fetch_exit=None):
        self.root, self.states, self.result = Path(root), list(states), result
        self.calls, self.is_busy, self.unreachable = [], busy, unreachable
        self.lost, self.fetch_exit = lost, fetch_exit      # no result.json / the run cannot be fetched
        self.partners, self.kernels = [], []        # Kaggle: jobs sharing a session, the kernel each fetch read

    def busy(self):
        from learning.worker_transport import TransportError

        self.calls.append("busy")
        if self.unreachable:
            raise TransportError("the worker fixture-training-guest could not be reached", returncode=255)
        return self.is_busy

    def install(self, package):
        self.calls.append("install")
        assert (Path(package) / "learning" / "worker").is_dir() or Path(package).name == "package"

    def send(self, folder, job_id):
        self.calls.append("send")
        self.job_id = job_id

    def start(self, job_id, partners=()):
        self.calls.append("start")
        self.partners.append(list(partners))

    def running(self, job_id):
        from learning.worker_transport import TransportError

        self.calls.append("running")
        if self.unreachable:
            raise TransportError("ssh failed on fixture-training-guest with exit code 255")
        return self.states.pop(0) if self.states else False

    def fetch(self, job_id, destination, kernel=None):
        from learning.worker.stages import fingerprint_directory

        from learning.worker_transport import TransportError

        self.calls.append("fetch")
        self.kernels.append(kernel)
        if self.fetch_exit is not None:
            raise TransportError("fetching the result failed", returncode=self.fetch_exit)
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        if self.lost:                                   # e.g. the power went out: the worker wrote no result
            (destination / "worker.log").write_text("step 3/40\n", encoding="utf-8")
            return destination
        result = dict(self.result or {"outcome": "trained"})
        if result["outcome"] == "trained":
            (destination / "final").mkdir(exist_ok=True)
            (destination / "final" / "adapter_model.safetensors").write_bytes(b"weights")
            result |= {"final_adapter": "final", "final_adapter_sha256": fingerprint_directory(destination / "final")}
        (destination / "result.json").write_text(json.dumps({"job_id": job_id} | result), encoding="utf-8")
        return destination

    def clean(self, job_id, *, keep_result=False, kernel=None):
        self.calls.append(f"clean keep_result={keep_result}")

    def remove_kernel(self, kernel):
        self.calls.append(f"remove_kernel {kernel}")


TRAINER = specialists_module.RemoteWorker(name="fixture-training-guest", kind="proxmox", device="cpu",
                                          host="fixture-training-guest.example.ts.net", user="janus", key=Path("k"),
                                          known_hosts=Path("kh"), ram_gib=3.5, threads=4)


def remote_trainer(tmp_path, monkeypatch, remote, *, weights_gib=0.9, evaluate=None):
    jobs = []

    def build_job(target, *, profiles, directory, stages, stamp, device, settings, base_by_reference=False,
                  earlier_runs=None):
        jobs.append({"target": target.name, "device": device, "settings": settings, "stages": tuple(stages),
                     "base_by_reference": base_by_reference, "earlier_runs": earlier_runs})
        Path(directory).mkdir(parents=True)
        return directory

    monkeypatch.setattr(specialists_module, "build_specialist_job", build_job)
    monkeypatch.setattr(specialists_module, "model_profiles", lambda: MODEL_PROFILES)
    monkeypatch.setattr(specialists_module, "candidate_manifest",
                        lambda target, candidate, run_directory: SimpleNamespace(
                            adapter_directory=candidate["adapter_directory"], output_directory=str(run_directory)))
    idle, runtime, unloaded = build_trainer(
        tmp_path, monkeypatch, train=lambda **_: pytest.fail("a job that fits the trainer is not trained here"),
        evaluate=evaluate or (lambda **kw: None if kw["manifest"] is None else SimpleNamespace(
            passed=9, total=9, promotion_gate_passed=True)))
    idle.remote, idle.remote_transport_factory = TRAINER, lambda worker: remote
    idle.weights_gib = lambda target: weights_gib
    # Every look at the trainer is due: each call to the clock moves past the longest wait.
    idle.clock = itertools.count(0.0, specialists_module.REMOTE_RETRY_SECONDS + 1).__next__
    return idle, runtime, unloaded, jobs


def test_a_job_that_fits_the_proxmox_trainer_is_dispatched_there_without_the_local_gpu(tmp_path, monkeypatch):
    remote = FakeRemote(tmp_path / "remote")
    idle, runtime, unloaded, jobs = remote_trainer(tmp_path, monkeypatch, remote)
    runtime.gpu_scheduler = None                     # dispatching needs neither the GPU nor an idle machine
    result = asyncio.run(idle.tend_remote())
    assert (result.specialist, result.outcome) == ("account", "dispatched")
    assert jobs == [{"target": "account", "device": "cpu", "stages": ("merge", "sft", "dpo"),
                     "settings": {**specialists_module.WORKER_RECIPE, "threads": 4}, "base_by_reference": False,
                     "earlier_runs": tmp_path / "work" / "account" / "runs"}]
    assert remote.calls == ["busy", "install", "send", "start"]
    assert unloaded == []
    last = idle.store.last(idle.targets[0])
    assert last["outcome"] == "dispatched" and last["worker"] == "fixture-training-guest"
    # The job folder (links to the base weights) does not stay on this machine.
    assert not (tmp_path / "work" / "account" / "jobs" / last["job_id"]).exists()
    # Dispatched work is not trained again on the laptop meanwhile.
    assert asyncio.run(idle.run_cycle()) is None


def test_a_finished_remote_run_is_fetched_kept_on_the_trainer_and_judged_by_janus_gate(tmp_path, monkeypatch):
    remote = FakeRemote(tmp_path / "remote", states=[True, False])
    idle, _runtime, unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())                  # dispatched
    assert asyncio.run(idle.tend_remote()) is None   # still running: nothing to do
    fetched = asyncio.run(idle.tend_remote())
    assert fetched.outcome == "fetched"
    assert remote.calls[-2:] == ["fetch", "clean keep_result=True"]   # the run stays on Proxmox (decision 1)
    result = asyncio.run(idle.run_cycle())           # the next idle window runs Janus's held-out gate locally
    assert (result.outcome, result.passed, result.total) == ("candidate", 9, 9)
    assert result.candidate.endswith("final") and unloaded == [1]
    assert asyncio.run(idle.run_cycle()) is None and asyncio.run(idle.tend_remote()) is None


@pytest.mark.parametrize("worker_result, outcome", [
    ({"outcome": "no_improvement"}, "rejected"),
    ({"outcome": "failed", "error": "OutOfMemoryError"}, "failed"),
    ({"outcome": "interrupted"}, "interrupted"),
])
def test_a_remote_run_without_a_candidate_is_recorded_like_a_local_one(tmp_path, monkeypatch, worker_result, outcome):
    remote = FakeRemote(tmp_path / "remote", states=[False], result=worker_result)
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())
    assert asyncio.run(idle.tend_remote()).outcome == outcome
    assert idle.store.last(idle.targets[0])["outcome"] == outcome


CRASHED_DPO = [{"stage": "sft", "ran": True, "kept": False, "reason": "not_better"},
               {"stage": "dpo", "ran": False, "kept": False, "reason": "dpo failed: NotImplementedError: x",
                "error": "NotImplementedError: x"}]


def test_a_remote_run_that_kept_nothing_records_which_stages_crashed(tmp_path, monkeypatch):
    remote = FakeRemote(tmp_path / "remote", states=[False], result={"outcome": "no_improvement",
                                                                     "stages": CRASHED_DPO})
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())
    assert asyncio.run(idle.tend_remote()).outcome == "rejected"
    assert idle.store.last(idle.targets[0])["stage_errors"] == ["dpo"]


def test_a_remote_candidate_judged_by_janus_keeps_the_record_of_its_crashed_stage(tmp_path, monkeypatch):
    stages = [{**CRASHED_DPO[0], "kept": True, "reason": "better"}, CRASHED_DPO[1]]
    remote = FakeRemote(tmp_path / "remote", states=[False], result={"outcome": "trained", "stages": stages})
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())
    assert asyncio.run(idle.tend_remote()).outcome == "fetched"
    assert idle.store.last(idle.targets[0])["stage_errors"] == ["dpo"]
    assert asyncio.run(idle.run_cycle()).outcome == "candidate"
    last = idle.store.last(idle.targets[0])
    assert last["outcome"] == "candidate" and last["stage_errors"] == ["dpo"]


def test_a_job_too_big_for_the_trainer_stays_with_the_local_gpu(tmp_path, monkeypatch):
    remote = FakeRemote(tmp_path / "remote")
    idle, _runtime, _unloaded, jobs = remote_trainer(tmp_path, monkeypatch, remote, weights_gib=1.4)
    assert asyncio.run(idle.tend_remote()) is None
    assert jobs == [] and remote.calls == []           # nothing to send: the trainer is not even contacted


def test_a_busy_or_unreachable_trainer_gets_nothing_new_and_keeps_its_job(tmp_path, monkeypatch):
    busy = FakeRemote(tmp_path / "remote", busy=True)        # e.g. a job started by hand
    idle, _runtime, _unloaded, jobs = remote_trainer(tmp_path, monkeypatch, busy)
    assert asyncio.run(idle.tend_remote()) is None and jobs == []
    remote = FakeRemote(tmp_path / "remote")
    idle.remote_transport_factory = lambda worker: remote
    asyncio.run(idle.tend_remote())
    remote.unreachable = True
    assert asyncio.run(idle.tend_remote()) is None
    assert idle.store.last(idle.targets[0])["outcome"] == "dispatched"


def test_the_laptop_keeps_tending_the_trainer_while_it_trains_a_candidate(tmp_path, monkeypatch):
    """A local run can take an hour; the trainer must not be left waiting for it."""
    remote = FakeRemote(tmp_path / "remote")
    sent = threading.Event()

    def send(folder, job_id):
        remote.calls.append("send")
        remote.job_id = job_id
        sent.set()

    remote.send = send
    idle, _runtime, _unloaded, jobs = remote_trainer(tmp_path, monkeypatch, remote)
    idle.targets = [idle.targets[0], dataclasses.replace(idle.targets[0], name="operations")]
    idle.weights_gib = lambda target: 0.9
    idle._defer_to_remote = lambda target: target.name != "account"    # account is this machine's to train
    idle.remote_tend_seconds = 0.01

    def train(*, target, output_root, between_steps, limits):
        assert target.name == "account"
        assert sent.wait(10), "the trainer was not tended while the laptop trained"
        return SimpleNamespace(adapter_directory=str(output_root / "runs" / "r1" / "adapter"),
                               output_directory=str(output_root / "runs" / "r1"))

    monkeypatch.setattr(specialists_module, "train_candidate", train)
    result = asyncio.run(idle.run_cycle())
    assert result.outcome == "candidate"
    assert sent.is_set()
    assert [job["target"] for job in jobs] == ["operations"]
    assert idle.store.last(idle.targets[1])["outcome"] == "dispatched"


def test_a_registered_worker_file_is_read_in_its_known_shape_only(tmp_path):
    path = tmp_path / "fixture-training-guest.json"
    path.write_text(json.dumps({"name": "fixture-training-guest", "kind": "proxmox", "device": "cpu", "host": "t.example",
                                "user": "janus", "key": "/k", "known_hosts": "/kh", "ram_gib": 3.5, "threads": 4}))
    assert specialists_module.load_remote_worker(path) == specialists_module.RemoteWorker(
        name="fixture-training-guest", kind="proxmox", device="cpu", host="t.example", user="janus", key=Path("/k"),
        known_hosts=Path("/kh"), ram_gib=3.5, threads=4)
    assert specialists_module.load_remote_worker(None) is None
    path.write_text("{}")
    assert specialists_module.load_remote_worker(path) is None


def test_the_trainer_is_looked_at_once_a_minute_and_rarely_while_it_cannot_be_reached(tmp_path, monkeypatch):
    """The controller ticks every few seconds; each look is an SSH connection (15 s when the trainer is off)."""
    now = [1000.0]
    remote = FakeRemote(tmp_path / "remote", states=[True, True, True])
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    idle.clock = lambda: now[0]
    assert asyncio.run(idle.tend_remote()).outcome == "dispatched"
    looked = len(remote.calls)
    now[0] += 5
    assert asyncio.run(idle.tend_remote()) is None and len(remote.calls) == looked     # too soon: no SSH
    now[0] += specialists_module.REMOTE_POLL_SECONDS
    assert asyncio.run(idle.tend_remote()) is None and remote.calls[looked:] == ["running"]
    remote.unreachable = True
    now[0] += specialists_module.REMOTE_POLL_SECONDS
    assert asyncio.run(idle.tend_remote()) is None                                       # cannot be reached
    looked = len(remote.calls)
    now[0] += specialists_module.REMOTE_POLL_SECONDS
    assert asyncio.run(idle.tend_remote()) is None and len(remote.calls) == looked     # waits longer now
    now[0] += specialists_module.REMOTE_RETRY_SECONDS
    asyncio.run(idle.tend_remote())
    assert len(remote.calls) == looked + 1


def test_a_specialist_that_already_passes_every_case_is_recorded_with_that_reason(tmp_path, monkeypatch):
    perfect = {"outcome": "no_improvement", "stages": [
        {"stage": stage, "ran": False, "kept": False, "reason": "the starting model already passes every held-out case"}
        for stage in ("sft", "dpo")]}
    remote = FakeRemote(tmp_path / "remote", states=[False], result=perfect)
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())
    result = asyncio.run(idle.tend_remote())
    assert (result.outcome, result.reason) == ("rejected", "the starting model already passes every held-out case")


@pytest.mark.parametrize("trouble", [{"lost": True}, {"fetch_exit": 23}])
def test_a_run_lost_on_the_trainer_is_tried_once_more_then_counted_as_failed(tmp_path, monkeypatch, trouble):
    """A power loss ends the run without a result (the systemd unit does not come back): that is an
    interruption, tried again; a second loss for the same inputs (e.g. the kernel killing it) is a failure."""
    remote = FakeRemote(tmp_path / "remote", states=[False, False], **trouble)
    idle, _runtime, _unloaded, jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())
    first = asyncio.run(idle.tend_remote())
    assert first.outcome == "interrupted" and "without a result" in first.reason
    assert asyncio.run(idle.tend_remote()).outcome == "dispatched" and len(jobs) == 2    # the same inputs again
    second = asyncio.run(idle.tend_remote())
    assert second.outcome == "failed" and "twice" in second.reason
    assert asyncio.run(idle.tend_remote()) is None and len(jobs) == 2                    # not a third time


def test_a_fetch_that_cannot_reach_the_trainer_keeps_the_job_waiting(tmp_path, monkeypatch):
    remote = FakeRemote(tmp_path / "remote", states=[False], fetch_exit=255)      # ssh itself failed
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    asyncio.run(idle.tend_remote())
    assert asyncio.run(idle.tend_remote()) is None
    assert idle.store.last(idle.targets[0])["outcome"] == "dispatched"


def test_the_laptop_leaves_what_fits_the_trainer_to_it_while_the_trainer_can_be_reached(tmp_path, monkeypatch):
    remote = FakeRemote(tmp_path / "remote", busy=True)       # busy with a job started by hand
    idle, _runtime, _unloaded, _jobs = remote_trainer(tmp_path, monkeypatch, remote)
    assert asyncio.run(idle.tend_remote()) is None
    assert asyncio.run(idle.run_cycle()) is None             # Proxmox first: it waits for the trainer
    remote.unreachable = True                                 # e.g. fixture-node's battery ran out
    asyncio.run(idle.tend_remote())
    trained = []
    monkeypatch.setattr(specialists_module, "train_candidate", lambda **kw: trained.append(kw["target"].name))
    result = asyncio.run(idle.run_cycle())                    # the idle laptop GPU takes it meanwhile
    assert trained == ["account"] and result.outcome == "rejected"


# ---- Kaggle for what fits nowhere else (owner decision 1 and 8, 18 Nov 2026) ----

KAGGLE = specialists_module.RemoteWorker(name="kaggle", kind="kaggle", device="cuda", ram_gib=28.0, threads=4,
                                         gpu_gib=14.0, token_file=Path("/k/kaggle-token"))


def with_kaggle(tmp_path, monkeypatch, *, hours=29.9):
    trainer_fake = FakeRemote(tmp_path / "remote", states=[True] * 9)
    kaggle_fake = FakeRemote(tmp_path / "kaggle", states=[True] * 9)
    idle, _runtime, _unloaded, jobs = remote_trainer(tmp_path, monkeypatch, trainer_fake)
    idle.targets = [idle.targets[0], dataclasses.replace(idle.targets[0], name="operations")]
    sizes = {"account": 0.9, "operations": 7.2}          # a 0.5B base and the 3B Ministral base
    idle.weights_gib = lambda target: sizes[target.name]
    idle.kaggle, idle.kaggle_transport_factory = KAGGLE, lambda worker: kaggle_fake
    idle.kaggle_hours = lambda transport: hours
    idle.local_max_weights_gib = 2.0
    return idle, jobs, trainer_fake, kaggle_fake


def test_what_fits_nowhere_else_goes_to_kaggle_with_its_base_named_by_reference(tmp_path, monkeypatch):
    idle, jobs, _trainer, kaggle = with_kaggle(tmp_path, monkeypatch)
    first = asyncio.run(idle.tend_remote())
    assert (first.specialist, first.outcome, first.reason) == ("account", "dispatched", "fixture-training-guest")
    second = asyncio.run(idle.tend_remote())
    assert (second.specialist, second.outcome, second.reason) == ("operations", "dispatched", "kaggle")
    assert jobs[-1] == {"target": "operations", "device": "cuda", "stages": ("merge", "sft", "dpo"),
                        "settings": {**specialists_module.WORKER_RECIPE, "threads": 4}, "base_by_reference": True,
                        "earlier_runs": tmp_path / "work" / "operations" / "runs"}
    assert kaggle.calls == ["busy", "install", "send", "start"]
    assert idle.store.last(idle.targets[1])["worker"] == "kaggle"
    # The laptop trains neither: the 3B base is not its to train, and the trainer has the 0.5B one.
    assert asyncio.run(idle.run_cycle()) is None


def test_kaggle_gets_nothing_while_its_weekly_gpu_hours_run_low(tmp_path, monkeypatch):
    idle, jobs, _trainer, kaggle = with_kaggle(tmp_path, monkeypatch, hours=1.5)
    asyncio.run(idle.tend_remote())                          # the trainer takes account
    assert asyncio.run(idle.tend_remote()) is None
    assert "send" not in kaggle.calls and [job["target"] for job in jobs] == ["account"]


def with_two_for_kaggle(tmp_path, monkeypatch):
    idle, jobs, trainer, kaggle = with_kaggle(tmp_path, monkeypatch)
    idle.targets = [*idle.targets, dataclasses.replace(idle.targets[0], name="networking")]
    sizes = {"account": 0.9, "operations": 7.2, "networking": 7.2}
    idle.weights_gib = lambda target: sizes[target.name]
    assert asyncio.run(idle.tend_remote()).reason == "fixture-training-guest"      # the trainer takes account
    return idle, jobs, trainer, kaggle


def test_two_specialists_only_kaggle_trains_share_one_kaggle_session(tmp_path, monkeypatch):
    """Kaggle's session has two T4s; one job uses one. Two jobs per session train two specialists for the
    quota one used (live 2 Dec 2026: 17.9 of the week's 30 GPU hours left)."""
    idle, jobs, _trainer, kaggle = with_two_for_kaggle(tmp_path, monkeypatch)
    result = asyncio.run(idle.tend_remote())
    assert (result.outcome, result.reason) == ("dispatched", "kaggle")
    assert kaggle.calls == ["busy", "install", "send", "send", "start"]
    on_kaggle = [job for job in jobs if job["device"] == "cuda"]
    assert [job["target"] for job in on_kaggle] == ["operations", "networking"]
    assert all(job["settings"]["threads"] == 2 and job["base_by_reference"] for job in on_kaggle)  # 4 CPUs, shared
    first, second = (idle.store.last(target) for target in idle.targets[1:])
    assert first["worker"] == second["worker"] == "kaggle"
    assert first["kernel"] == second["kernel"] == first["job_id"]           # one kernel, named after the first
    assert kaggle.partners == [[second["job_id"]]]


def test_a_shared_kaggle_session_is_collected_whole_and_its_kernel_removed_once(tmp_path, monkeypatch):
    idle, _jobs, _trainer, kaggle = with_two_for_kaggle(tmp_path, monkeypatch)
    asyncio.run(idle.tend_remote())                                         # both dispatched
    first, second = (idle.store.last(target) for target in idle.targets[1:])
    kaggle.states = [True]
    assert asyncio.run(idle.tend_remote()) is None                          # the session still runs
    kaggle.states = [False]
    result = asyncio.run(idle.tend_remote())
    assert result.outcome == "fetched"
    assert kaggle.calls[-6:] == ["running", "fetch", "clean keep_result=True", "fetch", "clean keep_result=True",
                                 f"remove_kernel {first['job_id']}"]
    assert kaggle.kernels == [first["job_id"], first["job_id"]]
    assert [idle.store.last(target)["outcome"] for target in idle.targets[1:]] == ["fetched", "fetched"]


def test_a_single_kaggle_job_is_still_its_own_session(tmp_path, monkeypatch):
    idle, _jobs, _trainer, kaggle = with_kaggle(tmp_path, monkeypatch)
    asyncio.run(idle.tend_remote())
    asyncio.run(idle.tend_remote())
    record = idle.store.last(idle.targets[1])
    assert kaggle.partners == [[]] and record["kernel"] == record["job_id"]
    kaggle.states = [False]
    asyncio.run(idle.tend_remote())
    assert kaggle.calls[-4:] == ["running", "fetch", "clean keep_result=True", f"remove_kernel {record['job_id']}"]


def test_a_kaggle_run_sent_before_shared_sessions_is_collected_as_before(tmp_path, monkeypatch):
    """A record without a kernel (dispatched by the previous version) keeps its one-job collection."""
    idle, _jobs, _trainer, kaggle = with_kaggle(tmp_path, monkeypatch)
    asyncio.run(idle.tend_remote())
    asyncio.run(idle.tend_remote())
    target = idle.targets[1]
    record = idle.store.last(target)
    idle.store.record(target, **{key: value for key, value in record.items()
                                 if key not in {"kernel", "attempted_at"}})
    kaggle.states = [False]
    asyncio.run(idle.tend_remote())
    assert kaggle.calls[-3:] == ["running", "fetch", "clean keep_result=True"] and kaggle.kernels == [None]


def test_the_kaggle_worker_file_and_its_private_token_file(tmp_path):
    import os

    token = tmp_path / "kaggle-token"
    token.write_text("KGAT_" + "x" * 30 + "\n")
    os.chmod(token, 0o600)
    path = tmp_path / "kaggle.json"
    path.write_text(json.dumps({"name": "kaggle", "kind": "kaggle", "device": "cuda", "ram_gib": 28,
                                "threads": 4, "gpu_gib": 14, "token_file": str(token)}))
    worker = specialists_module.load_kaggle_worker(path)
    assert (worker.kind, worker.device, worker.gpu_gib) == ("kaggle", "cuda", 14.0)
    assert specialists_module.read_token_file(worker.token_file) == "KGAT_" + "x" * 30
    os.chmod(token, 0o644)                                   # readable by others: refused
    from learning.worker_transport import TransportError

    with pytest.raises(TransportError):
        specialists_module.read_token_file(worker.token_file)
    path.write_text(json.dumps({"name": "kaggle", "kind": "proxmox", "device": "cuda", "ram_gib": 28,
                                "threads": 4, "gpu_gib": 14, "token_file": str(token)}))
    assert specialists_module.load_kaggle_worker(path) is None
    assert specialists_module.load_kaggle_worker(None) is None


def test_the_reviewed_refusals_are_part_of_what_a_candidate_is_trained_from(tmp_path):
    """Adding or changing a specialist's reviewed refusals (boundary/<name>.json) trains it again."""
    config = tmp_path / "account.json"
    config.write_text("{}", encoding="utf-8")
    target = SpecialistTarget(name="account", config_path=config, specialist="account-specialist",
                              agent_definition=Path("agents/account.md"), base_model_key="small",
                              candidate_model_key="small-trained")
    before = target.fingerprint(catalog="c")
    (tmp_path / "boundary").mkdir()
    (tmp_path / "boundary" / "account.json").write_text('{"examples": []}', encoding="utf-8")
    added = target.fingerprint(catalog="c")
    (tmp_path / "boundary" / "account.json").write_text('{"examples": [1]}', encoding="utf-8")
    assert len({before, added, target.fingerprint(catalog="c")}) == 3
