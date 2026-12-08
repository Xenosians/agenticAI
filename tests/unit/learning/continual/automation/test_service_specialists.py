"""The continual service trains small specialists when idle, before (or instead of) the Hub.

Specialist training needs no queued learning events: its material is the
reviewed specialist training sets. It shares the Hub cycle's breathing-room
checks and gives way to requests the same way.
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

from learning.continual.automation import service as service_module
from learning.continual.automation.config import ContinualAutomationSettings
from learning.continual.automation.service import ContinualAutomationService
from learning.continual.automation.specialists import SpecialistCycleResult
from learning.paths import REPOSITORY_ROOT


class Scheduler:
    active = False
    queue_depth = 0

    async def run(self, *, priority, work):
        return await asyncio.to_thread(work)


class Inference:
    def __init__(self):
        self.warmed = 0

    async def warm(self, model_key, *, stage):
        self.warmed += 1


class Specialists:
    def __init__(self, results, remote_results=()):
        self.results = list(results)
        self.remote_results = list(remote_results)
        self.cycles = 0
        self.tended = 0

    async def run_cycle(self):
        self.cycles += 1
        return self.results.pop(0) if self.results else None

    async def tend_remote(self):
        self.tended += 1
        return self.remote_results.pop(0) if self.remote_results else None


def build(tmp_path: Path, monkeypatch, *, specialist_training=True, results=(), remote_results=()):
    sources = tmp_path / "corpus-sources.json"
    sources.write_text("[]", encoding="utf-8")
    runtime = SimpleNamespace(
        settings=SimpleNamespace(hub_model_key="hub-main", agents_dir=REPOSITORY_ROOT / "subagents" / "agents"),
        active_jobs={}, gpu_scheduler=Scheduler(), inference=Inference(),
        model_manager=SimpleNamespace(unload_all=lambda: []),
    )
    settings = ContinualAutomationSettings(
        enabled=True, auto_train=True, specialist_training=specialist_training, single_gpu_idle_only=False,
        step_pause_seconds=0.0, state_db_path=tmp_path / "continuous.sqlite3", corpus_sources_path=sources,
    )
    specialists = Specialists(results, remote_results)
    monkeypatch.setattr(service_module, "room_to_train", lambda **_: None)
    # The machine running the tests may be on battery (a laptop): idle work waits for mains power, so these
    # tests fix it instead of reading the host's power supply (test_service_limiter.py covers that rule).
    monkeypatch.setattr(service_module, "on_mains_power", lambda: True)
    service = ContinualAutomationService(runtime=runtime, settings=settings, specialist_trainer=specialists)
    return service, runtime, specialists


def finished(name="account"):
    return SpecialistCycleResult(specialist=name, outcome="candidate", gate_passed=True, passed=9, total=9)


def test_an_idle_service_trains_a_specialist_without_waiting_for_learning_events(tmp_path, monkeypatch):
    service, runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    assert service.store.pending_event_counts()["total"] == 0
    result = asyncio.run(service.run_cycle())
    assert specialists.cycles == 1 and result.specialist == "account"
    # The serving Hub is warmed again after training released the GPU.
    assert runtime.inference.warmed == 1


def test_specialist_training_waits_for_room_like_the_hub_cycle(tmp_path, monkeypatch):
    service, _runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    monkeypatch.setattr(service_module, "room_to_train", lambda **_: "on_battery")
    assert asyncio.run(service.run_cycle()) is None
    assert specialists.cycles == 0


def test_specialist_training_waits_for_an_idle_machine(tmp_path, monkeypatch):
    service, runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    service.settings = service.settings.model_copy(update={"single_gpu_idle_only": True,
                                                           "idle_seconds_before_training": 60.0})
    assert asyncio.run(service.run_cycle()) is None
    service._last_activity -= 120
    runtime.active_jobs["chat"] = object()
    assert asyncio.run(service.run_cycle()) is None
    assert specialists.cycles == 0


def test_an_interrupted_specialist_run_waits_a_full_idle_window(tmp_path, monkeypatch):
    stopped = SpecialistCycleResult(specialist="account", outcome="interrupted", reason="request_waiting")
    service, _runtime, _specialists = build(tmp_path, monkeypatch, results=[stopped])
    service.settings = service.settings.model_copy(update={"single_gpu_idle_only": True,
                                                           "idle_seconds_before_training": 60.0})
    service._last_activity -= 120
    assert asyncio.run(service.run_cycle()).outcome == "interrupted"
    assert not service._idle_ready()


def test_specialist_training_is_off_unless_switched_on(tmp_path, monkeypatch):
    service, _runtime, specialists = build(tmp_path, monkeypatch, specialist_training=False, results=[finished()])
    assert asyncio.run(service.run_cycle()) is None
    assert specialists.cycles == 0


def test_with_nothing_new_for_specialists_the_hub_cycle_runs_as_before(tmp_path, monkeypatch):
    service, _runtime, specialists = build(tmp_path, monkeypatch, results=[])
    # No learning events queued: the Hub cycle has nothing to train either.
    assert asyncio.run(service.run_cycle()) is None
    assert specialists.cycles == 1


def test_specialist_training_is_controlled_from_the_environment(monkeypatch):
    monkeypatch.setenv("CONTINUAL_SPECIALIST_TRAINING", "true")
    monkeypatch.setenv("CONTINUAL_HUB_TRAINING", "false")
    monkeypatch.setenv("CONTINUAL_SPECIALIST_MAX_WEIGHTS_GIB", "1.5")
    settings = ContinualAutomationSettings.from_env()
    assert (settings.specialist_training, settings.hub_training, settings.specialist_max_weights_gib) == (
        True, False, 1.5)


def test_the_hub_cycle_can_be_left_off_while_specialists_train(tmp_path, monkeypatch):
    service, _runtime, _specialists = build(tmp_path, monkeypatch, results=[])
    # One queued event is enough to start a Hub cycle here, so only the switch keeps it off.
    service.settings = service.settings.model_copy(update={"hub_training": False, "min_events_per_cycle": 1})
    monkeypatch.setattr(service_module, "train_continual_candidate",
                        lambda **_: (_ for _ in ()).throw(AssertionError("the Hub cycle must not train")))
    service.enqueue_trajectory({
        "trajectory_id": "t", "job_id": "j", "attempt": 1, "hub_model": "hub-main",
        "signals": {"overall_success": True, "had_error": False, "waiting_approval": False}, "steps": []})
    assert asyncio.run(service.run_cycle()) is None
    assert service.store.latest_cycle() is None
    assert service.store.pending_event_counts()["total"] == 1


def test_status_reports_the_last_specialist_runs(tmp_path, monkeypatch):
    service, _runtime, _specialists = build(tmp_path, monkeypatch, results=[finished()])
    asyncio.run(service.run_cycle())
    status = service.status()
    assert status["controls"]["specialist_training"] is True
    assert status["latest_specialist_cycle"]["specialist"] == "account"


def test_status_shows_the_promotion_switch_and_each_promoted_specialists_canary(tmp_path, monkeypatch):
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.status()["controls"]["auto_promote_specialists"] is False
    assert service.status()["specialist_promotions"] == {}
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    service.promotions.observe("proxmox-specialist", model_failure=True)
    assert service.status()["specialist_promotions"] == {"proxmox-specialist": {
        "model_key": "proxmox-auto-1", "previous_key": "hub-main", "canary": "watching", "observed": 1,
        "failed": 1, "promoted_at": service.promotions.records()["proxmox-specialist"]["promoted_at"]}}


def test_the_proxmox_trainer_is_tended_on_every_tick_even_while_this_machine_is_busy(tmp_path, monkeypatch):
    # Proxmox first (owner decision 1): sending it work needs neither this GPU nor an idle machine.
    dispatched = SpecialistCycleResult(specialist="account", outcome="dispatched", reason="fixture-training-guest")
    service, runtime, specialists = build(tmp_path, monkeypatch, results=[finished()], remote_results=[dispatched])
    service.settings = service.settings.model_copy(update={"single_gpu_idle_only": True,
                                                           "idle_seconds_before_training": 60.0})
    runtime.active_jobs["chat"] = object()
    assert asyncio.run(service.run_cycle()) is None
    assert (specialists.tended, specialists.cycles) == (1, 0)
    assert service.status()["latest_remote_dispatch"]["outcome"] == "dispatched"
    assert service.status()["latest_remote_dispatch"]["worker"] == "fixture-training-guest"


def test_the_trainer_is_left_alone_while_specialist_training_is_off(tmp_path, monkeypatch):
    service, _runtime, specialists = build(tmp_path, monkeypatch, specialist_training=False)
    asyncio.run(service.run_cycle())
    assert specialists.tended == 0


def test_a_failing_remote_worker_never_stops_the_local_cycle(tmp_path, monkeypatch):
    service, _runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])

    async def broken():
        raise RuntimeError("worker file unreadable")

    specialists.tend_remote = broken
    assert asyncio.run(service.run_cycle()).specialist == "account"


def test_the_registered_trainer_is_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTINUAL_REMOTE_WORKER_FILE", str(tmp_path / "fixture-training-guest.json"))
    assert ContinualAutomationSettings.from_env().remote_worker_file == tmp_path / "fixture-training-guest.json"
    monkeypatch.delenv("CONTINUAL_REMOTE_WORKER_FILE")
    assert ContinualAutomationSettings.from_env().remote_worker_file is None


def test_the_kaggle_worker_is_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTINUAL_KAGGLE_WORKER_FILE", str(tmp_path / "kaggle.json"))
    assert ContinualAutomationSettings.from_env().kaggle_worker_file == tmp_path / "kaggle.json"
    monkeypatch.delenv("CONTINUAL_KAGGLE_WORKER_FILE")
    assert ContinualAutomationSettings.from_env().kaggle_worker_file is None


def test_with_kaggle_the_big_specialists_become_targets_and_the_laptop_keeps_its_limit(monkeypatch, tmp_path):
    from learning.continual.automation import service as service_module

    seen = {}

    def targets(*, profiles, max_weights_gib):
        seen["max_weights_gib"] = max_weights_gib
        return []

    class Trainer:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    import json

    monkeypatch.setattr(service_module, "small_specialist_targets", targets)
    monkeypatch.setattr(service_module, "SpecialistIdleTrainer", Trainer)
    kaggle = tmp_path / "kaggle.json"
    token = tmp_path / "token"
    token.write_text("t")
    kaggle.write_text(json.dumps({"name": "kaggle", "kind": "kaggle", "device": "cuda", "ram_gib": 28,
                                  "threads": 4, "gpu_gib": 14, "token_file": str(token)}))
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    service.settings = service.settings.model_copy(update={"kaggle_worker_file": kaggle})
    service._specialist_trainer = None
    service._specialists()
    assert seen["max_weights_gib"] == float("inf")              # the 3B specialists are targets now
    assert seen["local_max_weights_gib"] == service.settings.specialist_max_weights_gib
    assert seen["kaggle"].name == "kaggle"


# ---- a promotion serves at once (owner decision, 1 Dec 2026) ------------------------------------------------

def test_a_promotion_registers_its_profile_and_swaps_the_agents_model_in_the_running_hub(tmp_path):
    from config import ModelProfileSettings, Settings
    from learning.continual.automation.promotion import SpecialistPromotions
    from subagents.core.definitions.registry import AgentRegistry
    from subagents.core.definitions.types import AgentDefinition

    adapter = tmp_path / "final"
    adapter.mkdir()
    settings = Settings(_env_file=None, model_profiles={
        "hub-main": ModelProfileSettings(backend="ministral", model_path=tmp_path)})
    registered = []
    model_manager = SimpleNamespace(settings=settings, register_profile=lambda key: registered.append(key))
    registry = AgentRegistry()
    registry.register(AgentDefinition(name="proxmox-specialist", description="d", model="hub-main",
                                      tools=["proxmox_guests"]))
    runtime = SimpleNamespace(settings=settings, model_manager=model_manager,
                              hub=SimpleNamespace(runtime=SimpleNamespace(agent_registry=registry)))
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                       adapter=str(adapter), evidence="/e", base_key="hub-main")

    service_module.activate_promotion(runtime, promotions, "proxmox-specialist", "proxmox-auto-1")

    assert registered == ["proxmox-auto-1"]
    assert settings.require_model_profile("proxmox-auto-1").adapter_path == adapter
    assert registry.get("proxmox-specialist").model == "proxmox-auto-1"


def test_the_trainer_asks_the_running_hub_whether_an_agent_is_registered(monkeypatch, tmp_path):
    """A promotion for an agent the hub does not register yet waits (live 6 Dec 2026, the CLI specialist): the
    trainer reads the running hub's agent registry, so an owner switch that registers the agent later counts."""
    from learning.continual.automation import service as service_module
    from subagents.core.definitions.registry import AgentRegistry
    from subagents.core.definitions.types import AgentDefinition

    class Trainer:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(service_module, "small_specialist_targets", lambda **kwargs: [])
    monkeypatch.setattr(service_module, "SpecialistIdleTrainer", Trainer)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    registry = AgentRegistry()
    runtime.hub = SimpleNamespace(runtime=SimpleNamespace(agent_registry=registry))
    service._specialist_trainer = None
    trainer = service._specialists()
    assert trainer.agent_registered("cli-specialist") is False
    registry.register(AgentDefinition(name="cli-specialist", description="d", model="hub-main", tools=["cli_run"]))
    assert trainer.agent_registered("cli-specialist") is True
    # A runtime without a hub (tests, a service built before the hub) never blocks a promotion here: activation
    # still fails loudly and is rolled back if the agent is missing.
    del runtime.hub
    assert trainer.agent_registered("cli-specialist") is True


def test_an_activation_without_its_profile_changes_nothing_and_says_so(tmp_path):
    import pytest

    from config import Settings
    from learning.continual.automation.promotion import SpecialistPromotions
    from subagents.core.definitions.registry import AgentRegistry
    from subagents.core.definitions.types import AgentDefinition

    settings = Settings(_env_file=None, model_profiles={})
    registry = AgentRegistry()
    registry.register(AgentDefinition(name="proxmox-specialist", description="d", model="hub-main"))
    runtime = SimpleNamespace(settings=settings, model_manager=SimpleNamespace(settings=settings,
                                                                               register_profile=lambda key: None),
                              hub=SimpleNamespace(runtime=SimpleNamespace(agent_registry=registry)))
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                       adapter=str(tmp_path / "missing"), evidence="/e", base_key="hub-main")
    with pytest.raises(RuntimeError, match="profile"):
        service_module.activate_promotion(runtime, promotions, "proxmox-specialist", "proxmox-auto-1")
    assert registry.get("proxmox-specialist").model == "hub-main"


def test_each_specialists_own_steps_feed_its_canary_and_a_rollback_serves_the_old_model_again(tmp_path,
                                                                                               monkeypatch):
    from learning.continual.automation.promotion import SpecialistPromotions
    from subagents.core.definitions.registry import AgentRegistry
    from subagents.core.definitions.types import AgentDefinition

    service, runtime, _specialists = build(tmp_path, monkeypatch)
    registry = AgentRegistry()
    registry.register(AgentDefinition(name="proxmox-specialist", description="d", model="proxmox-auto-1"))
    runtime.hub = SimpleNamespace(runtime=SimpleNamespace(agent_registry=registry))
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json", min_events=2, canary_events=50)
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                       adapter=str(tmp_path), evidence="/e", base_key="hub-main")
    service.promotions = promotions

    # Fed from finished jobs since 3 Dec 2026 (capture is off live); see observe_job_outcome below.
    # Another specialist's failure is not this canary's business.
    service.observe_job_outcome(finished_job(outcome("networking-specialist", "semantic_tool_not_allowed")))
    assert promotions.serving_key("proxmox-specialist", default="x") == "proxmox-auto-1"
    service.observe_job_outcome(finished_job(outcome("proxmox-specialist", "semantic_tool_not_allowed")))
    service.observe_job_outcome(finished_job(outcome("proxmox-specialist", "semantic_tool_not_allowed")))
    assert promotions.serving_key("proxmox-specialist", default="x") == "hub-main"
    assert registry.get("proxmox-specialist").model == "hub-main"


# ---- every local model kept on Proxmox (owner, 2 Dec 2026) ------------------------------------------------------

class ModelStoreSpy:
    def __init__(self, stored=()):
        self.stored_names = set(stored)
        self.puts = []

    def put_model(self, folder, *, name=None, between=None, deadline=None):
        name = name or folder.name
        if between is not None:
            between()
        if name in self.stored_names:
            return {"model": name, "uploaded": 0, "bytes": 0, "changed": [], "missing": [], "complete": True}
        self.puts.append(name)
        self.stored_names.add(name)
        return {"model": name, "uploaded": 1, "bytes": 1, "changed": [], "missing": [], "complete": True}


def test_without_a_store_file_no_model_is_synced(tmp_path, monkeypatch):
    service, _runtime, _specialists = build(tmp_path, monkeypatch, specialist_training=False)
    assert service.settings.model_store_file is None
    assert asyncio.run(service._sync_model_store()) is None


def with_store_file(service, tmp_path):
    service.settings = service.settings.model_copy(update={"model_store_file": tmp_path / "fixture-store-guest.json"})
    return service


def test_an_idle_service_puts_every_local_model_folder_in_the_store_once(tmp_path, monkeypatch):
    service, runtime, _specialists = build(tmp_path, monkeypatch, specialist_training=False)
    with_store_file(service, tmp_path)
    folders = {"Qwen3-0.6B": tmp_path / "Qwen3-0.6B", "runs/access/access-1": tmp_path / "final"}
    spy = ModelStoreSpy(stored={"Qwen3-0.6B"})
    service._model_store = lambda: spy
    service._model_folders = lambda: folders
    report = asyncio.run(service._sync_model_store())
    assert report == {"stored": ["Qwen3-0.6B"], "uploaded": ["runs/access/access-1"], "failed": {}, "changed": {},
                      "missing": {}, "incomplete": False, "unavailable": None}
    assert spy.puts == ["runs/access/access-1"]
    assert service.status()["model_store"]["uploaded"] == ["runs/access/access-1"]
    # A second pass right away does not contact the store again (it looks again after its interval).
    assert asyncio.run(service._sync_model_store()) is None


def test_a_request_stops_the_sync_and_it_resumes_in_a_later_idle_window(tmp_path, monkeypatch):
    service, runtime, _specialists = build(tmp_path, monkeypatch, specialist_training=False)
    with_store_file(service, tmp_path)
    spy = ModelStoreSpy()
    service._model_store = lambda: spy
    service._model_folders = lambda: {"A": tmp_path / "A", "B": tmp_path / "B"}
    runtime.active_jobs["chat"] = object()
    report = asyncio.run(service._sync_model_store())
    assert report is None and spy.puts == []
    runtime.active_jobs.clear()
    service._next_model_sync = 0.0
    assert asyncio.run(service._sync_model_store())["uploaded"] == ["A", "B"]


def test_an_unreachable_store_waits_its_interval_and_the_status_says_why(tmp_path, monkeypatch):
    """The pass that finds the store unreachable is not an unfinished pass: the next try waits the normal interval
    (live 8 Dec 2026 it retried at once for 1.5 h), and the owner's status names the reason."""
    from learning.model_store import ModelStoreUnavailable

    service, _runtime, _specialists = build(tmp_path, monkeypatch, specialist_training=False)
    with_store_file(service, tmp_path)
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])

    class Unreachable(ModelStoreSpy):
        def put_model(self, folder, *, name=None, between=None, deadline=None):
            self.puts.append(name or folder.name)
            raise ModelStoreUnavailable("the model store could not be reached (ConnectTimeout)")

    spy = Unreachable()
    service._model_store = lambda: spy
    service._model_folders = lambda: {"A": tmp_path / "A", "B": tmp_path / "B"}
    report = asyncio.run(service._sync_model_store())
    assert report["unavailable"] == "the model store could not be reached (ConnectTimeout)"
    assert spy.puts == ["A"]
    assert service._next_model_sync == 1000.0 + service_module.MODEL_SYNC_SECONDS
    assert service.status()["model_store"]["unavailable"].startswith("the model store could not be reached")
    clock[0] += 60.0
    assert asyncio.run(service._sync_model_store()) is None and spy.puts == ["A"]


def test_the_folders_synced_are_the_configured_local_profiles_and_finished_runs(tmp_path, monkeypatch):
    """The real folder list, from the profiles the API serves: no outbound model, no duplicate name."""
    from config.settings import Settings as AppSettings
    from learning.continual.automation import service as service_module

    models = tmp_path / "models"
    for name in ("Qwen3-0.6B", "Unused-Base"):
        (models / name).mkdir(parents=True)
        (models / name / "model.safetensors").write_bytes(b"w")
    final = tmp_path / "runtime" / "continuous" / "specialists" / "access" / "runs" / "access-1" / "final"
    final.mkdir(parents=True)
    (final / "adapter_model.safetensors").write_bytes(b"a")
    profiles = {"qwen3-0.6b": {"backend": "qwen3", "model_path": str(models / "Qwen3-0.6B")},
                "outbound": {"backend": "http", "model": "gpt-x"}}
    # Only these profiles: pydantic-settings merges a dict field across sources, so no .env and no env value.
    monkeypatch.delenv("MODEL_PROFILES", raising=False)
    monkeypatch.setattr(service_module, "Settings",
                        lambda: AppSettings(_env_file=None, model_profiles=profiles))
    monkeypatch.setattr(service_module, "RUNTIME_LEARNING_ROOT", tmp_path / "runtime")
    service, _runtime, _specialists = build(tmp_path, monkeypatch, specialist_training=False)
    folders = service._model_folders()
    assert set(folders) == {"Qwen3-0.6B", "Unused-Base", "runs/access/access-1", "profiles/qwen3-0.6b"}
    assert folders["runs/access/access-1"] == final
    assert folders["profiles/qwen3-0.6b"] == folders["Qwen3-0.6B"]           # the serving pin's alias


def test_after_training_every_model_that_was_resident_is_warmed_again_not_only_the_hub(tmp_path, monkeypatch):
    """Live 1 Dec 2026: a specialist's first request after an idle cycle took 63.8 s for 18 tokens, because
    training unloaded it and only the hub was warmed again. Every model resident before the cycle is."""
    service, runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    warmed = []

    async def warm(model_key, *, stage):
        warmed.append(model_key)

    runtime.inference.warm = warm
    runtime.model_manager = SimpleNamespace(unload_all=lambda: [],
                                            list_loaded_models=lambda: ["hub-main", "networking-func-trained"])
    asyncio.run(service.run_cycle())
    assert warmed == ["hub-main", "networking-func-trained"]


def test_the_controller_settles_unknown_approval_outcomes_from_read_back_every_quarter_hour(tmp_path, monkeypatch):
    """Answer 9-era gap (live 63375cf6): an approval left `executing` after an unconfirmed provider answer is
    settled by agent/approval_reconcile.py from the provider's own read, never by resending; the controller
    looks every RECONCILE_SECONDS, idle or not."""
    from learning.continual.automation import service as service_module

    service, runtime, specialists = build(tmp_path, monkeypatch, results=[None, None])
    looks = []
    monkeypatch.setattr(service_module, "reconcile_executing",
                        lambda store, providers: looks.append((store, sorted(providers))) or
                        [providers["tailnet"] is service_module.owner_tailnet] and [])
    runtime.approvals = SimpleNamespace(store="approval-store")
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    asyncio.run(service.run_cycle())
    asyncio.run(service.run_cycle())
    assert looks == [("approval-store", ["tailnet"])]          # once per RECONCILE_SECONDS
    clock[0] += service_module.RECONCILE_SECONDS + 1
    asyncio.run(service.run_cycle())
    assert len(looks) == 2


def test_the_controller_reads_permitted_sites_on_a_schedule_only_when_idle(tmp_path, monkeypatch):
    """Slice E: every CRAWL_SECONDS an idle service queues the scheduled crawl pass (the same
    owner-permitted, robots.txt-bound reader as a search miss); a busy machine waits, and nothing trains."""
    service, runtime, _specialists = build(tmp_path, monkeypatch, results=[None, None, None, None])
    passes = []
    monkeypatch.setattr(service_module, "scheduled_crawl_pass", lambda: passes.append(1) or ["alice"])
    clock = [5000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    runtime.active_jobs = {"job": object()}
    asyncio.run(service.run_cycle())
    assert passes == []                                   # a request is running: no crawl
    runtime.active_jobs = {}
    asyncio.run(service.run_cycle())
    asyncio.run(service.run_cycle())
    assert passes == [1]                                  # once per CRAWL_SECONDS
    clock[0] += service_module.CRAWL_SECONDS + 1
    asyncio.run(service.run_cycle())
    assert passes == [1, 1]


# ---- the canary counts every finished job (owner, 3 Dec 2026: "Capture outcomes only (agent and result
# code), no chat text") -------------------------------------------------------------------------------------

def outcome(agent, code=None, model_key="proxmox-auto-1"):
    from subagents.core.definitions.types import AgentResult

    return AgentResult(task_id="t", agent_name=agent, status="error" if code else "success", outcome_code=code,
                       execution_provenance=None if model_key is None else {"model_key": model_key})


def finished_job(*steps):
    from subagents.core.definitions.types import HubResult

    return HubResult(status="success", user_request="not kept", results=list(steps))


def serving_hub(runtime):
    served = []
    runtime.hub = SimpleNamespace(runtime=SimpleNamespace(agent_registry=SimpleNamespace(
        serve_with=lambda agent, key: served.append((agent, key)))))
    return served


def test_a_promoted_specialists_canary_counts_finished_jobs_without_any_capture(tmp_path, monkeypatch):
    """Live gap (3 Dec 2026): the canary was fed only by captured trajectories, and capture is off, so no
    promoted specialist was ever watched (observed=0) or rolled back. Each finished job's outcome codes now
    feed it directly; nothing of the request is stored."""
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    served = serving_hub(runtime)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    for _ in range(service_module.CANARY_MIN_EVENTS if hasattr(service_module, "CANARY_MIN_EVENTS") else 5):
        service.observe_job_outcome(finished_job(outcome("proxmox-specialist", "tool_parse_error")))
    record = service.promotions.records()["proxmox-specialist"]
    assert record["canary"]["state"] == "rolled_back"
    assert record["model_key"] == "hub-main"
    assert served == [("proxmox-specialist", "hub-main")]       # the running hub serves the old model at once
    assert service.store.pending_event_counts()["total"] == 0  # no trajectory, no learning event


def test_only_steps_the_promoted_model_produced_count(tmp_path, monkeypatch):
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    serving_hub(runtime)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    service.observe_job_outcome(finished_job(
        outcome("proxmox-specialist", "tool_parse_error", model_key="hub-main"),   # before the swap
        outcome("proxmox-specialist", "tool_parse_error", model_key=None),         # determined read or own model
        outcome("networking-specialist", "tool_parse_error"),                      # no promotion to watch
    ))
    assert service.promotions.records()["proxmox-specialist"]["canary"]["observed"] == 0
    # One job is one observation for each watched agent, a failure when any of its steps failed.
    service.observe_job_outcome(finished_job(outcome("proxmox-specialist"),
                                             outcome("proxmox-specialist", "grounding_failed")))
    canary = service.promotions.records()["proxmox-specialist"]["canary"]
    assert (canary["observed"], canary["failed"]) == (1, 1)
    # A refusal is the ethics rule working, not a failure; an infrastructure error is not the model's.
    service.observe_job_outcome(finished_job(outcome("proxmox-specialist", "worker_refused")))
    service.observe_job_outcome(finished_job(outcome("proxmox-specialist", "tool_gateway_exception")))
    canary = service.promotions.records()["proxmox-specialist"]["canary"]
    assert (canary["observed"], canary["failed"]) == (3, 1)


def test_a_captured_trajectory_is_not_counted_a_second_time(tmp_path, monkeypatch):
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    serving_hub(runtime)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    service.enqueue_trajectory({
        "trajectory_id": "t", "job_id": "j", "attempt": 1, "hub_model": "hub-main",
        "signals": {"overall_success": False, "had_error": True, "waiting_approval": False},
        "steps": [{"agent": "proxmox-specialist", "outcome_code": "tool_parse_error"}]})
    assert service.promotions.records()["proxmox-specialist"]["canary"]["observed"] == 0
