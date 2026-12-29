"""The automation ledger (owner direction 3 Dec 2026: "fully autonomous but knew boundaries ... perform all of it
safely"): every action Janus takes on its own is recorded where the owner can see it, the owner can pause all
automatic actions at once, and a promotion Janus made itself can be undone by the owner."""
import json
from types import SimpleNamespace

import pytest

from learning.continual.automation.ledger import AutomationLedger, AutomationPaused


def test_every_automatic_action_is_appended_with_its_reason_and_survives_a_restart(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    first = ledger.record("specialist_promoted", subject="proxmox-specialist", reason="held-out 42/43 vs 40",
                          undo={"kind": "roll_back", "agent": "proxmox-specialist"})
    ledger.record("canary_rolled_back", subject="proxmox-specialist", reason="3 of 5 jobs failed")
    again = AutomationLedger(tmp_path / "automation")
    rows = again.recent()
    assert [row["action"] for row in rows] == ["canary_rolled_back", "specialist_promoted"]  # newest first
    assert rows[1]["id"] == first["id"] and rows[1]["reason"] == "held-out 42/43 vs 40"
    assert rows[1]["undo"] == {"kind": "roll_back", "agent": "proxmox-specialist"} and rows[0]["undo"] is None
    assert all(row["at"].endswith("Z") for row in rows)


def test_the_ledger_never_keeps_a_secret_or_an_endless_reason(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    row = ledger.record("lab_vm_started", subject="102", reason="x" * 5000,
                        details={"token_secret": "s3cret", "password": "p", "vmid": 102, "node": "fixture-node"})
    assert len(row["reason"]) <= 300
    assert row["details"] == {"vmid": 102, "node": "fixture-node"}
    text = (tmp_path / "automation" / "ledger.jsonl").read_text(encoding="utf-8")
    assert "s3cret" not in text and "password" not in text


def test_a_damaged_line_is_skipped_not_fatal(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    ledger.record("crawl_queued", subject="2 owners", reason="scheduled")
    with (tmp_path / "automation" / "ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    ledger.record("crawl_queued", subject="1 owner", reason="scheduled")
    assert [row["subject"] for row in AutomationLedger(tmp_path / "automation").recent()] == ["1 owner", "2 owners"]


def test_the_owner_pauses_and_resumes_every_automatic_action(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    assert ledger.paused() is None
    ledger.pause(by="alice", reason="maintenance window")
    pause = ledger.paused()
    assert pause["by"] == "alice" and pause["reason"] == "maintenance window"
    with pytest.raises(AutomationPaused):
        ledger.require_running("specialist_promoted")
    # The pause is a file on disk: a restart keeps it, and the owner can also create it by hand.
    assert AutomationLedger(tmp_path / "automation").paused()["by"] == "alice"
    ledger.resume(by="alice")
    assert ledger.paused() is None
    ledger.require_running("specialist_promoted")
    assert [row["action"] for row in ledger.recent()] == ["automation_resumed", "automation_paused"]


def test_an_unreadable_pause_file_counts_as_paused(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    (tmp_path / "automation").mkdir(parents=True, exist_ok=True)
    (tmp_path / "automation" / "PAUSED").write_text("{broken", encoding="utf-8")
    assert ledger.paused()["reason"] == "pause file present"
    with pytest.raises(AutomationPaused):
        ledger.require_running("lab_vm_started")


# ---- the service records what it does and stops when paused -------------------------------------------------

def service_with_ledger(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, runtime, specialists = build(tmp_path, monkeypatch)
    served = []
    runtime.hub = SimpleNamespace(runtime=SimpleNamespace(agent_registry=SimpleNamespace(
        serve_with=lambda agent, key: served.append((agent, key)))))
    return service, served


def failed_job(agent="proxmox-specialist", key="proxmox-auto-1"):
    from subagents.core.definitions.types import AgentResult, HubResult

    return HubResult(status="success", user_request="not kept", results=[AgentResult(
        task_id="t", agent_name=agent, status="error", outcome_code="tool_parse_error",
        execution_provenance={"model_key": key})])


def test_a_canary_rollback_is_recorded_in_the_ledger(tmp_path, monkeypatch):
    service, _served = service_with_ledger(tmp_path, monkeypatch)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    for _ in range(5):
        service.observe_job_outcome(failed_job())
    rows = service.ledger.recent()
    assert rows[0]["action"] == "canary_rolled_back" and rows[0]["subject"] == "proxmox-specialist"
    assert "hub-main" in rows[0]["reason"] and rows[0]["undo"] is None


def test_the_owner_undoes_a_promotion_janus_made_itself(tmp_path, monkeypatch):
    service, served = service_with_ledger(tmp_path, monkeypatch)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    row = service.ledger.record("specialist_promoted", subject="proxmox-specialist", reason="test",
                                undo={"kind": "roll_back", "agent": "proxmox-specialist",
                                      "model_key": "proxmox-auto-1"})
    outcome = service.undo_automatic_action(row["id"], by="alice")
    assert outcome == {"ok": True, "undone": row["id"], "serving": "hub-main"}
    assert served == [("proxmox-specialist", "hub-main")]
    assert service.promotions.records()["proxmox-specialist"]["canary"]["state"] == "rolled_back"
    assert service.ledger.recent()[0]["action"] == "owner_undid"
    # Twice is refused, and an action without an undo cannot be undone.
    assert service.undo_automatic_action(row["id"], by="alice")["error"] == "already_undone"
    plain = service.ledger.record("crawl_queued", subject="0 owners", reason="scheduled")
    assert service.undo_automatic_action(plain["id"], by="alice")["error"] == "no_undo"
    assert service.undo_automatic_action("missing", by="alice")["error"] == "not_found"


def test_while_paused_the_canary_still_counts_but_nothing_acts(tmp_path, monkeypatch):
    """A pause stops automatic actions; a canary rollback is the safety net, so it is the one action a pause
    never blocks (it only ever restores the last verified model)."""
    service, served = service_with_ledger(tmp_path, monkeypatch)
    service.ledger.pause(by="alice", reason="test")
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    for _ in range(5):
        service.observe_job_outcome(failed_job())
    assert served == [("proxmox-specialist", "hub-main")]
    status = service.status()
    assert status["automation"]["paused"]["by"] == "alice"
    assert status["automation"]["recent"][0]["action"] == "canary_rolled_back"


def test_a_paused_service_trains_dispatches_and_crawls_nothing(tmp_path, monkeypatch):
    import asyncio

    from tests.unit.learning.continual.automation.test_service_specialists import build, finished

    service, _runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    crawled = []
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass",
                        lambda: crawled.append(1) or [])
    service.ledger.pause(by="alice", reason="test")
    assert asyncio.run(service.run_cycle()) is None
    assert (specialists.cycles, specialists.tended, crawled) == (0, 0, [])
    service.ledger.resume(by="alice")
    assert asyncio.run(service.run_cycle()) is not None
    assert (specialists.cycles, specialists.tended, crawled) == (1, 1, [1])
    # The ledger lives beside the continual state.
    assert service.ledger.directory == tmp_path / "automation"


def test_a_promotion_and_a_queued_crawl_are_recorded(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation.specialists import SpecialistCycleResult
    from tests.unit.learning.continual.automation.test_service_specialists import build

    promoted = SpecialistCycleResult(specialist="proxmox", outcome="promoted", gate_passed=True, passed=42,
                                     total=43, serving_passed=40, reason="proxmox-auto-2")
    service, _runtime, _specialists = build(tmp_path, monkeypatch, results=[promoted])
    # What the trainer did before returning its result: the override names the agent, not the config.
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-2", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: ["alice", "bob"])
    asyncio.run(service.run_cycle())
    rows = {row["action"]: row for row in service.ledger.recent()}
    assert rows["crawl_queued"]["subject"] == "2 owners"
    assert rows["specialist_promoted"]["subject"] == "proxmox"
    assert rows["specialist_promoted"]["reason"] == "held-out 42/43, serving 40; served as proxmox-auto-2"
    assert rows["specialist_promoted"]["undo"] == {"kind": "roll_back", "agent": "proxmox-specialist",
                                                   "model_key": "proxmox-auto-2"}


def test_an_undo_never_rolls_back_a_later_promotion(tmp_path, monkeypatch):
    """The undo names the exact key it may undo: once the agent serves another key, it is refused."""
    service, served = service_with_ledger(tmp_path, monkeypatch)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    old = service.ledger.record("specialist_promoted", subject="proxmox", reason="first",
                                undo={"kind": "roll_back", "agent": "proxmox-specialist",
                                      "model_key": "proxmox-auto-1"})
    for _ in range(20):                                  # kept by its canary
        service.promotions.observe("proxmox-specialist", model_failure=False)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-2", previous_key="proxmox-auto-1",
                               adapter="/a", evidence="/e", base_key="hub-main")
    assert service.undo_automatic_action(old["id"], by="alice") == {"ok": False, "error": "not_serving"}
    assert served == []
    assert service.promotions.serving_key("proxmox-specialist", default="x") == "proxmox-auto-2"


def test_the_owner_may_undo_a_promotion_its_canary_already_kept(tmp_path, monkeypatch):
    service, served = service_with_ledger(tmp_path, monkeypatch)
    service.promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                               adapter="/a", evidence="/e", base_key="hub-main")
    for _ in range(20):
        service.promotions.observe("proxmox-specialist", model_failure=False)
    assert service.promotions.records()["proxmox-specialist"]["canary"]["state"] == "kept"
    row = service.ledger.record("specialist_promoted", subject="proxmox", reason="first",
                                undo={"kind": "roll_back", "agent": "proxmox-specialist",
                                      "model_key": "proxmox-auto-1"})
    assert service.undo_automatic_action(row["id"], by="alice")["serving"] == "hub-main"
    assert served == [("proxmox-specialist", "hub-main")]


def test_a_training_job_sent_to_a_worker_is_recorded(tmp_path, monkeypatch):
    """Jobs go out from the remote-worker tick (tend_remote), not the local cycle: both are recorded."""
    import asyncio

    from learning.continual.automation.specialists import SpecialistCycleResult
    from tests.unit.learning.continual.automation.test_service_specialists import build

    sent = SpecialistCycleResult(specialist="networking", outcome="dispatched", reason="kaggle")
    service, _runtime, _specialists = build(tmp_path, monkeypatch, remote_results=[sent])
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    asyncio.run(service.run_cycle())
    [row] = [row for row in service.ledger.recent() if row["action"] == "training_dispatched"]
    assert (row["subject"], row["undo"]) == ("networking", None)
    assert row["reason"] == "reviewed training set changed; sent to kaggle"


# ---- the lab-lease watchdog runs on every tick, even while paused (stopping is always allowed) ------------------

class Leases:
    def __init__(self):
        self.enforced = 0
        self.cleaned = 0

    def enforce(self):
        self.enforced += 1
        return []

    def stop_left_running(self):
        self.cleaned += 1
        return []


def test_every_tick_stops_expired_lab_leases_even_while_paused(tmp_path, monkeypatch):
    import asyncio

    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    leases = Leases()
    service.lab_leases = leases
    asyncio.run(service.run_cycle())
    service.ledger.pause(by="alice", reason="test")
    asyncio.run(service.run_cycle())
    assert leases.enforced == 2
    # VMs a previous run left running are stopped once, on the first tick after a start.
    assert leases.cleaned == 1


def test_a_failing_watchdog_never_stops_the_cycle(tmp_path, monkeypatch):
    import asyncio

    from tests.unit.learning.continual.automation.test_service_specialists import build, finished

    service, _runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])

    class Broken(Leases):
        def enforce(self):
            raise RuntimeError("proxmox down")

        def stop_left_running(self):
            raise RuntimeError("proxmox down")

    service.lab_leases = Broken()
    asyncio.run(service.run_cycle())
    assert specialists.cycles == 1


def test_the_service_builds_its_leases_beside_the_ledger(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.lab_leases.path == tmp_path / "automation" / "lab-leases.json"
    assert service.lab_leases.ledger is service.ledger


# ---- CI on the ci-build VM (owner answer 4, 3 Dec 2026) ------------------------------------------------------

class Ci:
    def __init__(self):
        self.passes = 0

    def run_pending(self):
        self.passes += 1
        return [{"repository": "ai", "sha": "a" * 40, "outcome": "passed"}]


def test_ci_runs_hourly_only_when_idle_and_never_while_paused(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    ci = Ci()
    service.ci_runner = ci
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    assert ci.passes == 1
    asyncio.run(service.run_cycle())                     # within the hour: not again
    assert ci.passes == 1
    clock[0] += service_module.CI_SECONDS + 1
    runtime.active_jobs = {"job": object()}              # a chat is running: wait
    asyncio.run(service.run_cycle())
    assert ci.passes == 1
    runtime.active_jobs = {}
    service.ledger.pause(by="alice", reason="test")
    asyncio.run(service.run_cycle())
    assert ci.passes == 1
    service.ledger.resume(by="alice")
    asyncio.run(service.run_cycle())
    assert ci.passes == 2


def test_a_failing_ci_pass_never_stops_the_cycle(tmp_path, monkeypatch):
    import asyncio

    from tests.unit.learning.continual.automation.test_service_specialists import build, finished

    service, _runtime, specialists = build(tmp_path, monkeypatch, results=[finished()])
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])

    class Broken:
        def run_pending(self):
            raise RuntimeError("GitHub down")

    service.ci_runner = Broken()
    asyncio.run(service.run_cycle())
    assert specialists.cycles == 1


LAB = {"lab_subnet": "10.250.0.0/24",
       "ci": {"vmid": 102, "host": "10.250.0.101", "user": "ubuntu",
              "repositories": {"ai": "Example/agentic-ai", "backend": "Example/agentic-backend"}},
       "scans": {"kali_vmid": 104, "kali_host": "10.250.0.103", "user": "kali",
                 "targets": {101: "10.250.0.100", 102: "10.250.0.101", 103: "10.250.0.102"}},
       "yields": (101,)}


def test_without_a_pinned_ci_vm_key_there_is_no_ci_runner(tmp_path, monkeypatch):
    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    key, pinned = tmp_path / "janus-vm_ed25519", tmp_path / "janus-ci-build_known_hosts"
    key.write_text("test key", encoding="utf-8")
    monkeypatch.setattr(service_module, "CI_KEY", key)
    monkeypatch.setattr(service_module, "CI_KNOWN_HOSTS", tmp_path / "missing_known_hosts")
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner is None                     # the key alone is not enough: the host key must be pinned
    pinned.write_text("ci-build host key", encoding="utf-8")
    monkeypatch.setattr(service_module, "CI_KNOWN_HOSTS", pinned)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner is not None
    assert service.ci_runner.vmid == 102
    assert [repository.name for repository in service.ci_runner.repositories] == [
        "Example/agentic-ai", "Example/agentic-backend"]


def test_without_the_profiles_automation_block_keys_alone_start_no_personal_automation(tmp_path, monkeypatch):
    """Owner, 4 Dec 2026: the personal automation is "for me only", one switch, off by default. Before, the SSH
    keys alone switched CI and scans on; now an enterprise machine that happens to hold keys runs none of it."""
    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    for name in ("CI_KEY", "CI_KNOWN_HOSTS", "KALI_KNOWN_HOSTS"):
        path = tmp_path / name.lower()
        path.write_text("present", encoding="utf-8")
        monkeypatch.setattr(service_module, name, path)
    monkeypatch.setattr(service_module, "automation_policy", lambda: None)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner is None and service.lab_scanner is None
    assert service.lab_leases.yields == ()               # no VM is ever stopped to make room
    assert service.status()["operator_automation"] == {"enabled": False}
    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner is not None and service.lab_scanner is not None
    assert service.status()["operator_automation"] == {"enabled": True, "ci_vm": 102, "scan_targets": [101, 102, 103],
                                                       "yields": [101]}


def test_a_refused_automation_block_starts_no_personal_automation(tmp_path, monkeypatch):
    from learning.continual.automation import service as service_module
    from services.lua_adapters.runtime import LuaAdapterError
    from tests.unit.learning.continual.automation.test_service_specialists import build

    def refused():
        raise LuaAdapterError("lua_adapter_configuration_invalid")

    monkeypatch.setattr(service_module, "automation_policy", refused)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner is None and service.lab_scanner is None and service.lab_leases.yields == ()
    assert service.status()["operator_automation"] == {"enabled": False, "error": "lua_adapter_configuration_invalid"}


def test_snyk_scans_ride_the_owners_ci_only_with_its_private_credentials_file(tmp_path, monkeypatch):
    """Owner, 5 Dec 2026: Snyk inside the lab CI/CD, overseeing the whole project; owner-only like the rest. The
    scanner exists only with the automation block, a CI runner and a private (0600) credentials file."""
    import json
    import os

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    for name in ("CI_KEY", "CI_KNOWN_HOSTS"):
        path = tmp_path / name.lower()
        path.write_text("present", encoding="utf-8")
        monkeypatch.setattr(service_module, name, path)
    credentials = tmp_path / "snyk.json"
    monkeypatch.setattr(service_module, "SNYK_CREDENTIALS", credentials)

    def built(name):
        folder = tmp_path / name
        folder.mkdir()
        return build(folder, monkeypatch)[0]

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    without = built("a")
    assert without.ci_runner.security is None and without.ci_runner.candidates is None   # no credentials: no Snyk
    credentials.write_text(json.dumps({"token": "11111111-2222-4333-8444-555555555555",
                                       "org": "99999999-8888-4777-8666-555555555555"}), encoding="utf-8")
    os.chmod(credentials, 0o600)
    service = built("b")
    assert service.ci_runner.security is not None
    assert service.status()["snyk"]["enabled"] is True and service.status()["snyk"]["latest"] == {}
    assert "11111111-2222" not in json.dumps(service.status())
    # Slice 2: the same scan's upgrade lines are proven on the CI VM; none proven yet, so none ready.
    assert service.ci_runner.candidates is not None
    assert service.ci_runner.candidates.directory == service.ci_runner.security.directory
    assert service.status()["snyk"]["ready_to_upgrade"] == {}
    if os.name == "posix":
        os.chmod(credentials, 0o644)                              # readable by others: refused
        assert built("c").ci_runner.security is None
        os.chmod(credentials, 0o600)
    monkeypatch.setattr(service_module, "automation_policy", lambda: None)
    service = built("d")
    assert service.ci_runner is None and service.status()["snyk"] == {"enabled": False}


def test_a_new_snyk_scan_is_triaged_by_the_local_model_while_idle_and_shows_in_the_status(tmp_path, monkeypatch):
    """Owner, 6 Dec 2026: the local LLM understands the Snyk report and acts on it (owner-only). After a scan, the
    next idle cycle triages it once; a running job or a busy GPU queue waits for it."""
    import asyncio
    import json
    import os
    from types import SimpleNamespace

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    for name in ("CI_KEY", "CI_KNOWN_HOSTS"):
        path = tmp_path / name.lower()
        path.write_text("present", encoding="utf-8")
        monkeypatch.setattr(service_module, name, path)
    credentials = tmp_path / "snyk.json"
    credentials.write_text(json.dumps({"token": "11111111-2222-4333-8444-555555555555",
                                       "org": "99999999-8888-4777-8666-555555555555"}), encoding="utf-8")
    os.chmod(credentials, 0o600)
    monkeypatch.setattr(service_module, "SNYK_CREDENTIALS", credentials)
    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    security = service.ci_runner.security
    assert service.snyk_triage is not None
    security._save({"ai": {"sha": "a" * 40, "at": 1.0, "counts": {}}})
    (security.directory / "latest").mkdir(parents=True, exist_ok=True)
    (security.directory / "latest" / "ai.json").write_text(json.dumps({"sha": "a" * 40, "summaries": [
        {"kind": "open_source", "target": "requirements.txt", "issues": [
            {"key": "k|pillow", "package": "pillow", "version": "12.3.0", "severity": "critical", "title": "t",
             "fixed_in": ["12.4.0"], "direct": True}]}]}), encoding="utf-8")
    calls = []

    async def triage(repository, sha, summaries, *, idle):
        calls.append((repository, sha, len(summaries), idle()))
        return {"outcome": "done", "code": [], "dependencies": [], "counts": {}}

    service.snyk_triage = SimpleNamespace(triage=triage, latest=lambda repository: {"sha": "a" * 40, "code": []},
                                          complete=lambda repository, sha: False)
    runtime.active_jobs = {"job": object()}
    assert asyncio.run(service._scheduled_snyk_triage()) is None and calls == []      # a user job runs: wait
    runtime.active_jobs = {}
    asyncio.run(service._scheduled_snyk_triage())
    assert calls == [("ai", "a" * 40, 1, True)]
    asyncio.run(service._scheduled_snyk_triage())
    assert len(calls) == 1                                    # the same scan is triaged once
    assert service.status()["snyk"]["triage"] == {"ai": {"sha": "a" * 40, "code": []}}


# ---- scheduled lab scans (owner decision 1 Dec 2026; answer 2, 3 Dec) -------------------------------------

class Scans:
    def __init__(self):
        self.targets = []

    def scan(self, vmid):
        self.targets.append(vmid)
        return {"outcome": "done", "target_vmid": vmid, "new_findings": 0}

    def findings(self):
        return [{"fingerprint": "f1", "status": "open", "title": "ssh open on port 22"}]


def test_lab_scans_run_one_target_per_pass_in_turn_only_when_idle(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    scans = Scans()
    service.lab_scanner = scans
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    assert scans.targets == [101]
    asyncio.run(service.run_cycle())                      # not again before the interval
    assert scans.targets == [101]
    clock[0] += service_module.SCAN_SECONDS + 1
    runtime.active_jobs = {"job": object()}
    asyncio.run(service.run_cycle())
    assert scans.targets == [101]
    runtime.active_jobs = {}
    asyncio.run(service.run_cycle())
    assert scans.targets == [101, 102]
    clock[0] += service_module.SCAN_SECONDS + 1
    service.ledger.pause(by="alice", reason="test")
    asyncio.run(service.run_cycle())
    assert scans.targets == [101, 102]
    status = service.status()
    assert status["lab_findings"]["open"] == 1


def test_a_restart_keeps_the_scan_rhythm_instead_of_scanning_at_once(tmp_path, monkeypatch):
    """Live 5-6 Dec 2026: every AI restart started a lab scan within a minute (two lab VMs started, VM 101 yielded),
    because the 8-hour clock lived only in memory. The next scan is due SCAN_SECONDS after the newest scan in the
    ledger, whatever restarted in between; a lab with no recorded scan is scanned at once as before."""
    import asyncio
    from datetime import datetime, timedelta, timezone

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(service_module, "_scan_clock", lambda: now)

    def restarted(name):
        folder = tmp_path / name
        folder.mkdir()
        service, _runtime, _specialists = build(folder, monkeypatch)
        service.ci_runner, service.lab_scanner = None, Scans()
        service._last_activity = -10**6
        return service

    fresh = restarted("fresh")
    asyncio.run(fresh.run_cycle())
    assert fresh.lab_scanner.targets == [101]                 # nothing recorded yet: scanned at once

    service = restarted("after")
    an_hour_ago = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    service.ledger.path.parent.mkdir(parents=True, exist_ok=True)
    with service.ledger.path.open("a", encoding="utf-8") as handle:
        handle.write('{"action": "lab_scan_done", "at": "' + an_hour_ago + '", "subject": "101 10.250.0.100", '
                     '"reason": "1 open services", "id": "x1", "undo": null, "details": {}}\n')
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == []                  # scanned an hour ago: not again after a restart
    now = now + timedelta(hours=7, minutes=1)                 # 8 h after that scan
    clock = [service_module.time.monotonic() + service_module.SCAN_SECONDS]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == [102]


def test_a_weekly_lab_runs_its_scans_and_ci_once_a_week_and_retries_a_refused_pass_sooner(tmp_path, monkeypatch):
    """Owner, 29 Dec 2026: the lab VMs run about once a week. One pass then scans every target, so each is scanned
    weekly; a pass the lab had no room for started nothing, and is tried again after the usual SCAN_SECONDS."""
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    week = 7 * 86400
    monkeypatch.setattr(service_module, "automation_policy", lambda: {**LAB, "every_days": 7})
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    service.ci_runner, service.lab_scanner = None, Scans()
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == [101, 102, 103]
    clock[0] += week - 60
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == [101, 102, 103]

    class Full(Scans):
        def scan(self, vmid):
            self.targets.append(vmid)
            return {"outcome": "waiting", "reason": "lab_full", "target_vmid": vmid}

    service.lab_scanner = Full()
    clock[0] += 120
    asyncio.run(service.run_cycle())
    refused = len(service.lab_scanner.targets)
    assert refused >= 1
    service.lab_scanner = Scans()
    clock[0] += service_module.SCAN_SECONDS + 1
    asyncio.run(service.run_cycle())
    assert sorted(service.lab_scanner.targets) == [101, 102, 103]

    service.ci_runner = Ci()
    asyncio.run(service.run_cycle())
    clock[0] += service_module.CI_SECONDS + 1
    asyncio.run(service.run_cycle())
    assert service.ci_runner.passes == 1
    every = {row["kind"]: row["every_seconds"] for row in service.board()["schedule"]}
    assert (every["ci"], every["lab_scan"]) == (week, week)


def test_a_weekly_ci_pass_the_lab_had_no_room_for_is_tried_again_after_the_usual_hour(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    class NoRoom(Ci):
        refused = "node_memory_low"

        def run_pending(self):
            self.passes += 1
            return []

    monkeypatch.setattr(service_module, "automation_policy", lambda: {**LAB, "every_days": 7})
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    service.ci_runner, service.lab_scanner = NoRoom(), None
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    clock[0] += service_module.CI_SECONDS + 1
    asyncio.run(service.run_cycle())
    assert service.ci_runner.passes == 2
    # A restart keeps the short wait too.
    assert service.schedule.seconds_until_due("ci", 7 * 86400.0) <= service_module.CI_SECONDS


def test_a_restart_remembers_the_last_scan_behind_any_number_of_other_actions(tmp_path, monkeypatch):
    """The live ledger got about 600 rows a week in December 2026, and the rhythm was read from its newest 500."""
    import asyncio
    from datetime import datetime, timedelta, timezone
    import json

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(service_module, "automation_policy", lambda: {**LAB, "every_days": 7})
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    monkeypatch.setattr(service_module, "_scan_clock", lambda: now)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    service.ci_runner, service.lab_scanner = None, Scans()
    service._last_activity = -10**6
    row = {"at": (now - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ"), "reason": "", "undo": None, "details": {}}
    rows = [{**row, "id": "s1", "action": "lab_scan_done", "subject": "103 10.250.0.102"}]
    rows += [{**row, "id": f"q{number}", "action": "qa_pass", "subject": "qa"} for number in range(600)]
    service.ledger.path.parent.mkdir(parents=True, exist_ok=True)
    service.ledger.path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == []                  # scanned two days ago: due in five


def test_a_restart_keeps_every_kind_of_works_rhythm_instead_of_running_them_all_at_once(tmp_path, monkeypatch):
    """Gap audit, 15 Dec 2026: every kind of idle work except the lab scan kept its next run only in memory, so each
    AI restart ran CI, self-learning, QA and the crawl pass back to back as soon as the machine was idle. Each kind
    now keeps its last run on disk: after a restart it runs when its interval has passed since that run, not at
    once, and a kind that never ran still runs at once."""
    import asyncio
    from datetime import datetime, timedelta, timezone

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    crawls = []
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: crawls.append(1) or [])
    wall = [datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)]
    monkeypatch.setattr(service_module, "_scan_clock", lambda: wall[0])
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])

    def started():
        service, _runtime, _specialists = build(tmp_path, monkeypatch)
        service.lab_scanner = None
        service.ci_runner, service.self_learner, service.qa_user = Ci(), Learner(), QaRunner()
        service._last_activity = -10**6
        return service

    first = started()
    asyncio.run(first.run_cycle())
    assert (first.ci_runner.passes, first.self_learner.passes, first.qa_user.passes, len(crawls)) == (1, 1, 1, 1)

    wall[0] += timedelta(minutes=10)                          # restarted ten minutes later: nothing is due yet
    clock[0] = 50.0                                           # a new process: its monotonic clock starts afresh
    second = started()
    asyncio.run(second.run_cycle())
    assert (second.ci_runner.passes, second.self_learner.passes, second.qa_user.passes, len(crawls)) == (0, 0, 0, 1)
    due = {row["kind"]: row["due_in_seconds"] for row in second.board()["schedule"]}
    assert due["qa"] == service_module.QA_SECONDS - 600 and due["ci"] == service_module.CI_SECONDS - 600

    wall[0] += timedelta(minutes=11)                          # QA is due 20 minutes after its last pass
    clock[0] += 11 * 60
    asyncio.run(second.run_cycle())
    assert (second.ci_runner.passes, second.self_learner.passes, second.qa_user.passes) == (0, 0, 1)


def test_a_schedule_file_from_the_future_or_unreadable_never_blocks_work_for_long(tmp_path, monkeypatch):
    """A clock that jumped back, or a damaged file, is read as 'run at most one interval from now', never later."""
    from datetime import datetime, timezone

    from learning.continual.automation import service as service_module
    from learning.continual.automation.schedule import WorkSchedule

    now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
    schedule = WorkSchedule(tmp_path / "schedule.json", clock=lambda: now)
    (tmp_path / "schedule.json").write_text('{"qa": "2027-06-01T00:00:00Z", "ci": "not a time", "crawl": 7}',
                                            encoding="utf-8")
    assert schedule.seconds_until_due("qa", service_module.QA_SECONDS) == service_module.QA_SECONDS
    assert schedule.seconds_until_due("ci", service_module.CI_SECONDS) == 0.0
    assert schedule.seconds_until_due("crawl", service_module.CRAWL_SECONDS) == 0.0
    (tmp_path / "schedule.json").write_text("{broken", encoding="utf-8")
    assert schedule.seconds_until_due("qa", service_module.QA_SECONDS) == 0.0
    schedule.ran("qa")
    assert schedule.seconds_until_due("qa", service_module.QA_SECONDS) == service_module.QA_SECONDS


def test_without_a_pinned_kali_key_there_is_no_scanner(tmp_path, monkeypatch):
    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    key, pinned = tmp_path / "janus-vm_ed25519", tmp_path / "janus-pentest_known_hosts"
    key.write_text("test key", encoding="utf-8")
    monkeypatch.setattr(service_module, "CI_KEY", key)
    monkeypatch.setattr(service_module, "KALI_KNOWN_HOSTS", tmp_path / "missing")
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.lab_scanner is None
    pinned.write_text("kali host key", encoding="utf-8")
    monkeypatch.setattr(service_module, "KALI_KNOWN_HOSTS", pinned)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.lab_scanner is not None



def test_the_controllers_lab_leases_may_make_room_only_from_the_fedora_store_vm(tmp_path, monkeypatch):
    """Owner answer 5, 3 Dec 2026: VM 101 yields its room to CI and scans; no other VM is ever stopped for room."""
    from tests.unit.learning.continual.automation.test_service_specialists import build

    from learning.continual.automation import service as service_module

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.lab_leases.yields == (101,)



# ---- idle self-learning (owner, 3 Dec 2026: "constantly search the internet (if idle) ... learn it themselves") ---

class Learner:
    def __init__(self):
        self.passes = 0

    async def learn_once(self):
        self.passes += 1
        return {"outcome": "learned", "domain": "itsm", "term": "major incident", "pages": 2}


def test_self_learning_runs_one_pass_per_interval_only_when_idle_and_never_while_paused(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    service.lab_scanner = None
    learner = Learner()
    service.self_learner = learner
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    asyncio.run(service.run_cycle())
    assert learner.passes == 1
    asyncio.run(service.run_cycle())
    assert learner.passes == 1                                   # not again before the interval
    clock[0] += service_module.SELF_LEARNING_SECONDS + 1
    runtime.active_jobs = {"job": object()}
    asyncio.run(service.run_cycle())
    assert learner.passes == 1                                   # a request is running: wait
    runtime.active_jobs = {}
    asyncio.run(service.run_cycle())
    assert learner.passes == 2
    clock[0] += service_module.SELF_LEARNING_SECONDS + 1
    service.ledger.pause(by="owner", reason="test")
    asyncio.run(service.run_cycle())
    assert learner.passes == 2
    assert service.status()["self_learning"]["latest"]["term"] == "major incident"


def test_the_owners_repository_docs_are_kept_as_reference_once_a_day_while_idle(tmp_path, monkeypatch):
    """Owner, 6 Dec 2026: "RAG too can search like... non destructive files, safe and trusted source". Where
    self-learning runs (the owner's machine), the configured repositories' committed docs are refreshed into the
    owner's reference knowledge, at most once a day and only while no request runs."""
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    service.lab_scanner = None
    service.self_learner = None
    calls = []

    def refresh(repositories, *, store, owner, ledger=None):
        calls.append((dict(repositories), owner))
        return {key: "saved" for key in repositories}

    monkeypatch.setattr("services.knowledge.repository_docs.refresh_repository_docs", refresh)
    # Only the repositories the machine names (REPOSITORY_DOCS) are read: "mvp" is the tool matrix's scratch
    # repository on the live machine (6 Dec 2026), not documentation.
    runtime.settings.git_repositories = {"ai": "/repos/ai", "backend": "/repos/backend", "mvp": "/repos/mvp"}
    monkeypatch.setenv("REPOSITORY_DOCS", "ai, backend, unknown")
    service.repository_docs_owner = "owner-account-id"
    service.repository_docs_store = object()
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    asyncio.run(service.run_cycle())
    assert calls == [({"ai": "/repos/ai", "backend": "/repos/backend"}, "owner-account-id")]
    asyncio.run(service.run_cycle())
    assert len(calls) == 1                                            # not again the same day
    clock[0] += service_module.REPOSITORY_DOCS_SECONDS + 1
    runtime.active_jobs = {"job": object()}
    asyncio.run(service.run_cycle())
    assert len(calls) == 1                                            # a request runs: wait
    runtime.active_jobs = {}
    asyncio.run(service.run_cycle())
    assert len(calls) == 2
    assert service.status()["repository_docs"]["latest"]["outcomes"] == {"ai": "saved", "backend": "saved"}
    # Without the machine's list nothing is read.
    monkeypatch.delenv("REPOSITORY_DOCS")
    clock[0] += service_module.REPOSITORY_DOCS_SECONDS + 1
    asyncio.run(service.run_cycle())
    assert len(calls) == 2


def test_repository_docs_are_read_only_where_self_learning_has_its_owner(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.delenv("CONTINUAL_SELF_LEARNING", raising=False)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.repository_docs_owner is None
    assert service.status()["repository_docs"] == {"enabled": False}
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING", "1")
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "owner-account-id")
    monkeypatch.setattr("services.extensions.service.extension_store", lambda: object())
    (tmp_path / "on").mkdir()
    service, _runtime, _specialists = build(tmp_path / "on", monkeypatch)
    assert service.repository_docs_owner == "owner-account-id"


def test_self_learning_is_off_unless_the_owner_machine_turns_it_on(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.delenv("CONTINUAL_SELF_LEARNING", raising=False)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.self_learner is None


def test_self_learning_needs_the_owners_account_to_file_its_knowledge_under(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setenv("CONTINUAL_SELF_LEARNING", "1")
    monkeypatch.delenv("CONTINUAL_SELF_LEARNING_OWNER", raising=False)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.self_learner is None
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "owner-account-id")
    monkeypatch.setattr("services.extensions.service.extension_store", lambda: object())
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.self_learner is not None and service.self_learner.owner == "owner-account-id"
    # It reads what Janus needs from the continual state's own findings (Snyk triage, lab scans).
    assert service.self_learner.records == service.ledger.directory.parent


def test_a_service_built_in_a_test_never_reaches_the_real_lab_or_github(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner is None and service.lab_scanner is None and service.self_learner is None


class BusyScans(Scans):
    """VM 101 (the model store, running on purpose) can never be leased; the others scan."""

    def scan(self, vmid):
        self.targets.append(vmid)
        if vmid == 101:
            return {"outcome": "waiting", "target_vmid": vmid, "reason": "already_running"}
        return {"outcome": "done", "target_vmid": vmid, "new_findings": 0}


def test_a_busy_target_hands_its_turn_to_the_next_target_in_the_same_pass(tmp_path, monkeypatch):
    """Live 3-5 Dec 2026: 24 scheduled scans in a row waited on VM 101 ("already_running": the Fedora model store
    runs at boot) and only one scan ever completed. A busy target is skipped for the next one in the same pass."""
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    scans = BusyScans()
    service.lab_scanner = scans
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    assert scans.targets == [101, 102]  # 101 waits, 102 scans in the same pass


def test_the_turn_survives_a_restart_from_the_ledger(tmp_path, monkeypatch):
    """Every AI restart began the turn at the first target again, so with passes 8 h apart the same busy target
    was tried after each restart. The next target follows the newest scan recorded in the ledger."""
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    service.ledger.record("lab_scan_done", subject="102 10.250.0.101", reason="1 open services, 0 new, 0 resolved")
    # The recorded scans are one interval old: the next scan is due (the rhythm survives restarts).
    _one_interval_later(monkeypatch, service_module)
    scans = Scans()
    service.lab_scanner = scans
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    assert scans.targets[0] != 102  # not the target scanned last, wherever the turn counter starts
    assert scans.targets[0] == sorted(LAB["scans"]["targets"])[(sorted(LAB["scans"]["targets"]).index(102) + 1)
                                                               % len(LAB["scans"]["targets"])]


class QaRunner:
    def __init__(self):
        self.passes = 0

    async def run_pass(self, *, idle):
        self.passes += 1
        return {"outcome": "done", "cases": 2, "passed": 1, "failed": 1, "classes": {"invalid_json": 1}}

    def findings(self, limit=200):
        return [{"passed": False, "class": "invalid_json"}, {"passed": True}]

    def factor_counts(self, limit=400):
        return {"catalog": {"passed": 1, "failed": 1}}


def test_the_qa_user_exists_only_with_operator_automation_and_its_switch_file(tmp_path, monkeypatch):
    """Owner, 5 Dec 2026: the QA user is the owner's automation, never the product's. Without the operator
    automation block, or without ~/.config/janus-live/qa-user, it is never built."""
    from types import SimpleNamespace

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    switch = tmp_path / "qa-user"
    monkeypatch.setattr(service_module, "QA_USER_SWITCH", switch)
    original = service_module.ContinualAutomationService.__init__

    def with_hub(self, *, runtime, **kwargs):
        # The live runtime's hub: its router and the agent registry the QA cases are checked against.
        runtime.hub = SimpleNamespace(router=object(), runtime=SimpleNamespace(agent_registry=object()))
        original(self, runtime=runtime, **kwargs)

    monkeypatch.setattr(service_module.ContinualAutomationService, "__init__", with_hub)

    def built(name):
        folder = tmp_path / name
        folder.mkdir()
        return build(folder, monkeypatch)[0]

    monkeypatch.setattr(service_module, "automation_policy", lambda: None)
    assert built("a").qa_user is None
    switch.write_text("on", encoding="utf-8")
    assert built("b").qa_user is None  # the switch alone does not start it
    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    assert built("c").qa_user is not None
    switch.unlink()
    assert built("d").qa_user is None


def test_qa_passes_run_only_when_idle_on_their_interval_and_show_in_the_status(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    service.lab_scanner = None
    qa = QaRunner()
    service.qa_user = qa
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    asyncio.run(service.run_cycle())
    assert qa.passes == 1
    asyncio.run(service.run_cycle())  # not again before the interval
    assert qa.passes == 1
    clock[0] += service_module.QA_SECONDS + 1
    runtime.active_jobs = {"job": object()}
    asyncio.run(service.run_cycle())  # a user job runs: no QA pass
    assert qa.passes == 1
    runtime.active_jobs = {}
    asyncio.run(service.run_cycle())
    assert qa.passes == 2
    status = service.status()["qa_user"]
    assert status["enabled"] is True and status["latest"]["passed"] == 1
    assert status["recent_failure_classes"] == {"invalid_json": 1}
    assert status["factors"] == {"catalog": {"passed": 1, "failed": 1}}


def test_owner_background_inference_waits_the_idle_window_after_a_start(tmp_path, monkeypatch):
    """Live 7 Dec 2026: a QA pass began 48 s after a restart and its 428 s hub generation held the GPU while the
    first user request waited 251.6 s. QA passes and Snyk triage wait the same idle window as training, so the
    first requests after a start are not queued behind owner background work."""
    import asyncio
    from types import SimpleNamespace

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    service.settings = service.settings.model_copy(update={"single_gpu_idle_only": True,
                                                           "idle_seconds_before_training": 90.0})
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = clock[0]                                  # the service has just started
    qa = QaRunner()
    service.qa_user = qa
    triaged = []

    async def triage(repository, sha, summaries, *, idle):
        triaged.append(repository)
        return {"outcome": "done", "code": [], "dependencies": [], "counts": {}}

    service.ci_runner = SimpleNamespace(security=SimpleNamespace(latest=lambda: {"ai": {"sha": "a" * 40}},
                                                                 summaries=lambda key: []))
    service.snyk_triage = SimpleNamespace(triage=triage, complete=lambda repository, sha: False)
    assert asyncio.run(service._scheduled_qa()) is None and qa.passes == 0
    assert asyncio.run(service._scheduled_snyk_triage()) is None and triaged == []
    clock[0] += 91
    asyncio.run(service._scheduled_qa())
    asyncio.run(service._scheduled_snyk_triage())
    assert qa.passes == 1 and triaged == ["ai"]


def test_the_qa_user_routes_every_factor_of_slice_2(tmp_path, monkeypatch):
    """Owner, 6 Dec 2026: "permutation of all tools, added with like user ambiguity factors". The live QA user's
    cases are slice 2's full set (catalog, pairs, ambiguity variants, removed values, vague requests)."""
    from types import SimpleNamespace

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    switch = tmp_path / "qa-user"
    switch.write_text("on", encoding="utf-8")
    monkeypatch.setattr(service_module, "QA_USER_SWITCH", switch)
    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    seen = {}

    def permutation_cases(directory, registry, *, seed):
        seen.update(directory=directory, registry=registry, seed=seed)
        return ["case"]

    monkeypatch.setattr("services.qa_user.permutation_cases", permutation_cases)
    original = service_module.ContinualAutomationService.__init__
    registry = object()

    def with_hub(self, *, runtime, **kwargs):
        runtime.hub = SimpleNamespace(router=object(), runtime=SimpleNamespace(agent_registry=registry))
        original(self, runtime=runtime, **kwargs)

    monkeypatch.setattr(service_module.ContinualAutomationService, "__init__", with_hub)
    service = build(tmp_path, monkeypatch)[0]
    assert service.qa_user.cases() == ["case"]
    assert seen["registry"] is registry and seen["seed"] == "qa-user-v2"


def _one_interval_later(monkeypatch, service_module):
    """Read the ledger's scan history as SCAN_SECONDS (and a minute) old, still inside a target's rest window."""
    from datetime import datetime, timedelta, timezone

    later = datetime.now(timezone.utc) + timedelta(seconds=service_module.SCAN_SECONDS + 60)
    monkeypatch.setattr(service_module, "_scan_clock", lambda: later)


class SilentTarget(Scans):
    """VM 103 boots its installer ISO and never answers on its lab address (live 5 Dec 2026)."""

    def scan(self, vmid):
        self.targets.append(vmid)
        if vmid == 103:
            return {"outcome": "error", "target_vmid": vmid}
        return {"outcome": "done", "target_vmid": vmid, "new_findings": 0}


def test_a_target_that_never_answered_twice_rests_and_its_turn_goes_to_the_next(tmp_path, monkeypatch):
    """Live 5 Dec 2026: VM 103 (OPNsense, never installed) was leased with Kali, which stopped the model store for
    ten minutes, and "did not answer" after 7 minutes. A target whose last two scans in the ledger did not answer
    rests for SCAN_REST_SECONDS: its turn goes to the next target, so nothing is started for it. The rest is visible
    in the ledger (lab_scan_skipped) and ends on its own."""
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    for _ in range(2):
        service.ledger.record("lab_scan_error", subject="103 10.250.0.102", reason="exit 255: the target did not answer")
    # The recorded scans are one interval old: the next scan is due (the rhythm survives restarts).
    _one_interval_later(monkeypatch, service_module)
    scans = SilentTarget()
    service.lab_scanner = scans
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    service._scan_turn = 2  # 103's turn
    asyncio.run(service.run_cycle())
    assert scans.targets == [101]  # 103 rests: nothing leased for it; the next target scans instead
    skipped = [row for row in service.ledger.recent() if row["action"] == "lab_scan_skipped"]
    assert len(skipped) == 1 and skipped[0]["subject"].startswith("103 ")
    assert "did not answer" in skipped[0]["reason"]


def test_one_unanswered_scan_or_an_answer_in_between_does_not_rest_the_target(tmp_path, monkeypatch):
    import asyncio

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    service.ledger.record("lab_scan_error", subject="103 10.250.0.102", reason="exit 255: the target did not answer")
    service.ledger.record("lab_scan_done", subject="103 10.250.0.102", reason="1 open services, 0 new, 0 resolved")
    service.ledger.record("lab_scan_error", subject="103 10.250.0.102", reason="exit 255: the target did not answer")
    # The recorded scans are one interval old: the next scan is due (the rhythm survives restarts).
    _one_interval_later(monkeypatch, service_module)
    scans = SilentTarget()
    service.lab_scanner = scans
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    service._scan_turn = 2
    asyncio.run(service.run_cycle())
    assert scans.targets == [103]


def test_a_rested_target_is_tried_again_after_the_rest(tmp_path, monkeypatch):
    import asyncio
    from datetime import datetime, timedelta, timezone

    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = None
    for _ in range(2):
        service.ledger.record("lab_scan_error", subject="103 10.250.0.102", reason="exit 255: the target did not answer")
    later = datetime.now(timezone.utc) + timedelta(seconds=service_module.SCAN_REST_SECONDS + 60)
    monkeypatch.setattr(service_module, "_scan_clock", lambda: later)
    scans = SilentTarget()
    service.lab_scanner = scans
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    service._scan_turn = 2
    asyncio.run(service.run_cycle())
    assert scans.targets == [103]


# ---- the owner's Automation board (FR-141, slice 1) --------------------------------------------------------------

def test_the_automation_owner_is_the_configured_account_and_none_without_one(tmp_path, monkeypatch):
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "  owner-account  ")
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.automation_owner() == "owner-account"
    monkeypatch.setenv("CONTINUAL_SELF_LEARNING_OWNER", "")
    assert service.automation_owner() is None


def test_the_board_names_each_kind_of_work_its_interval_and_when_it_runs_next(tmp_path, monkeypatch):
    """What runs next, in the order it is due; work this machine does not have (no CI VM, no scans) is not listed,
    and nothing on the board reveals a path, address or key."""
    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    clock = [5000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service.ci_runner = None
    service.lab_scanner = None
    service.qa_user = QaRunner()
    service._next_qa = 5600.0
    service._next_crawl = 5100.0
    board = service.board()
    kinds = [row["kind"] for row in board["schedule"]]
    assert "ci" not in kinds and "lab_scan" not in kinds
    assert kinds.index("crawl") < kinds.index("qa")
    qa = next(row for row in board["schedule"] if row["kind"] == "qa")
    assert qa == {"kind": "qa", "every_seconds": service_module.QA_SECONDS, "due_in_seconds": 600.0}
    assert set(board) >= {"schedule", "qa_user", "snyk", "lab_findings", "self_learning", "idle_ready", "gpu"}
    text = json.dumps(board)
    assert "/home/" not in text and "10.77." not in text and "known_hosts" not in text


# ---- scans reuse the CI lease (SRS 2.0 NFR-047; owner, 8 Dec 2026: "lab scans inside the CI window") --------

class LeaseScans(Scans):
    """Records each scan with the lease it ran in, and its outcome in the ledger as the real scanner does."""

    def __init__(self, ledger):
        super().__init__()
        self.ledger, self.within = ledger, []

    def scan(self, vmid, within=None):
        self.targets.append(vmid)
        self.within.append(within)
        self.ledger.record("lab_scan_done", subject=f"{vmid} {LAB['scans']['targets'][vmid]}", reason="0 open services")
        return {"outcome": "done", "target_vmid": vmid, "new_findings": 0}


def _ci_scan_service(tmp_path, monkeypatch):
    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    monkeypatch.setattr("learning.continual.automation.service.scheduled_crawl_pass", lambda: [])
    service.ci_runner = SimpleNamespace(run_pending=lambda: [])       # CI exists; nothing new to test
    service.lab_scanner = LeaseScans(service.ledger)
    clock = [1000.0]
    monkeypatch.setattr(service_module.time, "monotonic", lambda: clock[0])
    service._last_activity = -10**6
    return service, service_module, clock


def test_the_ci_vms_scan_turn_goes_to_its_next_ci_lease_and_runs_there_once(tmp_path, monkeypatch):
    """Live 3-8 Dec 2026: the ci-build VM (102) was started 9 times only to be scanned, each start stopping the model
    store for room. Its turn now goes to its next CI lease: nothing is started for it by the scan pass, and the CI
    run scans it beside the running VM, once per turn."""
    import asyncio

    service, _module, _clock = _ci_scan_service(tmp_path, monkeypatch)
    service._scan_turn = 1                                            # 102's turn
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == []                          # nothing started by the scan pass
    handed = [row for row in service.ledger.recent() if row["action"] == "lab_scan_deferred"]
    assert len(handed) == 1 and handed[0]["subject"].startswith("102 ") and "CI" in handed[0]["reason"]
    lease = {"id": "ci-lease", "vmid": 102}
    assert service._scan_in_ci_lease(lease)["outcome"] == "done"
    assert service.lab_scanner.targets == [102] and service.lab_scanner.within == [lease]
    assert service._scan_in_ci_lease(lease) is None                   # once per turn: the next CI run scans nothing
    assert service._scan_in_ci_lease({"id": "other", "vmid": 101}) is None
    assert service.lab_scanner.targets == [102]


def test_a_turn_no_ci_lease_picked_up_is_scanned_on_its_own_one_rotation_later(tmp_path, monkeypatch):
    """A quiet repository may not run CI for a while: a hand-over nobody picked up by the CI VM's next turn is
    scanned on its own, as before, so the CI VM is never left unscanned."""
    import asyncio

    service, service_module, _clock = _ci_scan_service(tmp_path, monkeypatch)
    service.ledger.record("lab_scan_deferred", subject="102 10.250.0.101", reason="its next CI lease scans it")
    _one_interval_later(monkeypatch, service_module)
    service._scan_turn = 1
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == [102] and service.lab_scanner.within == [None]


def test_a_turn_the_ci_lease_could_not_scan_is_scanned_on_its_own_one_rotation_later(tmp_path, monkeypatch):
    """Live 8-20 Dec 2026: VM 102 went 12 days unscanned. Its turn went to the CI lease, whose scan beside the VM the
    suite had just loaded never found room for Kali (lab_full), and each rotation handed the turn to CI again. A
    hand-over that ended without a scan is now scanned on its own at the next rotation, as an unused one was."""
    import asyncio

    service, service_module, _clock = _ci_scan_service(tmp_path, monkeypatch)
    service.ledger.record("lab_scan_deferred", subject="102 10.250.0.101", reason="its next CI lease scans it")
    service.ledger.record("lab_scan_waiting", subject="102 10.250.0.101", reason="lab VMs not leased: lab_full")
    _one_interval_later(monkeypatch, service_module)
    service._scan_turn = 1
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == [102] and service.lab_scanner.within == [None]
    assert service._scan_in_ci_lease({"id": "ci-lease", "vmid": 102}) is None   # the CI lease does not try again


@pytest.mark.parametrize("history", [
    [("lab_scan_deferred", "its next CI lease scans it"), ("lab_scan_done", "scanned in the CI lease")],
    [("lab_scan_done", "1 open services"), ("lab_scan_waiting", "lab VMs not leased: lab_full")],
])
def test_a_scanned_hand_over_or_a_failed_own_scan_hands_the_next_turn_to_ci(tmp_path, monkeypatch, history):
    import asyncio

    service, service_module, _clock = _ci_scan_service(tmp_path, monkeypatch)
    for action, reason in history:
        service.ledger.record(action, subject="102 10.250.0.101", reason=reason)
    _one_interval_later(monkeypatch, service_module)
    service._scan_turn = 1
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == []
    scans = [row["action"] for row in service.ledger.recent() if row["action"].startswith("lab_scan")]
    assert scans[0] == "lab_scan_deferred"


def test_without_a_ci_runner_the_ci_vm_is_scanned_in_turn_as_before(tmp_path, monkeypatch):
    import asyncio

    service, _module, _clock = _ci_scan_service(tmp_path, monkeypatch)
    service.ci_runner = None
    service._scan_turn = 1
    asyncio.run(service.run_cycle())
    assert service.lab_scanner.targets == [102] and service.lab_scanner.within == [None]
    assert service._scan_in_ci_lease({"id": "ci-lease", "vmid": 102}) is None


def test_the_ci_runner_is_built_with_the_scan_in_its_lease(tmp_path, monkeypatch):
    from learning.continual.automation import service as service_module
    from tests.unit.learning.continual.automation.test_service_specialists import build

    monkeypatch.setattr(service_module, "automation_policy", lambda: LAB)
    key, pinned = tmp_path / "janus-vm_ed25519", tmp_path / "janus-ci-build_known_hosts"
    key.write_text("test key", encoding="utf-8")
    pinned.write_text("ci-build host key", encoding="utf-8")
    monkeypatch.setattr(service_module, "CI_KEY", key)
    monkeypatch.setattr(service_module, "CI_KNOWN_HOSTS", pinned)
    service, _runtime, _specialists = build(tmp_path, monkeypatch)
    assert service.ci_runner.lab_scan == service._scan_in_ci_lease
