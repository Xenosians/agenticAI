"""Lab leases: Janus starts its own lab VMs on its own for a task and stops them after (owner, 2 Dec 2026: "On
demand: the hub starts a VM for a delegated task and stops it after"; "lab VM start/stop may be automatic: lab
VMs only, at most 2 running, stopped afterwards"; 3 Dec: "fully autonomous but knew boundaries")."""
import pytest

from learning.continual.automation.ledger import AutomationLedger
from services.lab_lease import LabLeases, LeaseRefused

NODE = "fixture-node"
GIB = 2**30


class Proxmox:
    """A fake Proxmox: lab VMs 101-104 tagged janus-vm, the trainer 991 tagged fixture-training-guest."""

    def __init__(self, *, free_gib=4.0, running=(), fail=None):
        self.guests = {vmid: {"vmid": vmid, "node": NODE, "type": "qemu", "name": name, "tags": tags,
                              "status": "running" if vmid in running else "stopped", "memory_mib": memory}
                       for vmid, name, tags, memory in (
                           (101, "janus-ai-server", ["janus-ai-server", "janus-vm"], 4096),
                           (102, "janus-ci-build", ["janus-ci-build", "janus-vm"], 2048),
                           (103, "janus-network-dash", ["janus-network-dash", "janus-vm"], 2048),
                           (104, "janus-pentest", ["janus-pentest", "janus-vm"], 2048),
                           (991, "fixture-training-guest", ["fixture-training-guest"], 3072))}
        self.free_gib = free_gib
        self.fail = set(fail or ())
        # /cluster/resources lags a just-finished action by a few seconds (seen live, 3 Dec 2026).
        self.inventory_lag: dict[int, str] = {}
        self.calls = []
        self.closed = 0

    def guest_inventory(self):
        return {"ok": True, "data": {"nodes": [NODE], "guests": [
            {**{key: guest[key] for key in ("vmid", "node", "type", "name", "status", "tags")},
             "status": self.inventory_lag.get(guest["vmid"], guest["status"])}
            for guest in self.guests.values()]}}

    def guest_status(self, node, vmid):
        return {"ok": True, "data": {"vmid": vmid, "status": self.guests[vmid]["status"]}}

    def guest_placement(self, node, vmid):
        return {"pool": None, "tags": list(self.guests[vmid]["tags"])}

    def nodes(self):
        return {"ok": True, "data": {"nodes": [{"node": NODE, "status": "online",
                                                "memory_total_bytes": 6 * GIB,
                                                "memory_bytes": int((6 - self.free_gib) * GIB)}]}}

    def guest_config(self, node, vmid):
        return {"ok": True, "data": {"memory_mib": self.guests[vmid]["memory_mib"]}}

    def guest_power(self, node, vmid, action, *, expected_type, expected_name):
        self.calls.append((action, vmid))
        guest = self.guests[vmid]
        if action in self.fail:
            return {"ok": False, "status": "failed", "error": "refused", "vmid": vmid, "action": action,
                    "type": guest["type"], "name": guest["name"], "observed_status": guest["status"],
                    "task_exit_status": "ERROR", "retry_safe": False}
        if (expected_type, expected_name) != (guest["type"], guest["name"]):
            return {"ok": False, "status": "conflict", "error": "moved", "vmid": vmid, "action": action,
                    "type": guest["type"], "name": guest["name"], "observed_status": guest["status"]}
        if action == "shutdown" and guest["status"] == "stopped":
            return {"ok": False, "status": "conflict", "error": "already stopped", "vmid": vmid,
                    "action": action, "type": guest["type"], "name": guest["name"],
                    "observed_status": "stopped", "retry_safe": True}
        self.inventory_lag[vmid] = guest["status"]          # the inventory still shows the old state
        guest["status"] = "running" if action == "start" else "stopped"
        return {"ok": True, "status": "success", "vmid": vmid, "action": action, "upid": "UPID:x",
                "type": guest["type"], "name": guest["name"], "observed_status": guest["status"]}

    def close(self):
        self.closed += 1


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def lab(tmp_path):
    proxmox, clock = Proxmox(), Clock()
    ledger = AutomationLedger(tmp_path / "automation")
    leases = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock)
    return leases, proxmox, ledger, clock


def test_janus_starts_a_lab_vm_for_a_task_records_the_lease_and_stops_it_after(lab):
    leases, proxmox, ledger, _clock = lab
    lease = leases.acquire(102, purpose="CI run for itsm-agent abc123", minutes=30)
    assert proxmox.guests[102]["status"] == "running"
    assert (lease["vmid"], lease["name"], lease["purpose"]) == (102, "janus-ci-build", "CI run for itsm-agent abc123")
    assert [vmid for vmid in leases.active()] == [102]
    leases.release(lease["id"])
    assert proxmox.guests[102]["status"] == "stopped"
    assert proxmox.calls == [("start", 102), ("shutdown", 102)]
    assert leases.active() == {}
    assert [row["action"] for row in ledger.recent()] == ["lab_vm_stopped", "lab_vm_started"]
    assert ledger.recent()[1]["reason"] == "CI run for itsm-agent abc123"
    assert proxmox.closed >= 2


def test_a_lease_is_a_context_that_always_stops_its_vm(lab):
    leases, proxmox, _ledger, _clock = lab
    with pytest.raises(RuntimeError):
        with leases.lease(102, purpose="scan", minutes=30):
            assert proxmox.guests[102]["status"] == "running"
            raise RuntimeError("the task failed")
    assert proxmox.guests[102]["status"] == "stopped"


def test_never_a_third_lab_vm(lab):
    leases, proxmox, _ledger, _clock = lab
    proxmox.guests[101]["status"] = "running"        # started by the owner
    leases.acquire(102, purpose="a", minutes=30)
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(103, purpose="b", minutes=30)
    assert refused.value.code == "lab_full"
    assert proxmox.guests[103]["status"] == "stopped"


@pytest.mark.parametrize("vmid", [991, 100, 990])
def test_never_a_guest_that_is_not_a_lab_vm(lab, vmid):
    leases, proxmox, _ledger, _clock = lab
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(vmid, purpose="x", minutes=30)
    assert refused.value.code in {"not_a_lab_vm", "automation_outside_lab"}
    assert proxmox.calls == []


def test_only_when_the_node_has_room(lab):
    leases, proxmox, _ledger, _clock = lab
    proxmox.free_gib = 1.5                            # VM 102 needs 2 GiB plus headroom
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "node_memory_low"
    assert proxmox.calls == []


def test_paused_automation_starts_nothing_but_still_stops(lab):
    leases, proxmox, ledger, _clock = lab
    lease = leases.acquire(102, purpose="x", minutes=30)
    ledger.pause(by="alice", reason="test")
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(103, purpose="y", minutes=30)
    assert refused.value.code == "automation_paused"
    leases.release(lease["id"])
    assert proxmox.guests[102]["status"] == "stopped"


def test_a_lease_longer_than_the_limit_is_refused(lab):
    leases, _proxmox, _ledger, _clock = lab
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=24 * 60)
    assert refused.value.code == "lease_too_long"


def test_the_watchdog_stops_an_expired_lease(lab):
    leases, proxmox, ledger, clock = lab
    leases.acquire(102, purpose="x", minutes=30)
    assert leases.enforce() == []
    clock.now += 31 * 60
    assert leases.enforce() == [102]
    assert proxmox.guests[102]["status"] == "stopped"
    assert leases.active() == {}
    assert ledger.recent()[0]["action"] == "lab_vm_stopped" and "expired" in ledger.recent()[0]["reason"]


def test_after_a_crash_the_lease_file_still_stops_the_vm(lab, tmp_path):
    leases, proxmox, ledger, clock = lab
    leases.acquire(102, purpose="x", minutes=30)
    # A new process (the AI restarted): the lease is read back from disk and its VM stopped when it expires.
    again = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock)
    assert list(again.active()) == [102]
    assert again.stop_left_running() == [102]
    assert proxmox.guests[102]["status"] == "stopped"


def test_a_vm_the_owner_started_is_never_stopped_by_the_watchdog(lab):
    leases, proxmox, _ledger, clock = lab
    proxmox.guests[101]["status"] = "running"
    clock.now += 10 * 3600
    assert leases.enforce() == [] and leases.stop_left_running() == []
    assert proxmox.guests[101]["status"] == "running"


def test_a_vm_already_running_is_not_leased(lab):
    """It belongs to whoever started it; Janus neither takes it over nor stops it later."""
    leases, proxmox, _ledger, _clock = lab
    proxmox.guests[102]["status"] = "running"
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "already_running"
    assert proxmox.calls == []


def test_a_failed_start_leaves_no_lease_and_is_recorded(lab):
    leases, proxmox, ledger, _clock = lab
    proxmox.fail = {"start"}
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "start_failed"
    assert leases.active() == {}
    assert ledger.recent()[0]["action"] == "lab_vm_start_failed"


def test_a_failed_stop_keeps_the_lease_so_the_watchdog_tries_again(lab):
    leases, proxmox, ledger, clock = lab
    lease = leases.acquire(102, purpose="x", minutes=30)
    proxmox.fail = {"shutdown", "force_stop"}
    leases.release(lease["id"])
    assert list(leases.active()) == [102]
    assert ledger.recent()[0]["action"] == "lab_vm_stop_failed"
    proxmox.fail = set()
    clock.now += 31 * 60
    assert leases.enforce() == [102]
    assert leases.active() == {}


def test_a_failing_stop_waits_longer_after_each_failure_instead_of_retrying_every_tick(lab):
    """Live 10-11 Dec 2026: Proxmox could not be read, and the watchdog retried two expired leases on every
    controller tick: 965 failed stops in about ten hours buried the owner's ledger. A failed stop now waits
    before the next try (1, 2, 4, 8 minutes, at most 15), and the lease is still stopped once Proxmox answers."""
    leases, proxmox, ledger, clock = lab
    leases.acquire(102, purpose="x", minutes=30)
    proxmox.fail = {"shutdown", "force_stop"}
    clock.now += 31 * 60
    for _ in range(120):                                  # ten minutes of five-second controller ticks
        assert leases.enforce() == []
        clock.now += 5
    failed = [row for row in reversed(ledger.recent(500)) if row["action"] == "lab_vm_stop_failed"]
    assert [row["details"]["retry_in_seconds"] for row in failed] == [60, 120, 240, 480]
    assert [row["details"]["failures"] for row in failed] == [1, 2, 3, 4]
    assert list(leases.active()) == [102]
    proxmox.fail = set()
    clock.now += 15 * 60
    assert leases.enforce() == [102]
    assert leases.active() == {}


def test_the_wait_after_a_failed_stop_is_capped_and_survives_a_restart(lab, tmp_path):
    leases, proxmox, ledger, clock = lab
    leases.acquire(102, purpose="x", minutes=30)
    proxmox.fail = {"shutdown", "force_stop"}
    clock.now += 31 * 60
    for _ in range(8):
        leases.enforce()
        clock.now += 15 * 60
    waits = [row["details"]["retry_in_seconds"] for row in ledger.recent(500)
             if row["action"] == "lab_vm_stop_failed"]
    assert len(waits) == 8 and max(waits) == 15 * 60
    leases.enforce()                                      # tries now; the next try waits fifteen minutes
    calls = len(proxmox.calls)
    clock.now += 60
    LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock).enforce()
    assert len(proxmox.calls) == calls                    # a restarted process keeps the wait


def test_a_failed_state_read_does_not_escalate_to_force_stop(lab):
    leases, proxmox, ledger, _clock = lab
    lease = leases.acquire(102, purpose="x", minutes=30)
    original = proxmox.guest_power

    def unreadable_state(node, vmid, action, *, expected_type, expected_name):
        proxmox.calls.append((action, vmid))
        if action == "shutdown":
            return {"ok": False, "status": "denied", "retry_safe": True, "type": None, "name": None,
                    "observed_status": None}
        return original(node, vmid, action, expected_type=expected_type, expected_name=expected_name)

    proxmox.guest_power = unreadable_state
    assert leases.release(lease["id"]) is False
    assert proxmox.calls == [("start", 102), ("shutdown", 102)]
    assert list(leases.active()) == [102]
    assert ledger.recent()[0]["details"]["status"] == "denied"


def test_a_verified_stopped_guest_resolves_its_lease_without_force_stop(lab):
    leases, proxmox, _ledger, _clock = lab
    lease = leases.acquire(102, purpose="x", minutes=30)
    proxmox.guests[102]["status"] = "stopped"
    assert leases.release(lease["id"]) is True
    assert proxmox.calls == [("start", 102), ("shutdown", 102)]
    assert leases.active() == {}


def test_a_replaced_guest_is_never_force_stopped_by_a_stale_lease(lab):
    leases, proxmox, ledger, _clock = lab
    lease = leases.acquire(102, purpose="x", minutes=30)
    proxmox.guests[102]["name"] = "different-guest"
    assert leases.release(lease["id"]) is False
    assert proxmox.calls == [("start", 102), ("shutdown", 102)]
    assert list(leases.active()) == [102]
    assert ledger.recent()[0]["details"]["status"] == "conflict"


def test_every_start_is_judged_by_the_change_guard_as_janus_acting_on_its_own(lab, monkeypatch):
    leases, proxmox, _ledger, _clock = lab
    seen = []

    def guard(name, arguments, **facts):
        seen.append((name, facts["principal"], facts["lab_running"], facts["phase"]))
        return {"allowed": False, "code": "lab_full", "message": "no", "policy_sha256": "x"}

    monkeypatch.setattr("services.lab_lease.admit_change", guard)
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "lab_full"
    assert seen == [("proxmox_guest_start", "automation", 0, "propose")]
    assert proxmox.calls == []


def test_a_shutdown_that_fails_falls_back_to_a_forced_stop(lab):
    leases, proxmox, _ledger, _clock = lab
    lease = leases.acquire(102, purpose="x", minutes=30)
    proxmox.fail = {"shutdown"}
    assert leases.release(lease["id"]) is True
    assert proxmox.calls[-2:] == [("shutdown", 102), ("force_stop", 102)]
    assert proxmox.guests[102]["status"] == "stopped" and leases.active() == {}


def test_a_lagging_inventory_never_lets_a_vm_be_leased_twice_or_a_third_one_start(lab):
    """Live, 3 Dec 2026: right after a start, Proxmox's inventory still showed the VM stopped; Janus's checks
    passed and only Proxmox's own pre-check refused the second start. The count of running lab VMs must come
    from each VM's live status and Janus's own held leases, never from the lagging inventory alone."""
    leases, proxmox, ledger, _clock = lab
    leases.acquire(102, purpose="a", minutes=30)
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="again", minutes=30)
    assert refused.value.code == "already_running"
    leases.acquire(103, purpose="b", minutes=30)
    assert proxmox.inventory_lag == {102: "stopped", 103: "stopped"}
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(104, purpose="c", minutes=30)
    assert refused.value.code == "lab_full"
    assert proxmox.calls == [("start", 102), ("start", 103)]
    assert "lab_vm_start_failed" not in [row["action"] for row in ledger.recent()]


def test_the_ledger_says_how_each_vm_was_stopped(lab):
    leases, proxmox, ledger, _clock = lab
    first = leases.acquire(102, purpose="x", minutes=30)
    leases.release(first["id"])
    assert ledger.recent()[0]["details"]["how"] == "shutdown"
    second = leases.acquire(102, purpose="y", minutes=30)
    proxmox.fail = {"shutdown"}
    leases.release(second["id"])
    assert ledger.recent()[0]["details"]["how"] == "force_stop"


def test_the_big_lab_vm_waits_until_the_node_has_its_memory(lab):
    """VM 101 (4 GiB) on a node with 4 GiB free: refused, as live on fixture-node (4.1 GiB free, 3 Dec 2026)."""
    leases, proxmox, _ledger, _clock = lab
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(101, purpose="x", minutes=30)
    assert refused.value.code == "node_memory_low" and proxmox.calls == []


def test_an_unreadable_lab_vm_state_counts_as_running(lab, monkeypatch):
    leases, proxmox, _ledger, _clock = lab

    def broken(node, vmid):
        if vmid == 103:
            raise RuntimeError("status unreadable")
        return {"ok": True, "data": {"vmid": vmid, "status": proxmox.guests[vmid]["status"]}}

    monkeypatch.setattr(proxmox, "guest_status", broken)
    leases.acquire(102, purpose="a", minutes=30)
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(104, purpose="b", minutes=30)
    assert refused.value.code == "lab_full"


# ---- making room (owner answer 5, 3 Dec 2026: "VM 101 starts at boot and stays a lab VM. When CI or a scan needs
# room, Janus stops it and serves models from Blackhawk's verified cache meanwhile, then restarts it after") -------

def room_lab(tmp_path, *, free_gib, running=(101,)):
    proxmox, clock = Proxmox(free_gib=free_gib, running=running), Clock()
    proxmox.guests[101]["memory_mib"] = 1024              # live: VM 101 runs with 1 GiB
    # Live fixture-node: stopping VM 101 frees its memory; the fake models that.
    real_power = proxmox.guest_power

    def power(node, vmid, action, *, expected_type, expected_name):
        before = proxmox.guests[vmid]["status"]
        receipt = real_power(node, vmid, action, expected_type=expected_type, expected_name=expected_name)
        after = proxmox.guests[vmid]["status"]
        if receipt.get("ok") and before != after:
            proxmox.free_gib += (1 if after == "stopped" else -1) * proxmox.guests[vmid]["memory_mib"] / 1024
        return receipt

    proxmox.guest_power = power
    ledger = AutomationLedger(tmp_path / "automation")
    leases = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock,
                       yields=(101,))
    return leases, proxmox, ledger, clock


def test_a_lease_that_does_not_fit_stops_the_yielding_vm_and_restarts_it_after(tmp_path):
    leases, proxmox, ledger, _clock = room_lab(tmp_path, free_gib=2.45)     # live: 2,510 MiB free
    lease = leases.acquire(102, purpose="CI: ai abc", minutes=30)
    assert proxmox.guests[101]["status"] == "stopped" and proxmox.guests[102]["status"] == "running"
    assert proxmox.calls == [("shutdown", 101), ("start", 102)]
    actions = [row["action"] for row in reversed(ledger.recent())]
    assert actions == ["lab_vm_yielded", "lab_vm_started"]
    assert "CI: ai abc" in ledger.recent()[1]["reason"]
    leases.release(lease["id"])
    assert proxmox.guests[102]["status"] == "stopped" and proxmox.guests[101]["status"] == "running"
    assert proxmox.calls[-2:] == [("shutdown", 102), ("start", 101)]
    assert [row["action"] for row in ledger.recent()[:2]] == ["lab_vm_restored", "lab_vm_stopped"]
    assert leases.active() == {} and leases.yielded() == {}


def test_a_lease_that_fits_leaves_the_yielding_vm_running(tmp_path):
    leases, proxmox, _ledger, _clock = room_lab(tmp_path, free_gib=4.0)
    lease = leases.acquire(102, purpose="x", minutes=30)
    assert proxmox.guests[101]["status"] == "running" and proxmox.calls == [("start", 102)]
    leases.release(lease["id"])
    assert proxmox.calls == [("start", 102), ("shutdown", 102)]


def test_the_yielding_vm_comes_back_only_when_the_last_lease_that_needed_room_ends(tmp_path):
    leases, proxmox, _ledger, _clock = room_lab(tmp_path, free_gib=2.45)
    first = leases.acquire(102, purpose="scan target", minutes=30)
    # A running VM costs the real node far less than its maximum (ballooning: VM 102 measured 780 MiB of 2 GiB),
    # so Kali fits beside it once VM 101 is stopped; the fake charges the maximum, so it is given that memory back.
    proxmox.free_gib += 1.3
    second = leases.acquire(104, purpose="scan from Kali", minutes=30)
    leases.release(first["id"])
    assert proxmox.guests[101]["status"] == "stopped"                         # Kali was admitted on that room
    leases.release(second["id"])
    assert proxmox.guests[101]["status"] == "running"


def test_a_full_lab_gives_its_slot_too(tmp_path):
    """Two lab VMs run (VM 101 and one the owner started): the third slot comes from the yielding VM."""
    leases, proxmox, ledger, _clock = room_lab(tmp_path, free_gib=8.0, running=(101, 103))
    lease = leases.acquire(102, purpose="CI", minutes=30)
    assert [proxmox.guests[vmid]["status"] for vmid in (101, 102, 103)] == ["stopped", "running", "running"]
    leases.release(lease["id"])
    assert [proxmox.guests[vmid]["status"] for vmid in (101, 102, 103)] == ["running", "stopped", "running"]
    assert ledger.recent()[0]["action"] == "lab_vm_restored"


def test_a_room_another_process_is_still_using_is_not_restored_early(tmp_path):
    """A yield whose lease is not saved yet (another process is mid-acquire) waits for that lease."""
    leases, proxmox, ledger, clock = room_lab(tmp_path, free_gib=2.45)
    leases._save_yielded({"101": {"vmid": 101, "node": NODE, "type": "qemu", "name": "janus-ai-server",
                                  "needed_by": [], "pending_until": clock.now + 900}})
    proxmox.guests[101]["status"] = "stopped"
    assert leases.restore_yielded() == [] and proxmox.guests[101]["status"] == "stopped"
    clock.now += 901                                                          # that acquire never finished
    assert leases.restore_yielded() == [101] and proxmox.guests[101]["status"] == "running"


def test_room_is_made_only_from_the_owner_named_vm_and_never_when_it_would_not_be_enough(tmp_path):
    leases, proxmox, _ledger, _clock = room_lab(tmp_path, free_gib=0.9)     # 0.9 + 1 GiB < 2 GiB + headroom
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "node_memory_low"
    assert proxmox.calls == [] and proxmox.guests[101]["status"] == "running"


def test_a_vm_janus_holds_a_lease_on_is_never_stopped_to_make_room(tmp_path):
    leases, proxmox, _ledger, _clock = room_lab(tmp_path, free_gib=4.0, running=())
    leases.acquire(101, purpose="owner-queued work on the ai-server", minutes=30)
    proxmox.free_gib = 1.0
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "node_memory_low"
    assert proxmox.guests[101]["status"] == "running"


def test_paused_automation_neither_yields_nor_starts_but_still_restores(tmp_path):
    leases, proxmox, ledger, _clock = room_lab(tmp_path, free_gib=2.45)
    lease = leases.acquire(102, purpose="x", minutes=30)
    ledger.pause(by="owner", reason="test")
    leases.release(lease["id"])
    assert proxmox.guests[101]["status"] == "running"                         # restoring is never blocked


def test_a_failing_restore_waits_longer_after_each_failure_instead_of_retrying_every_tick(tmp_path):
    """The watchdog restores yielded VMs on every tick: a restore that keeps failing (Proxmox unreachable) waits
    before the next try, exactly as a failed stop does, and the VM is still started once Proxmox answers."""
    leases, proxmox, ledger, clock = room_lab(tmp_path, free_gib=2.45)
    lease = leases.acquire(102, purpose="CI: ai abc", minutes=30)
    proxmox.fail = {"start"}
    leases.release(lease["id"])
    for _ in range(120):                                  # ten minutes of five-second controller ticks
        leases.enforce()
        clock.now += 5
    failed = [row for row in reversed(ledger.recent(500)) if row["action"] == "lab_vm_restore_failed"]
    assert [row["details"]["retry_in_seconds"] for row in failed] == [60, 120, 240, 480]
    assert list(leases.yielded()) == ["101"]
    proxmox.fail = set()
    clock.now += 15 * 60
    assert leases.restore_yielded() == [101]
    assert proxmox.guests[101]["status"] == "running" and leases.yielded() == {}


def test_a_failed_yield_starts_nothing(tmp_path):
    leases, proxmox, ledger, _clock = room_lab(tmp_path, free_gib=2.45)
    proxmox.fail = {"shutdown", "force_stop"}
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "yield_failed"
    assert proxmox.guests[102]["status"] == "stopped" and leases.yielded() == {}
    assert ledger.recent()[0]["action"] == "lab_vm_yield_failed"


def test_a_start_that_fails_after_a_yield_restores_the_yielding_vm(tmp_path):
    leases, proxmox, _ledger, _clock = room_lab(tmp_path, free_gib=2.45)
    real_power = proxmox.guest_power

    def power(node, vmid, action, *, expected_type, expected_name):
        if (vmid, action) == (102, "start"):
            return {"ok": False, "status": "failed", "error": "refused", "vmid": vmid, "action": action}
        return real_power(node, vmid, action, expected_type=expected_type, expected_name=expected_name)

    proxmox.guest_power = power
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(102, purpose="x", minutes=30)
    assert refused.value.code == "start_failed"
    assert proxmox.guests[101]["status"] == "running" and leases.yielded() == {}


def test_after_a_crash_the_yielded_vm_is_restored_at_startup(tmp_path):
    leases, proxmox, ledger, clock = room_lab(tmp_path, free_gib=2.45)
    leases.acquire(102, purpose="x", minutes=30)
    again = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock, yields=(101,))
    assert again.stop_left_running() == [102]
    assert proxmox.guests[101]["status"] == "running" and again.yielded() == {}


def test_a_yielding_vm_the_owner_stopped_is_not_started_by_janus(tmp_path):
    leases, proxmox, _ledger, _clock = room_lab(tmp_path, free_gib=4.0, running=())
    lease = leases.acquire(102, purpose="x", minutes=30)
    leases.release(lease["id"])
    assert proxmox.guests[101]["status"] == "stopped"
    assert ("start", 101) not in proxmox.calls


def test_a_vm_named_in_keep_is_never_stopped_to_make_room(tmp_path):
    """A scan of the running model store (101) starts Kali beside it: making room for Kali must not stop the
    target it is about to scan. Without keep the same lease would yield 101."""
    proxmox, clock = Proxmox(free_gib=2.0, running=(101,)), Clock()
    ledger = AutomationLedger(tmp_path / "automation")
    leases = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock, yields=(101,))
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(104, purpose="lab scan of VM 101", minutes=60, keep=(101,))
    assert refused.value.code == "node_memory_low"
    assert proxmox.guests[101]["status"] == "running" and ("shutdown", 101) not in proxmox.calls


def test_a_lease_right_after_a_stop_waits_for_the_node_reading_to_settle(tmp_path):
    """Live 5 Dec 2026: the scan that follows a CI run in the same cycle was refused node_memory_low three times;
    Proxmox's node reading still counted the CI VM stopped three seconds before (settled, the node had room)."""
    proxmox, clock = Proxmox(free_gib=4.0), Clock()
    ledger = AutomationLedger(tmp_path / "automation")
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        proxmox.free_gib = 4.0                      # the reading catches up with the stop

    leases = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=ledger, clock=clock, sleep=sleep)
    lease = leases.acquire(102, purpose="CI", minutes=30)
    assert leases.release(lease["id"])
    proxmox.free_gib = 1.0                          # still counts VM 102 a few seconds after its stop
    leases.acquire(104, purpose="lab scan of VM 101", minutes=60)
    assert proxmox.guests[104]["status"] == "running" and slept == [5]


def test_without_a_recent_stop_a_full_node_is_refused_at_once(tmp_path):
    proxmox, clock = Proxmox(free_gib=1.0), Clock()
    slept = []
    leases = LabLeases(tmp_path / "leases.json", service=lambda: proxmox, ledger=AutomationLedger(tmp_path / "a"),
                       clock=clock, sleep=slept.append)
    with pytest.raises(LeaseRefused) as refused:
        leases.acquire(104, purpose="x", minutes=60)
    assert refused.value.code == "node_memory_low" and slept == []
