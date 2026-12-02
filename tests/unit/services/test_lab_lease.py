"""Lab leases: Janus starts its own lab VMs on its own for a task and stops them after (owner, 2 Dec 2026: "On
demand: the hub starts a VM for a delegated task and stops it after"; "lab VM start/stop may be automatic: lab
VMs only, at most 2 running, stopped afterwards"; 3 Dec: "fully autonomous but knew boundaries")."""
import pytest

from learning.continual.automation.ledger import AutomationLedger
from services.lab_lease import LabLeases, LeaseRefused

NODE = "hummingbird"
GIB = 2**30


class Proxmox:
    """A fake Proxmox: lab VMs 101-104 tagged janus-vm, the trainer 991 tagged janus-trainer."""

    def __init__(self, *, free_gib=4.0, running=(), fail=None):
        self.guests = {vmid: {"vmid": vmid, "node": NODE, "type": "qemu", "name": name, "tags": tags,
                              "status": "running" if vmid in running else "stopped", "memory_mib": memory}
                       for vmid, name, tags, memory in (
                           (101, "janus-ai-server", ["janus-ai-server", "janus-vm"], 4096),
                           (102, "janus-ci-build", ["janus-ci-build", "janus-vm"], 2048),
                           (103, "janus-network-dash", ["janus-network-dash", "janus-vm"], 2048),
                           (104, "janus-pentest", ["janus-pentest", "janus-vm"], 2048),
                           (991, "janus-trainer", ["janus-trainer"], 3072))}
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
        if action in self.fail:
            return {"ok": False, "status": "failed", "error": "refused", "vmid": vmid, "action": action}
        guest = self.guests[vmid]
        if (expected_type, expected_name) != (guest["type"], guest["name"]):
            return {"ok": False, "status": "conflict", "error": "moved", "vmid": vmid, "action": action}
        self.inventory_lag[vmid] = guest["status"]          # the inventory still shows the old state
        guest["status"] = "running" if action == "start" else "stopped"
        return {"ok": True, "status": "success", "vmid": vmid, "action": action, "upid": "UPID:x"}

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
    """VM 101 (4 GiB) on a node with 4 GiB free: refused, as live on hummingbird (4.1 GiB free, 3 Dec 2026)."""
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
