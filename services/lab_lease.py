"""Lab leases: Janus starts one of its own lab VMs for a task and stops it after.

Owner decisions: 2 December 2026, "On demand: the hub starts a VM for a delegated task and stops it after" and
"lab VM start/stop may be automatic: lab VMs only, at most 2 running, stopped afterwards"; 3 December, "fully
autonomous but knew boundaries ... perform all of it safely".

Boundaries, each enforced here and again by the Lua change guard (``principal = "automation"``):
- only guests tagged ``janus-vm`` (the profile VMs 101-104), never Janus's own trainer, control plane or model
  store, and never a guest that is already running (it belongs to whoever started it);
- at most two lab VMs running, counted live from Proxmox, owner-started ones included;
- only when the node has the VM's memory free plus headroom;
- every lease has a deadline (at most ``MAX_LEASE_MINUTES``); the controller's watchdog stops an expired lease,
  and leases are saved to disk so a VM a crashed process left running is stopped after a restart;
- nothing but start and shutdown (graceful, then a forced stop only when the graceful one fails); never a
  config, network, snapshot or delete;
- the owner's pause (the automation ledger) stops new starts; stopping always works;
- every start, stop and failure goes into the automation ledger with its reason.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from services.change_admission import admit_change

LAB_TAG = "janus-vm"
MAX_LAB_RUNNING = 2
MAX_LEASE_MINUTES = 6 * 60
HEADROOM_MIB = 512                  # free memory the node keeps beyond the VM's own
AUTOMATION_OWNER = "automation:lab"


class LeaseRefused(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LabLeases:
    def __init__(self, path: Path, *, service: Callable[[], Any], ledger, clock=time.time):
        self.path = Path(path)
        self.service = service
        self.ledger = ledger
        self.clock = clock
        self._lock = threading.RLock()

    # ---- saved leases --------------------------------------------------------------------------------------

    def _load(self) -> dict[str, dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {key: value for key, value in data.items() if isinstance(value, dict)} if isinstance(data, dict) \
            else {}

    def _save(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    def active(self) -> dict[int, dict]:
        """The leases Janus holds now, by VMID."""
        return {int(lease["vmid"]): lease for lease in self._load().values()}

    # ---- Proxmox -------------------------------------------------------------------------------------------

    @contextmanager
    def _proxmox(self) -> Iterator[Any]:
        service = self.service()
        if service is None:
            raise LeaseRefused("proxmox_unavailable", "Janus has no Proxmox connection for its lab.")
        try:
            yield service
        finally:
            service.close()

    @staticmethod
    def _guests(service) -> list[dict]:
        return list(service.guest_inventory()["data"]["guests"])

    def _live_lab(self, service, guests: list[dict]) -> dict[int, str]:
        """Each lab VM's state from its own status/current: the inventory lags a just-finished start or stop
        by several seconds (live, 3 Dec 2026). A VM Janus holds a lease on counts as running whatever it says.
        A state Proxmox cannot give is "unknown" and counts as running (refuse, never guess)."""
        held = set(self.active())
        states = {}
        for guest in guests:
            if LAB_TAG not in (guest.get("tags") or []):
                continue
            try:
                state = service.guest_status(guest["node"], guest["vmid"])["data"]["status"]
            except Exception:  # noqa: BLE001 - an unreadable state counts as running
                state = "unknown"
            states[guest["vmid"]] = "running" if guest["vmid"] in held else str(state)
        return states

    @staticmethod
    def _free_mib(service, node: str) -> float:
        for row in service.nodes()["data"]["nodes"]:
            if row.get("node") == node:
                return ((row.get("memory_total_bytes") or 0) - (row.get("memory_bytes") or 0)) / 2**20
        return 0.0

    # ---- acquire and release -------------------------------------------------------------------------------

    def acquire(self, vmid: int, *, purpose: str, minutes: int) -> dict:
        """Start one lab VM for a task; returns the lease. Refused (LeaseRefused) outside the boundaries."""
        if type(minutes) is not int or not (1 <= minutes <= MAX_LEASE_MINUTES):
            raise LeaseRefused("lease_too_long", f"A lab lease lasts at most {MAX_LEASE_MINUTES} minutes.")
        if self.ledger.paused() is not None:
            raise LeaseRefused("automation_paused", "The owner paused Janus's automatic actions.")
        with self._lock, self._proxmox() as service:
            guests = self._guests(service)
            guest = next((row for row in guests if row.get("vmid") == vmid), None)
            if guest is None or LAB_TAG not in (guest.get("tags") or []):
                raise LeaseRefused("not_a_lab_vm", f"Guest {vmid} is not one of Janus's lab VMs (tag {LAB_TAG}).")
            states = self._live_lab(service, guests)
            if states.get(vmid) != "stopped":
                raise LeaseRefused("already_running", f"{guest['name']} is {states.get(vmid)}; Janus leases "
                                   "only a stopped lab VM.")
            running = sum(1 for state in states.values() if state != "stopped")
            if running >= MAX_LAB_RUNNING:
                raise LeaseRefused("lab_full", f"{running} lab VMs run already; at most {MAX_LAB_RUNNING}.")
            memory = service.guest_config(guest["node"], vmid)["data"].get("memory_mib") or 0
            if self._free_mib(service, guest["node"]) < memory + HEADROOM_MIB:
                raise LeaseRefused("node_memory_low", f"{guest['node']} lacks the memory for {guest['name']}.")
            arguments = {"node": guest["node"], "vmid": vmid, "expected_type": guest["type"],
                         "expected_name": guest["name"]}
            verdict = admit_change("proxmox_guest_start", arguments, owner=AUTOMATION_OWNER, phase="propose",
                                   changes_last_hour=0, principal="automation", lab_running=running,
                                   target=lambda: service.guest_placement(guest["node"], vmid))
            if verdict.get("allowed") is not True:
                raise LeaseRefused(str(verdict.get("code") or "guard_unavailable"),
                                   str(verdict.get("message") or "The change guard refused the start."))
            receipt = service.guest_power(guest["node"], vmid, "start", expected_type=guest["type"],
                                          expected_name=guest["name"])
            if not receipt.get("ok"):
                self.ledger.record("lab_vm_start_failed", subject=f"{vmid} {guest['name']}", reason=purpose,
                                   details={"status": receipt.get("status"), "vmid": vmid})
                raise LeaseRefused("start_failed", f"{guest['name']} did not start: {receipt.get('error')}")
            lease = {"id": uuid.uuid4().hex[:12], "vmid": vmid, "node": guest["node"], "type": guest["type"],
                     "name": guest["name"], "purpose": str(purpose)[:200], "started_at": _now_text(),
                     "deadline": self.clock() + minutes * 60}
            data = self._load()
            data[lease["id"]] = lease
            self._save(data)
            self.ledger.record("lab_vm_started", subject=f"{vmid} {guest['name']}", reason=purpose,
                               details={"vmid": vmid, "minutes": minutes, "lease": lease["id"]})
            return lease

    def release(self, lease_id: str, *, reason: str = "task finished") -> bool:
        """Stop the lease's VM; the lease stays (and the watchdog retries) when the stop fails."""
        with self._lock:
            lease = self._load().get(lease_id)
            if lease is None:
                return False
            return self._stop(lease, reason)

    def _stop(self, lease: dict, reason: str) -> bool:
        how = "shutdown"
        try:
            with self._proxmox() as service:
                receipt = service.guest_power(lease["node"], lease["vmid"], "shutdown",
                                              expected_type=lease["type"], expected_name=lease["name"])
                if not receipt.get("ok") and receipt.get("status") == "conflict":
                    # Already stopped (or no longer the leased guest): nothing of Janus's left to stop.
                    receipt, how = {"ok": True}, "already_stopped"
                if not receipt.get("ok"):
                    how = "force_stop"
                    receipt = service.guest_power(lease["node"], lease["vmid"], "force_stop",
                                                  expected_type=lease["type"], expected_name=lease["name"])
        except LeaseRefused:
            receipt = {"ok": False, "status": "proxmox_unavailable"}
        if not receipt.get("ok"):
            self.ledger.record("lab_vm_stop_failed", subject=f"{lease['vmid']} {lease['name']}", reason=reason,
                               details={"status": receipt.get("status"), "lease": lease["id"]})
            return False
        data = self._load()
        data.pop(lease["id"], None)
        self._save(data)
        self.ledger.record("lab_vm_stopped", subject=f"{lease['vmid']} {lease['name']}", reason=reason,
                           details={"vmid": lease["vmid"], "lease": lease["id"], "how": how})
        return True

    @contextmanager
    def lease(self, vmid: int, *, purpose: str, minutes: int) -> Iterator[dict]:
        """A lab VM for the length of a block; stopped however the block ends."""
        held = self.acquire(vmid, purpose=purpose, minutes=minutes)
        try:
            yield held
        finally:
            self.release(held["id"])

    # ---- watchdog ------------------------------------------------------------------------------------------

    def enforce(self) -> list[int]:
        """Stop every lease past its deadline (the controller calls this on each tick)."""
        stopped = []
        with self._lock:
            for lease in list(self._load().values()):
                if self.clock() >= float(lease.get("deadline") or 0) and \
                        self._stop(lease, f"lease expired ({lease.get('purpose')})"):
                    stopped.append(int(lease["vmid"]))
        return stopped

    def stop_left_running(self) -> list[int]:
        """At startup: stop every VM a lease from before the restart left running (no task holds it now)."""
        stopped = []
        with self._lock:
            for lease in list(self._load().values()):
                if self._stop(lease, "left running by a previous run of Janus"):
                    stopped.append(int(lease["vmid"]))
        return stopped
