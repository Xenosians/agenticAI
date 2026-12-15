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

Making room (owner answer 5, 3 Dec 2026: "VM 101 starts at boot and stays a lab VM. When CI or a scan needs room,
Janus stops it and serves models from Blackhawk's verified cache meanwhile, then restarts it after"): only the VMs
named in ``yields`` may be stopped for a lease, only when the node would then have room (never a VM Janus holds a
lease on), and each is started again when the last lease that needed its room ends. Yielded VMs are saved with
the leases, so a crashed process's successor restores them; a VM the owner stopped is never started by Janus.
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
# Proxmox's node memory reading follows a stop by a few seconds; a lease within this long of one of Janus's own stops
# waits up to SETTLE_TRIES x 5 s for the reading before it decides the node is full.
SETTLE_SECONDS = 120
SETTLE_TRIES = 6
AUTOMATION_OWNER = "automation:lab"
# A failed stop waits before the watchdog tries again: 1, 2, 4, 8 minutes, at most 15 (live 10-11 Dec 2026: an
# unreachable Proxmox made the watchdog retry two expired leases on every five-second tick, 965 failed stops).
STOP_RETRY_FIRST_SECONDS = 60
STOP_RETRY_MAX_SECONDS = 15 * 60


class LeaseRefused(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LabLeases:
    def __init__(self, path: Path, *, service: Callable[[], Any], ledger, clock=time.time,
                 yields: tuple[int, ...] = (), sleep: Callable[[float], None] = time.sleep):
        self.path = Path(path)
        self.service = service
        self.ledger = ledger
        self.clock = clock
        self.sleep = sleep
        self.yields = tuple(int(vmid) for vmid in yields)
        self._lock = threading.RLock()
        self._last_stop: float | None = None

    # ---- saved leases --------------------------------------------------------------------------------------

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    def _load(self) -> dict[str, dict]:
        """The leases (one entry per lease id); the yielded VMs live under the reserved key ``_yielded``."""
        return {key: value for key, value in self._read().items() if key != "_yielded" and isinstance(value, dict)}

    def _save(self, data: dict[str, dict]) -> None:
        self._write({**data, "_yielded": self.yielded()} if self.yielded() else dict(data))

    def yielded(self) -> dict[str, dict]:
        """The VMs Janus stopped to make room, by VMID (as text), each with the leases that needed the room."""
        value = self._read().get("_yielded")
        return {key: item for key, item in value.items() if isinstance(item, dict)} if isinstance(value, dict) else {}

    def _save_yielded(self, yielded: dict[str, dict]) -> None:
        data = self._load()
        if yielded:
            data["_yielded"] = yielded
        self._write(data)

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

    def acquire(self, vmid: int, *, purpose: str, minutes: int, keep: tuple[int, ...] = ()) -> dict:
        """Start one lab VM for a task; returns the lease. Refused (LeaseRefused) outside the boundaries.

        ``keep``: VMs the task needs running as they are (a scan of the running model store), so making room
        never stops them, even when they are named in ``yields``."""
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
            memory = service.guest_config(guest["node"], vmid)["data"].get("memory_mib") or 0
            if (running < MAX_LAB_RUNNING and self._last_stop is not None
                    and self.clock() - self._last_stop < SETTLE_SECONDS):
                # Live 5 Dec 2026: every scan right after a CI run was refused node_memory_low, because the node's
                # reading still counted the CI VM stopped seconds before. Let the reading settle first.
                for _ in range(SETTLE_TRIES):
                    if self._free_mib(service, guest["node"]) >= memory + HEADROOM_MIB:
                        break
                    self.sleep(5)
            made_room: list[int] = []
            if running >= MAX_LAB_RUNNING or self._free_mib(service, guest["node"]) < memory + HEADROOM_MIB:
                made_room = self._make_room(service, guests, states, guest, memory, purpose,
                                            full=running >= MAX_LAB_RUNNING, keep=set(keep))
                running = sum(1 for key, state in self._live_lab(service, guests).items()
                              if state != "stopped" and key != vmid)
            arguments = {"node": guest["node"], "vmid": vmid, "expected_type": guest["type"],
                         "expected_name": guest["name"]}
            verdict = admit_change("proxmox_guest_start", arguments, owner=AUTOMATION_OWNER, phase="propose",
                                   changes_last_hour=0, principal="automation", lab_running=running,
                                   target=lambda: service.guest_placement(guest["node"], vmid))
            if verdict.get("allowed") is not True:
                self._restore(made_room, reason="the lease that needed the room was refused")
                raise LeaseRefused(str(verdict.get("code") or "guard_unavailable"),
                                   str(verdict.get("message") or "The change guard refused the start."))
            receipt = service.guest_power(guest["node"], vmid, "start", expected_type=guest["type"],
                                          expected_name=guest["name"])
            if not receipt.get("ok"):
                self.ledger.record("lab_vm_start_failed", subject=f"{vmid} {guest['name']}", reason=purpose,
                                   details={"status": receipt.get("status"), "vmid": vmid})
                self._restore(made_room, reason=f"{guest['name']} did not start")
                raise LeaseRefused("start_failed", f"{guest['name']} did not start: {receipt.get('error')}")
            lease = {"id": uuid.uuid4().hex[:12], "vmid": vmid, "node": guest["node"], "type": guest["type"],
                     "name": guest["name"], "purpose": str(purpose)[:200], "started_at": _now_text(),
                     "deadline": self.clock() + minutes * 60}
            data = self._load()
            data[lease["id"]] = lease
            self._save(data)
            # Every VM stopped for room (now or for an earlier lease still running) waits for this lease too.
            yielded = self.yielded()
            for entry in yielded.values():
                entry["needed_by"] = sorted(set(entry.get("needed_by") or []) | {lease["id"]})
                entry.pop("pending_until", None)
            if yielded:
                self._save_yielded(yielded)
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
                same_guest = (receipt.get("type") == lease["type"] and receipt.get("name") == lease["name"])
                if receipt.get("status") == "not_found":
                    # The leased guest is gone. Never act on a replacement guest using the same VMID.
                    receipt, how = {"ok": True}, "not_found"
                elif (not receipt.get("ok") and same_guest
                      and receipt.get("observed_status") == "stopped"):
                    # Proxmox read-back proves the exact leased guest already reached the desired state.
                    receipt, how = {"ok": True}, "already_stopped"
                elif (receipt.get("status") == "failed" and not receipt.get("retry_safe")
                      and bool(receipt.get("task_exit_status")) and receipt.get("observed_status") == "running"
                      and same_guest):
                    # Escalate only after the graceful task finished unsuccessfully and read-back still proves this
                    # exact VM is running. An unavailable read or an unknown task outcome sends no second action.
                    how = "force_stop"
                    receipt = service.guest_power(lease["node"], lease["vmid"], "force_stop",
                                                  expected_type=lease["type"], expected_name=lease["name"])
                    same_guest = receipt.get("type") == lease["type"] and receipt.get("name") == lease["name"]
                    if receipt.get("status") == "not_found":
                        receipt, how = {"ok": True}, "not_found"
                    elif (not receipt.get("ok") and same_guest
                          and receipt.get("observed_status") == "stopped"):
                        receipt, how = {"ok": True}, "already_stopped"
        except LeaseRefused:
            receipt = {"ok": False, "status": "proxmox_unavailable"}
        if not receipt.get("ok"):
            failures = int(lease.get("stop_failures") or 0) + 1
            wait = min(STOP_RETRY_MAX_SECONDS, STOP_RETRY_FIRST_SECONDS * 2 ** (failures - 1))
            data = self._load()
            if lease["id"] in data:
                data[lease["id"]] = {**data[lease["id"]], "stop_failures": failures,
                                     "stop_retry_at": self.clock() + wait}
                self._save(data)
            self.ledger.record("lab_vm_stop_failed", subject=f"{lease['vmid']} {lease['name']}", reason=reason,
                               details={"status": receipt.get("status"),
                                        "observed_status": receipt.get("observed_status"),
                                        "lease": lease["id"], "failures": failures, "retry_in_seconds": wait})
            return False
        self._last_stop = self.clock()
        data = self._load()
        data.pop(lease["id"], None)
        self._save(data)
        self.ledger.record("lab_vm_stopped", subject=f"{lease['vmid']} {lease['name']}", reason=reason,
                           details={"vmid": lease["vmid"], "lease": lease["id"], "how": how})
        self._lease_ended(lease["id"])
        return True

    # ---- making room ---------------------------------------------------------------------------------------

    def _make_room(self, service, guests: list[dict], states: dict[int, str], guest: dict, memory: int,
                   purpose: str, *, full: bool, keep: set[int] = frozenset()) -> list[int]:
        """Stop the owner-named yielding VMs (running, not leased) when that gives the lease its slot and its
        memory; otherwise refuse as before (``lab_full`` / ``node_memory_low``) and stop nothing."""
        held = set(self.active())
        candidates = [row for row in guests if row.get("vmid") in self.yields and row.get("vmid") != guest["vmid"]
                      and states.get(row.get("vmid")) == "running" and row.get("vmid") not in held
                      and row.get("vmid") not in keep]
        refusal = (LeaseRefused("lab_full", f"{MAX_LAB_RUNNING} lab VMs run already; at most {MAX_LAB_RUNNING}.")
                   if full else
                   LeaseRefused("node_memory_low", f"{guest['node']} lacks the memory for {guest['name']}."))
        # The configured maximum bounds what a VM costs the host; the real figure is checked after the stop.
        reclaim = sum(float(service.guest_config(row["node"], row["vmid"])["data"].get("memory_mib") or 0)
                      for row in candidates)
        if not candidates or self._free_mib(service, guest["node"]) + reclaim < memory + HEADROOM_MIB:
            raise refusal
        stopped = []
        for row in candidates:
            verdict = admit_change("proxmox_guest_shutdown", {"node": row["node"], "vmid": row["vmid"],
                                                              "expected_type": row["type"],
                                                              "expected_name": row["name"]},
                                   owner=AUTOMATION_OWNER, phase="propose", changes_last_hour=0,
                                   principal="automation",
                                   lab_running=sum(1 for state in states.values() if state != "stopped"),
                                   target=lambda row=row: service.guest_placement(row["node"], row["vmid"]))
            receipt = ({"ok": False, "status": str(verdict.get("code"))} if verdict.get("allowed") is not True else
                       service.guest_power(row["node"], row["vmid"], "shutdown", expected_type=row["type"],
                                           expected_name=row["name"]))
            if not receipt.get("ok"):
                self.ledger.record("lab_vm_yield_failed", subject=f"{row['vmid']} {row['name']}",
                                   reason=f"room for {guest['name']}: {purpose}"[:300],
                                   details={"status": receipt.get("status"), "vmid": row["vmid"]})
                self._restore(stopped, reason="the room could not be made")
                raise LeaseRefused("yield_failed", f"{row['name']} could not be stopped to make room.")
            stopped.append(row["vmid"])
            yielded = self.yielded()
            # "pending_until": another process's watchdog must not restart it before this lease is saved.
            yielded[str(row["vmid"])] = {"vmid": row["vmid"], "node": row["node"], "type": row["type"],
                                         "name": row["name"], "needed_by": [], "stopped_at": _now_text(),
                                         "pending_until": self.clock() + 900}
            self._save_yielded(yielded)
            self.ledger.record("lab_vm_yielded", subject=f"{row['vmid']} {row['name']}",
                               reason=f"room for {guest['name']}: {purpose}"[:300],
                               details={"vmid": row["vmid"], "for": guest["vmid"]})
        # Proxmox's node reading follows a stop by a few seconds (its status daemon); wait up to 30 s for it.
        for attempt in range(7):
            if self._free_mib(service, guest["node"]) >= memory + HEADROOM_MIB:
                return stopped
            if attempt < 6:
                self.sleep(5)
        self._restore(stopped, reason="stopping it did not free enough memory")
        raise LeaseRefused("node_memory_low", f"{guest['node']} lacks the memory for {guest['name']}.")

    def _lease_ended(self, lease_id: str) -> None:
        yielded = self.yielded()
        done = []
        for key, entry in yielded.items():
            entry["needed_by"] = [item for item in entry.get("needed_by") or [] if item != lease_id]
            if not entry["needed_by"] and float(entry.get("pending_until") or 0) <= self.clock():
                done.append(int(entry["vmid"]))
        self._save_yielded(yielded)
        self._restore(done, reason="the lab work that needed its room finished")

    def _restore(self, vmids: list[int], *, reason: str) -> None:
        """Start again the yielded VMs named; never blocked by the owner's pause (it undoes Janus's own stop)."""
        if not vmids:
            return
        yielded = self.yielded()
        for vmid in vmids:
            entry = yielded.get(str(vmid))
            if entry is None:
                continue
            try:
                with self._proxmox() as service:
                    running = sum(1 for state in self._live_lab(service, self._guests(service)).values()
                                  if state != "stopped")
                    verdict = admit_change("proxmox_guest_start", {"node": entry["node"], "vmid": vmid,
                                                                   "expected_type": entry["type"],
                                                                   "expected_name": entry["name"]},
                                           owner=AUTOMATION_OWNER, phase="propose", changes_last_hour=0,
                                           principal="automation", lab_running=running,
                                           target=lambda: service.guest_placement(entry["node"], vmid))
                    receipt = ({"ok": False, "status": str(verdict.get("code"))}
                               if verdict.get("allowed") is not True else
                               service.guest_power(entry["node"], vmid, "start", expected_type=entry["type"],
                                                   expected_name=entry["name"]))
            except LeaseRefused:
                receipt = {"ok": False, "status": "proxmox_unavailable"}
            if receipt.get("ok") or receipt.get("status") == "conflict":
                yielded.pop(str(vmid), None)
                self._save_yielded(yielded)
                self.ledger.record("lab_vm_restored", subject=f"{vmid} {entry['name']}", reason=reason,
                                   details={"vmid": vmid, "how": "started" if receipt.get("ok") else "already_running"})
            else:
                failures = int(entry.get("restore_failures") or 0) + 1
                wait = min(STOP_RETRY_MAX_SECONDS, STOP_RETRY_FIRST_SECONDS * 2 ** (failures - 1))
                entry.update(restore_failures=failures, restore_retry_at=self.clock() + wait)
                self._save_yielded(yielded)
                self.ledger.record("lab_vm_restore_failed", subject=f"{vmid} {entry['name']}", reason=reason,
                                   details={"vmid": vmid, "status": receipt.get("status"), "failures": failures,
                                            "retry_in_seconds": wait})

    def restore_yielded(self) -> list[int]:
        """Start every yielded VM no held lease still needs (the watchdog and a restarted process call this); a VM
        whose last restore failed waits until its retry time."""
        with self._lock:
            held = {lease["id"] for lease in self._load().values()}
            yielded = self.yielded()
            for entry in yielded.values():
                entry["needed_by"] = [item for item in entry.get("needed_by") or [] if item in held]
            self._save_yielded(yielded)
            now = self.clock()
            free = [int(entry["vmid"]) for entry in yielded.values()
                    if not entry["needed_by"] and float(entry.get("pending_until") or 0) <= now
                    and float(entry.get("restore_retry_at") or 0) <= now]
            self._restore(free, reason="no lab work needs its room any more")
            return [vmid for vmid in free if str(vmid) not in self.yielded()]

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
        """Stop every lease past its deadline (the controller calls this on each tick); a lease whose last stop
        failed waits until its retry time."""
        stopped = []
        with self._lock:
            for lease in list(self._load().values()):
                now = self.clock()
                if now >= float(lease.get("deadline") or 0) and now >= float(lease.get("stop_retry_at") or 0) and \
                        self._stop(lease, f"lease expired ({lease.get('purpose')})"):
                    stopped.append(int(lease["vmid"]))
            self.restore_yielded()
        return stopped

    def stop_left_running(self) -> list[int]:
        """At startup: stop every VM a lease from before the restart left running (no task holds it now)."""
        stopped = []
        with self._lock:
            for lease in list(self._load().values()):
                if self._stop(lease, "left running by a previous run of Janus"):
                    stopped.append(int(lease["vmid"]))
            self.restore_yielded()
        return stopped
