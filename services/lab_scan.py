"""Scheduled lab scans from Janus's own Kali VM, findings kept in Janus's own list.

Owner decisions: 1 Dec 2026, "Only Janus's own lab: scheduled non-destructive scans from the isolated Kali VM
against the configured lab and profile VMs; findings become tickets; any exploit step needs your approval"; answer 2,
3 Dec, "Janus's own findings list inside the app (no approval needed), with an 'Open as ticket' button for you";
3 Dec, "no fake nodes, actual automation now".

Boundaries enforced here (and by the lab leases and the Lua change guard behind them):
- targets are only the lab VMs the machine profile's automation block names, at their declared addresses inside
  the declared lab subnet (owner, 4 Dec 2026: machine values live in that block, off by default;
  services/lua_adapters/profile.py automation_policy()); never the Kali VM itself, Janus's trainer, control plane
  or model store, the host, the LAN or the tailnet (the lab network drops those anyway);
- one fixed nmap profile, connect scan with service detection and nmap's "default and safe" scripts at a capped
  rate: nothing intrusive, no brute force, no exploit, no denial of service; no argument comes from a model;
- Kali and the target are leased for the scan and stopped after, whatever happens; the owner's pause stops it;
- findings are de-duplicated by fingerprint; a service that vanished is marked resolved, never deleted.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid
import xml.etree.ElementTree as ElementTree

from services.lab_lease import LeaseRefused

LEASE_MINUTES = 60
SCAN_TIMEOUT_SECONDS = 1800
MAX_XML_BYTES = 5 * 1024 * 1024


def _lab_target(address: str, targets: dict[int, str]) -> str:
    if address not in targets.values():
        raise ValueError("Janus scans only its own lab VMs at their declared addresses")
    return address


def scan_command(address: str, targets: dict[int, str]) -> str:
    """The one scan Janus runs: non-destructive, rate-capped, against one lab address."""
    return ("nmap -n -Pn -sT -sV --version-light --script 'default and safe' -T3 --max-rate 50 "
            f"--host-timeout 20m -oX - {_lab_target(address, targets)}")


def reach_command(address: str, targets: dict[int, str]) -> str:
    """Whether the target answers yet (it boots beside Kali); one ping, nothing else."""
    return f"ping -c 1 -W 2 {_lab_target(address, targets)}"


def _nmap_root(xml_text: str) -> ElementTree.Element | None:
    """Parse a bounded nmap report while allowing only nmap's bare doctype."""
    if not isinstance(xml_text, str):
        return None
    try:
        if len(xml_text.encode("utf-8")) > MAX_XML_BYTES:
            return None
    except UnicodeEncodeError:
        return None
    # nmap emits this one empty doctype. Reject subsets, external identifiers, and all entity declarations.
    xml_text = re.sub(r"<!DOCTYPE\s+nmaprun\s*>", "", xml_text, count=1, flags=re.IGNORECASE)
    upper = xml_text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        return None
    try:
        root = ElementTree.fromstring(xml_text)
    except (ElementTree.ParseError, RecursionError):
        return None
    return root if root.tag == "nmaprun" else None


def report_complete(xml_text: str, *, address: str) -> bool:
    """Require a successful nmap receipt and a valid port table for the exact target.

    Only a complete report may mark a finding resolved: a host that timed out or a cut-off or malformed report
    says nothing about the services it did not list.
    """
    root = _nmap_root(xml_text)
    if root is None:
        return False
    finished = root.find("./runstats/finished")
    if finished is None or finished.get("exit") != "success":
        return False
    hosts = []
    for host in root.findall("./host"):
        ipv4 = {node.get("addr") for node in host.findall("./address") if node.get("addrtype") == "ipv4"}
        if address in ipv4:
            hosts.append((host, ipv4))
    if len(hosts) != 1 or hosts[0][1] != {address}:
        return False
    ports = hosts[0][0].find("./ports")
    if ports is None:
        return False
    for port in ports.findall("./port"):
        state = port.find("./state")
        try:
            number = int(port.get("portid") or "")
        except (TypeError, ValueError):
            return False
        if not 1 <= number <= 65535 or port.get("protocol") != "tcp" or state is None or \
                state.get("state") not in {"open", "closed", "filtered", "open|filtered", "closed|filtered"}:
            return False
    return True


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def findings_from_nmap(xml_text: str, *, target_vmid: int, targets: dict[int, str]) -> list[dict]:
    """One finding per open TCP service of the scanned target; [] for anything malformed or hostile."""
    address = targets.get(target_vmid)
    root = _nmap_root(xml_text)
    if address is None or root is None:
        return []
    findings = []
    for host in root.findall("host"):
        addresses = {node.get("addr") for node in host.findall("address") if node.get("addrtype") == "ipv4"}
        if addresses != {address}:
            continue
        for port in host.findall("ports/port"):
            state = port.find("state")
            if port.get("protocol") != "tcp" or state is None or state.get("state") != "open":
                continue
            try:
                number = int(port.get("portid") or "")
            except (TypeError, ValueError):
                return []
            if not 1 <= number <= 65535:
                return []
            service = port.find("service")
            name = (service.get("name") if service is not None else None) or "unknown"
            product = " ".join(part for part in ((service.get("product") or "", service.get("version") or "")
                                                 if service is not None else ()) if part)
            evidence = {script.get("id"): (script.get("output") or "").strip()[:300]
                        for script in port.findall("script") if script.get("id")}
            evidence = {key: value for key, value in sorted(evidence.items()) if key != "ssh-hostkey"}
            fingerprint = hashlib.sha256(f"{target_vmid}|tcp|{number}|{name}|{product}".encode()).hexdigest()[:16]
            findings.append({"fingerprint": fingerprint, "target_vmid": target_vmid, "address": address,
                             "port": number, "protocol": "tcp", "service": name, "product": product,
                             "severity": "info", "evidence": evidence,
                             "title": f"{name} open on port {number}" + (f" ({product})" if product else "")})
    findings.sort(key=lambda finding: finding["port"])
    return findings


class LabScanner:
    def __init__(self, directory: Path, *, lab: dict, leases, ledger, kali: Callable[..., tuple[int, str, str]],
                 sleep: Callable[[float], None] = time.sleep):
        """``lab``: the profile's checked ``scans`` block (kali_vmid, targets: vmid -> address)."""
        self.directory = Path(directory)
        self.kali_vmid = int(lab["kali_vmid"])
        self.targets = {int(vmid): str(address) for vmid, address in lab["targets"].items()}
        self.leases, self.ledger, self.kali, self.sleep = leases, ledger, kali, sleep

    def findings(self) -> list[dict]:
        return list(self._load().values())

    def _load(self) -> dict:
        try:
            data = json.loads((self.directory / "findings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, data: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f"findings.json.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.directory / "findings.json")

    def _release_held(self, held: list[dict], *, reason: str) -> list[int]:
        """Attempt every release and return VMs whose lease stop was not confirmed."""
        unconfirmed = []
        for lease in reversed(held):
            try:
                released = self.leases.release(lease["id"], reason=reason)
            except Exception:
                released = False
            if released is not True:
                unconfirmed.append(int(lease.get("vmid") or 0))
        return unconfirmed

    def _recover_new_leases(self, held: list[dict], *, before: dict, purpose: str,
                            target_vmid: int) -> tuple[list[dict], bool]:
        """Recover a lease persisted by acquire() before it raised; True means state could not be read."""
        read_active = getattr(self.leases, "active", None)
        if not callable(read_active):
            return held, False
        try:
            after = read_active()
        except Exception:
            return held, True
        if not isinstance(after, dict):
            return held, True
        known_ids = {lease.get("id") for lease in held if isinstance(lease, dict)}
        before_ids = {vmid: lease.get("id") for vmid, lease in before.items() if isinstance(lease, dict)}
        for vmid in (target_vmid, self.kali_vmid):
            lease = after.get(vmid)
            if not isinstance(lease, dict):
                continue
            lease_id = lease.get("id")
            if lease_id and lease_id != before_ids.get(vmid) and lease.get("purpose") == purpose \
                    and lease_id not in known_ids:
                held.append(lease)
                known_ids.add(lease_id)
        return held, False

    def scan(self, target_vmid: int, within: dict | None = None) -> dict:
        """One scan of one lab target.

        ``within``: the lease a Janus task already holds on the target, the CI run's (SRS 2.0 NFR-047 "scans reuse
        the CI lease"; owner, 8 Dec 2026: lab scans inside the CI window). The target is then neither leased again
        nor stopped here: only Kali is started and stopped, and the task stops its own VM after."""
        address = self.targets.get(target_vmid)
        if address is None:
            return {"outcome": "refused", "target_vmid": target_vmid,
                    "reason": "Janus scans only the lab VMs its machine profile names"}
        if self.ledger.paused() is not None:
            return {"outcome": "paused", "target_vmid": target_vmid}
        subject = f"{target_vmid} {address}"
        read_active = getattr(self.leases, "active", None)
        try:
            active_before = read_active() if callable(read_active) else {}
        except Exception as error:
            self.ledger.record("lab_scan_error", subject=subject,
                               reason=f"lease state unavailable ({type(error).__name__})")
            return {"outcome": "error", "target_vmid": target_vmid, "reason": "lease_state_unreadable"}
        if not isinstance(active_before, dict):
            self.ledger.record("lab_scan_error", subject=subject, reason="lease state unavailable (invalid shape)")
            return {"outcome": "error", "target_vmid": target_vmid, "reason": "lease_state_unreadable"}
        in_task_lease = within is not None
        if in_task_lease and not (isinstance(within, dict) and within.get("vmid") == target_vmid
                                  and isinstance(active_before.get(target_vmid), dict)
                                  and active_before[target_vmid].get("id") == within.get("id")):
            # Only a lease Janus holds on this very target now; anything else starts nothing.
            return {"outcome": "error", "target_vmid": target_vmid, "reason": "lease_not_held"}
        held = []
        purpose = f"lab scan of VM {target_vmid}" + (" in the CI lease" if in_task_lease else "")
        in_place = in_task_lease
        try:
            # The target first: a target that is busy (a CI run holds it) starts nothing at all.
            try:
                if not in_task_lease:
                    held.append(self.leases.acquire(target_vmid, purpose=purpose, minutes=LEASE_MINUTES))
            except LeaseRefused as refused:
                # A lab VM that runs on purpose (the model store) and that no Janus task holds is scanned where it
                # runs: only Kali is started, and making room for Kali never stops the target (live 5 Dec 2026:
                # every pass refused 101 as "already_running" and nothing was ever scanned).
                # Only when the leases can say who holds what, re-read now: a CI run that started the target since
                # the pass began still makes this scan wait.
                if refused.code != "already_running" or not callable(read_active) \
                        or target_vmid in active_before or target_vmid in read_active():
                    raise
                in_place = True
            held.append(self.leases.acquire(self.kali_vmid, purpose=purpose, minutes=LEASE_MINUTES,
                                            **({"keep": (target_vmid,)} if in_place else {})))
        except LeaseRefused as refused:
            unconfirmed = self._release_held(held, reason="lab scan not started")
            if unconfirmed:
                self.ledger.record("lab_scan_error", subject=subject,
                                   reason=f"lease release unconfirmed after refusal ({refused.code})")
                return {"outcome": "error", "target_vmid": target_vmid, "reason": "lease_release_unconfirmed"}
            self.ledger.record("lab_scan_waiting", subject=subject, reason=f"lab VMs not leased: {refused.code}")
            return {"outcome": "waiting", "target_vmid": target_vmid, "reason": refused.code}
        except Exception as error:
            held, state_unreadable = self._recover_new_leases(
                held, before=active_before, purpose=purpose, target_vmid=target_vmid)
            unconfirmed = self._release_held(held, reason="lab scan could not acquire both VMs")
            reason = f"lease acquisition failed ({type(error).__name__})"
            if state_unreadable:
                reason += "; lease state unreadable"
            if unconfirmed:
                reason += "; lease release unconfirmed"
            self.ledger.record("lab_scan_error", subject=subject, reason=reason)
            return {"outcome": "error", "target_vmid": target_vmid,
                    "reason": "lease_state_unreadable" if state_unreadable else
                    "lease_release_unconfirmed" if unconfirmed else "lease_acquisition_error"}
        code, out, err, seconds = 255, "", "Kali did not answer", 0.0
        try:
            if self._wait(lambda: self.kali("true", timeout=30)[0] == 0):          # Kali booted
                if self._wait(lambda: self.kali(reach_command(address, self.targets), timeout=30)[0] == 0):
                    started = time.monotonic()                                              # the target too
                    code, out, err = self.kali(scan_command(address, self.targets), timeout=SCAN_TIMEOUT_SECONDS)
                    seconds = round(time.monotonic() - started, 1)
                else:
                    err = "the target did not answer"
        except Exception as error:
            code, out, err = 255, "", f"scanner operation failed ({type(error).__name__})"
        finally:
            unconfirmed = self._release_held(held, reason=f"lab scan of VM {target_vmid} finished")
        runs = self.directory / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{target_vmid}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.xml").write_text(
            out if code == 0 else (out + "\n" + err), encoding="utf-8")
        if unconfirmed:
            self.ledger.record("lab_scan_error", subject=subject,
                               reason=f"lease release unconfirmed for VM(s): {','.join(map(str, unconfirmed))}")
            return {"outcome": "error", "target_vmid": target_vmid, "reason": "lease_release_unconfirmed",
                    "seconds": seconds}
        if code != 0 or not report_complete(out, address=address):
            reason = err.strip()[:200] if code != 0 else "the report is incomplete"
            self.ledger.record("lab_scan_error", subject=subject, reason=f"exit {code}: {reason}")
            return {"outcome": "error", "target_vmid": target_vmid, "seconds": seconds}
        found = findings_from_nmap(out, target_vmid=target_vmid, targets=self.targets)
        data, now = self._load(), _now()
        seen = {finding["fingerprint"] for finding in found}
        new = 0
        for finding in found:
            existing = data.get(finding["fingerprint"])
            if existing is None:
                new += 1
                data[finding["fingerprint"]] = {**finding, "status": "open", "first_seen": now, "last_seen": now}
            else:
                existing.update({**finding, "status": "open", "last_seen": now})
        resolved = 0
        for fingerprint, finding in data.items():
            if finding.get("target_vmid") == target_vmid and fingerprint not in seen and finding.get("status") == "open":
                finding.update({"status": "resolved", "resolved_at": now})
                resolved += 1
        self._save(data)
        self.ledger.record("lab_scan_done", subject=subject,
                           reason=f"{len(found)} open services, {new} new, {resolved} resolved, in {seconds}s"
                                  + ("; scanned in the CI lease (only Kali was started)" if in_task_lease else
                                     "; scanned where it runs (only Kali was started)" if in_place else ""))
        return {"outcome": "done", "target_vmid": target_vmid, "open": len(found), "new_findings": new,
                "resolved": resolved, "seconds": seconds}


    def _wait(self, ready: Callable[[], bool], *, tries: int = 84) -> bool:
        """Up to 7 minutes (84 x 5 s) for a booting VM."""
        for _ in range(tries):
            if ready():
                return True
            self.sleep(5)
        return False


def kali_remote(*, lab: dict, key: Path, known_hosts: Path) -> Callable[..., tuple[int, str, str]]:
    """One command on the Kali VM over SSH (key login only, pinned host key)."""
    import subprocess

    targets = {int(vmid): str(address) for vmid, address in lab["targets"].items()}
    login = f"{lab['user']}@{lab['kali_host']}"
    allowed = {"true"} | {scan_command(a, targets) for a in targets.values()} \
        | {reach_command(a, targets) for a in targets.values()}

    def run(command: str, *, timeout: float) -> tuple[int, str, str]:
        if command not in allowed:
            raise ValueError("only the fixed scan and reach probe run on Kali")
        try:
            result = subprocess.run(["ssh", "-i", str(key), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                                     "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}",
                                     "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
                                     login, command], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, "", "timed out"
        return result.returncode, result.stdout[:MAX_XML_BYTES], result.stderr[-20_000:]

    return run
