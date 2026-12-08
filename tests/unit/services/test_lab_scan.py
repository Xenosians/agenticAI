"""Scheduled lab scans (owner decision 1 Dec 2026: "Only Janus's own lab: scheduled non-destructive scans from the
isolated Kali VM against test-lab-guest and the profile VMs; findings become tickets; any exploit step needs your
approval"; answer 2, 3 Dec: "Janus's own findings list inside the app (no approval needed), with an 'Open as
ticket' button for you").

Janus leases the Kali VM and one target lab VM, runs one fixed non-destructive nmap profile from Kali against
that target only, turns the XML into findings (one per open service, de-duplicated by fingerprint), keeps them
in its own list, and stops both VMs. Nothing a model writes ever reaches the scanner."""
import json
from pathlib import Path

import pytest

from learning.continual.automation.ledger import AutomationLedger
from services import lab_scan
from services.lab_scan import LabScanner, findings_from_nmap

XML = (Path(__file__).resolve().parents[2] / "fixtures" / "nmap" / "default_safe_scan.xml").read_text(encoding="utf-8")
# The lab, as the machine profile's automation block declares it (services/lua_adapters/profile.py).
LAB = {"kali_vmid": 104, "kali_host": "10.250.0.103", "user": "kali",
       "targets": {101: "10.250.0.100", 102: "10.250.0.101", 103: "10.250.0.102"}}
TARGETS = LAB["targets"]


def test_open_services_become_findings_and_closed_ports_do_not():
    findings = findings_from_nmap(XML, target_vmid=102, targets=TARGETS)
    assert [(finding["port"], finding["service"], finding["product"]) for finding in findings] == [
        (22, "ssh", "OpenSSH 10.2p1 Ubuntu 3"), (80, "http", "nginx 1.29.0")]
    http = findings[1]
    assert http["evidence"] == {"http-server-header": "nginx/1.29.0", "http-title": "Welcome to nginx!"}
    assert http["severity"] == "info" and http["target_vmid"] == 102 and http["address"] == "10.250.0.101"
    assert len({finding["fingerprint"] for finding in findings}) == 2


def test_a_finding_keeps_its_fingerprint_across_scans():
    assert [f["fingerprint"] for f in findings_from_nmap(XML, target_vmid=102, targets=TARGETS)] == \
        [f["fingerprint"] for f in findings_from_nmap(XML, target_vmid=102, targets=TARGETS)]


@pytest.mark.parametrize("bad", ["<not-xml", "<!DOCTYPE x [<!ENTITY e SYSTEM 'file:///etc/passwd'>]><nmaprun>&e;</nmaprun>",
                                 "<nmaprun/>"])
def test_malformed_or_hostile_xml_yields_no_findings(bad):
    assert findings_from_nmap(bad, target_vmid=102, targets=TARGETS) == []


def test_only_the_scanned_targets_address_is_reported():
    other = XML.replace('addr="10.250.0.101"', 'addr="10.250.0.10"')
    assert findings_from_nmap(other, target_vmid=102, targets=TARGETS) == []


# ---- one scan pass on the real path (leases and SSH stand-ins record what would run) -----------------------

class Leases:
    def __init__(self, refuse=None):
        self.refuse, self.held, self.released = refuse, [], []

    def acquire(self, vmid, *, purpose, minutes):
        from services.lab_lease import LeaseRefused

        if self.refuse and vmid in self.refuse:
            raise LeaseRefused(self.refuse[vmid], "refused")
        lease = {"id": f"lease-{vmid}", "vmid": vmid}
        self.held.append(lease)
        return lease

    def release(self, lease_id, *, reason="task finished"):
        self.released.append(lease_id)
        return True


class Kali:
    def __init__(self, xml=XML, code=0):
        self.commands, self.xml, self.code, self.target_up = [], xml, code, True

    def __call__(self, command, *, timeout):
        self.commands.append(command)
        if command == "true":
            return 0, "", ""
        if command.startswith("ping "):
            return (0 if self.target_up else 1), "", ""
        return self.code, self.xml, ""


@pytest.fixture
def scanner(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    leases, kali = Leases(), Kali()
    return LabScanner(tmp_path / "scans", lab=LAB, leases=leases, ledger=ledger, kali=kali, sleep=lambda s: None), \
        leases, kali, ledger


def test_a_scan_leases_kali_and_the_target_runs_the_fixed_profile_and_keeps_the_findings(scanner):
    scan, leases, kali, ledger = scanner
    result = scan.scan(102)
    assert result["outcome"] == "done" and result["new_findings"] == 2
    assert [lease["vmid"] for lease in leases.held] == [102, 104]      # the target first: a busy one starts nothing
    assert sorted(leases.released) == ["lease-102", "lease-104"]
    [command] = [command for command in kali.commands if command.startswith("nmap ")]
    assert kali.commands.index(lab_scan.reach_command("10.250.0.101", TARGETS)) < kali.commands.index(command)
    assert command == lab_scan.scan_command("10.250.0.101", TARGETS)
    assert "--script 'default and safe'" in command and "--max-rate 50" in command and "10.250.0.101" in command
    assert all(word not in command for word in ("vuln", "exploit", "brute", "intrusive", "dos"))
    stored = json.loads((scan.directory / "findings.json").read_text(encoding="utf-8"))
    assert len(stored) == 2 and all(finding["status"] == "open" for finding in stored.values())
    assert any(row["action"] == "lab_scan_done" for row in ledger.recent())


def test_a_second_scan_finds_nothing_new_and_marks_a_vanished_service_resolved(scanner):
    scan, _leases, kali, _ledger = scanner
    scan.scan(102)
    assert scan.scan(102)["new_findings"] == 0
    kali.xml = XML.replace('portid="80"><state state="open"', 'portid="80"><state state="closed"')
    result = scan.scan(102)
    assert result["resolved"] == 1
    statuses = sorted(finding["status"] for finding in scan.findings())
    assert statuses == ["open", "resolved"]


@pytest.mark.parametrize("vmid", [104, 991, 992, 993, 100, 990])
def test_janus_scans_only_its_lab_vms_never_itself_or_its_own_guests(scanner, vmid):
    scan, leases, kali, _ledger = scanner
    result = scan.scan(vmid)
    assert result["outcome"] == "refused"
    assert leases.held == [] and kali.commands == []


def test_a_refused_lease_scans_nothing_and_releases_what_it_held(scanner):
    scan, leases, kali, ledger = scanner
    leases.refuse = {104: "lab_full"}
    result = scan.scan(102)
    assert result["outcome"] == "waiting"
    assert leases.released == ["lease-102"] and kali.commands == []
    assert any(row["action"] == "lab_scan_waiting" for row in ledger.recent())


def test_a_failed_scan_keeps_the_old_findings(scanner):
    scan, _leases, kali, _ledger = scanner
    scan.scan(102)
    kali.code = 1
    assert scan.scan(102)["outcome"] == "error"
    assert sorted(finding["status"] for finding in scan.findings()) == ["open", "open"]


def test_paused_automation_scans_nothing(scanner):
    scan, leases, kali, ledger = scanner
    ledger.pause(by="alice", reason="test")
    assert scan.scan(102)["outcome"] == "paused"
    assert leases.held == [] and kali.commands == []


def test_the_scan_command_is_fixed_and_takes_only_a_lab_address():
    assert lab_scan.scan_command("10.250.0.100", TARGETS).endswith(" 10.250.0.100")
    for bad in ("10.250.0.10", "10.250.0.1", "192.168.1.1", "10.250.0.101; rm -rf /", "10.250.0.0/24"):
        with pytest.raises(ValueError):
            lab_scan.scan_command(bad, TARGETS)


def test_a_busy_target_starts_nothing(scanner):
    scan, leases, kali, _ledger = scanner
    leases.refuse = {102: "already_running"}
    assert scan.scan(102)["outcome"] == "waiting"
    assert leases.held == [] and leases.released == [] and kali.commands == []


def test_a_target_that_never_answers_is_an_error_and_resolves_nothing(scanner):
    scan, leases, kali, ledger = scanner
    scan.scan(102)
    kali.target_up = False
    result = scan.scan(102)
    assert result["outcome"] == "error"
    assert not any(command.startswith("nmap ") for command in kali.commands[kali.commands.index("true", 3):])
    assert sorted(finding["status"] for finding in scan.findings()) == ["open", "open"]
    assert sorted(leases.released).count("lease-102") == 2
    assert ledger.recent()[0]["action"] == "lab_scan_error"


def test_an_incomplete_report_resolves_nothing(scanner):
    scan, _leases, kali, _ledger = scanner
    scan.scan(102)
    kali.xml = XML.replace('exit="success"', 'exit="error"')
    assert scan.scan(102)["outcome"] == "error"
    kali.xml = XML.split("<ports>")[0] + "</host></nmaprun>"     # the host timed out: no port table
    assert scan.scan(102)["outcome"] == "error"
    assert sorted(finding["status"] for finding in scan.findings()) == ["open", "open"]


def test_a_complete_report_with_nothing_open_resolves_the_old_findings(scanner):
    scan, _leases, kali, _ledger = scanner
    scan.scan(102)
    kali.xml = XML.replace('<state state="open"', '<state state="closed"')
    result = scan.scan(102)
    assert result["outcome"] == "done" and result["resolved"] == 2


def test_the_reach_probe_takes_only_a_lab_address():
    assert lab_scan.reach_command("10.250.0.101", TARGETS) == "ping -c 1 -W 2 10.250.0.101"
    with pytest.raises(ValueError):
        lab_scan.reach_command("10.250.0.10", TARGETS)


# ---- the lab comes from the machine profile (owner, 4 Dec 2026: no machine values in code) ---------------------

def test_the_kali_vm_and_targets_come_from_the_machine_profile_not_the_code(tmp_path):
    import inspect

    source = inspect.getsource(lab_scan)
    assert "10.77." not in source
    assert not any(hasattr(lab_scan, name) for name in ("KALI_VMID", "KALI_HOST", "TARGETS"))
    lab = {"kali_vmid": 210, "kali_host": "172.16.5.9", "user": "scanner", "targets": {211: "172.16.5.20"}}
    leases, kali = Leases(), Kali(xml=XML.replace('addr="10.250.0.101"', 'addr="172.16.5.20"'))
    scan = LabScanner(tmp_path / "scans", lab=lab, leases=leases, ledger=AutomationLedger(tmp_path / "automation"),
                      kali=kali, sleep=lambda s: None)
    assert scan.scan(211)["outcome"] == "done"
    assert [lease["vmid"] for lease in leases.held] == [211, 210]
    assert scan.scan(102)["outcome"] == "refused"                      # not a target of this machine's lab


def test_the_remote_runs_only_the_fixed_commands_for_this_labs_targets(tmp_path, monkeypatch):
    calls = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr("subprocess.run", lambda argv, **kwargs: calls.append(argv) or Done())
    run = lab_scan.kali_remote(lab=LAB, key=tmp_path / "key", known_hosts=tmp_path / "known_hosts")
    run(lab_scan.scan_command("10.250.0.102", TARGETS), timeout=5)
    assert calls[-1][-2] == "kali@10.250.0.103"
    with pytest.raises(ValueError):
        run("nmap -sS 10.250.0.102", timeout=5)


# ---- a running lab target is scanned where it runs (live 5 Dec 2026) -----------------------------------------

class KnowingLeases(Leases):
    """Leases that can say which VMs a Janus task holds (the real LabLeases.active())."""

    def __init__(self, refuse=None, held_by_janus=()):
        super().__init__(refuse)
        self.held_by_janus = set(held_by_janus)
        self.keep = []

    def active(self):
        return {vmid: {"id": f"task-{vmid}", "vmid": vmid} for vmid in self.held_by_janus}

    def acquire(self, vmid, *, purpose, minutes, keep=()):
        self.keep.append((vmid, tuple(keep)))
        return super().acquire(vmid, purpose=purpose, minutes=minutes)


def test_a_running_target_no_janus_task_holds_is_scanned_where_it_runs(tmp_path):
    """Live 5 Dec 2026: the model store (101) runs on purpose, so every pass refused it ("already_running"), 102
    plus Kali never fit next to the trainer, and 103 is not installed: the scanner could scan nothing. A running
    lab VM that no Janus task holds is scanned in place: only Kali is started (and stopped after); the target is
    never started, stopped or yielded for room."""
    ledger = AutomationLedger(tmp_path / "automation")
    leases = KnowingLeases(refuse={101: "already_running"})
    kali = Kali(xml=XML.replace('addr="10.250.0.101"', 'addr="10.250.0.100"'))
    scan = LabScanner(tmp_path / "scans", lab=LAB, leases=leases, ledger=ledger, kali=kali, sleep=lambda s: None)
    result = scan.scan(101)
    assert result["outcome"] == "done" and result["new_findings"] == 2
    assert [lease["vmid"] for lease in leases.held] == [104]          # only Kali was started
    assert leases.released == ["lease-104"]                           # and only Kali stopped
    assert (104, (101,)) in leases.keep                                # making room for Kali never stops 101
    assert any(command.startswith("nmap ") and command.endswith(" 10.250.0.100") for command in kali.commands)
    done = [row for row in ledger.recent() if row["action"] == "lab_scan_done"]
    assert done and "scanned where it runs" in done[0]["reason"]


def test_a_target_a_janus_task_holds_is_still_left_alone(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    leases = KnowingLeases(refuse={102: "already_running"}, held_by_janus={102})   # a CI run holds it
    kali = Kali()
    scan = LabScanner(tmp_path / "scans", lab=LAB, leases=leases, ledger=ledger, kali=kali, sleep=lambda s: None)
    assert scan.scan(102)["outcome"] == "waiting"
    assert leases.held == [] and kali.commands == []


# ---- scans reuse the CI lease (SRS 2.0 NFR-047; owner, 8 Dec 2026: "lab scans inside the CI window") --------

def test_a_scan_inside_the_ci_lease_starts_only_kali_and_never_stops_the_ci_vm(tmp_path):
    """Live 3-8 Dec 2026: the ci-build VM was started 9 times only to be scanned, each time stopping the model store
    for room. Inside the CI lease the target already runs under Janus's own lease: only Kali is started (making room
    never stops the CI VM), only Kali is stopped, and the CI run stops its own VM after."""
    ledger = AutomationLedger(tmp_path / "automation")
    leases = KnowingLeases(held_by_janus={102})
    kali = Kali()
    scan = LabScanner(tmp_path / "scans", lab=LAB, leases=leases, ledger=ledger, kali=kali, sleep=lambda s: None)
    result = scan.scan(102, within={"id": "task-102", "vmid": 102})
    assert result["outcome"] == "done"
    assert [lease["vmid"] for lease in leases.held] == [104]          # only Kali was started
    assert leases.released == ["lease-104"]                           # the CI lease is never released here
    assert (104, (102,)) in leases.keep                                # making room for Kali never stops 102
    assert any(command.startswith("nmap ") and command.endswith(" 10.250.0.101") for command in kali.commands)
    done = [row for row in ledger.recent() if row["action"] == "lab_scan_done"]
    assert done and "in the CI lease" in done[0]["reason"]


def test_a_scan_names_only_a_lease_janus_holds_on_that_target(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    leases = KnowingLeases(held_by_janus={102})
    kali = Kali()
    scan = LabScanner(tmp_path / "scans", lab=LAB, leases=leases, ledger=ledger, kali=kali, sleep=lambda s: None)
    for within in ({"id": "someone-else", "vmid": 102}, {"id": "task-102", "vmid": 101}):
        assert scan.scan(102, within=within) == {"outcome": "error", "target_vmid": 102, "reason": "lease_not_held"}
    assert leases.held == [] and leases.released == [] and kali.commands == []
