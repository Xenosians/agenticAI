"""Snyk in the owner's lab CI (owner, 5 Dec 2026: "add snyk inside the proxmox ci/cd and like set it to oversee the
whole project too").

After a repository's suite ran on the ci-build VM, in the same lease, the pinned Snyk CLI tests that commit's
dependencies (then monitors them, so Snyk's cloud re-tests the snapshot daily while the VM is off) and its code
(analysed in Snyk's cloud). Only compact summaries come back. The token travels only through SSH's standard input.
"""
import json
import os
import subprocess
import sys

import pytest

from learning.continual.automation.ledger import AutomationLedger
from services import snyk_scan, snyk_summary
from services.ci_runner import CiRunner, Repository
from services.snyk_scan import SnykCredentials, SnykScanner

AI = Repository(key="ai", name="Example/agentic-ai", suite="ai")
BE = Repository(key="backend", name="Example/agentic-backend", suite="backend")
FE = Repository(key="frontend", name="Example/agentic-frontend", suite="frontend")
SHA = "a" * 40
TOKEN = "11111111-2222-4333-8444-555555555555"
ORG = "99999999-8888-4777-8666-555555555555"


def vulnerability(identifier, package, version, severity, *, fixed=(), path=None, title="Issue"):
    return {"id": identifier, "packageName": package, "version": version, "severity": severity, "title": title,
            "fixedIn": list(fixed), "from": path or ["root@0.1.0", f"{package}@{version}"],
            "isUpgradable": False, "upgradePath": []}


OPEN_SOURCE = {"ok": False, "dependencyCount": 34, "packageManager": "hex", "vulnerabilities": [
    vulnerability("SNYK-HEX-PHOENIX-1", "phoenix", "1.8.13", "high", fixed=["1.5.16", "1.6.18", "1.7.25", "1.8.17"],
                  title="Uncaught Exception"),
    vulnerability("SNYK-HEX-PHOENIX-1", "phoenix", "1.8.13", "high", path=["root@0.1.0", "x@1", "phoenix@1.8.13"]),
    vulnerability("SNYK-HEX-IDNA-1", "idna", "7.1.0", "medium", path=["root@0.1.0", "x@1", "idna@7.1.0"]),
    vulnerability("SNYK-PYTHON-PILLOW-1", "pillow", "12.3.0", "critical", fixed=["12.4.0"]),
]}


def location(uri, line):
    return {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": line}}}


CODE = {"runs": [{
    "tool": {"driver": {"rules": [{"id": "python/CommandInjection", "properties": {"cwe": ["CWE-78"]}}]}},
    "results": [
        {"ruleId": "python/NoHardcodedPasswords/test", "level": "note", "message": {"text": "Do not hardcode passwords"},
         "locations": [location("tests/test_credentials.py", 12)], "fingerprints": {"identity": "id-note"}},
        {"ruleId": "python/CommandInjection", "level": "error",
         "message": {"text": "Unsanitized input from an HTTP parameter flows into asyncio.create_subprocess_exec"},
         "locations": [location("api/extensions.py", 40)], "fingerprints": {"identity": "id-error", "0": "x"},
         "codeFlows": [{"threadFlows": [{"locations": [{"location": location("api/extensions.py", 37)},
                                                       {"location": location("services/harness.py", 429)}]}]}]},
    ],
    "properties": {"uploadResult": {"projectId": "p1", "snapshotId": "s1",
                                    "reportUrl": "https://app.snyk.io/org/example/project/p1/history/s1"}},
}]}

MONITOR = {"ok": True, "id": "m1", "isMonitored": True, "projectName": "Example/agentic-backend:mix.exs",
           "uri": "https://app.snyk.io/org/example/project/m1/history/h1", "packageManager": "hex", "path": "/x"}


# ---- summaries: only these compact lines leave the VM ---------------------------------------------------------

def test_dependency_issues_are_counted_once_each_worst_first_with_their_fix():
    summary = snyk_summary.open_source(OPEN_SOURCE, target="mix.exs")
    assert summary["counts"] == {"critical": 1, "high": 1, "medium": 1, "low": 0}
    assert [issue["package"] for issue in summary["issues"]] == ["pillow", "phoenix", "idna"]
    phoenix = summary["issues"][1]
    assert phoenix["fixed_in"] == ["1.5.16", "1.6.18", "1.7.25"] and phoenix["direct"] is True
    assert summary["issues"][2]["direct"] is False            # idna comes in through another package
    assert summary["keys"] == sorted(["SNYK-HEX-PHOENIX-1|phoenix", "SNYK-HEX-IDNA-1|idna",
                                      "SNYK-PYTHON-PILLOW-1|pillow"])
    assert summary["dependencies"] == 34


def test_code_results_keep_snyks_stable_identity_the_flow_and_the_report_link():
    summary = snyk_summary.code(CODE, target=".")
    assert summary["counts"] == {"error": 1, "warning": 0, "note": 1}
    error, note = summary["results"]
    assert (error["rule"], error["file"], error["line"], error["key"]) == (
        "python/CommandInjection", "api/extensions.py", 40, "id-error")
    assert error["cwe"] == ["CWE-78"] and error["test_file"] is False
    assert error["flow"] == ["api/extensions.py:37", "services/harness.py:429"]
    assert note["test_file"] is True
    assert summary["report_url"].endswith("/project/p1/history/s1")


def test_a_long_flow_keeps_its_sink(tmp_path):
    """Live 6 Dec 2026: the api/extensions.py flow had 16 steps; the sink (create_subprocess_exec) is the last one."""
    steps = [{"location": location(f"f{index}.py", index + 1)} for index in range(20)]
    data = {"runs": [{"results": [{"ruleId": "python/CommandInjection", "level": "error", "message": {"text": "m"},
                                   "locations": [location("f0.py", 1)], "fingerprints": {"identity": "i"},
                                   "codeFlows": [{"threadFlows": [{"locations": steps}]}]}]}]}
    [result] = snyk_summary.code(data, target=".")["results"]
    assert len(result["flow"]) == snyk_summary.MAX_FLOW
    assert result["flow"][0] == "f0.py:1" and result["flow"][-1] == "f19.py:20"


def test_a_monitored_snapshot_is_recorded_with_its_project_link():
    summary = snyk_summary.monitor(MONITOR, target="mix.exs")
    assert summary["monitored"] is True and summary["url"].endswith("/project/m1/history/h1")


def test_a_failed_snyk_run_reports_why_without_any_token_line(tmp_path):
    stderr = tmp_path / "err"
    stderr.write_text(f"Authorization: token {TOKEN}\n ERROR   Unspecified Error (SNYK-CLI-0000)\n"
                      "           Failed to test pip project\n", encoding="utf-8")
    summary = snyk_summary.summarise("open_source", "requirements.txt", tmp_path / "missing.json", 2, stderr)
    assert "Failed to test pip project" in summary["failed"]
    assert TOKEN not in json.dumps(summary) and "authorization" not in json.dumps(summary).lower()
    assert snyk_summary.summarise("code", ".", tmp_path / "missing.json", 3, stderr)["skipped"]


def test_the_summariser_runs_on_its_own_as_the_vm_runs_it(tmp_path):
    """On the VM the scan script writes this module's source to a file and runs it with python3 (standard library
    only): one JANUS_SNYK line per Snyk output."""
    data = tmp_path / "os.json"
    data.write_text(json.dumps(OPEN_SOURCE), encoding="utf-8")
    (tmp_path / "err").write_text("", encoding="utf-8")
    script = tmp_path / "summary.py"
    script.write_text(snyk_scan.summariser_source(), encoding="utf-8")
    result = subprocess.run([sys.executable, str(script), "open_source", "mix.exs", str(data), "1",
                             str(tmp_path / "err")], capture_output=True, text=True, timeout=60)
    [line] = result.stdout.splitlines()
    assert line.startswith("JANUS_SNYK ") and json.loads(line.removeprefix("JANUS_SNYK "))["counts"]["critical"] == 1


# ---- the scan script: fixed text, no secret, the pinned CLI ---------------------------------------------------

def test_each_suite_scans_what_it_has_with_the_pinned_cli_and_no_secret():
    ai, backend, frontend = (snyk_scan.scan_script(repository) for repository in (AI, BE, FE))
    assert "--file=requirements.txt --package-manager=pip --command=.venv/bin/python" in ai
    assert "--file=requirements-control.txt" in ai and "uv pip install" in ai   # the uv venv gets pip for Snyk
    assert "--file=mix.exs" in backend and "--package-manager=pip" not in backend
    # A scan-only pass follows `git clean -fdx`: the mix resolver gets the deps back first.
    assert script_order(backend, "[ -d deps ] || { mix local.hex --force --if-missing && mix deps.get; }",
                        "scan_open_source mix.exs")
    assert "scan_open_source" not in frontend.split("# ---- scans", 1)[1]    # Nim: no manifest Snyk reads
    for script in (ai, backend, frontend):
        assert snyk_scan.SNYK_SHA256 in script and snyk_scan.SNYK_URL in script
        assert script_order(script, "df -Pk", "curl -fsSL")   # room is checked before the 200 MB download
        assert "code test --report" in script and "--remote-repo-url=" in script
        assert TOKEN not in script and ORG not in script
        assert "git push" not in script and "deploy" not in script.lower()
        # The token leaves the environment before anything else runs; only the Snyk CLI ever gets it back.
        assert script.count("SNYK_TOKEN=") == 1 and 'SNYK_TOKEN="$janus_token"' in script
        assert script.index("unset JANUS_SNYK_TOKEN JANUS_SNYK_ORG") < script.index("# ---- scans")
    assert script_order(ai, "unset JANUS_SNYK_TOKEN", "uv pip install")
    assert "--remote-repo-url=\"$REPO_URL\"" in ai and "https://github.com/Example/agentic-ai" in ai
    # Snyk Code reads exactly the commit's files (git archive), never the suite's venv, deps or build output.
    assert "git -C \"$CHECKOUT\" archive HEAD" in ai


def script_order(script, first, then):
    return script.index(first) < script.index(then)


@pytest.mark.parametrize("name", ["Example/../x", "$(reboot)/x", "a b/c", "x"])
def test_a_repository_name_that_is_not_owner_slash_name_never_reaches_a_script(name):
    with pytest.raises(ValueError):
        snyk_scan.scan_script(Repository(key="ai", name=name, suite="ai"))


# ---- the scanner ----------------------------------------------------------------------------------------------

class ScanVm:
    """The VM's SSH side for a scan: records each command and its standard input; answers with JANUS_SNYK lines."""

    def __init__(self, lines, *, code=0, echo_token=False):
        self.lines, self.code, self.echo_token = lines, code, echo_token
        self.calls = []

    def __call__(self, command, *, timeout, input=None):
        self.calls.append((command, input))
        out = "\n".join(self.lines) + "\n"
        return self.code, out + (f"debug token {TOKEN}\n" if self.echo_token else ""), ""


def marker(summary):
    return "JANUS_SNYK " + json.dumps(summary)


def scanner(tmp_path, **kwargs):
    ledger = AutomationLedger(tmp_path / "automation")
    return SnykScanner(tmp_path / "snyk", credentials=SnykCredentials(token=TOKEN, org=ORG), ledger=ledger,
                       **kwargs), ledger


def test_a_scan_sends_the_token_only_on_standard_input_and_redacts_any_echo(tmp_path):
    scan, ledger = scanner(tmp_path)
    vm = ScanVm([marker(snyk_summary.open_source(OPEN_SOURCE, target="mix.exs")),
                 marker(snyk_summary.monitor(MONITOR, target="mix.exs")),
                 marker(snyk_summary.code(CODE, target="."))], echo_token=True)
    result = scan.scan(vm, BE, SHA)
    [(command, stdin)] = vm.calls
    assert TOKEN not in command and ORG not in command
    assert stdin == f"{TOKEN}\n{ORG}\n"
    assert command.startswith("# snyk backend\n") and "IFS= read -r JANUS_SNYK_TOKEN" in command
    logs = list((tmp_path / "snyk" / "runs").glob("*.log"))
    assert logs and TOKEN not in logs[0].read_text(encoding="utf-8")
    assert TOKEN not in json.dumps(result)
    row = ledger.recent()[0]
    assert row["action"] == "snyk_scan" and row["subject"] == f"backend {SHA[:12]}"
    assert "1 critical" in row["reason"] and "1 error" in row["reason"] and "watched by Snyk daily" in row["reason"]
    assert result["new"] == {"dependencies": 3, "code": 2} and result["fixed"] == {"dependencies": 0, "code": 0}


def test_the_next_scan_says_what_is_new_and_what_was_fixed(tmp_path):
    scan, ledger = scanner(tmp_path, min_interval=0)
    first = ScanVm([marker(snyk_summary.open_source(OPEN_SOURCE, target="mix.exs"))])
    scan.scan(first, BE, SHA)
    fixed = dict(OPEN_SOURCE, vulnerabilities=[v for v in OPEN_SOURCE["vulnerabilities"] if v["packageName"] != "phoenix"]
                 + [vulnerability("SNYK-HEX-PLUG-1", "plug", "1.18.0", "low")])
    result = scan.scan(ScanVm([marker(snyk_summary.open_source(fixed, target="mix.exs"))]), BE, "b" * 40)
    assert result["new"]["dependencies"] == 1 and result["fixed"]["dependencies"] == 1
    assert "+1 new, 1 fixed" in ledger.recent()[0]["reason"]


def test_a_repository_is_scanned_at_most_once_per_interval(tmp_path):
    now = [1_000_000.0]
    scan, _ledger = scanner(tmp_path, clock=lambda: now[0])
    assert scan.due("backend")
    scan.scan(ScanVm([marker(snyk_summary.code(CODE, target="."))]), BE, SHA)
    assert not scan.due("backend") and scan.due("ai")
    now[0] += snyk_scan.MIN_INTERVAL_SECONDS
    assert scan.due("backend")


def test_a_scan_that_produced_nothing_is_recorded_as_failed_and_not_marked_scanned(tmp_path):
    scan, ledger = scanner(tmp_path)
    result = scan.scan(ScanVm(["JANUS_SNYK_FAILED the Snyk CLI download did not match its pinned SHA-256"]), BE, SHA)
    assert result["outcome"] == "failed"
    row = ledger.recent()[0]
    assert row["action"] == "snyk_scan_failed" and "pinned SHA-256" in row["reason"]
    assert "backend" not in scan.latest()                     # not scanned: a later pass scans that commit again


def test_a_failed_scan_waits_its_interval_before_the_vm_is_leased_for_it_again(tmp_path):
    """Owner, 5 Dec 2026: Snyk should reduce the Proxmox load. A scan that keeps failing must not start the
    ci-build VM every hour: the next attempt waits the same interval as a successful scan."""
    now = [1_000_000.0]
    scan, _ledger = scanner(tmp_path, clock=lambda: now[0])
    scan.scan(ScanVm(["JANUS_SNYK_FAILED the Snyk CLI could not be downloaded"]), BE, SHA)
    assert not scan.due("backend") and scan.latest().get("backend", {}).get("sha") is None
    now[0] += snyk_scan.MIN_INTERVAL_SECONDS
    assert scan.due("backend")


# ---- inside the CI pass ---------------------------------------------------------------------------------------

class Leases:
    def __init__(self):
        self.events = []

    def acquire(self, vmid, *, purpose, minutes):
        self.events.append("acquire")
        return {"id": "lease0", "vmid": vmid}

    def release(self, lease_id, *, reason="task finished"):
        self.events.append("release")
        return True


class CiVm:
    """Checkout and suite answer by exit code; a scan answers with one code summary."""

    def __init__(self, *, suite_code=0, checkout_code=0):
        self.suite_code, self.checkout_code = suite_code, checkout_code
        self.steps = []

    def __call__(self, command, *, timeout, input=None):
        if command == "true":
            return 0, "", ""
        step = command.splitlines()[0]
        self.steps.append(step)
        if step.startswith("# checkout"):
            return self.checkout_code, "", "fatal: could not fetch" if self.checkout_code else ""
        if step.startswith("# ci-suite"):
            return self.suite_code, "FAILED tests/x.py::test_y - boom" if self.suite_code else "10 passed", ""
        return 0, marker(snyk_summary.code(CODE, target=".")) + "\n", ""


def ci_with_scan(tmp_path, vm, *, scan=None):
    ledger = AutomationLedger(tmp_path / "automation")
    security = scan or SnykScanner(tmp_path / "snyk", credentials=SnykCredentials(token=TOKEN, org=ORG), ledger=ledger)
    leases = Leases()
    ci = CiRunner(tmp_path / "ci", vmid=102, repositories=[AI], leases=leases, ledger=ledger, head=lambda name: SHA,
                  remote=vm, sleep=lambda seconds: None, security=security)
    return ci, leases, ledger


@pytest.mark.parametrize("suite_code,outcome", [(0, "passed"), (1, "failed")])
def test_snyk_runs_after_the_suite_in_the_same_lease_whatever_the_suite_said(tmp_path, suite_code, outcome):
    vm = CiVm(suite_code=suite_code)
    ci, leases, ledger = ci_with_scan(tmp_path, vm)
    [result] = ci.run_pending()
    assert result["outcome"] == outcome
    assert [step.split()[1] for step in vm.steps] == ["checkout", "ci-suite", "snyk"]
    assert leases.events == ["acquire", "release"]          # one lease: the scan ran before the VM stopped
    assert result["security"]["counts"]["code"] == {"error": 1, "warning": 0, "note": 1}
    assert {row["action"] for row in ledger.recent()} >= {f"ci_{outcome}", "snyk_scan"}


def test_no_scan_when_the_commit_never_checked_out(tmp_path):
    vm = CiVm(checkout_code=128)
    ci, _leases, _ledger = ci_with_scan(tmp_path, vm)
    [result] = ci.run_pending()
    assert result["outcome"] == "error" and [step.split()[1] for step in vm.steps] == ["checkout"]


def test_a_broken_scan_never_changes_the_suites_outcome(tmp_path):
    class Exploding(SnykScanner):
        def scan(self, remote, repository, sha):
            raise RuntimeError("snyk exploded")

    ledger = AutomationLedger(tmp_path / "automation")
    scan = Exploding(tmp_path / "snyk", credentials=SnykCredentials(token=TOKEN, org=ORG), ledger=ledger)
    ci, _leases, _ = ci_with_scan(tmp_path, CiVm(), scan=scan)
    [result] = ci.run_pending()
    assert result["outcome"] == "passed" and "security" not in result


def test_the_ssh_remote_hands_standard_input_to_ssh_and_nothing_else(monkeypatch, tmp_path):
    from services import ci_runner

    seen = {}

    class Done:
        returncode, stdout, stderr = 0, "ok", ""

    def run(argv, **kwargs):
        seen["argv"], seen["input"] = argv, kwargs.get("input")
        return Done()

    monkeypatch.setattr(ci_runner.subprocess, "run", run)
    remote = ci_runner.ssh_remote(host="10.0.0.9", user="ci", key=tmp_path / "k", known_hosts=tmp_path / "h")
    assert remote("# snyk ai\nbash -s", timeout=5, input=f"{TOKEN}\n{ORG}\n") == (0, "ok", "")
    assert seen["input"] == f"{TOKEN}\n{ORG}\n" and TOKEN not in " ".join(seen["argv"])
    remote("true", timeout=5)
    assert seen["input"] is None


def test_pip_manifests_scan_what_is_installed_and_report_what_was_not():
    script = snyk_scan.scan_script(AI)
    assert script.count("--skip-unresolved") == 2


def test_a_failed_dependency_scan_says_snyks_own_reason(tmp_path):
    data = tmp_path / "os.json"
    data.write_text(json.dumps({"ok": False, "error": "Required packages missing: torch, peft", "path": "/x"}),
                    encoding="utf-8")
    (tmp_path / "err").write_text("", encoding="utf-8")
    summary = snyk_summary.summarise("open_source", "requirements.txt", data, 2, tmp_path / "err")
    assert summary["failed"] == "Required packages missing: torch, peft"


class Scans(SnykScanner):
    def __init__(self, directory, *, scanned=None, **kwargs):
        super().__init__(directory, credentials=SnykCredentials(token=TOKEN, org=ORG), **kwargs)
        self.calls = []
        self._scanned = scanned or {}

    def latest(self):
        return {key: {"sha": sha} for key, sha in self._scanned.items()}

    def scan(self, remote, repository, sha):
        self.calls.append((repository.key, sha))
        self._scanned[repository.key] = sha
        return {"repository": repository.key, "sha": sha, "outcome": "scanned"}


def tested(tmp_path, **heads):
    (tmp_path / "ci").mkdir(exist_ok=True)
    (tmp_path / "ci" / "state.json").write_text(json.dumps(
        {key: {"sha": sha, "outcome": "passed"} for key, sha in heads.items()}), encoding="utf-8")


def test_a_tested_head_never_scanned_gets_a_scan_only_pass_without_its_suite(tmp_path):
    """Owner, 5 Dec 2026: Snyk oversees the whole project. A repository whose head was tested before Snyk was on
    is scanned at that commit in the next pass: checkout and scan, never its suite again."""
    tested(tmp_path, ai=SHA, backend="b" * 40)
    ledger = AutomationLedger(tmp_path / "automation")
    scans = Scans(tmp_path / "snyk", ledger=ledger, scanned={"ai": SHA})
    vm, leases = CiVm(), Leases()
    ci = CiRunner(tmp_path / "ci", vmid=102, repositories=[AI, BE], leases=leases, ledger=ledger,
                  head=lambda name: {AI.name: SHA, BE.name: "b" * 40}[name], remote=vm, sleep=lambda s: None,
                  security=scans)
    results = ci.run_pending()
    assert [(r["repository"], r["outcome"]) for r in results] == [("backend", "scanned")]
    assert scans.calls == [("backend", "b" * 40)]
    assert [step.split()[1] for step in vm.steps] == ["checkout"] and leases.events == ["acquire", "release"]
    assert not any(row["action"].startswith("ci_") for row in ledger.recent())   # nothing was re-tested
    vm.steps.clear()
    assert ci.run_pending() == [] and vm.steps == []          # scanned now: nothing left to do


def test_no_scan_only_pass_while_the_scan_is_not_due_or_snyk_is_off(tmp_path):
    tested(tmp_path, backend="b" * 40)
    ledger = AutomationLedger(tmp_path / "automation")
    now = [1_000_000.0]
    scans = Scans(tmp_path / "snyk", ledger=ledger, scanned={"backend": "c" * 40}, clock=lambda: now[0])
    scans._save({"backend": {"sha": "c" * 40, "at": now[0]}})   # scanned an older commit moments ago
    vm = CiVm()
    ci = CiRunner(tmp_path / "ci", vmid=102, repositories=[BE], leases=Leases(), ledger=ledger,
                  head=lambda name: "b" * 40, remote=vm, sleep=lambda s: None, security=scans)
    assert ci.run_pending() == [] and vm.steps == []
    ci.security = None
    assert ci.run_pending() == []


# ---- the owner's credentials file -----------------------------------------------------------------------------

def write_private(path, data, mode=0o600):
    path.write_text(json.dumps(data), encoding="utf-8")
    os.chmod(path, mode)
    return path


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
def test_credentials_come_only_from_a_private_regular_file_and_never_show(tmp_path):
    good = write_private(tmp_path / "snyk.json", {"token": TOKEN, "org": ORG})
    credentials = snyk_scan.load_credentials(good)
    assert credentials.token == TOKEN and credentials.org == ORG
    assert TOKEN not in repr(credentials) and ORG not in repr(credentials)
    assert snyk_scan.load_credentials(write_private(tmp_path / "open.json", {"token": TOKEN, "org": ORG}, 0o644)) is None
    assert snyk_scan.load_credentials(write_private(tmp_path / "bad.json", {"token": "not-a-token", "org": ORG})) is None
    link = tmp_path / "link.json"
    link.symlink_to(good)
    assert snyk_scan.load_credentials(link) is None
    assert snyk_scan.load_credentials(tmp_path / "absent.json") is None
