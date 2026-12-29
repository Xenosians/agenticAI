"""The CI runner (owner answer 4, 3 Dec 2026: "Full test suites on the ci-build VM for every new commit on main;
failures reported; no automatic deployment"; 3 Dec: "no fake nodes, actual automation now").

Janus checks each repository's main branch on GitHub, and for a commit it has not tested leases the ci-build VM
(VM 102), runs that repository's full suite there over SSH with the pinned host key, records the result, and
stops the VM. The VM holds no credentials and nothing is deployed."""
import json

import pytest

from learning.continual.automation.ledger import AutomationLedger
from services import ci_runner
from services.ci_runner import CiRunner, Repository

AI = Repository(key="ai", name="Xenosians/agenticAI", suite="ai")
BE = Repository(key="backend", name="Xenosians/agenticBackend", suite="backend")
FE = Repository(key="frontend", name="Xenosians/agenticFrontend", suite="frontend")
CI_VMID = 102
SHA = "a" * 40


class Leases:
    def __init__(self, refuse=None):
        self.refuse = refuse
        self.held = []
        self.released = []

    def acquire(self, vmid, *, purpose, minutes):
        from services.lab_lease import LeaseRefused

        if self.refuse:
            raise LeaseRefused(self.refuse, "refused")
        lease = {"id": f"lease{len(self.held)}", "vmid": vmid, "purpose": purpose, "minutes": minutes}
        self.held.append(lease)
        return lease

    def release(self, lease_id, *, reason="task finished"):
        self.released.append(lease_id)
        return True


class Vm:
    """The VM's SSH side: records each command; answers by the command's first word."""

    def __init__(self, *, exit_codes=None, reachable_after=0, outputs=None):
        self.commands = []
        self.exit_codes = exit_codes or {}
        self.outputs = outputs or {}           # marker -> (stdout, stderr) for a failing step
        self.reachable_after = reachable_after

    def __call__(self, command, *, timeout):
        self.commands.append(command)
        if "true" == command and self.reachable_after > 0:
            self.reachable_after -= 1
            return 255, "", "connection refused"
        for marker, code in self.exit_codes.items():
            if marker in command:
                out, err = self.outputs.get(marker, (f"{marker} output\nFAILED tests/x.py::test_y - boom\n"
                                                     "5 failed, 10 passed", ""))
                return code, out, err
        return 0, "all good\n10 passed", ""


@pytest.fixture
def runner(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    leases, vm = Leases(), Vm()
    heads = {AI.name: SHA, BE.name: "b" * 40, FE.name: "c" * 40}
    reports = []
    ci = CiRunner(tmp_path / "ci", vmid=CI_VMID, repositories=[AI, BE, FE], leases=leases, ledger=ledger,
                  head=lambda name: heads[name], remote=vm, report=reports.append, sleep=lambda seconds: None)
    return ci, leases, vm, heads, ledger, reports


def test_a_new_main_commit_is_tested_on_the_ci_vm_and_the_vm_is_stopped(runner):
    ci, leases, vm, _heads, ledger, reports = runner
    results = ci.run_pending()
    assert [(result["repository"], result["sha"], result["outcome"]) for result in results] == [
        ("ai", SHA, "passed"), ("backend", "b" * 40, "passed"), ("frontend", "c" * 40, "passed")]
    # One lease for the whole pass, released at the end.
    assert [lease["vmid"] for lease in leases.held] == [102]
    assert leases.released == ["lease0"]
    # The VM fetches exactly that commit of the public repository (never a branch name) and runs its suite.
    ai_commands = [command for command in vm.commands if "agenticAI" in command]
    assert any(f"git fetch -q origin {SHA} && git checkout -q --detach {SHA}" in command for command in ai_commands)
    assert sorted(row["subject"] for row in ledger.recent() if row["action"] == "ci_passed") == [
        f"ai {SHA[:12]}", f"backend {'b' * 12}", f"frontend {'c' * 12}"]
    assert reports == []                                   # nothing to report when everything passed


def test_a_commit_already_tested_is_not_tested_again(runner):
    ci, leases, vm, heads, _ledger, _reports = runner
    ci.run_pending()
    vm.commands.clear()
    assert ci.run_pending() == []
    assert vm.commands == [] and len(leases.held) == 1      # no lease when nothing is new
    heads[BE.name] = "d" * 40
    assert [result["repository"] for result in ci.run_pending()] == ["backend"]


def test_a_failing_suite_is_recorded_and_reported(runner):
    ci, _leases, vm, _heads, ledger, reports = runner
    vm.exit_codes = {"ci-suite ai": 1}
    results = {result["repository"]: result for result in ci.run_pending()}
    assert results["ai"]["outcome"] == "failed"
    assert "FAILED tests/x.py::test_y - boom" in results["ai"]["failures"]
    assert results["backend"]["outcome"] == "passed"
    [report] = reports
    assert report["repository"] == "ai" and report["sha"] == SHA and report["outcome"] == "failed"
    assert any(row["action"] == "ci_failed" and row["subject"] == f"ai {SHA[:12]}" for row in ledger.recent())
    # The full log is kept on this machine for the owner.
    log = ci.directory / "runs" / f"ai-{SHA[:12]}.log"
    assert "boom" in log.read_text(encoding="utf-8")


def test_a_refused_lease_tests_nothing_and_tries_again_later(runner):
    ci, leases, vm, _heads, ledger, _reports = runner
    leases.refuse = "lab_full"
    assert ci.run_pending() == []
    assert vm.commands == []
    assert ci.refused == "lab_full"
    assert any(row["action"] == "ci_waiting" and "lab_full" in row["reason"] for row in ledger.recent())
    leases.refuse = None
    assert len(ci.run_pending()) == 3                     # nothing was marked tested
    assert ci.refused is None


def test_an_unreachable_vm_is_an_infrastructure_error_not_a_failed_commit(runner):
    ci, leases, vm, _heads, _ledger, reports = runner
    vm.reachable_after = 10**6
    results = ci.run_pending()
    assert {result["outcome"] for result in results} == {"error"}
    assert leases.released == ["lease0"]
    assert reports == []
    vm.reachable_after = 0
    assert {result["outcome"] for result in ci.run_pending()} == {"passed"}   # retried, not marked tested


def test_a_package_manager_failure_on_the_vm_is_retried_not_blamed_on_the_commit(runner):
    """Live 16-17 Dec 2026: the frontend suite's browser step runs the VM's apt, which stopped once on a dpkg lock
    held by unattended-upgrades and once on an Ubuntu mirror in mid-sync. Both commits were recorded as failed and
    never tested again. Such a step now ends the suite as infrastructure (exit 75 with an "infrastructure:" line):
    an error the next pass retries, never the commit's failure, and no failure report."""
    ci, _leases, vm, _heads, ledger, reports = runner
    vm.exit_codes = {"ci-suite frontend": 75}
    vm.outputs = {"ci-suite frontend": ("", "E: Could not get lock /var/lib/dpkg/lock-frontend\n"
                                            "infrastructure: the browser system packages could not be installed")}
    results = {result["repository"]: result for result in ci.run_pending()}
    assert results["frontend"]["outcome"] == "error"
    assert results["ai"]["outcome"] == results["backend"]["outcome"] == "passed"
    assert reports == []
    [row] = [row for row in ledger.recent() if row["subject"] == f"frontend {'c' * 12}"]
    assert row["action"] == "ci_error" and "system packages could not be installed" in row["reason"]
    assert "Could not get lock" in (ci.directory / "runs" / f"frontend-{'c' * 12}.log").read_text(encoding="utf-8")
    vm.exit_codes = {}
    assert [result["repository"] for result in ci.run_pending()] == ["frontend"]   # retried, not marked tested


def test_only_the_infrastructure_exit_with_its_line_is_infrastructure(runner):
    """A suite that happens to exit 75, or prints an "infrastructure:" line and fails, is still the commit's."""
    ci, _leases, vm, _heads, _ledger, _reports = runner
    vm.exit_codes = {"ci-suite ai": 75, "ci-suite backend": 1}
    vm.outputs = {"ci-suite backend": ("infrastructure: a test's own words\n1 failed", "")}
    results = {result["repository"]: result["outcome"] for result in ci.run_pending()}
    assert results == {"ai": "failed", "backend": "failed", "frontend": "passed"}


def _infra_step(tmp_path, command):
    import os
    import subprocess

    script = ("set -euo pipefail\n" + ci_runner.INFRASTRUCTURE_STEP
              + f'janus_infra_step "the packages could not be installed" {command} >/dev/null\n'
              + 'echo "after the step"\n')
    return subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=60,
                          env={**os.environ, "JANUS_INFRA_PAUSE": "0"})


def test_a_package_step_is_tried_three_times_then_reported_as_infrastructure(tmp_path):
    result = _infra_step(tmp_path, "sh -c 'echo try >> tries; exit 100'")
    assert result.returncode == ci_runner.INFRASTRUCTURE_EXIT == 75
    assert result.stderr.splitlines()[-1] == "infrastructure: the packages could not be installed"
    assert "after the step" not in result.stdout
    assert (tmp_path / "tries").read_text().splitlines() == ["try"] * 3


def test_a_package_step_that_succeeds_on_a_later_try_lets_the_suite_go_on(tmp_path):
    result = _infra_step(tmp_path, "sh -c 'echo try >> tries; [ $(wc -l < tries) -ge 2 ]'")
    assert result.returncode == 0 and result.stdout.strip() == "after the step"
    assert (tmp_path / "tries").read_text().splitlines() == ["try"] * 2


def test_the_frontend_suites_browser_packages_step_is_an_infrastructure_step():
    """Only the step whose inputs the commit does not control: the VM's apt through Playwright. Dependency installs
    from the commit's own pins (uv, mix, nimble) stay the commit's: a bad pin must fail, not retry forever."""
    def logical(suite):
        return ci_runner.suite_script(suite).replace("\\\n", "")        # bash joins a line ending in a backslash

    script = logical("frontend")
    [install] = [line for line in script.splitlines() if "playwright install" in line]
    assert install.startswith("janus_infra_step ")
    assert script.index(ci_runner.INFRASTRUCTURE_STEP) < script.index(install)
    for suite in ("ai", "backend", "frontend"):
        lines = logical(suite).splitlines()
        assert not [line for line in lines if line.startswith("janus_infra_step ") and "playwright" not in line]


def test_the_vm_waits_until_ssh_answers(runner):
    ci, _leases, vm, _heads, _ledger, _reports = runner
    vm.reachable_after = 3
    assert {result["outcome"] for result in ci.run_pending()} == {"passed"}


def test_an_unreadable_github_head_skips_that_repository(runner):
    ci, _leases, _vm, heads, _ledger, _reports = runner

    def head(name):
        if name == BE.name:
            raise OSError("GitHub unreachable")
        return heads[name]

    ci.head = head
    assert [result["repository"] for result in ci.run_pending()] == ["ai", "frontend"]


@pytest.mark.parametrize("sha", ["main", "a" * 39, "A" * 40, "$(reboot)", "a" * 40 + ";x"])
def test_only_a_full_commit_hash_ever_reaches_the_vm(runner, sha):
    ci, _leases, vm, heads, _ledger, _reports = runner
    heads[AI.name] = sha
    results = {result["repository"]: result for result in ci.run_pending()}
    assert "ai" not in results
    assert not any(sha in command for command in vm.commands)


def test_the_state_survives_a_restart(runner, tmp_path):
    ci, leases, vm, heads, ledger, reports = runner
    ci.run_pending()
    again = CiRunner(tmp_path / "ci", vmid=CI_VMID, repositories=[AI, BE, FE], leases=leases, ledger=ledger,
                     head=lambda name: heads[name], remote=vm, report=reports.append, sleep=lambda seconds: None)
    assert again.run_pending() == []
    state = json.loads((tmp_path / "ci" / "state.json").read_text(encoding="utf-8"))
    assert state["ai"]["sha"] == SHA and state["ai"]["outcome"] == "passed"


def test_paused_automation_runs_no_ci(runner):
    ci, leases, vm, _heads, ledger, _reports = runner
    ledger.pause(by="alice", reason="test")
    assert ci.run_pending() == []
    assert leases.held == [] and vm.commands == []


def test_the_suite_scripts_never_hold_a_credential():
    for suite in ("ai", "backend", "frontend"):
        script = ci_runner.suite_script(suite)
        lowered = script.lower()
        assert "token=" not in lowered.replace("itsm_internal_job_token=ci-fixture", "")
        assert "password=" not in lowered.replace("surrealdb_password=ci-fixture", "")
        assert "git push" not in lowered and "deploy" not in lowered


def test_main_head_comes_from_git_not_the_rate_limited_api(monkeypatch):
    """Live, 3 Dec 2026: GitHub's anonymous API answered 403 rate limit exceeded (60 an hour per address, shared
    with every other reader on this machine). git ls-remote over HTTPS reads the same ref without that limit."""
    calls = []

    class Done:
        returncode = 0
        stdout = "a" * 40 + "\trefs/heads/main\n"
        stderr = ""

    def run(argv, **kwargs):
        calls.append(argv)
        return Done()

    monkeypatch.setattr(ci_runner.subprocess, "run", run)
    assert ci_runner.github_head("Xenosians/agenticAI") == "a" * 40
    assert calls == [["git", "ls-remote", "--exit-code", "https://github.com/Xenosians/agenticAI.git",
                      "refs/heads/main"]]


def test_an_unreadable_head_raises_so_the_repository_is_skipped(monkeypatch):
    class Failed:
        returncode = 128
        stdout = ""
        stderr = "fatal: unable to access"

    monkeypatch.setattr(ci_runner.subprocess, "run", lambda argv, **kwargs: Failed())
    with pytest.raises(OSError):
        ci_runner.github_head("Xenosians/agenticAI")


# ---- why SSH failed (live 3 Dec 2026: a changed host key was reported as "did not answer SSH" for 4 hours) ---

class Refusing:
    """The VM answers, but SSH refuses with the given error text on every probe."""

    def __init__(self, stderr):
        self.stderr, self.commands = stderr, []

    def __call__(self, command, *, timeout):
        self.commands.append(command)
        return 255, "", self.stderr


CHANGED_KEY = ("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
               "@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\n"
               "Host key verification failed.")


def test_a_changed_host_key_is_reported_as_such_and_stops_waiting_at_once(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    leases, vm = Leases(), Refusing(CHANGED_KEY)
    ci = CiRunner(tmp_path / "ci", vmid=CI_VMID, repositories=[AI], leases=leases, ledger=ledger,
                  head=lambda name: SHA, remote=vm, sleep=lambda seconds: None)
    [result] = ci.run_pending()
    assert result["outcome"] == "error"
    assert result["failures"] == ["the ci-build VM's SSH host key changed; it is not trusted until it is pinned again"]
    assert len(vm.commands) <= 2                       # not 60 probes against a key that will never match
    assert leases.released == ["lease0"]
    row = ledger.recent()[0]
    assert row["action"] == "ci_error" and "host key changed" in row["reason"]


def test_an_unanswering_vm_is_still_reported_as_not_answering(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    vm = Refusing("ssh: connect to host 10.250.0.101 port 22: Connection timed out")
    ci = CiRunner(tmp_path / "ci", vmid=CI_VMID, repositories=[AI], leases=Leases(), ledger=ledger,
                  head=lambda name: SHA, remote=vm, sleep=lambda seconds: None)
    [result] = ci.run_pending()
    assert result["failures"] == ["the ci-build VM did not answer SSH"]


def test_a_refused_login_is_reported_as_refused(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    vm = Refusing("ubuntu@10.250.0.101: Permission denied (publickey).")
    ci = CiRunner(tmp_path / "ci", vmid=CI_VMID, repositories=[AI], leases=Leases(), ledger=ledger,
                  head=lambda name: SHA, remote=vm, sleep=lambda seconds: None)
    [result] = ci.run_pending()
    assert result["failures"] == ["the ci-build VM refused Janus's key"]


# ---- the lab comes from the machine profile (owner, 4 Dec 2026: no machine values in code) ---------------------

def test_the_ci_vm_and_repositories_come_from_the_machine_profile_not_the_code(tmp_path):
    """Owner, 4 Dec 2026 (answer ~13:45): machine values live in the profile's automation block; the code names no
    VM, address or repository of the owner's lab."""
    import inspect

    source = inspect.getsource(ci_runner)
    assert "Xenosians" not in source and "10.77." not in source
    assert not hasattr(ci_runner, "REPOSITORIES") and not hasattr(ci_runner, "CI_VMID")
    ledger, leases, vm = AutomationLedger(tmp_path / "automation"), Leases(), Vm()
    repositories = ci_runner.repositories_from({"ai": "Example/agentic-ai", "frontend": "Example/agentic-frontend"})
    assert [(r.key, r.name, r.suite) for r in repositories] == [
        ("ai", "Example/agentic-ai", "ai"), ("frontend", "Example/agentic-frontend", "frontend")]
    ci = CiRunner(tmp_path / "ci", vmid=117, repositories=repositories, leases=leases, ledger=ledger,
                  head=lambda name: SHA, remote=vm, sleep=lambda seconds: None)
    assert [result["outcome"] for result in ci.run_pending()] == ["passed", "passed"]
    assert [lease["vmid"] for lease in leases.held] == [117]


def test_a_checkout_lands_where_its_suite_runs_whatever_the_repository_is_called(tmp_path):
    """The suite scripts work in fixed folders (~/ci/src/agenticAI ...); a profile may name the repository anything."""
    [repository] = ci_runner.repositories_from({"backend": "Example/janus-be"})
    script = ci_runner.checkout_script(repository, SHA)
    assert '"$HOME/ci/src/agenticBackend"' in script and "https://github.com/Example/janus-be.git" in script
    assert 'cd "$HOME/ci/src/agenticBackend"' in ci_runner.suite_script("backend")


def test_the_ai_suite_reads_its_sibling_repositories_from_the_ci_workspace():
    """Live 5 Dec 2026: every AI pass on the ci-build VM failed the same 35 tests (test_cross_repo_acceptance.py,
    "Cannot read canonical public contract: /home/ubuntu/ci/agenticBackend/..."): the acceptance script looks for
    the backend beside its own resolved path, where the VM has none. The suite names the workspace checkouts, as
    the GitHub lane's layout provides them."""
    script = ci_runner.suite_script("ai")
    assert 'export ACCEPTANCE_BACKEND_REPO="$root/agenticBackend/itsm_backend"' in script
    assert 'export ACCEPTANCE_FRONTEND_REPO="$root/agenticFrontend"' in script
    assert script.index("ACCEPTANCE_BACKEND_REPO") < script.index("-m pytest")



def _chunk_tree(tmp_path, codes):
    """A fake checkout: five test files and a .venv python that records each pytest call and exits with a code."""
    import os
    import stat

    for relative in ("tests/unit/test_top.py", "tests/unit/agent/test_a.py", "tests/unit/learning/test_l.py",
                     "tests/unit/learning/training/test_t.py", "tests/unit/learning/continual/automation/test_c.py",
                     "tests/unit/learning/helpers.py", "tests/unit/learning/__pycache__/test_x.cpython-312.pyc"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("", encoding="utf-8")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    cases = "".join(f'  *{marker}*) exit {code} ;;\n' for marker, code in codes.items())
    python.write_text('#!/usr/bin/env bash\necho "$*" >> calls.log\ncase "$*" in\n' + cases + "esac\nexit 0\n",
                      encoding="utf-8")
    python.chmod(python.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return os.environ.copy()


def _run_chunks(tmp_path, codes, files_per_chunk=2):
    import subprocess

    env = _chunk_tree(tmp_path, codes)
    script = "set -euo pipefail\n" + ci_runner.ai_chunked_pytest(files_per_chunk)
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=60)
    calls = (tmp_path / "calls.log").read_text(encoding="utf-8").splitlines()
    return result, [call.removeprefix("-m pytest -p no:cacheprovider -q -rfE ") for call in calls]


def test_the_ai_suite_runs_in_bounded_chunks_of_test_files_one_process_each(tmp_path):
    """Live 5 Dec 2026: the ci-build VM (1.4 GB, no swap) killed the single pytest process of the whole AI suite
    (exit 137: 93b852f at 27%, 1adad36 after 167 s). The test files now run in sorted chunks of a bounded size,
    each in its own process, so the memory one chunk built up is returned before the next starts."""
    result, calls = _run_chunks(tmp_path, {})
    assert result.returncode == 0, result.stderr
    assert calls == ["tests/unit/agent/test_a.py tests/unit/learning/continual/automation/test_c.py",
                     "tests/unit/learning/test_l.py tests/unit/learning/training/test_t.py",
                     "tests/unit/test_top.py"]
    script = ci_runner.suite_script("ai")
    assert ci_runner.ai_chunked_pytest(ci_runner.AI_CHUNK_FILES) in script
    assert "-rfE tests/unit\n" not in script  # never one process for the whole suite


def test_a_failing_or_killed_chunk_fails_the_suite_but_every_other_chunk_still_runs(tmp_path):
    result, calls = _run_chunks(tmp_path, {"test_c": 137, "training": 1})
    assert result.returncode == 1
    assert len(calls) == 3  # nothing was skipped after the failures
    lines = result.stdout.splitlines()
    assert any("failed" in line and "killed: out of memory?" in line and "tests/unit/agent/test_a.py" in line
               for line in lines)  # the runner keeps lines containing "failed" as failure lines
    assert lines[-1] == "2 of 3 test chunks failed"


def test_a_chunk_that_collects_no_tests_is_not_a_failure(tmp_path):
    result, _calls = _run_chunks(tmp_path, {"test_top": 5})
    assert result.returncode == 0


# ---- scans reuse the CI lease (SRS 2.0 NFR-047) ------------------------------------------------------------

def _runner_with_scan(tmp_path, scan, vm=None):
    ledger = AutomationLedger(tmp_path / "automation")
    leases, vm = Leases(), vm or Vm()
    heads = {AI.name: SHA}
    ci = CiRunner(tmp_path / "ci", vmid=CI_VMID, repositories=[AI], leases=leases, ledger=ledger,
                  head=lambda name: heads[name], remote=vm, sleep=lambda seconds: None, lab_scan=scan)
    return ci, leases


def test_the_lab_scan_runs_inside_the_ci_lease_before_the_vm_is_stopped(tmp_path):
    calls = []
    ci, leases = None, None

    def scan(lease):
        calls.append((lease["id"], lease["vmid"], list(leases.released)))
        return {"outcome": "done"}

    ci, leases = _runner_with_scan(tmp_path, scan)
    results = ci.run_pending()
    assert [(result["repository"], result["outcome"]) for result in results] == [("ai", "passed")]  # CI's own only
    assert calls == [("lease0", 102, [])]                 # in the lease, while the VM still runs
    assert leases.released == ["lease0"]


def test_a_failing_lab_scan_never_changes_the_ci_results_or_keeps_the_vm_running(tmp_path):
    def scan(lease):
        raise RuntimeError("Kali exploded")

    ci, leases = _runner_with_scan(tmp_path, scan)
    assert [result["outcome"] for result in ci.run_pending()] == ["passed"]
    assert leases.released == ["lease0"]


def test_a_vm_that_never_answered_gets_no_lab_scan(tmp_path):
    calls = []
    ci, leases = _runner_with_scan(tmp_path, lambda lease: calls.append(lease), vm=Vm(reachable_after=10**6))
    assert [result["outcome"] for result in ci.run_pending()] == ["error"]
    assert calls == [] and leases.released == ["lease0"]
