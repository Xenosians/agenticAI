"""Snyk act-upon, slice 2 (owner, 6 Dec 2026: "the local LLM should be able to understand snyk report and act upon it
with automation"): the triage's upgrade lines are proven on the ci-build VM, inside the CI pass's lease, after the
repository's own suite passed. The VM installs exactly the fixed version into the suite's venv, runs the same chunked
suite, and puts the venv back. Nothing is committed, pushed, branched or deployed: a candidate that passed is shown
as ready to upgrade."""
import json

import pytest

from learning.continual.automation.ledger import AutomationLedger
from services.ci_runner import CiRunner, Repository
from services.snyk_candidates import (SnykCandidates, candidate_script, choose_candidate, pin_bump_script,
                                      requirement_lines)

AI = Repository(key="ai", name="Xenosians/agenticAI", suite="ai")
BE = Repository(key="backend", name="Xenosians/agenticBackend", suite="backend")
SHA = "a" * 40
PLAN = [
    {"package": "pypdf", "version": "6.21.4", "to": "7.1.1", "action": "upgrade", "severity": "high", "advisories": 9},
    {"package": "pydantic", "version": "2.13.5", "to": "2.14.2", "action": "upgrade", "severity": "medium"},
    {"package": "accelerate", "version": "1.16.0", "to": None, "action": "no_fix", "severity": "high"},
    {"package": "urllib3", "version": "2.2.0", "to": "2.5.0", "action": "transitive", "severity": "high"},
]
PINS = {"pypdf": "pypdf>=6.9.1,<7", "pydantic": "pydantic==2.13.5"}


def triage_file(tmp_path, plan=PLAN, sha=SHA, complete=True):
    folder = tmp_path / "snyk" / "triage"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ai.json").write_text(json.dumps({"sha": sha, "complete": complete, "code": [], "dependencies": plan}),
                                    encoding="utf-8")
    return tmp_path / "snyk"


NOW = 1_796_000_000.0


@pytest.fixture
def clock():
    return [NOW]


@pytest.fixture
def candidates(tmp_path, clock):
    ledger = AutomationLedger(tmp_path / "automation")
    return SnykCandidates(triage_file(tmp_path), ledger=ledger, pins=lambda repository: PINS,
                          clock=lambda: clock[0]), ledger


# ---- which line is a candidate: trusted rules only ---------------------------------------------------------------

def test_the_worst_direct_upgrade_is_chosen_and_nothing_else_ever_is():
    assert choose_candidate(PLAN, PINS, tested=set()) == {
        "package": "pypdf", "from": "6.21.4", "to": "7.1.1", "severity": "high"}
    # A transitive, an unfixed or an unpinned package is never a candidate.
    assert choose_candidate(PLAN[2:], PINS, tested=set()) is None
    assert choose_candidate(PLAN, {"pydantic": "pydantic==2.13.5"}, tested=set())["package"] == "pydantic"
    # One already proven at this commit is not run again; the next one is.
    assert choose_candidate(PLAN, PINS, tested={("pypdf", "7.1.1")})["package"] == "pydantic"


@pytest.mark.parametrize("line", [
    {"package": "pypdf; rm -rf /", "version": "6.21.4", "to": "7.1.1", "action": "upgrade", "severity": "high"},
    {"package": "pypdf", "version": "6.21.4", "to": "7.1.1 --index-url http://evil", "action": "upgrade",
     "severity": "high"},
    {"package": "pypdf", "version": "7.1.1", "to": "7.1.1", "action": "upgrade", "severity": "high"},   # not newer
    {"package": "pypdf", "version": "6.21.4", "to": "6.0.0", "action": "upgrade", "severity": "high"},  # older
])
def test_a_line_that_is_not_a_plain_newer_version_of_a_plain_name_is_refused(line):
    assert choose_candidate([line], {"pypdf; rm -rf /": "x", "pypdf": "pypdf"}, tested=set()) is None


def test_the_script_installs_exactly_that_version_runs_the_suite_and_restores_the_venv():
    import subprocess

    script = candidate_script(AI, {"package": "pypdf", "from": "6.21.4", "to": "7.1.1"})
    assert "uv pip install -q --python .venv/bin/python 'pypdf==7.1.1'" in script
    # The restore is registered before the install: the exact previous version back, then the suite's own installs,
    # then a count of what still differs from the venv as it was.
    restore = script.index("restore() {")
    assert restore < script.index("trap restore EXIT") < script.index("'pypdf==7.1.1'") < script.index("pytest")
    body = script[restore:script.index("trap restore EXIT")]
    assert '"pypdf==$before"' in body and "-r requirements-dev.txt -r requirements-control.txt trl==1.12.0" in body
    assert "venv differences after restore" in body
    # A venv already at or above the version is not proven again.
    assert script.index("already at or above 7.1.1") < script.index("trap restore EXIT")
    # Same environment as the CI suite, and nothing that writes the repository or leaves the VM.
    assert 'cd "$HOME/ci/src/agenticAI"' in script and "ACCEPTANCE_BACKEND_REPO" in script
    assert "git commit" not in script and "git push" not in script and "requirements.txt >" not in script
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
    with pytest.raises(ValueError):
        candidate_script(BE, {"package": "phoenix", "from": "1.8.13", "to": "1.8.17"})   # only the Python suite


def test_the_pins_are_the_packages_a_requirement_file_names_not_its_options_or_comments():
    text = "-r requirements.txt\n# pypdf is used for PDFs\npypdf>=6.9.1,<7  # bounded\ntorch\n\npydantic[email]==2.13.5\n"
    assert requirement_lines(text) == {"pypdf": "pypdf>=6.9.1,<7", "torch": "torch",
                                       "pydantic": "pydantic[email]==2.13.5"}


def test_exact_pins_of_the_package_are_bumped_in_the_checkout_and_nothing_else(tmp_path):
    """Live 6 Dec 2026: pydantic 2.14.2 failed its proof only because requirements-control.txt pins pydantic==2.13.5
    exactly and a test checks that pin against the installed version. The proof now tests what would be committed:
    every exact pin of the package bumped (extras kept); a range, a longer name sharing the prefix and other
    packages stay as they are."""
    import subprocess

    (tmp_path / "requirements-control.txt").write_text("pydantic==2.13.5\nwebsockets==16.0\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("pydantic>=2\npydantic-settings==2.13.5\npydantic[email]==2.13.5  # x\n",
                                               encoding="utf-8")
    (tmp_path / "requirements-container.constraints").write_text("pydantic==2.13.5\n", encoding="utf-8")
    script = pin_bump_script({"package": "pydantic", "from": "2.13.5", "to": "2.14.2"})
    done = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "requirements-control.txt").read_text() == "pydantic==2.14.2\nwebsockets==16.0\n"
    assert (tmp_path / "requirements.txt").read_text() == (
        "pydantic>=2\npydantic-settings==2.13.5\npydantic[email]==2.14.2  # x\n")
    assert (tmp_path / "requirements-container.constraints").read_text() == "pydantic==2.14.2\n"
    assert "pins bumped: requirements-container.constraints requirements-control.txt requirements.txt" in done.stdout


def test_the_bumped_pins_are_put_back_when_the_run_ends():
    script = candidate_script(AI, {"package": "pydantic", "from": "2.13.5", "to": "2.14.2"})
    restore = script[script.index("restore() {"):script.index("trap restore EXIT")]
    assert "git checkout -q -- 'requirements*'" in restore
    assert restore.index("git checkout") < restore.index("pydantic==$before")       # files first, then the venv
    assert script.index("trap restore EXIT") < script.index("pins bumped") < script.index("'pydantic==2.14.2'")


# ---- one run: recorded, ledgered, never repeated -----------------------------------------------------------------

class Vm:
    """The ci-build VM: the SSH probe and checkouts succeed; a suite (or a candidate's suite) exits with ``code``."""

    OUTPUT = {0: "before: pypdf 6.21.4\ninstalled: 7.1.1\n4012 passed\nJANUS_CANDIDATE_RESTORE\n"
                 "venv differences after restore: 0",
              1: "FAILED tests/unit/services/test_dataset_documents.py::test_pdf - boom\n1 failed\n"
                 "1 of 81 test chunks failed\nJANUS_CANDIDATE_RESTORE\nvenv differences after restore: 0",
              3: "before: pypdf 6.21.4\n  x No solution found when resolving dependencies:\n"
                 "  Because you require pypdf==7.1.1 and pypdf<7, we can conclude that your requirements are "
                 "unsatisfiable.\nthe candidate pypdf==7.1.1 could not be installed\nJANUS_CANDIDATE_RESTORE\n"
                 "venv differences after restore: 0",
              4: "before: pypdf 7.1.1\npypdf 7.1.1 is already at or above 7.1.1"}

    def __init__(self, code=0):
        self.code, self.commands = code, []

    def __call__(self, command, *, timeout, input=None):
        if command == "true" or command.startswith("# checkout"):
            return 0, "", ""
        self.commands.append(command)
        return self.code, self.OUTPUT.get(self.code, "killed"), ""


def test_a_passing_candidate_is_recorded_as_ready_to_upgrade(candidates, clock):
    proof, ledger = candidates
    vm = Vm()
    result = proof.run(vm, AI, SHA)
    assert result["outcome"] == "passed" and result["package"] == "pypdf" and result["to"] == "7.1.1"
    assert result["restore_differences"] == 0
    assert len(vm.commands) == 1 and "pypdf==7.1.1" in vm.commands[0]
    assert proof.ready("ai") == [{"package": "pypdf", "from": "6.21.4", "to": "7.1.1", "sha": SHA}]
    row = ledger.recent()[0]
    assert row["action"] == "snyk_candidate_passed" and row["subject"] == "ai pypdf 6.21.4 -> 7.1.1"
    # The next pass proves the next candidate, even at a later commit; a proven one is not run again that week.
    assert proof.run(Vm(), AI, "c" * 40)["package"] == "pydantic"
    assert proof.run(Vm(), AI, "c" * 40) is None
    clock[0] += 8 * 24 * 3600
    assert proof.run(Vm(), AI, "d" * 40)["package"] == "pypdf"                # a week later: proven again


def test_a_failure_from_the_earlier_proof_method_is_tried_again_and_a_pass_is_kept(tmp_path, clock):
    """Runs recorded before exact pins were bumped (no "proof" field): their failures may be the method's, so they
    are proven again; their passes stand."""
    import json

    ledger = AutomationLedger(tmp_path / "automation")
    folder = triage_file(tmp_path)
    (folder / "candidates").mkdir()
    stamp = "2026-12-06T06:39:29Z"
    (folder / "candidates" / "ai.json").write_text(json.dumps({"runs": [
        {"package": "pypdf", "from": "6.21.4", "to": "7.1.1", "sha": SHA, "outcome": "passed", "finished_at": stamp},
        {"package": "pydantic", "from": "2.13.5", "to": "2.14.2", "sha": SHA, "outcome": "failed",
         "finished_at": stamp}]}), encoding="utf-8")
    from datetime import datetime, timezone

    clock[0] = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc).timestamp()
    proof = SnykCandidates(folder, ledger=ledger, pins=lambda r: PINS, clock=lambda: clock[0])
    run = proof.run(Vm(), AI, "c" * 40)
    assert run["package"] == "pydantic" and run["proof"] == 2


def test_a_failing_candidate_keeps_its_failure_lines_and_is_not_ready(candidates):
    proof, ledger = candidates
    result = proof.run(Vm(code=1), AI, SHA)
    assert result["outcome"] == "failed" and result["failures"] == [
        "FAILED tests/unit/services/test_dataset_documents.py::test_pdf - boom", "1 failed",
        "1 of 81 test chunks failed"]
    assert proof.ready("ai") == []
    row = ledger.recent()[0]
    assert row["action"] == "snyk_candidate_failed" and "the pin stays" in row["reason"]


def test_a_candidate_the_resolver_refuses_says_why(candidates):
    proof, ledger = candidates
    result = proof.run(Vm(code=3), AI, SHA)
    assert result["outcome"] == "failed"
    assert any("pypdf<7" in line for line in result["failures"])               # the project's own pin conflicts
    assert "could not be installed" in ledger.recent()[0]["reason"]


def test_a_venv_already_at_the_version_needs_no_proof_and_no_ledger_row(candidates):
    proof, ledger = candidates
    assert proof.run(Vm(code=4), AI, SHA)["outcome"] == "not_needed"
    assert ledger.recent() == [] and proof.ready("ai") == []
    assert proof.run(Vm(), AI, SHA)["package"] == "pydantic"                  # moves on to the next one


@pytest.mark.parametrize("code", [255, 2, 137])
def test_a_vm_that_stops_answering_or_a_killed_run_is_not_a_verdict_and_is_tried_again(candidates, code):
    proof, ledger = candidates
    assert proof.run(Vm(code=code), AI, SHA)["outcome"] == "error"
    assert ledger.recent() == []
    assert proof.run(Vm(), AI, SHA)["package"] == "pypdf"                      # not marked tested


def test_only_a_finished_triage_is_acted_on_and_a_bumped_pin_is_no_longer_ready(tmp_path, clock):
    ledger = AutomationLedger(tmp_path / "automation")
    unfinished = SnykCandidates(triage_file(tmp_path / "b", complete=False), ledger=ledger, pins=lambda r: PINS)
    assert unfinished.run(Vm(), AI, SHA) is None
    # A triage of an earlier commit is still the newest plan: its candidates are proven at the tested commit.
    earlier = SnykCandidates(triage_file(tmp_path / "a", sha="b" * 40), ledger=ledger, pins=lambda r: PINS)
    assert earlier.run(Vm(), AI, SHA)["outcome"] == "passed"
    assert [item["package"] for item in earlier.ready("ai")] == ["pypdf"]
    # Once the pin is bumped, the next triage no longer lists the upgrade, and it is not shown as ready any more.
    triage_file(tmp_path / "a", plan=PLAN[1:])
    assert earlier.ready("ai") == []


@pytest.mark.parametrize("pins,ready", [
    ({"pypdf": "pypdf>=7.1.1,<8"}, False),          # live 6 Dec 2026: bumped at 2a406ba, still listed until re-triage
    ({"pypdf": "pypdf==7.1.1"}, False),
    ({"pypdf": "pypdf==7.2"}, False),
    ({"pypdf": "pypdf>=6.9.1,<7"}, True),           # the old range still admits the vulnerable version
    ({"pypdf": "pypdf"}, True),
    ({}, True),                                     # not pinned here at all: the run's record stands
])
def test_a_candidate_whose_committed_pins_already_require_the_fix_is_not_ready(tmp_path, clock, pins, ready):
    """The triage is refreshed only by the next Snyk scan; until then a pin bump already committed must not keep the
    candidate on the owner's ready list. Read from the committed requirement lines only."""
    ledger = AutomationLedger(tmp_path / "automation")
    proof = SnykCandidates(triage_file(tmp_path), ledger=ledger, pins=lambda r: PINS, clock=lambda: clock[0])
    proof.run(Vm(), AI, SHA)
    proof.pins = lambda repository: pins
    assert [item["package"] for item in proof.ready("ai")] == (["pypdf"] if ready else [])


def test_a_paused_owner_runs_no_candidate(candidates):
    proof, ledger = candidates
    ledger.pause(by="owner", reason="test")
    vm = Vm()
    assert proof.run(vm, AI, SHA) is None and vm.commands == []


# ---- inside the CI pass ------------------------------------------------------------------------------------------

class Leases:
    def __init__(self):
        self.held, self.released = [], []

    def acquire(self, vmid, *, purpose, minutes):
        self.held.append(purpose)
        return {"id": "lease0"}

    def release(self, lease_id, *, reason="task finished"):
        self.released.append(lease_id)


class Proof:
    def __init__(self):
        self.runs = []

    def run(self, remote, repository, sha):
        self.runs.append((repository.key, sha))
        return {"outcome": "passed"}


def test_the_ci_pass_proves_one_candidate_after_a_passing_suite_inside_its_lease(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    leases, proof = Leases(), Proof()
    vm = Vm()
    ci = CiRunner(tmp_path / "ci", vmid=102, repositories=[AI], leases=leases, ledger=ledger,
                  head=lambda name: SHA, remote=lambda command, *, timeout, input=None: vm(command, timeout=timeout),
                  sleep=lambda seconds: None, candidates=proof)
    [result] = ci.run_pending()
    assert result["outcome"] == "passed" and result["candidate"] == {"outcome": "passed"}
    assert proof.runs == [("ai", SHA)] and leases.released == ["lease0"]       # inside the lease, released after


def test_a_failing_suite_proves_no_candidate(tmp_path):
    ledger = AutomationLedger(tmp_path / "automation")
    proof = Proof()
    vm = Vm(code=1)
    ci = CiRunner(tmp_path / "ci", vmid=102, repositories=[AI], leases=Leases(), ledger=ledger,
                  head=lambda name: SHA, remote=lambda command, *, timeout, input=None: vm(command, timeout=timeout),
                  sleep=lambda seconds: None, candidates=proof)
    [result] = ci.run_pending()
    assert result["outcome"] == "failed" and proof.runs == []
