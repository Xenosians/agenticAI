"""Snyk act-upon, slice 2: the triage's upgrade lines proven on the ci-build VM (owner, 6 Dec 2026: "the local LLM
should be able to understand snyk report and act upon it with automation (again this is just my proxmox and or
machine case)").

Owner-only, inside the CI pass's existing lease, after a repository's own suite passed at a commit:

1. trusted code picks ONE candidate from the newest finished triage (``choose_candidate``): an ``upgrade`` line of a
   package the repository pins directly, to a plain version newer than the installed one, worst severity first, not
   proven in the last week. The triage is usually of an earlier commit (it runs while idle, after the scan); the
   proof is of the commit the CI just tested;
2. the VM bumps the checkout's exact pins of the package (what the pin-bump commit would change), installs exactly
   that version into the suite's own venv and runs the same chunked suite; on exit it puts the files back, puts
   the package back at its exact previous version, reruns the suite's own install lines and reports how many
   installed packages still differ from before (``candidate_script``). A venv already at or above the version
   needs no proof;
3. the outcome is kept per repository (``<snyk>/candidates/<repo>.json``) and written to the ledger
   (``snyk_candidate_passed`` / ``snyk_candidate_failed``). A VM that stops answering is no verdict and is tried again.

Nothing is committed, pushed, branched or deployed here: a candidate that passed is shown as ready to upgrade until
the pin is bumped in an ordinary gated commit (direction note, "Snyk act-upon, slice 2").
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
import uuid

from services.ci_runner import _ENV, _SUITES, AI_CHUNK_FILES, SHA, ai_chunked_pytest
from services.snyk_summary import SEVERITIES

CANDIDATE_TIMEOUT_SECONDS = 3600
MAX_FAILURE_LINES = 30
RETRY_SECONDS = 7 * 24 * 3600          # a proven (or failed) candidate is not run again within a week
# 2: the checkout's exact pins of the package are bumped too, so the proof tests what would be committed (live 6 Dec
# 2026: pydantic 2.14.2 failed only on a test comparing requirements-control.txt's exact pin with the installed one).
# A failure recorded by an earlier proof is tried again; a pass stands.
PROOF_VERSION = 2
NOT_NEEDED_EXIT = 4                    # the venv already holds the version or a newer one
INSTALL_FAILED_EXIT = 3
_PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}")
_VERSION = re.compile(r"\d+(?:\.\d+){0,3}(?:(?:a|b|rc|post|dev)\d+)?")
_RESTORE = "JANUS_CANDIDATE_RESTORE"
# The suites a candidate can be proven in: the Python one, whose venv the CI suite builds.
_REQUIREMENTS = {"ai": "-r requirements-dev.txt -r requirements-control.txt"}
_INSTALL = "uv pip install -q --python .venv/bin/python"


def _suite_setup(suite: str) -> tuple[str, str]:
    """The suite's own script split at its install lines: (its venv install lines, the rest of its set-up), so a
    candidate runs with exactly the CI suite's environment and the restore reinstalls exactly what the suite does."""
    script = _SUITES[suite].split(ai_chunked_pytest(AI_CHUNK_FILES))[0]
    lines = script.splitlines()
    installs = [line for line in lines if line.startswith(_INSTALL)]
    rest = [line for line in lines if not line.startswith(_INSTALL) and "uv venv" not in line]
    return "\n".join(installs), "\n".join(rest)


def _version(text: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", str(text))[:4])


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def choose_candidate(plan: list[dict], pins: dict[str, str], *, tested: set[tuple[str, str]]) -> dict | None:
    """The worst ``upgrade`` line of a directly pinned package, to a plain newer version, not proven yet; or None."""
    order = {severity: index for index, severity in enumerate(SEVERITIES)}
    pinned = {_normalized(name) for name in pins}
    choices = []
    for line in plan:
        if not isinstance(line, dict) or line.get("action") != "upgrade":
            continue
        package, installed, target = str(line.get("package") or ""), str(line.get("version") or ""), \
            str(line.get("to") or "")
        if not (_PACKAGE.fullmatch(package) and _VERSION.fullmatch(installed) and _VERSION.fullmatch(target)):
            continue
        if _normalized(package) not in pinned or _version(target) <= _version(installed):
            continue
        if (package, target) in tested:
            continue
        choices.append((order.get(line.get("severity"), len(order)), package,
                        {"package": package, "from": installed, "to": target, "severity": line.get("severity")}))
    return min(choices, key=lambda item: item[:2])[2] if choices else None


def _version_pattern(version: str) -> str:
    return version.replace(".", "\\.")


def pin_bump_script(candidate: dict) -> str:
    """Bash, run in the checkout, that bumps every exact pin of the package at its installed version to the fixed
    version in the requirement and constraint files, and prints which files changed. Extras and comments are kept;
    ranges, other versions, other packages and longer names sharing the prefix stay. No value comes from a model."""
    package, installed, target = candidate["package"], candidate["from"], candidate["to"]
    if not (_PACKAGE.fullmatch(package) and _VERSION.fullmatch(installed) and _VERSION.fullmatch(target)):
        raise ValueError("a candidate is one plain package name and plain versions")
    name = re.sub(r"[-_.]", "[-_.]", package)          # pip names compare case-insensitively, - _ . alike
    expression = (f"s/^([[:space:]]*{name}(\\[[^]]*\\])?[[:space:]]*)==[[:space:]]*{_version_pattern(installed)}"
                  f"([[:space:]]*(#.*)?)$/\\1=={target}\\3/I")
    return f"""janus_bumped=""
for f in $(ls -1 requirements* 2>/dev/null | LC_ALL=C sort); do
  case "$f" in *.txt|*.constraints) ;; *) continue ;; esac
  cp "$f" "$f.janus-before" && sed -i -E '{expression}' "$f"
  cmp -s "$f" "$f.janus-before" || janus_bumped="$janus_bumped $f"
  rm -f "$f.janus-before"
done
echo "pins bumped:${{janus_bumped:- none}}"
"""


def candidate_script(repository, candidate: dict) -> str:
    """The fixed bash that proves one candidate in the suite's checkout; no value in it comes from a model."""
    requirements = _REQUIREMENTS.get(repository.suite)
    if requirements is None:
        raise ValueError("candidates are proven only in a Python suite")
    package, target = candidate["package"], candidate["to"]
    if not (_PACKAGE.fullmatch(package) and _VERSION.fullmatch(target)):
        raise ValueError("a candidate is one plain package name and one plain version")
    installs, setup = _suite_setup(repository.suite)
    if requirements not in installs:
        raise ValueError("the suite no longer installs its requirement set as expected")
    # Both parts are fully matched above, so they are safe inside single quotes and Python string literals.
    reinstall = "; ".join(f"{line} >/dev/null 2>&1" for line in installs.splitlines())
    version = (".venv/bin/python -c 'import importlib.metadata as m; print(m.version(\"" + package + "\"))' "
               "2>/dev/null || echo none")
    at_least = ("'import re, sys; v = lambda s: tuple(int(x) for x in re.findall(r\"[0-9]+\", s)[:4]); "
                "sys.exit(0 if v(sys.argv[1]) >= v(sys.argv[2]) else 1)'")
    return f"""set -uo pipefail
{_ENV}
{setup}
[ -x .venv/bin/python ] || {{ echo "the suite's venv is missing"; exit 2; }}
frozen="$(mktemp)"; uv pip freeze --python .venv/bin/python >"$frozen" 2>/dev/null
before="$({version})"
echo "before: {package} $before"
if .venv/bin/python -c {at_least} "$before" '{target}'; then echo "{package} $before is already at or above {target}"; rm -f "$frozen"; exit {NOT_NEEDED_EXIT}; fi
restore() {{
  echo "{_RESTORE}"
  git checkout -q -- 'requirements*' 2>/dev/null || true
  if [ "$before" = none ]; then {_INSTALL.replace(" install -q", " uninstall -q")} '{package}' >/dev/null 2>&1; else {_INSTALL} "{package}==$before" >/dev/null 2>&1; fi
  {reinstall}
  echo "venv differences after restore: $(uv pip freeze --python .venv/bin/python 2>/dev/null | diff - "$frozen" | grep -c '^[<>]')"
  rm -f "$frozen"
}}
trap restore EXIT
{pin_bump_script(candidate)}{_INSTALL} '{package}=={target}' 2>&1 | tail -n 8 || {{ echo "the candidate {package}=={target} could not be installed"; exit {INSTALL_FAILED_EXIT}; }}
echo "installed: $({version})"
{ai_chunked_pytest(AI_CHUNK_FILES)}"""


def _stamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _seconds(stamp: object) -> float | None:
    try:
        return datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


class SnykCandidates:
    def __init__(self, directory: Path, *, ledger, pins: Callable[[object], dict[str, str]],
                 clock: Callable[[], float] = time.time):
        self.directory = Path(directory)            # the Snyk state folder: triage/ is read, candidates/ written
        self.ledger = ledger
        self.pins = pins
        self.clock = clock

    def _load(self, repository: str) -> dict:
        try:
            data = json.loads((self.directory / "candidates" / f"{repository}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, repository: str, data: dict) -> None:
        folder = self.directory / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f"{repository}.json.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, folder / f"{repository}.json")

    def _plan(self, repository: str) -> list[dict] | None:
        """The dependency plan of the newest finished triage, of whichever commit it was."""
        try:
            data = json.loads((self.directory / "triage" / f"{repository}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("complete") is not True:
            return None
        plan = data.get("dependencies")
        return plan if isinstance(plan, list) else None

    def ready(self, repository: str) -> list[dict]:
        """Candidates whose suite passed on the CI VM, that the newest triage still lists, and whose committed pins
        do not already require the fixed version: ready for an ordinary gated pin bump. The triage is refreshed only
        by the next scan (live 6 Dec 2026: pypdf and pyarrow stayed listed after their bump at 2a406ba), so the
        committed requirement lines are read too."""
        plan = self._plan(repository)
        listed = None if plan is None else {(line.get("package"), line.get("to")) for line in plan
                                             if isinstance(line, dict) and line.get("action") == "upgrade"}
        try:
            pins = {_normalized(name): line for name, line in (self.pins(repository) or {}).items()}
        except Exception:  # noqa: BLE001 - an unreadable checkout hides nothing: every passed run stays listed
            pins = {}
        return [{key: run[key] for key in ("package", "from", "to", "sha")}
                for run in self._load(repository).get("runs") or []
                if run.get("outcome") == "passed" and (listed is None or (run.get("package"), run.get("to")) in listed)
                and not requires_at_least(pins.get(_normalized(str(run.get("package") or ""))), str(run.get("to")))]

    def run(self, remote, repository, sha: str) -> dict | None:
        """Prove the next candidate of ``repository`` at ``sha`` on the VM (one per call), or None when there is
        nothing to prove or the owner paused automation."""
        if self.ledger.paused() is not None or repository.suite not in _REQUIREMENTS or not SHA.fullmatch(sha):
            return None
        plan = self._plan(repository.key)
        if plan is None:
            return None
        state = self._load(repository.key)
        now = self.clock()
        tested = {(run.get("package"), run.get("to")) for run in state.get("runs") or []
                  if (run.get("outcome") in {"passed", "not_needed"}
                      or (run.get("outcome") == "failed" and run.get("proof", 1) >= PROOF_VERSION))
                  and now - (_seconds(run.get("finished_at")) or 0) < RETRY_SECONDS}
        candidate = choose_candidate(plan, self.pins(repository), tested=tested)
        if candidate is None:
            return None
        code, out, err = remote(f"# snyk candidate {repository.key}\nbash -s <<'JANUS_CANDIDATE'\n"
                                f"{candidate_script(repository, candidate)}\nJANUS_CANDIDATE",
                                timeout=CANDIDATE_TIMEOUT_SECONDS)
        text = (out or "") + "\n" + (err or "")
        lines = [line for line in text.splitlines() if line.strip()]
        if code == 0:
            outcome, failures = "passed", []
        elif code == NOT_NEEDED_EXIT:
            outcome, failures = "not_needed", []
        elif code == INSTALL_FAILED_EXIT:
            # The resolver's own words say why (a conflicting pin, a missing wheel).
            outcome = "failed"
            failures = [line for line in lines if "JANUS_CANDIDATE_RESTORE" not in line
                        and not line.startswith(("venv differences", "before:"))][-10:]
        elif code == 1:
            outcome = "failed"
            failures = [line for line in lines if line.startswith(("FAILED ", "ERROR "))
                        or re.search(r"\b\d+ failed\b|test chunks? failed", line)]
        else:
            # The VM stopped answering, the venv was missing or the run was killed: no verdict, tried again.
            return {**candidate, "sha": sha, "outcome": "error", "exit": code,
                    "failures": ["the ci-build VM stopped answering"] if code == 255 else lines[-5:]}
        differences = re.findall(r"venv differences after restore: (\d+)", text)
        bumped = re.findall(r"^pins bumped:(.*)$", text, flags=re.MULTILINE)
        run = {**candidate, "sha": sha, "outcome": outcome, "failures": failures[-MAX_FAILURE_LINES:],
               "finished_at": _stamp(now), "proof": PROOF_VERSION}
        if differences:
            run["restore_differences"] = int(differences[-1])
        if bumped:
            run["pins_bumped"] = [name for name in bumped[-1].split() if name != "none"]
        runs = [item for item in state.get("runs") or []
                if not (item.get("package") == candidate["package"] and item.get("to") == candidate["to"])]
        self._save(repository.key, {"runs": (runs + [run])[-50:]})
        if outcome == "not_needed":
            return run
        subject = f"{repository.key} {candidate['package']} {candidate['from']} -> {candidate['to']}"
        restored = ("" if not run.get("restore_differences") else
                    f"; {run['restore_differences']} venv lines still differ after the restore")
        if run.get("pins_bumped"):
            restored = f" (exact pins in {', '.join(run['pins_bumped'])})" + restored
        self.ledger.record(f"snyk_candidate_{outcome}", subject=subject,
                           reason=(f"the full suite passed on the ci-build VM at {sha[:12]} with "
                                   f"{candidate['package']}=={candidate['to']}; ready for a pin bump{restored}"
                                   if outcome == "passed" else
                                   f"with {candidate['package']}=={candidate['to']} at {sha[:12]}: "
                                   f"{(failures or ['the suite failed'])[-1][:160]}; the pin stays{restored}"))
        return run


def requires_at_least(requirement: str | None, version: str) -> bool:
    """True when a requirement line already excludes every version below ``version``: an exact pin (``==``) at or
    above it, or a lower bound (``>=`` at or above it, ``>`` at or above it). Anything else, including no line, an
    unparsable one or an older bound, is False, so a candidate stays listed."""
    if not requirement or not _VERSION.fullmatch(version):
        return False
    target = _version(version)
    for operator, bound in re.findall(r"(==|>=|>)\s*([0-9][0-9A-Za-z.+!-]*)", requirement.split(";", 1)[0]):
        if not _VERSION.fullmatch(bound):
            continue
        if _version(bound) >= target:
            return True
    return False


def requirement_lines(text: str) -> dict[str, str]:
    """The packages a requirement file's text pins directly (name -> its requirement line); options such as
    ``-r other.txt`` and comments are not packages."""
    pins: dict[str, str] = {}
    for line in text.splitlines():
        requirement = line.split("#", 1)[0].strip()
        match = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
        if match and not requirement.startswith("-"):
            pins.setdefault(match.group(1), requirement)
    return pins
