"""The CI runner: Janus tests every new commit on main on its own ci-build VM.

Owner answer 4 (3 Dec 2026): "Full test suites on the ci-build VM for every new commit on main; failures reported;
no automatic deployment". Owner, 3 Dec: "no fake nodes, actual automation now".

For each repository Janus reads main's head on GitHub (the repositories are public; no token). A commit it has
not tested gets a run: one lab lease on the ci-build VM (services/lab_lease.py) for the whole pass, the
repository fetched at that exact commit (never a branch name), the repository's own full suite run by a fixed
script (no argument comes from a model), the result and its log kept here, a failure reported, and the VM
stopped. The VM holds no credential: the backend's test database is a throwaway in-memory SurrealDB with
fixture credentials, exactly as the GitHub lane runs it. Nothing is pushed or deployed.

Toolchains are pinned and checked against their vendors' published SHA-256 before use (setup_script()).

When a security scanner is given (services/snyk_scan.py, owner, 5 Dec 2026: Snyk in the lab CI), each checked-out
commit is also scanned in the same lease, after its suite, whatever the suite said; a broken scan never changes the
suite's outcome.

Which VM and which repositories are the machine's own: the profile's automation block (owner, 4 Dec 2026: "Move
every machine value out of code into one 'operator automation' block ... off by default";
services/lua_adapters/profile.py automation_policy()). This module names no VM, address or repository.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import uuid

from services.lab_lease import LeaseRefused

LEASE_MINUTES = 150
SHA = re.compile(r"[0-9a-f]{40}")
REMOTE_ROOT = "$HOME/ci"
SSH_WAIT_SECONDS = 300
SUITE_TIMEOUT_SECONDS = 3600
MAX_FAILURE_LINES = 40
# A suite step whose inputs the commit does not control (the VM's own package manager) ends the suite with this exit
# and a last line "infrastructure: <why>" when it still fails after its tries: an infrastructure error that the next
# pass retries, never the commit's failure (live 16-17 Dec 2026: a dpkg lock held by unattended-upgrades and an
# Ubuntu mirror in mid-sync were recorded as two failed frontend commits, never tested again). 75 is EX_TEMPFAIL.
INFRASTRUCTURE_EXIT = 75
INFRASTRUCTURE_LINE = "infrastructure: "
INFRASTRUCTURE_STEP = (
    "janus_infra_step() {\n"
    '  local why="$1"; shift; local try\n'
    "  for try in 1 2 3; do\n"
    '    "$@" && return 0\n'
    '    [ \"$try\" -lt 3 ] && sleep \"${JANUS_INFRA_PAUSE:-60}\"\n'
    "  done\n"
    f'  echo "{INFRASTRUCTURE_LINE}$why" >&2\n'
    f"  exit {INFRASTRUCTURE_EXIT}\n"
    "}\n"
)


@dataclass(frozen=True)
class Repository:
    key: str            # ai | backend | frontend
    name: str           # owner/repository on GitHub (public)
    suite: str          # which suite script runs it


# The folder each suite script works in on the VM (_SUITES below), whatever the repository is called on GitHub.
SUITE_FOLDERS = {"ai": "agenticAI", "backend": "agenticBackend", "frontend": "agenticFrontend"}


def repositories_from(declared: dict) -> list[Repository]:
    """The profile's ``ci.repositories`` (suite -> GitHub owner/name), in suite order."""
    return [Repository(key=suite, name=declared[suite], suite=suite) for suite in SUITE_FOLDERS if suite in declared]

# ---- the VM's toolchains, pinned (vendor SHA-256, read 3 Dec 2026) -------------------------------------------

TOOLS = {
    "uv": ("https://github.com/astral-sh/uv/releases/download/0.13.12/uv-x86_64-unknown-linux-gnu.tar.gz",
           "0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee"),
    "otp": ("https://builds.hex.pm/builds/otp/ubuntu-24.04/OTP-29.0.5.tar.gz",
            "1ecf8a20104afa053e6701e36ec1485cbce1a2fa4aef962d5e73f9eb5c6e9fc0"),
    "elixir": ("https://builds.hex.pm/builds/elixir/v1.20.3-otp-29.zip",
               "51f799b78374d569a5df659bdedeb0dd9ef8251230bcdaef00c533019086e625"),
    "surreal": ("https://download.surrealdb.com/v3.2.4/surreal-v3.2.4.linux-amd64.tgz",
                "aaf9c8d388248db63e10300385c94ec9f85ef4430e79f9569886045d896df369"),
    "nim": ("https://nim-lang.org/download/nim-2.2.10-linux_x64.tar.xz",
            "0a3a38752e97e9d44aa479b3a7b37336dfe0176daf22ee5b5218ad0991ecd211"),
    "node": ("https://nodejs.org/dist/v26.7.0/node-v26.7.0-linux-x64.tar.xz",
             "982aa24dd8be4c889c6a8ab337ddff3b0896645b20f4239356e80552c16277ee"),
}


def setup_script() -> str:
    """Installs the pinned toolchains under ~/ci/tools once (each checked by SHA-256 first); idempotent."""
    lines = ["set -euo pipefail", f'T="{REMOTE_ROOT}/tools"; mkdir -p "$T/dl"',
             "command -v unzip >/dev/null && command -v xz >/dev/null && command -v git >/dev/null || "
             "{ sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq unzip "
             "xz-utils git build-essential >/dev/null; }",
             "fetch() { [ -f \"$T/dl/$1.ok\" ] && return 0; curl -fsSL --retry 3 -o \"$T/dl/$1\" \"$2\"; "
             "echo \"$3  $T/dl/$1\" | sha256sum -c --quiet - && touch \"$T/dl/$1.ok\"; }"]
    for name, (url, digest) in TOOLS.items():
        lines.append(f"fetch {name} {shlex.quote(url)} {digest}")
    lines += [
        '[ -x "$T/uv/uv" ] || { mkdir -p "$T/uv" && tar -xzf "$T/dl/uv" -C "$T/uv" --strip-components=1; }',
        '[ -x "$T/otp/bin/erl" ] || { mkdir -p "$T/otp-src" && tar -xzf "$T/dl/otp" -C "$T/otp-src" '
        '--strip-components=1 && "$T/otp-src/Install" -minimal "$T/otp-src" >/dev/null && '
        'ln -sfn "$T/otp-src" "$T/otp"; }',
        '[ -x "$T/elixir/bin/elixir" ] || { mkdir -p "$T/elixir" && unzip -q -o "$T/dl/elixir" -d "$T/elixir"; }',
        '[ -x "$T/surreal/surreal" ] || { mkdir -p "$T/surreal" && tar -xzf "$T/dl/surreal" -C "$T/surreal"; }',
        '[ -x "$T/nim/bin/nim" ] || { mkdir -p "$T/nim" && tar -xJf "$T/dl/nim" -C "$T/nim" --strip-components=1; }',
        '[ -x "$T/node/bin/node" ] || { mkdir -p "$T/node" && tar -xJf "$T/dl/node" -C "$T/node" '
        '--strip-components=1; }',
        'echo "tools ready"',
    ]
    return "\n".join(lines) + "\n"


_ENV = ('export PATH="$HOME/ci/tools/uv:$HOME/ci/tools/otp/bin:$HOME/ci/tools/elixir/bin:'
        '$HOME/ci/tools/surreal:$HOME/ci/tools/nim/bin:$HOME/.nimble/bin:$HOME/ci/tools/node/bin:$PATH"')

# The AI unit suite runs in sorted chunks of at most this many test files, one pytest process each (live 5 Dec
# 2026: the ci-build VM, 1.4 GB and no swap, killed the single process of the whole suite with exit 137).
AI_CHUNK_FILES = 50


def ai_chunked_pytest(files_per_chunk: int) -> str:
    """Bash that runs tests/unit in sorted chunks of ``files_per_chunk`` test files, one pytest process each.

    Every chunk runs even after one fails; the suite fails if any chunk failed or was killed. A chunk that
    collects no tests (pytest exit 5) is not a failure. Failure lines contain "failed", which the runner keeps.
    """
    if not isinstance(files_per_chunk, int) or isinstance(files_per_chunk, bool) or files_per_chunk < 1:
        raise ValueError("a chunk holds at least one test file")
    return f"""mapfile -t janus_tests < <(find tests/unit -name 'test_*.py' -type f | LC_ALL=C sort)
janus_failed=0; janus_chunks=0
for ((janus_i = 0; janus_i < ${{#janus_tests[@]}}; janus_i += {files_per_chunk})); do
  janus_chunk=("${{janus_tests[@]:janus_i:{files_per_chunk}}}")
  janus_chunks=$((janus_chunks + 1)); janus_code=0
  .venv/bin/python -m pytest -p no:cacheprovider -q -rfE "${{janus_chunk[@]}}" || janus_code=$?
  if [ "$janus_code" -ne 0 ] && [ "$janus_code" -ne 5 ]; then
    janus_failed=$((janus_failed + 1))
    janus_why="exit $janus_code"; [ "$janus_code" -eq 137 ] && janus_why="exit 137, killed: out of memory?"
    echo "test chunk failed ($janus_why): ${{janus_chunk[0]}} and $((${{#janus_chunk[@]}} - 1)) more"
  fi
done
if [ "$janus_failed" -ne 0 ]; then echo "$janus_failed of $janus_chunks test chunks failed"; exit 1; fi
"""


_SUITES = {
    # The AI unit suite, as the GitHub lane runs it (CPU-only torch, the project's pins), on Python 3.12.
    "ai": """cd "$HOME/ci/src/agenticAI"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -q --python .venv/bin/python -r requirements-dev.txt -r requirements-control.txt trl==1.12.0
root="$HOME/ci/workspace"; mkdir -p "$root/agenticaiPersonal" "$root/agenticBackend"
ln -sfn "$HOME/ci/src/agenticAI" "$root/agenticaiPersonal/itsm-agent"
ln -sfn "$HOME/ci/src/agenticBackend" "$root/agenticBackend/itsm_backend"
ln -sfn "$HOME/ci/src/agenticFrontend" "$root/agenticFrontend"
export PROCESS_WORKSPACE_ROOT="$root" GIT_DEFAULT_REPOSITORY=ai
# The acceptance scripts look for the backend and frontend beside the AI checkout's resolved path, which the VM
# does not have (live 5 Dec 2026: 35 failures, "Cannot read canonical public contract"); name the checkouts.
export ACCEPTANCE_BACKEND_REPO="$root/agenticBackend/itsm_backend"
export ACCEPTANCE_FRONTEND_REPO="$root/agenticFrontend"
export GIT_REPOSITORIES="{\\"ai\\": \\"$root/agenticaiPersonal/itsm-agent\\", \\"backend\\": \\"$root/agenticBackend/itsm_backend\\", \\"frontend\\": \\"$root/agenticFrontend\\"}"
""" + ai_chunked_pytest(AI_CHUNK_FILES),
    # The backend gate: mix precommit against a throwaway in-memory SurrealDB with fixture credentials.
    "backend": """cd "$HOME/ci/src/agenticBackend"
export MIX_ENV=test SURREALDB_URL=http://127.0.0.1:8001 SURREALDB_NAMESPACE=ci SURREALDB_DATABASE=ci_unused
export SURREALDB_TEST_DATABASE=ci_tests SURREALDB_USERNAME=ci_root SURREALDB_PASSWORD=ci-fixture-only
export ITSM_INTERNAL_JOB_TOKEN=ci-fixture-only-not-a-real-token QUEUE_WORKER_ENABLED=false MAIL_OUTBOX_ENABLED=false
surreal start --log warn --bind 127.0.0.1:8001 --user "$SURREALDB_USERNAME" --pass "$SURREALDB_PASSWORD" memory &
db=$!; trap 'kill $db 2>/dev/null' EXIT
for _ in $(seq 1 30); do curl -sf -m 2 http://127.0.0.1:8001/health >/dev/null && break; sleep 1; done
mix local.hex --force --if-missing >/dev/null && mix local.rebar --force --if-missing >/dev/null
mix deps.get >/dev/null
mix precommit
git diff --exit-code
""",
    # The frontend gate: Node and Nim units, the compiler check, the release build and every browser suite.
    "frontend": """cd "$HOME/ci/src/agenticFrontend"
export PYTHONDONTWRITEBYTECODE=1
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python playwright
""" + INFRASTRUCTURE_STEP + """janus_infra_step "the browser system packages could not be installed (the VM's apt)" \\
  .venv/bin/python -m playwright install --with-deps chromium >/dev/null
nimble -y setup >/dev/null
mkdir -p .runtime
nim js --hints:off -o:.runtime/job_submission_client_driver.js tests/job_submission_client_driver.nim
nim js --hints:off -o:.runtime/job_submission_flow_driver.js tests/job_submission_flow_driver.nim
node --test tests/*.js
for suite in tests/test_*.nim; do nim js --hints:off -o:".runtime/$(basename "$suite" .nim).js" -r "$suite"; done
nim js --hints:off -o:.runtime/compiler-checked-app.js src/agenticFrontend.nim
nimble -y build -d:release
for suite in tests/test_*.py; do echo "== $suite"; .venv/bin/python "$suite"; done
""",
}


def suite_script(suite: str) -> str:
    return "set -euo pipefail\n" + _ENV + "\n" + _SUITES[suite]


def checkout_script(repository: Repository, sha: str) -> str:
    """Fetch exactly ``sha`` of the public repository into ~/ci/src/<name> (a detached checkout)."""
    if not SHA.fullmatch(sha):
        raise ValueError("a CI run names one full commit hash")
    folder = SUITE_FOLDERS[repository.suite]
    url = f"https://github.com/{repository.name}.git"
    return ("set -euo pipefail\n"
            f'd="$HOME/ci/src/{folder}"; mkdir -p "$HOME/ci/src"\n'
            f'[ -d "$d/.git" ] || git clone -q --filter=blob:none {shlex.quote(url)} "$d"\n'
            f'cd "$d" && git fetch -q origin {sha} && git checkout -q --detach {sha} && git clean -qfdx -e .venv\n')


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class CiRunner:
    def __init__(self, directory: Path, *, vmid: int, repositories, leases, ledger,
                 head: Callable[[str], str], remote: Callable[..., tuple[int, str, str]],
                 report: Callable[[dict], None] | None = None, sleep: Callable[[float], None] = time.sleep,
                 security=None, candidates=None, lab_scan: Callable[[dict], dict | None] | None = None):
        self.directory = Path(directory)
        self.vmid = int(vmid)
        self.repositories = list(repositories)
        self.leases, self.ledger, self.head, self.remote = leases, ledger, head, remote
        self.report = report or (lambda result: None)
        self.sleep = sleep
        self.security = security
        # Snyk act-upon, slice 2 (services/snyk_candidates.py): one upgrade candidate proven per passing suite.
        self.candidates = candidates
        # Scans reuse the CI lease (SRS 2.0 NFR-047; owner, 8 Dec 2026): given the lease, the lab scan the CI VM is
        # owed runs while the VM is up, so it is never started a second time only to be scanned.
        self.lab_scan = lab_scan
        self.refused: str | None = None        # why the last pass got no VM; None when it ran or had nothing to do

    # ---- state -----------------------------------------------------------------------------------------------

    def _state(self) -> dict:
        try:
            data = json.loads((self.directory / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, state: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f"state.json.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.directory / "state.json")

    def pending(self) -> list[tuple[Repository, str]]:
        """The repositories whose main head is a commit Janus has not tested yet."""
        state, pending = self._state(), []
        for repository in self.repositories:
            try:
                sha = str(self.head(repository.name)).strip()
            except Exception:  # noqa: BLE001 - an unreadable head is checked again next time
                continue
            if not SHA.fullmatch(sha):
                continue
            if (state.get(repository.key) or {}).get("sha") == sha:
                continue
            pending.append((repository, sha))
        return pending

    # ---- one pass --------------------------------------------------------------------------------------------

    def scan_pending(self, heads: dict[str, str] | None = None) -> list[tuple[Repository, str]]:
        """Repositories whose head was already tested but never scanned (Snyk came later), when a scan is due."""
        if self.security is None:
            return []
        state, scanned, waiting = self._state(), self.security.latest(), []
        for repository in self.repositories:
            sha = (heads or {}).get(repository.key) or (state.get(repository.key) or {}).get("sha")
            if (isinstance(sha, str) and SHA.fullmatch(sha) and (state.get(repository.key) or {}).get("sha") == sha
                    and (scanned.get(repository.key) or {}).get("sha") != sha and self.security.due(repository.key)):
                waiting.append((repository, sha))
        return waiting

    def run_pending(self) -> list[dict]:
        self.refused = None
        if self.ledger.paused() is not None:
            return []
        pending = self.pending()
        scan_only = [(repository, sha) for repository, sha in self.scan_pending()
                     if repository.key not in {queued.key for queued, _ in pending}]
        if not pending and not scan_only:
            return []
        subjects = ", ".join([f"{repository.key} {sha[:12]}" for repository, sha in pending]
                             + [f"{repository.key} {sha[:12]} (scan)" for repository, sha in scan_only])
        try:
            lease = self.leases.acquire(self.vmid, purpose=f"CI: {subjects}", minutes=LEASE_MINUTES)
        except LeaseRefused as refused:
            self.refused = refused.code
            self.ledger.record("ci_waiting", subject=subjects, reason=f"ci-build VM not leased: {refused.code}")
            return []
        results = []
        try:
            unreachable = self._wait_for_ssh()
            for repository, sha in pending:
                results.append(self._run_one(repository, sha) if unreachable is None else
                               self._result(repository, sha, "error", [unreachable]))
            for repository, sha in scan_only if unreachable is None else ():
                results.append(self._scan_only(repository, sha))
            if unreachable is None and self.lab_scan is not None:
                try:
                    self.lab_scan(lease)
                except Exception as exc:  # noqa: BLE001 - the lab scan is extra: it never changes CI's results
                    print(f"[CI] lab scan in the CI lease failed error={type(exc).__name__}")
        finally:
            self.leases.release(lease["id"], reason=f"CI finished: {subjects}")
        return results

    def _wait_for_ssh(self) -> str | None:
        """None once the VM answers; otherwise why not, in words the owner can act on.

        A changed host key or a refused key will not fix itself while the VM boots, so the wait ends at once
        (live 3 Dec 2026: a regenerated host key was retried for 5 minutes each hour and reported as "did not
        answer SSH" for four hours)."""
        waited = 0.0
        while waited <= SSH_WAIT_SECONDS:
            code, _out, err = self.remote("true", timeout=30)
            if code == 0:
                return None
            refusal = ssh_refusal(err)
            if refusal is not None:
                return refusal
            self.sleep(5)
            waited += 5
        return "the ci-build VM did not answer SSH"

    def _run_one(self, repository: Repository, sha: str) -> dict:
        result = self._run_suite(repository, sha)
        if self.security is not None and result.get("checked_out"):
            try:
                if self.security.due(repository.key):
                    result["security"] = self.security.scan(self.remote, repository, sha)
            except Exception as exc:  # noqa: BLE001 - the scan is extra: it never changes the suite's outcome
                print(f"[CI] security scan failed repository={repository.key} error={type(exc).__name__}")
        if self.candidates is not None and result.get("outcome") == "passed":
            try:
                candidate = self.candidates.run(self.remote, repository, sha)
            except Exception as exc:  # noqa: BLE001 - a candidate is extra: it never changes the suite's outcome
                print(f"[CI] snyk candidate failed repository={repository.key} error={type(exc).__name__}")
                candidate = None
            if candidate is not None:
                result["candidate"] = candidate
        result.pop("checked_out", None)
        return result

    def _scan_only(self, repository: Repository, sha: str) -> dict:
        """Check out an already tested commit and scan it; its suite does not run again."""
        code, _out, err = self.remote(f"# checkout (scan)\nbash -s <<'JANUS_CI'\n{checkout_script(repository, sha)}JANUS_CI",
                                      timeout=SUITE_TIMEOUT_SECONDS)
        if code != 0:
            print(f"[CI] scan checkout failed repository={repository.key} exit={code} {err.strip()[-160:]}")
            return {"repository": repository.key, "sha": sha, "outcome": "scan_error"}
        try:
            result = self.security.scan(self.remote, repository, sha)
        except Exception as exc:  # noqa: BLE001 - a broken scan is retried with the next pass
            print(f"[CI] security scan failed repository={repository.key} error={type(exc).__name__}")
            return {"repository": repository.key, "sha": sha, "outcome": "scan_error"}
        return {"repository": repository.key, "sha": sha, "outcome": result.get("outcome", "scanned"),
                "security": result}

    def _run_suite(self, repository: Repository, sha: str) -> dict:
        started = time.monotonic()
        log_lines = []
        for step, script in (("checkout", checkout_script(repository, sha)),
                             (f"ci-suite {repository.suite}", suite_script(repository.suite))):
            code, out, err = self.remote(f"# {step}\nbash -s <<'JANUS_CI'\n{script}JANUS_CI", timeout=SUITE_TIMEOUT_SECONDS)
            log_lines += [f"== {step} (exit {code})", out, err]
            if code == 255:
                return self._result(repository, sha, "error", ["the ci-build VM stopped answering"], log_lines,
                                    started)
            infrastructure = infrastructure_reason(code, err)
            if infrastructure is not None:
                # The VM's own tooling, not the commit: an error the next pass retries.
                return self._result(repository, sha, "error", [infrastructure], log_lines, started)
            if code != 0:
                failures = [line for line in (out + "\n" + err).splitlines()
                            if line.startswith(("FAILED ", "ERROR ", "** (", "  ", "not ok")) or "failed" in line]
                result = self._result(repository, sha, "failed" if step != "checkout" else "error",
                                      failures[-MAX_FAILURE_LINES:], log_lines, started)
                result["checked_out"] = step != "checkout"
                return result
        return {**self._result(repository, sha, "passed", [], log_lines, started), "checked_out": True}

    def _result(self, repository: Repository, sha: str, outcome: str, failures: list[str],
                log_lines: list[str] | None = None, started: float | None = None) -> dict:
        result = {"repository": repository.key, "sha": sha, "outcome": outcome, "failures": failures,
                  "finished_at": _now(),
                  "seconds": None if started is None else round(time.monotonic() - started, 1)}
        runs = self.directory / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{repository.key}-{sha[:12]}.log").write_text("\n".join(log_lines or failures) + "\n",
                                                               encoding="utf-8")
        subject = f"{repository.key} {sha[:12]}"
        if outcome == "error":
            # Infrastructure, not the commit: not marked tested, so the next pass tries again.
            self.ledger.record("ci_error", subject=subject, reason="; ".join(failures)[:300] or "infrastructure")
            return result
        state = self._state()
        state[repository.key] = {key: result[key] for key in ("sha", "outcome", "finished_at", "seconds")}
        self._save(state)
        self.ledger.record(f"ci_{outcome}", subject=subject,
                           reason=f"full suite on the ci-build VM: {outcome}"
                                  + (f" ({len(failures)} failure lines)" if failures else ""))
        if outcome == "failed":
            self.report(result)
        return result


def infrastructure_reason(code: int, stderr: str) -> str | None:
    """Why a suite step failed for the VM's own tooling (INFRASTRUCTURE_STEP), or None when the failure is the
    commit's. Both the exit code and the step's own last line are required: a suite that merely exits 75, or a test
    that prints such a line and fails, is still the commit's failure."""
    lines = [line for line in str(stderr or "").splitlines() if line.strip()]
    if code != INFRASTRUCTURE_EXIT or not lines or not lines[-1].startswith(INFRASTRUCTURE_LINE):
        return None
    return lines[-1][:300]


def ssh_refusal(stderr: str) -> str | None:
    """The reason an SSH attempt can never succeed as things stand, or None when retrying may help."""
    if "REMOTE HOST IDENTIFICATION HAS CHANGED" in stderr or "Host key verification failed" in stderr:
        return "the ci-build VM's SSH host key changed; it is not trusted until it is pinned again"
    if "Permission denied" in stderr:
        return "the ci-build VM refused Janus's key"
    return None


def github_head(name: str, *, branch: str = "main", timeout: float = 30.0) -> str:
    """main's head commit of a public repository, read with git over HTTPS (no token).

    Not GitHub's REST API: its anonymous limit (60 an hour per address, shared with every reader on this machine)
    answered 403 live on 3 Dec 2026. An unreadable head raises OSError; the pass skips that repository.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name) or not re.fullmatch(r"[A-Za-z0-9_./-]+", branch):
        raise ValueError("a repository is owner/name and a branch name")
    try:
        result = subprocess.run(["git", "ls-remote", "--exit-code", f"https://github.com/{name}.git",
                                 f"refs/heads/{branch}"], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise OSError(f"git ls-remote timed out for {name}") from error
    if result.returncode != 0:
        raise OSError(f"git ls-remote failed for {name} (exit {result.returncode})")
    return result.stdout.split()[0] if result.stdout.split() else ""


def ssh_remote(*, host: str, user: str, key: Path, known_hosts: Path) -> Callable[..., tuple[int, str, str]]:
    """Run one command on the VM over SSH with the pinned host key only."""

    def run(command: str, *, timeout: float, input: str | None = None) -> tuple[int, str, str]:
        """``input`` goes to the remote command's standard input only (how a scan receives its token)."""
        try:
            result = subprocess.run(["ssh", "-i", str(key), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                                     "-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={known_hosts}",
                                     "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
                                     f"{user}@{host}", command],
                                    capture_output=True, text=True, timeout=timeout, input=input)
        except subprocess.TimeoutExpired:
            return 124, "", "timed out"
        return result.returncode, result.stdout[-200_000:], result.stderr[-20_000:]

    return run
