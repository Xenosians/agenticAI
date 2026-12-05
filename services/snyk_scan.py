"""Snyk in the owner's lab CI (owner, 5 Dec 2026: "add snyk inside the proxmox ci/cd and like set it to oversee the
whole project too", "use snyk to reduce the loads of proxmox, ci/cd").

After a repository's suite ran on the ci-build VM, still inside the CI pass's lease, the pinned Snyk CLI tests that
exact commit, reusing what the suite installed:

- dependencies: ``snyk test`` per manifest, then ``snyk monitor``, so Snyk's cloud re-tests the snapshot every day
  while the VM stays off (oversight without Proxmox load);
- code: ``snyk code test --report`` on exactly the commit's files (``git archive``), analysed in Snyk's cloud: no
  local analysis tools on the VM, results kept in the org's projects.

Only compact summaries come back (services/snyk_summary.py runs on the VM). Each repository is scanned at most once
per MIN_INTERVAL_SECONDS; a scan that produced nothing is tried again with the next tested commit.

The token: read from the owner's 0600 file (load_credentials), sent only on SSH's standard input, read by the remote
shell into the scan's environment, moved into a shell variable before anything else runs, and handed back only to
the Snyk CLI process. It is never in a command line, a file on the VM, a log, the ledger or a summary.

Owner-only automation: built only with the profile's operator automation block and the credentials file
(learning/continual/automation/service.py). The repositories are public, so these tests do not count against the
Free plan's test limits (each project carries the public repository URL).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid

from services.ci_runner import SUITE_FOLDERS, _ENV

SNYK_VERSION = "1.1309.1"
SNYK_URL = f"https://downloads.snyk.io/cli/v{SNYK_VERSION}/snyk-linux"
# From Snyk's sha256sums.txt.asc for this release, signature checked on 5 Dec 2026 against Snyk's code-signing key
# 4677 17A3 0B2B 4658 4159 7562 9691 DA64 D002 5194 (tmp/hermes/snyk_release_verify.sh).
SNYK_SHA256 = "728976a87371c5c631bd51a2d6f7d8dfcdcb59033cb020894c2ea85acb498d15"
MIN_INTERVAL_SECONDS = 6 * 3600
SCAN_TIMEOUT_SECONDS = 1500
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_NAME = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_KINDS = {"open_source": "dependencies", "code": "code"}

# Manifests Snyk reads per suite, with the arguments that resolve them in what the suite installed. The frontend is
# Nim: Snyk has no manifest for it, so only its code is scanned.
_OPEN_SOURCE = {
    # --skip-unresolved: a pin the venv does not hold (live: the AI venv lacks some requirements.txt entries) is
    # skipped instead of failing the whole manifest; what is installed is still tested.
    "ai": (("requirements.txt",
            "--file=requirements.txt --package-manager=pip --command=.venv/bin/python --skip-unresolved"),
           ("requirements-control.txt",
            "--file=requirements-control.txt --package-manager=pip --command=.venv/bin/python --skip-unresolved")),
    "backend": (("mix.exs", "--file=mix.exs"),),
    "frontend": (),
}
# Snyk's pip resolver needs pip inside the venv; uv builds venvs without it. A scan-only pass follows a checkout's
# `git clean -fdx`, which removes the backend's fetched deps: Snyk's mix resolver needs them back.
_PREPARE = {
    "ai": "uv pip install -q --python .venv/bin/python pip </dev/null >/dev/null 2>&1 || true\n",
    "backend": "[ -d deps ] || { mix local.hex --force --if-missing && mix deps.get; } </dev/null >/dev/null 2>&1 "
               "|| true\n",
}


@dataclass(frozen=True)
class SnykCredentials:
    token: str = field(repr=False)
    org: str = field(repr=False)


def load_credentials(path: Path) -> SnykCredentials | None:
    """The owner's token and org id from a private regular file (0600, no symlink), or None."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size > 4096:
                return None
            data = json.loads(handle.read())
    except (OSError, ValueError):
        return None
    token, org = (data.get("token"), data.get("org")) if isinstance(data, dict) else (None, None)
    if not (isinstance(token, str) and isinstance(org, str) and _UUID.fullmatch(token) and _UUID.fullmatch(org)):
        return None
    return SnykCredentials(token=token, org=org)


def summariser_source() -> str:
    source = Path(__file__).with_name("snyk_summary.py").read_text(encoding="utf-8")
    if any(line.strip() in ("JANUS_SNYK", "JANUS_SUMMARY") for line in source.splitlines()):
        raise ValueError("the summariser holds a line that would end its heredoc")
    return source


def scan_script(repository) -> str:
    """The fixed bash the VM runs for one repository; no value in it comes from a model or holds a secret."""
    name = str(repository.name)
    if not _NAME.fullmatch(name) or any(part in (".", "..") for part in name.split("/")):
        raise ValueError("a repository is owner/name")
    folder = SUITE_FOLDERS[repository.suite]
    scans = "".join(f"scan_open_source {target} {arguments}\n" for target, arguments in _OPEN_SOURCE[repository.suite])
    return f"""set -uo pipefail
janus_token=$JANUS_SNYK_TOKEN; janus_org=$JANUS_SNYK_ORG; unset JANUS_SNYK_TOKEN JANUS_SNYK_ORG
{_ENV}
REPO_NAME="{name}"; REPO_URL="https://github.com/{name}"; CHECKOUT="$HOME/ci/src/{folder}"
SNYK_BIN="$HOME/ci/tools/snyk/{SNYK_VERSION}/snyk"
fail() {{ echo "JANUS_SNYK_FAILED $*"; exit 0; }}
# The VM's own interpreter: a toolchain shim earlier on PATH may not resolve python3 at all.
PY=/usr/bin/python3; [ -x "$PY" ] || PY=$(command -v python3) || fail "the ci-build VM has no python3 to summarise Snyk's reports"
mkdir -p "${{SNYK_BIN%/*}}"
if ! echo "{SNYK_SHA256}  $SNYK_BIN" | sha256sum -c --quiet - >/dev/null 2>&1; then
  [ "$(df -Pk "$HOME" | awk 'NR==2 {{print $4}}')" -gt 716800 ] || fail "the ci-build VM has under 700 MiB free for the Snyk CLI"
  curl -fsSL --retry 3 -o "$SNYK_BIN.part" "{SNYK_URL}" </dev/null || fail "the Snyk CLI could not be downloaded"
  echo "{SNYK_SHA256}  $SNYK_BIN.part" | sha256sum -c --quiet - >/dev/null 2>&1 || {{
    rm -f "$SNYK_BIN.part"; fail "the Snyk CLI download did not match its pinned SHA-256"; }}
  mv "$SNYK_BIN.part" "$SNYK_BIN" && chmod 755 "$SNYK_BIN"
fi
snyk() {{ SNYK_TOKEN="$janus_token" SNYK_CFG_ORG="$janus_org" SNYK_DISABLE_ANALYTICS=1 "$SNYK_BIN" "$@" </dev/null; }}
W=$(mktemp -d "$HOME/ci/snyk.XXXXXX") || fail "no scratch folder on the ci-build VM"
trap 'rm -rf "$W"' EXIT
cat > "$W/summary.py" <<'JANUS_SUMMARY'
{summariser_source()}JANUS_SUMMARY
report() {{ "$PY" "$W/summary.py" "$1" "$2" "$3" "$4" "$W/err" </dev/null 2>"$W/report.err" || echo "JANUS_SNYK_FAILED $1 $2: the summary failed ($(tail -1 "$W/report.err" | cut -c1-160))"; }}
scan_open_source() {{
  local target=$1; shift; local code=0
  snyk test --json --remote-repo-url="$REPO_URL" "$@" >"$W/os.json" 2>"$W/err" || code=$?
  report open_source "$target" "$W/os.json" "$code"
  if [ "$code" -le 1 ]; then
    code=0
    snyk monitor --json --remote-repo-url="$REPO_URL" --project-name="$REPO_NAME:$target" --target-reference=main \\
      "$@" >"$W/monitor.json" 2>"$W/err" || code=$?
    report monitor "$target" "$W/monitor.json" "$code"
  fi
}}
scan_code() {{
  rm -rf "$W/src" && mkdir -p "$W/src" || return
  git -C "$CHECKOUT" archive HEAD | tar -x -C "$W/src" || {{ echo "JANUS_SNYK_FAILED code .: no archive of the commit"; return; }}
  local code=0
  (cd "$W/src" && snyk code test --report --json --project-name="$REPO_NAME" --remote-repo-url="$REPO_URL" \\
    --target-reference=main) >"$W/code.json" 2>"$W/err" || code=$?
  report code . "$W/code.json" "$code"
}}
cd "$CHECKOUT" || fail "the checkout of $REPO_NAME is missing"
# ---- scans
{_PREPARE.get(repository.suite, "")}{scans}scan_code
"""


def _redact(text: str, *secrets: str) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


class SnykScanner:
    def __init__(self, directory: Path, *, credentials: SnykCredentials, ledger,
                 min_interval: float = MIN_INTERVAL_SECONDS, clock: Callable[[], float] = time.time):
        self.directory = Path(directory)
        self.credentials = credentials
        self.ledger = ledger
        self.min_interval = float(min_interval)
        self.clock = clock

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

    def due(self, key: str) -> bool:
        """Whether a scan of ``key`` may run now: the last attempt, good or failed, is MIN_INTERVAL_SECONDS old.

        A failed attempt counts too, so a scan that keeps failing never starts the ci-build VM every hour."""
        entry = self._state().get(key) or {}
        last = max((value for value in (entry.get("at"), entry.get("attempted_at"))
                    if isinstance(value, (int, float))), default=None)
        return last is None or self.clock() - last >= self.min_interval

    def latest(self) -> dict:
        """Per repository: the last scanned commit, when, and its counts (for the status page)."""
        return {key: {name: entry.get(name) for name in ("sha", "at", "counts", "report_url")}
                for key, entry in self._state().items() if isinstance(entry, dict) and entry.get("sha")}

    def summaries(self, key: str) -> list[dict]:
        """The full summaries of a repository's newest scan (read by the triage)."""
        try:
            data = json.loads((self.directory / "latest" / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return data.get("summaries", []) if isinstance(data, dict) else []

    # ---- one scan --------------------------------------------------------------------------------------------

    def scan(self, remote, repository, sha: str) -> dict:
        script = scan_script(repository)
        command = (f"# snyk {repository.key}\n"
                   "IFS= read -r JANUS_SNYK_TOKEN && IFS= read -r JANUS_SNYK_ORG && "
                   "export JANUS_SNYK_TOKEN JANUS_SNYK_ORG && "
                   f"bash -s <<'JANUS_SNYK'\n{script}JANUS_SNYK")
        started = time.monotonic()
        code, out, err = remote(command, timeout=SCAN_TIMEOUT_SECONDS,
                                input=f"{self.credentials.token}\n{self.credentials.org}\n")
        out = _redact(out or "", self.credentials.token, self.credentials.org)
        err = _redact(err or "", self.credentials.token, self.credentials.org)
        summaries, failures = [], []
        for line in out.splitlines():
            if line.startswith("JANUS_SNYK "):
                try:
                    summary = json.loads(line.removeprefix("JANUS_SNYK "))
                except ValueError:
                    failures.append("a summary line was not JSON")
                    continue
                if isinstance(summary, dict):
                    summaries.append(summary)
            elif line.startswith("JANUS_SNYK_FAILED "):
                failures.append(line.removeprefix("JANUS_SNYK_FAILED ").strip()[:300])
        failures += [f"{summary.get('target')}: {summary['failed']}" for summary in summaries if summary.get("failed")]
        runs = self.directory / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{repository.key}-{sha[:12]}.log").write_text(
            f"== snyk {repository.key} {sha} (exit {code}, {time.monotonic() - started:.0f} s)\n{out}\n{err}\n",
            encoding="utf-8")
        scanned = [summary for summary in summaries if summary.get("kind") in _KINDS and "counts" in summary]
        subject = f"{repository.key} {sha[:12]}"
        if not scanned:
            if not failures:
                failures.append(f"the scan exited {code} without a report" if code else "the scan produced nothing")
            state = self._state()
            state[repository.key] = {**(state.get(repository.key) or {}), "attempted_at": self.clock()}
            self._save(state)
            self.ledger.record("snyk_scan_failed", subject=subject, reason="; ".join(failures)[:400])
            return {"repository": repository.key, "sha": sha, "outcome": "failed", "failed": failures}
        return self._record(repository, sha, summaries, scanned, failures, subject)

    def _record(self, repository, sha, summaries, scanned, failures, subject) -> dict:
        state = self._state()
        previous = (state.get(repository.key) or {}).get("keys") or {}
        keys = dict(previous)
        new = {"dependencies": 0, "code": 0}
        fixed = {"dependencies": 0, "code": 0}
        counts: dict[str, dict | None] = {"dependencies": None, "code": None}
        for summary in scanned:
            kind = _KINDS[summary["kind"]]
            slot = f"{summary['kind']}:{summary.get('target')}"
            current = set(summary.get("keys") or [])
            before = set(previous.get(slot) or [])
            new[kind] += len(current - before)
            fixed[kind] += len(before - current)
            keys[slot] = sorted(current)
            total = counts[kind] or {}
            counts[kind] = {name: total.get(name, 0) + value for name, value in summary["counts"].items()}
        monitored = [summary.get("target") for summary in summaries
                     if summary.get("kind") == "monitor" and summary.get("monitored")]
        report_url = next((summary.get("report_url") for summary in scanned if summary.get("report_url")), None)
        state[repository.key] = {"sha": sha, "at": self.clock(), "keys": keys, "counts": counts,
                                 "report_url": report_url}
        self._save(state)
        latest = self.directory / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        (latest / f"{repository.key}.json").write_text(
            json.dumps({"sha": sha, "summaries": summaries}, sort_keys=True) + "\n", encoding="utf-8")
        parts = []
        if counts["dependencies"] is not None:
            c = counts["dependencies"]
            parts.append(f"dependencies {c.get('critical', 0)} critical, {c.get('high', 0)} high, "
                         f"{c.get('medium', 0)} medium, {c.get('low', 0)} low "
                         f"(+{new['dependencies']} new, {fixed['dependencies']} fixed)")
        if counts["code"] is not None:
            c = counts["code"]
            parts.append(f"code {c.get('error', 0)} error{'s' if c.get('error', 0) != 1 else ''}, "
                         f"{c.get('warning', 0)} warning{'s' if c.get('warning', 0) != 1 else ''}, "
                         f"{c.get('note', 0)} note{'s' if c.get('note', 0) != 1 else ''} "
                         f"(+{new['code']} new, {fixed['code']} fixed)")
        if monitored:
            parts.append("watched by Snyk daily: " + ", ".join(str(target) for target in monitored))
        if failures:
            parts.append("not scanned: " + "; ".join(failures))
        details = {f"{kind}_{name}": value for kind, total in counts.items() if total
                   for name, value in total.items()}
        details.update({"new_dependencies": new["dependencies"], "new_code": new["code"],
                        "fixed_dependencies": fixed["dependencies"], "fixed_code": fixed["code"],
                        "report_url": report_url})
        self.ledger.record("snyk_scan", subject=subject, reason="; ".join(parts)[:600], details=details)
        return {"repository": repository.key, "sha": sha, "outcome": "scanned", "counts": counts, "new": new,
                "fixed": fixed, "monitored": monitored, "report_url": report_url, "failed": failures}
