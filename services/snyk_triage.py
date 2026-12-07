"""The local LLM reads Snyk's report and acts on it (owner, 6 Dec 2026: "the local LLM should be able to understand
snyk report and act upon it with automation (again this is just my proxmox and or machine case, from business
standpoint user are given agnostic harness)").

Owner-only, after each Snyk scan of the lab CI (services/snyk_scan.py):

- dependency issues get a rule, no model: ``upgrade`` (a direct dependency with a fixed version above the installed
  one, the smallest such version), ``transitive`` (it comes in through another package), ``no_fix``;
- each error or warning outside test files is judged by the local model from the flagged source lines and the
  flow's files, read from this machine's checkout at the scanned commit; the model answers one JSON object
  ``{"verdict": "real"|"false_positive"|"unsure", "reason": ..., "evidence_line": n}``;
- trusted code checks every verdict: a false positive counts only when its cited line is inside the shown source
  and holds a guard (a full match, an escape, a type check, an allow-list); anything else is ``unsure``.

The result is kept per repository (``<state>/snyk/triage/<repo>.json``) and summed up in one ``snyk_triage`` ledger
row. A judged finding is not asked again at a later commit. Nothing is suppressed, pushed or changed here: acting on
an ``upgrade`` or a confirmed false positive waits for the owner (direction note, triage slice 2).
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
import json
import os
from pathlib import Path
import re
import uuid

from services.snyk_summary import SEVERITIES
from subagents.llm.runtime.background import BackgroundYielded, check_not_yielded, scope

CONTEXT_LINES = 6
MAX_SOURCE_CHARS = 6000
MAX_FLOW_FILES = 3
MAX_REASON = 300
VERDICTS = ("real", "false_positive", "unsure")
# Words that make a cited line a guard: a full match, an escape or quote, a type or membership check, an allow-list.
_GUARD = re.compile(r"fullmatch|\bmatch\(|escape|quote\(|isinstance|\bnot in\b|\bin \(|\bin \{|\bin \[|"
                    r"allow|ALLOWED|frozenset|validate|_checked|raise ValueError|is_relative_to|resolve\(\)")
# A line that looks like it holds a secret value never reaches the model.
_SECRET_LINE = re.compile(r"(?i)(token|secret|password|passwd|api[_-]?key|private[_-]?key)\s*[:=]\s*['\"][^'\"]{6,}")
_VERSION_PART = re.compile(r"\d+")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Names too common to tie a guard to a sink.
_COMMON = frozenset({"self", "return", "if", "not", "in", "is", "and", "or", "raise", "await", "async", "def", "for",
                     "str", "int", "dict", "list", "None", "True", "False", "ValueError", "re", "os", "path", "args"})


def _names(line: str) -> set[str]:
    return {name for name in _NAME.findall(line) if name not in _COMMON and len(name) > 1}


def _version(text: str) -> tuple:
    return tuple(int(part) for part in _VERSION_PART.findall(str(text))[:4])


def dependency_plan(issues: list[dict]) -> list[dict]:
    """One line per package, worst first; no model involved (live 6 Dec 2026: pypdf's 18 advisories read as 18
    upgrades). ``upgrade``: a direct dependency, to the smallest version above the installed one that fixes every
    fixable advisory listed for it; ``transitive``: it comes in through another package; ``no_fix``: no advisory has
    a fixed version above the installed one. ``unfixed`` counts the advisories no version fixes yet."""
    order = {severity: index for index, severity in enumerate(SEVERITIES)}
    packages: dict[str, dict] = {}
    for issue in issues:
        name = str(issue.get("package"))
        entry = packages.setdefault(name, {"package": issue.get("package"), "version": issue.get("version"),
                                           "severity": issue.get("severity"), "title": issue.get("title"),
                                           "keys": [], "direct": False, "needed": [], "unfixed": 0})
        entry["keys"].append(issue.get("key"))
        entry["direct"] = entry["direct"] or bool(issue.get("direct"))
        if order.get(issue.get("severity"), len(order)) < order.get(entry["severity"], len(order)):
            entry["severity"], entry["title"] = issue.get("severity"), issue.get("title")
        installed = _version(issue.get("version", ""))
        newer = sorted((version for version in issue.get("fixed_in") or [] if _version(version) > installed),
                       key=_version)
        if newer:
            entry["needed"].append(newer[0])
        else:
            entry["unfixed"] += 1
    plan = []
    for entry in packages.values():
        target = max(entry["needed"], key=_version) if entry["needed"] else None
        action = "transitive" if not entry["direct"] else ("upgrade" if target else "no_fix")
        plan.append({"key": entry["keys"][0], "package": entry["package"], "version": entry["version"],
                     "severity": entry["severity"], "title": entry["title"], "action": action, "to": target,
                     "advisories": len(entry["keys"]), "unfixed": entry["unfixed"]})
    plan.sort(key=lambda item: (order.get(item["severity"], len(order)), str(item["package"])))
    return plan


def code_worklist(results: list[dict]) -> list[dict]:
    """The code findings the model judges: errors and warnings outside test files."""
    return [result for result in results if result.get("level") in ("error", "warning") and not result.get("test_file")]


def _numbered(text: str, around: int | None) -> tuple[str, range]:
    lines = text.splitlines()
    if around is None:
        start, end = 1, min(len(lines), 2 * CONTEXT_LINES + 1)
    else:
        start, end = max(1, around - CONTEXT_LINES), min(len(lines), around + CONTEXT_LINES)
    shown = []
    for number in range(start, end + 1):
        line = lines[number - 1]
        shown.append(f"{number:4d} | {'[a value that looks like a secret was removed]' if _SECRET_LINE.search(line) else line}")
    return "\n".join(shown), range(start, end + 1)


def _point(text: str) -> tuple[str, int | None]:
    path, _, line = str(text).rpartition(":")
    return (path, int(line)) if line.isdigit() else (str(text), None)


def _parse(reply: str) -> dict | None:
    # Qwen/DeepSeek reasoning models may think aloud first: only what follows the thinking block is the answer.
    text = re.sub(r"(?s)^.*</think>", "", str(reply or "")).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


class SnykTriage:
    def __init__(self, directory: Path, *, model: Callable[[list[dict]], Awaitable[str]],
                 source: Callable[[str, str], str | None], ledger):
        self.directory = Path(directory)
        self.model = model
        self.source = source
        self.ledger = ledger

    def _load(self, repository: str) -> dict:
        try:
            data = json.loads((self.directory / f"{repository}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, repository: str, data: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f"{repository}.json.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.directory / f"{repository}.json")

    def latest(self, repository: str) -> dict:
        return self._load(repository)

    def complete(self, repository: str, sha: str) -> bool:
        """Whether the scan of ``sha`` was triaged to the end (survives a restart of the service)."""
        data = self._load(repository)
        return data.get("sha") == sha and data.get("complete") is True

    # ---- one finding -----------------------------------------------------------------------------------------

    def _evidence(self, sha: str, finding: dict) -> tuple[str, dict[str, range]] | None:
        """The flagged file's lines around the finding, the sink's file (the flow's last step), then the flow's other
        files; None without the source."""
        main = self.source(sha, finding.get("file", ""))
        if not main:
            return None
        parts, shown = [], {}
        text, lines = _numbered(main, finding.get("line"))
        parts.append(f"--- {finding['file']} (flagged line {finding.get('line')})\n{text}")
        shown[finding["file"]] = lines
        flow = list(finding.get("flow") or [])
        for point in flow[-1:] + flow[:-1]:
            path, line = _point(point)
            if path in shown or len(shown) > MAX_FLOW_FILES:
                continue
            other = self.source(sha, path)
            if other:
                text, lines = _numbered(other, line)
                parts.append(f"--- {path} (flow step at line {line})\n{text}")
                shown[path] = lines
        return "\n\n".join(parts)[:MAX_SOURCE_CHARS], shown

    def _messages(self, finding: dict, evidence: str) -> list[dict]:
        flow = " -> ".join(finding.get("flow") or []) or "(none given)"
        return [
            {"role": "system", "content": (
                "You review one static-analysis finding in this project's own code. Read the source lines. Decide "
                "whether untrusted input can really reach the flagged call in the way the rule says. Answer with ONE "
                'JSON object and nothing else: {"verdict": "real" | "false_positive" | "unsure", "reason": "<one '
                'sentence>", "evidence_line": <the line number that decides it>}. Say false_positive only when a '
                "line you cite checks or restricts the value first.")},
            {"role": "user", "content": (
                f"Rule: {finding.get('rule')} ({', '.join(finding.get('cwe') or []) or 'no CWE'})\n"
                f"Snyk says: {finding.get('message')}\nFlow: {flow}\n\n{evidence}")},
        ]

    @staticmethod
    def _sink_names(finding: dict, sources: dict[str, str]) -> set[str]:
        """The names the sink uses (the flow's last step, else the flagged line), widened by every name assigned
        from them in the CONTEXT_LINES above the sink: `target = (destination / member.filename).resolve()` makes
        a guard on `target` a guard on the sink's `member`."""
        flow = finding.get("flow") or []
        path, line = _point(flow[-1]) if flow else (finding.get("file"), finding.get("line"))
        lines = (sources.get(path) or "").splitlines()
        if not (isinstance(line, int) and 0 < line <= len(lines)):
            return set()
        names = _names(lines[line - 1])
        for above in reversed(lines[max(0, line - 1 - CONTEXT_LINES):line - 1]):
            assigned, equals, value = above.partition("=")
            if equals and not value.startswith("=") and not assigned.rstrip().endswith(("!", "<", ">", "=")):
                targets = _names(assigned)
                if targets and _names(value) & names:
                    names |= targets
        return names

    def _checked(self, reply: str, shown: dict[str, range], sources: dict[str, str],
                 sink: set[str] | None = None) -> dict:
        data = _parse(reply) or {}
        verdict = data.get("verdict") if data.get("verdict") in VERDICTS else "unsure"
        reason = " ".join(str(data.get("reason") or "").split())[:MAX_REASON] or "no reason given"
        line = data.get("evidence_line")
        evidence = None
        if isinstance(line, int) and not isinstance(line, bool):
            for path, lines in shown.items():
                if line in lines:
                    text = (sources.get(path) or "").splitlines()[line - 1].strip()
                    evidence = f"{line}: {text[:160]}"
                    if verdict == "false_positive" and not _GUARD.search(text):
                        verdict, reason = "unsure", f"cited line {line} holds no guard; model said: {reason}"[:MAX_REASON]
                    elif verdict == "false_positive" and sink and not (_names(text) & sink):
                        # Live 6 Dec 2026: a real guard on a different value (`action`) was cited for the model id
                        # that reaches the subprocess. The guard must name something the sink uses.
                        verdict, reason = "unsure", (f"cited guard on line {line} checks none of the values used at "
                                                     f"the sink; model said: {reason}")[:MAX_REASON]
                    break
        if verdict == "false_positive" and evidence is None:
            verdict, reason = "unsure", f"no cited line inside the shown source; model said: {reason}"[:MAX_REASON]
        return {"verdict": verdict, "reason": reason, "evidence": evidence}

    # ---- one scan --------------------------------------------------------------------------------------------

    async def triage(self, repository: str, sha: str, summaries: list[dict], *, idle: Callable[[], bool]) -> dict:
        if self.ledger.paused() is not None:
            return {"outcome": "paused"}
        issues = [issue for summary in summaries if summary.get("kind") == "open_source"
                  for issue in summary.get("issues") or []]
        results = [result for summary in summaries if summary.get("kind") == "code"
                   for result in summary.get("results") or []]
        previous = self._load(repository)
        judged = {item["key"]: item for item in previous.get("code") or [] if item.get("verdict") in VERDICTS}
        code, yielded = [], False
        for finding in code_worklist(results):
            if finding["key"] in judged:
                code.append({**judged[finding["key"]], "file": finding.get("file"), "line": finding.get("line")})
                continue
            if not idle():
                yielded = True
                break
            base = {"key": finding["key"], "rule": finding.get("rule"), "level": finding.get("level"),
                    "file": finding.get("file"), "line": finding.get("line")}
            evidence = self._evidence(sha, finding)
            if evidence is None:
                code.append({**base, "verdict": "not_judged", "reason": "the source is not on this machine",
                             "evidence": None})
                continue
            text, shown = evidence
            sources = {path: self.source(sha, path) or "" for path in shown}
            for point in (finding.get("flow") or [])[-1:]:
                path, _ = _point(point)
                if path not in sources:
                    sources[path] = self.source(sha, path) or ""
            try:
                # Background work (subagents/llm/runtime/background.py): the judging generation stops at its next
                # decode step once a user needs the local model.
                with scope(idle):
                    reply = await self.model(self._messages(finding, text))
                    check_not_yielded()
            except BackgroundYielded:
                # Cut short for a user, not a model failure: nothing is recorded for it and the next pass asks again.
                yielded = True
                break
            except Exception as exc:  # noqa: BLE001 - a model failure leaves the finding unjudged
                code.append({**base, "verdict": "not_judged", "reason": f"the model failed: {type(exc).__name__}",
                             "evidence": None})
                continue
            code.append({**base, **self._checked(reply, shown, sources, self._sink_names(finding, sources))})
            # Keep every verdict at once, so a pass that yields later does not ask it again.
            self._save(repository, {**previous, "sha": sha, "code": code + [item for key, item in judged.items()
                                                                            if key not in {c["key"] for c in code}]})
        plan = dependency_plan(issues)
        data = {"sha": sha, "code": code, "dependencies": plan, "complete": not yielded}
        if yielded:
            data["code"] = code + [item for key, item in judged.items() if key not in {c["key"] for c in code}]
            self._save(repository, {**previous, **data})
            return {"outcome": "yielded", "code": code, "dependencies": plan}
        self._save(repository, data)
        counts = {verdict: sum(1 for item in code if item["verdict"] == verdict)
                  for verdict in (*VERDICTS, "not_judged")}
        upgrades = [item for item in plan if item["action"] == "upgrade"]
        parts = [f"{counts['real']} real", f"{counts['false_positive']} false positive{'s' if counts['false_positive'] != 1 else ''}",
                 f"{counts['unsure']} unsure"]
        if counts["not_judged"]:
            parts.append(f"{counts['not_judged']} not judged")
        parts.append(f"{len(upgrades)} to upgrade"
                     + (" (" + ", ".join(f"{item['package']} {item['version']} -> {item['to']}"
                                         for item in upgrades[:4]) + ")" if upgrades else ""))
        worst = next((item for item in code if item["verdict"] == "real"), None)
        if worst:
            parts.append(f"worst: {worst['rule']} at {worst['file']}:{worst['line']}")
        self.ledger.record("snyk_triage", subject=f"{repository} {sha[:12]}", reason="; ".join(parts)[:600],
                           details={**{f"code_{key}": value for key, value in counts.items()},
                                    "upgrades": len(upgrades)})
        return {"outcome": "done", "code": code, "dependencies": plan, "counts": counts}
