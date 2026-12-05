"""Compact summaries of the Snyk CLI's JSON output (owner, 5 Dec 2026: Snyk in the lab CI).

This file is also run on its own on the ci-build VM: services/snyk_scan.py ships its source to the VM, where it reads
one Snyk output file and prints one ``JANUS_SNYK <json>`` line. Standard library only, so it runs with the VM's
system python3 whatever the repository installs. Only these summaries come back to the AI host; the full Snyk
reports stay in the org's projects on snyk.io.

A summary never carries a token: the stderr reason drops every line that mentions one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SEVERITIES = ("critical", "high", "medium", "low")
LEVELS = ("error", "warning", "note")
MAX_ISSUES = 40
MAX_RESULTS = 40
MAX_FLOW = 12
MAX_FIXES = 3
_TEST_PARTS = ("tests/", "test/", "/tests/", "/test/", "spec/")
_SECRET_WORDS = ("token", "authorization", "bearer", "password", "secret")


def _text(value, limit: int = 200) -> str:
    return " ".join(str(value or "").split())[:limit]


def _is_test_file(path: str) -> bool:
    lowered = path.lower()
    name = lowered.rsplit("/", 1)[-1]
    return (lowered.startswith(_TEST_PARTS[:2]) or any(part in lowered for part in _TEST_PARTS[2:])
            or name.startswith("test_") or name.endswith(("_test.py", "_test.exs", ".test.js", "_spec.rb")))


def open_source(data, *, target: str) -> dict:
    """One dependency scan (``snyk test --json``): each issue once per (id, package), worst first."""
    projects = data if isinstance(data, list) else [data]
    issues: dict[str, dict] = {}
    dependencies = 0
    errors = []
    for project in projects:
        if not isinstance(project, dict):
            continue
        if project.get("error"):
            errors.append(_text(project.get("error")))
        dependencies += int(project.get("dependencyCount") or 0)
        for vulnerability in project.get("vulnerabilities") or []:
            if not isinstance(vulnerability, dict):
                continue
            package = _text(vulnerability.get("packageName"), 120)
            key = f"{_text(vulnerability.get('id'), 120)}|{package}"
            path = [str(step) for step in vulnerability.get("from") or []]
            direct = len(path) <= 2
            issue = issues.get(key)
            if issue is None:
                severity = str(vulnerability.get("severity") or "low").lower()
                issues[key] = {
                    "key": key, "id": _text(vulnerability.get("id"), 120), "package": package,
                    "version": _text(vulnerability.get("version"), 60),
                    "severity": severity if severity in SEVERITIES else "low",
                    "title": _text(vulnerability.get("title"), 120),
                    "fixed_in": [_text(version, 40) for version in (vulnerability.get("fixedIn") or [])[:MAX_FIXES]],
                    "direct": direct, "upgradable": bool(vulnerability.get("isUpgradable")),
                    "via": _text(path[1] if len(path) > 1 else "", 120),
                }
            elif direct:
                issue["direct"] = True
    ordered = sorted(issues.values(), key=lambda issue: (SEVERITIES.index(issue["severity"]), issue["package"]))
    counts = {severity: sum(1 for issue in ordered if issue["severity"] == severity) for severity in SEVERITIES}
    summary = {"kind": "open_source", "target": target, "dependencies": dependencies, "counts": counts,
               "issues": ordered[:MAX_ISSUES], "keys": sorted(issues)}
    if errors and not issues:
        summary["failed"] = "; ".join(errors)[:300]
    return summary


def code(data, *, target: str) -> dict:
    """One Snyk Code scan (SARIF from ``snyk code test --json``), keyed by Snyk's stable finding identity."""
    run = ((data or {}).get("runs") or [{}])[0] or {}
    rules = {rule.get("id"): rule for rule in ((run.get("tool") or {}).get("driver") or {}).get("rules") or []
             if isinstance(rule, dict)}
    results = []
    for result in run.get("results") or []:
        if not isinstance(result, dict):
            continue
        physical = ((result.get("locations") or [{}])[0] or {}).get("physicalLocation") or {}
        uri = _text((physical.get("artifactLocation") or {}).get("uri"), 200)
        line = (physical.get("region") or {}).get("startLine")
        flow = []
        for code_flow in (result.get("codeFlows") or [])[:1]:
            for step in (((code_flow or {}).get("threadFlows") or [{}])[0] or {}).get("locations") or []:
                where = ((step or {}).get("location") or {}).get("physicalLocation") or {}
                point = f"{_text((where.get('artifactLocation') or {}).get('uri'), 160)}:" \
                        f"{(where.get('region') or {}).get('startLine')}"
                if not flow or flow[-1] != point:
                    flow.append(point)
        fingerprints = result.get("fingerprints") or {}
        rule = rules.get(result.get("ruleId")) or {}
        level = str(result.get("level") or "note")
        results.append({
            "key": _text(fingerprints.get("identity") or fingerprints.get("0")
                         or f"{result.get('ruleId')}|{uri}|{line}", 120),
            "rule": _text(result.get("ruleId"), 120), "level": level if level in LEVELS else "note",
            "file": uri, "line": line if isinstance(line, int) else None,
            "message": _text((result.get("message") or {}).get("text"), 240),
            "cwe": [_text(cwe, 20) for cwe in ((rule.get("properties") or {}).get("cwe") or [])[:3]],
            # A long flow keeps its source and its sink (the last step: the call the rule is about).
            "test_file": _is_test_file(uri), "flow": flow if len(flow) <= MAX_FLOW else flow[:MAX_FLOW - 1] + flow[-1:],
        })
    results.sort(key=lambda result: (LEVELS.index(result["level"]), result["test_file"], result["file"]))
    counts = {level: sum(1 for result in results if result["level"] == level) for level in LEVELS}
    upload = (run.get("properties") or {}).get("uploadResult") or {}
    return {"kind": "code", "target": target, "counts": counts, "results": results[:MAX_RESULTS],
            "keys": sorted({result["key"] for result in results}),
            "report_url": _text(upload.get("reportUrl"), 300) or None}


def monitor(data, *, target: str) -> dict:
    """``snyk monitor --json``: the snapshot Snyk's cloud now re-tests daily on its own."""
    data = data[0] if isinstance(data, list) and data else data
    data = data if isinstance(data, dict) else {}
    summary = {"kind": "monitor", "target": target, "monitored": bool(data.get("ok") and data.get("isMonitored")),
               "url": _text(data.get("uri"), 300) or None, "project": _text(data.get("projectName"), 160)}
    if not summary["monitored"]:
        summary["failed"] = _text(data.get("error") or "not monitored", 300)
    return summary


def _reason(stderr: Path | None) -> str:
    try:
        lines = Path(stderr).read_text(encoding="utf-8", errors="replace").splitlines() if stderr else []
    except OSError:
        lines = []
    kept = [" ".join(line.split()) for line in lines
            if line.strip() and not any(word in line.lower() for word in _SECRET_WORDS)
            and not line.lstrip().startswith(("Docs:", "Tip:", "ID:"))]
    return "; ".join(kept[-3:])[:300]


def summarise(kind: str, target: str, path: Path, exit_code: int, stderr: Path | None = None) -> dict:
    """The summary of one Snyk output file. Exit 0/1 mean scanned (1 = issues found); 2 failed; 3 nothing to scan."""
    if exit_code == 3:
        return {"kind": kind, "target": target, "skipped": "no supported project"}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if data is None or exit_code not in (0, 1):
        own = data.get("error") if isinstance(data, dict) else None   # Snyk's JSON names its own reason
        return {"kind": kind, "target": target,
                "failed": _text(own, 300) if own else (_reason(stderr)
                                                       or f"the Snyk CLI exited {exit_code} without a report")}
    if kind == "open_source":
        return open_source(data, target=target)
    if kind == "code":
        return code(data, target=target)
    return monitor(data, target=target)


if __name__ == "__main__":
    kind_, target_, path_, code_, stderr_ = sys.argv[1:6]
    print("JANUS_SNYK " + json.dumps(summarise(kind_, target_, Path(path_), int(code_), Path(stderr_)),
                                     sort_keys=True))
