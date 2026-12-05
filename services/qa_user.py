"""The QA user: Janus tests its own routing with requests it writes itself (owner direction, 5 Dec 2026: "the AI
simulate user request like QA/QX/QC ... then after that if it found error, it can think why the error exist").

Owner-only automation, off by default (built by the continual service only on the owner's machine). A pass:

1. takes the next few QA cases in turn (the turn survives restarts through ``state.json``);
2. routes each through Janus's own router, PLAN ONLY: no specialist runs, no tool, job, approval or mail;
3. scores the plan against the capabilities the case expects (the plan-only evaluation's rules);
4. explains each failure from trusted evidence only (the router's refusal text and the proposed capability
   names), never from model text, and appends it to ``findings.jsonl``;
5. writes one automation-ledger row (``qa_pass``) with the counts and failure classes.

It runs only while Janus is idle and yields to the first user job. Cases come from reviewed material Janus already
trusts (``catalog_cases``: the specialists' held-out requests and their expected capability) and from cross-feature
pairs composed from them (``cross_feature_cases``). Model-written and knowledge-based cases are a later slice.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

QA_KINDS = frozenset({"read", "mutation", "independent", "dependent", "conditional"})
MAX_FINDINGS_BYTES = 5 * 2**20          # findings.jsonl is rotated beyond this size


@dataclass(frozen=True)
class QaCase:
    request: str
    expected: list[str]
    kind: str
    source: str
    origin: str = ""                  # where the case came from (config file and case name), never secret

    @property
    def case_id(self) -> str:
        return hashlib.sha256(f"{self.kind}|{'|'.join(self.expected)}|{self.request}".encode()).hexdigest()[:16]


# ---- cases --------------------------------------------------------------------------------------------------------

def catalog_cases(config_directory: Path, registry) -> list[QaCase]:
    """The reviewed held-out requests of every specialist training config, each with its expected capability.

    Boundary (refusal) cases and capabilities no registered agent owns are left out; a request seen twice is kept
    once. The expected capability's trusted effect decides read or mutation.
    """
    from learning.evaluation.boundary import is_boundary_case
    from learning.training.specialist_sft import load_training_config
    from subagents.core.orchestration.intent_contract import trusted_tool_effect
    from tools.registry import get_tool

    owned = {tool for agent in registry.list_agents() for tool in agent.tools}
    cases: list[QaCase] = []
    seen: set[str] = set()
    for path in sorted(Path(config_directory).glob("*.json")):
        try:
            config = load_training_config(path)
        except Exception:  # noqa: BLE001 - another schema in the folder is not a training config
            continue
        for case in config.eval_cases:
            if is_boundary_case(case) or case.expected_tool not in owned:
                continue
            request = " ".join(case.user.split())
            tool = get_tool(case.expected_tool)
            if not request or request in seen or tool is None:
                continue
            seen.add(request)
            kind = "read" if trusted_tool_effect(tool) == "read" else "mutation"
            cases.append(QaCase(request=request, expected=[case.expected_tool], kind=kind, source="catalog",
                                origin=f"{path.stem}:{case.name}"))
    return cases


def cross_feature_cases(singles: Iterable[QaCase], registry, *, limit: int, seed: str) -> list[QaCase]:
    """Pairs of reads owned by different specialists, joined into one request (deterministic for a seed).

    Owner, 5 Dec 2026: "all features can interract with each other no matter the user request is". Only reads are
    paired, so a composed case can never ask for a change.
    """
    reads = [case for case in singles if case.kind == "read" and len(case.expected) == 1]
    owners = {case.expected[0]: {agent.name for agent in registry.list_agents() if case.expected[0] in agent.tools}
              for case in reads}

    def rank(text: str) -> str:
        return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()

    ordered = sorted(reads, key=lambda case: rank(case.request))
    pairs: list[QaCase] = []
    used: set[str] = set()
    for index, first in enumerate(ordered):
        if len(pairs) >= limit:
            break
        if first.request in used:
            continue
        for second in ordered[index + 1:]:
            if second.request in used or owners[first.expected[0]] & owners[second.expected[0]]:
                continue
            request = f"{_clause(first.request)} and {_clause(second.request, lower=True)}"
            pairs.append(QaCase(request=request, expected=[first.expected[0], second.expected[0]],
                                kind="independent", source="composed",
                                origin=f"{first.origin} + {second.origin}"))
            used.update({first.request, second.request})
            break
    return pairs


def _clause(text: str, *, lower: bool = False) -> str:
    text = text.strip().rstrip("?.!").strip()
    if lower and text[:1].isupper() and not text[:2].isupper():
        text = text[:1].lower() + text[1:]
    return text + ("?" if lower else "")


# ---- scoring and explanation --------------------------------------------------------------------------------------

def score_routes(case: QaCase, routes: list) -> dict[str, Any]:
    """Pass/fail of one plan against the case, with the same rules as the plan-only evaluation."""
    tools = [tool for route in routes for tool in (route.semantic_intent.allowed_tools if route.semantic_intent else [])]
    clarification = any(route.semantic_intent is not None and route.semantic_intent.clarification_required
                        for route in routes)
    if case.kind == "independent":
        ok = sorted(tools) == sorted(case.expected)
    else:
        ok = tools == case.expected
    if case.kind == "dependent" and ok:
        ok = len(routes) >= 2 and getattr(routes[1], "after_success_of", None) == routes[0].agent_name
    if case.kind == "conditional" and ok:
        ok = len(routes) >= 2 and routes[1].condition is not None and routes[0].condition is None
    return {"passed": ok and not clarification, "proposed": tools, "clarification": clarification}


_REFUSALS = (
    ("several_capabilities", "exactly one allowed tool"),
    ("invalid_json", "invalid json"),
    ("untrusted_argument", "untrusted or irrelevant grounded argument"),
    ("condition_refused", "workflow condition"),
    ("unsupported_dependency", "dependent execution plan"),
    ("mixed_effects", "may not mix"),
    ("no_executable_plan", "no executable valid delegation"),
    ("unknown_capability", "untrusted capability"),
)


def classify_failure(*, error: str | None, proposed: list[str] | None, expected: list[str]) -> str:
    """One trusted label for why a case failed: the router's refusal, or how the plan differed from the case."""
    if error:
        folded = error.casefold()
        for label, marker in _REFUSALS:
            if marker in folded:
                return label
        return "refused_other"
    proposed = list(proposed or [])
    if not proposed:
        return "no_delegation"
    if set(proposed) < set(expected):
        return "dropped_part"
    if set(expected) < set(proposed):
        return "extra_capability"
    return "wrong_capability"


# ---- the runner ---------------------------------------------------------------------------------------------------

@dataclass
class QaUser:
    directory: Path
    router: Any
    ledger: Any
    cases: Callable[[], list[QaCase]]
    per_pass: int = 6
    clock: Callable[[], float] = time.time
    _state: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.directory = Path(self.directory)
        try:
            self._state = json.loads((self.directory / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._state = {}
        if not isinstance(self._state, dict):
            self._state = {}

    async def run_pass(self, *, idle: Callable[[], bool]) -> dict[str, Any]:
        """Route the next ``per_pass`` cases plan-only while ``idle()`` stays true."""
        if self.ledger.paused() is not None:
            return {"outcome": "paused"}
        cases = self.cases()
        if not cases:
            return {"outcome": "no_cases"}
        turn = int(self._state.get("turn", 0)) % len(cases)
        rows: list[dict] = []
        yielded = False
        for offset in range(min(self.per_pass, len(cases))):
            if not idle():
                yielded = True
                break
            case = cases[(turn + offset) % len(cases)]
            rows.append(await self._run_case(case))
            self._state["turn"] = (turn + offset + 1) % len(cases)
            self._save_state()
        if not rows:
            return {"outcome": "yielded", "cases": 0}
        passed = sum(1 for row in rows if row["passed"])
        classes: dict[str, int] = {}
        for row in rows:
            if not row["passed"]:
                classes[row["class"]] = classes.get(row["class"], 0) + 1
        self.ledger.record(
            "qa_pass", subject=f"{len(rows)} QA requests",
            reason=f"{passed} of {len(rows)} passed (plan only, nothing executed)"
                   + (f"; failures: {', '.join(f'{k} {v}' for k, v in sorted(classes.items()))}" if classes else ""),
            details={"passed": passed, "cases": len(rows), "classes": classes},
        )
        result = {"outcome": "yielded" if yielded else "done", "cases": len(rows), "passed": passed,
                  "failed": len(rows) - passed, "classes": classes}
        return result

    async def _run_case(self, case: QaCase) -> dict[str, Any]:
        from learning.evidence.hub_routing import consume_hub_routing_trace

        started = time.monotonic()
        error = None
        routes: list = []
        try:
            routes = await self.router.route_with_repair(case.request)
            score = score_routes(case, routes)
        except Exception as exc:  # a refused or unparsable plan is a failed case, never executed
            error = str(exc)[:400]
            score = {"passed": False, "proposed": None, "clarification": False}
        try:
            trace = consume_hub_routing_trace()
        except Exception:  # noqa: BLE001 - the trace is evidence only
            trace = []
        row = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "case_id": case.case_id,
               "request": case.request, "kind": case.kind, "source": case.source, "origin": case.origin,
               "expected": case.expected, "passed": score["passed"], "proposed": score["proposed"],
               "seconds": round(time.monotonic() - started, 2),
               "generations": len(trace),
               "repairs": sorted({repair for attempt in trace for repair in (attempt.format_repairs or [])})}
        if not score["passed"]:
            row["class"] = classify_failure(error=error, proposed=score["proposed"], expected=case.expected)
            if score["clarification"]:
                row["class"] = "clarification"
                row["missing"] = sorted({name for route in routes for name in
                                         (route.semantic_intent.missing_required_arguments
                                          if route.semantic_intent else [])})
                row["bound"] = sorted({name for route in routes for name in
                                       (route.semantic_intent.allowed_arguments if route.semantic_intent else {})})
            if error:
                row["refusal"] = _trusted_refusal(error)
            # The router's own sanitized trace of the plan(s) the model wrote, cut short: the evidence a reviewer (or
            # a later automated diagnosis) needs to see why the case failed. It is the router's stored trace, never
            # executed and never used as authority.
            row["plans"] = [str(getattr(attempt, "raw_response", ""))[:600] for attempt in trace][:2]
        self._append(row)
        return row

    # ---- storage -----------------------------------------------------------------------------------------------

    def _save_state(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f"state.json.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(self._state, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.directory / "state.json")

    def _append(self, row: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "findings.jsonl"
        if path.exists() and path.stat().st_size > MAX_FINDINGS_BYTES:
            os.replace(path, self.directory / "findings.1.jsonl")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def findings(self, limit: int = 200) -> list[dict]:
        try:
            lines = (self.directory / "findings.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        rows = []
        for line in lines[-limit:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows


_TRUSTED_NAME = re.compile(r"[a-z][a-z0-9_]{2,63}")


def _trusted_refusal(error: str) -> str:
    """The refusal text cut short; the router composes it from trusted names and fixed sentences only."""
    return " ".join(error.split())[:300]
