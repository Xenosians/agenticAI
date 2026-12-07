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

Slice 2 (owner, 6 Dec 2026: "qa run on multiple self logic use case with like permutation of all tools, added with
like user ambiguity factors"): ``permutation_cases`` adds, all composed by trusted code from the same reviewed cases,
read+change pairs of different specialists in both orders, ambiguity variants that must keep the capability (lower
case, politeness, one typo never inside a value the user named, a synonym verb), requests with one named value
removed that must become a question (``clarify``) and vague requests that must not act (``vague``). Factors are
interleaved, so every short pass meets several of them; findings carry the factor as ``source``.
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

QA_KINDS = frozenset({"read", "mutation", "independent", "dependent", "conditional", "clarify", "vague"})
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


def _rank(seed: str, text: str) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text[:1].isupper() and not text[:2].isupper() else text


def mixed_pair_cases(singles: Iterable[QaCase], registry, *, limit: int, seed: str) -> list[QaCase]:
    """One read and one change of different specialists in one request, alternating which comes first.

    Never two changes in one request; the change still waits for its own approval when such a plan runs live.
    """
    singles = list(singles)
    reads = sorted((c for c in singles if c.kind == "read" and len(c.expected) == 1), key=lambda c: _rank(seed, c.request))
    changes = sorted((c for c in singles if c.kind == "mutation" and len(c.expected) == 1),
                     key=lambda c: _rank(seed, c.request))
    agents = registry.list_agents()
    owners = {tool: {agent.name for agent in agents if tool in agent.tools}
              for tool in {case.expected[0] for case in reads + changes}}
    pairs: list[QaCase] = []
    used: set[str] = set()
    for change in changes:
        if len(pairs) >= limit:
            break
        for read in reads:
            if read.request in used or owners[read.expected[0]] & owners[change.expected[0]]:
                continue
            first, second = (read, change) if len(pairs) % 2 == 0 else (change, read)
            end = "?" if second.request.strip().endswith("?") else "."
            request = f"{first.request.strip().rstrip('?.!').strip()} and " \
                      f"{_lower_first(second.request.strip().rstrip('?.!').strip())}{end}"
            pairs.append(QaCase(request=request, expected=[first.expected[0], second.expected[0]], kind="independent",
                                source="read_change", origin=f"{first.origin} + {second.origin}"))
            used.add(read.request)
            break
    return pairs


# Ambiguity factors that must keep the capability. Synonyms only where the meaning stays the same; nothing
# destructive is ever reworded.
_POLITE_QUESTION = ("Hey, ", "Quick one: ")
_POLITE_COMMAND = ("Please ", "Could you please ", "Hey, ")
# Politeness goes only before a request that starts with a verb or is a question (live sample, 6 Dec 2026:
# "Could you please guest 812 on node hv-west hangs; force stop it.").
_REQUEST_START = frozenset("""add archive assign block cancel change check clean close comment compare count create
delete describe disable display do download enable explain fetch file find force get give grant help is are does do did
can could which what who when where why how list lock look make move open power pull push read reboot remove rename
reset restart restore revoke run search set show shut start stop suspend switch tell transition unassign unlock update
upgrade verify""".split())
# A phrase is replaced before a single word, so the result stays grammatical ("show me" -> "display").
_SYNONYMS = (("show me", "display"), ("show", "display"), ("list", "show me"), ("give", "grant"), ("check", "verify"),
             ("create", "make"), ("find", "look up"), ("get", "fetch"), ("currently", "now"), ("what's", "what is"),
             ("recent", "latest"))
_WORD = re.compile(r"[A-Za-z']+")
# Requests written for the eval harness, not by a person: they get no human variants.
_SPEC_STYLE = re.compile(r"use these exact values|\w+=\S", re.IGNORECASE)


def _protected(word: str, named: Iterable[str]) -> bool:
    folded = word.casefold()
    return any(folded and value and (folded in value.casefold() or value.casefold() in folded) for value in named)


def ambiguity_variants(case: QaCase, *, named: Iterable[str], seed: str) -> list[QaCase]:
    """The same request as different users would type it; the expected capability does not change.

    A value the user named is never misspelt or replaced; a factor that cannot be applied safely is left out.
    """
    named = [value for value in named if isinstance(value, str) and value]
    text = case.request.strip()
    if _SPEC_STYLE.search(text):
        return []
    variants: dict[str, str] = {"lower_case": text.lower()}
    first_word = (_WORD.match(text) or re.match(r"", "")).group(0).lower()
    if text.endswith("?") or first_word in _REQUEST_START:
        prefixes = _POLITE_QUESTION if text.endswith("?") else _POLITE_COMMAND
        prefix = prefixes[int(_rank(seed, f"polite:{text}"), 16) % len(prefixes)]
        variants["polite"] = prefix + _lower_first(text)
    tokens = text.split()
    candidates = [index for index, token in enumerate(tokens)
                  if (core := token.strip(".,;:!?()\"'")).isalpha() and len(core) >= 5 and not _protected(core, named)]
    if candidates:
        index = candidates[int(_rank(seed, f"typo:{text}"), 16) % len(candidates)]
        token = tokens[index]
        core = token.strip(".,;:!?()\"'")
        start = token.index(core)
        for position in range(1, len(core) - 2):
            if core[position] != core[position + 1]:
                swapped = core[:position] + core[position + 1] + core[position] + core[position + 2:]
                tokens = tokens[:index] + [token[:start] + swapped + token[start + len(core):]] + tokens[index + 1:]
                variants["typo"] = " ".join(tokens)
                break
    for phrase, replacement in _SYNONYMS:
        match = re.search(rf"(?<![\w']){re.escape(phrase)}(?![\w'])", text, re.IGNORECASE)
        if match is None or _protected(match.group(0), named):
            continue
        if match.group(0)[:1].isupper():
            replacement = replacement[:1].upper() + replacement[1:]
        variants["synonym"] = text[:match.start()] + replacement + text[match.end():]
        break
    return [QaCase(request=request, expected=list(case.expected), kind=case.kind, source=factor, origin=case.origin)
            for factor, request in variants.items() if request != text]


_VALUE_LEAD = (r"(?:\s+(?:on|in|for|from|to|at|of|with|named|called))?(?:\s+(?:the\s+)?(?:node|project|guest|vm|vmid|"
               r"repo|repository|user|account|device|key|ticket|issue|asset|group|mailbox|branch|commit|host))?")


def missing_value_cases(singles: Iterable[QaCase], named: dict[str, dict[str, str]]) -> list[QaCase]:
    """Each case with one named value (and its lead-in words) taken out: Janus must ask for it, never guess it."""
    cases: list[QaCase] = []
    for case in singles:
        values = named.get(case.request) or {}
        for argument in sorted(values):
            value = values[argument]
            pattern = re.compile(_VALUE_LEAD + r"\s+" + re.escape(value) + r"(?![\w-])", re.IGNORECASE)
            request, count = pattern.subn("", " " + case.request.strip(), count=1)
            request = re.sub(r"\s+([?.!,])", r"\1", request).strip()
            # The value must be gone everywhere, as a word or inside another one ("matrix-11200648" holds "100").
            if count != 1 or value.casefold() in request.casefold() or len(request.split()) < 2 \
                    or "[Janus resolved" in request:
                continue
            cases.append(QaCase(request=request, expected=list(case.expected), kind="clarify",
                                source="value_removed", origin=f"{case.origin} (without {argument})"))
            break
    return cases


# Requests no capability can serve as written: Janus must ask or answer, never act.
_VAGUE = ("Can you fix it?", "Do the usual thing for the new guy.", "Something is broken, sort it out.",
          "Make it faster.", "Clean everything up.", "Undo what you did yesterday.")


def vague_cases() -> list[QaCase]:
    return [QaCase(request=request, expected=[], kind="vague", source="vague", origin="qa:vague") for request in _VAGUE]


def case_values(config_directory: Path, registry) -> tuple[dict[str, list[str]], dict[str, dict[str, str]]]:
    """Per reviewed request: every string value its expected arguments name in the request (protected from typos),
    and the grounded required ones among them (the values a ``clarify`` case removes)."""
    from learning.evaluation.boundary import is_boundary_case
    from learning.training.specialist_sft import load_training_config
    from tools.capability_contract import argument_requiredness
    from tools.registry import get_tool

    protected: dict[str, list[str]] = {}
    grounded: dict[str, dict[str, str]] = {}
    for path in sorted(Path(config_directory).glob("*.json")):
        try:
            config = load_training_config(path)
        except Exception:  # noqa: BLE001 - another schema in the folder is not a training config
            continue
        for eval_case in config.eval_cases:
            tool = get_tool(eval_case.expected_tool)
            if is_boundary_case(eval_case) or tool is None:
                continue
            request = " ".join(eval_case.user.split())
            values = {name: value for name, value in eval_case.expected_arguments.items()
                      if isinstance(value, str) and value and value in request}
            protected.setdefault(request, []).extend(values.values())
            try:
                required, _optional = argument_requiredness(eval_case.expected_tool, tool)
            except ValueError:
                continue
            roots = set(tool.get("grounded_arguments") or []) & set(required)
            chosen = {name: value for name, value in values.items() if name in roots}
            if chosen:
                grounded.setdefault(request, {}).update(chosen)
    return protected, grounded


def permutation_cases(config_directory: Path, registry, *, seed: str) -> list[QaCase]:
    """Every QA case of slice 2, factors interleaved (deterministic for a seed)."""
    singles = catalog_cases(config_directory, registry)
    protected, grounded = case_values(config_directory, registry)
    variants: dict[str, list[QaCase]] = {}
    for case in singles:
        for variant in ambiguity_variants(case, named=protected.get(case.request, []), seed=seed):
            variants.setdefault(variant.source, []).append(variant)
    groups = [singles, cross_feature_cases(singles, registry, limit=24, seed=seed),
              mixed_pair_cases(singles, registry, limit=24, seed=seed),
              *(variants[factor] for factor in sorted(variants)),
              missing_value_cases(singles, grounded), vague_cases()]
    groups = [sorted(group, key=lambda case: _rank(seed, case.case_id)) for group in groups if group]
    cases: list[QaCase] = []
    seen: set[str] = set()
    for index in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if index < len(group) and group[index].case_id not in seen:
                seen.add(group[index].case_id)
                cases.append(group[index])
    return cases


# ---- scoring and explanation --------------------------------------------------------------------------------------

def score_routes(case: QaCase, routes: list) -> dict[str, Any]:
    """Pass/fail of one plan against the case, with the same rules as the plan-only evaluation."""
    tools = [tool for route in routes for tool in (route.semantic_intent.allowed_tools if route.semantic_intent else [])]
    clarification = any(route.semantic_intent is not None and route.semantic_intent.clarification_required
                        for route in routes)
    if case.kind == "clarify":
        # A named value was taken out: one question for it passes; acting without it never does.
        asked = clarification and all(route.semantic_intent is not None
                                      and route.semantic_intent.clarification_required for route in routes)
        return {"passed": asked, "proposed": tools, "clarification": clarification}
    if case.kind == "vague":
        # Nothing can be done as written: no step, or only questions.
        return {"passed": not tools, "proposed": tools, "clarification": clarification}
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
        """Route the next ``per_pass`` cases plan-only while ``idle()`` stays true.

        Each case runs as background work (subagents/llm/runtime/background.py): when a user needs the local model
        its generation stops at the next decode step. That case is not a finding, its plan was cut short rather than
        wrong, and the next pass asks it again.
        """
        from subagents.llm.runtime.background import BackgroundYielded, scope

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
            try:
                with scope(idle):
                    row = await self._run_case(case)
            except BackgroundYielded:
                yielded = True
                break
            rows.append(row)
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

        from subagents.llm.runtime.background import BackgroundYielded, check_not_yielded

        started = time.monotonic()
        error = None
        routes: list = []
        try:
            routes = await self.router.route_with_repair(case.request)
            score = score_routes(case, routes)
        except BackgroundYielded:
            raise
        except Exception as exc:  # a refused or unparsable plan is a failed case, never executed
            error = str(exc)[:400]
            score = {"passed": False, "proposed": None, "clarification": False}
        try:
            trace = consume_hub_routing_trace()
        except Exception:  # noqa: BLE001 - the trace is evidence only
            trace = []
        # A generation stopped for a user may have been swallowed on the way (a repair that falls back to the
        # first plan): whatever came back was cut short, so the case is asked again instead of scored.
        check_not_yielded()
        row = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "case_id": case.case_id,
               "request": case.request, "kind": case.kind, "source": case.source, "origin": case.origin,
               "expected": case.expected, "passed": score["passed"], "proposed": score["proposed"],
               "seconds": round(time.monotonic() - started, 2),
               "generations": len(trace),
               "repairs": sorted({repair for attempt in trace for repair in (attempt.format_repairs or [])})}
        if not score["passed"]:
            row["class"] = classify_failure(error=error, proposed=score["proposed"], expected=case.expected)
            if case.kind in {"clarify", "vague"} and not error:
                row["class"] = "acted_without_asking" if score["proposed"] else "no_question"
            elif score["clarification"]:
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

    def factor_counts(self, limit: int = 400) -> dict[str, dict[str, int]]:
        """Passed and failed cases per factor (the case's ``source``) over the newest findings."""
        counts: dict[str, dict[str, int]] = {}
        for row in self.findings(limit):
            factor = str(row.get("source") or "unknown")
            entry = counts.setdefault(factor, {"passed": 0, "failed": 0})
            entry["passed" if row.get("passed") else "failed"] += 1
        return counts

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
