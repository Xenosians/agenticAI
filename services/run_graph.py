"""Janus run graph: an explicit graph of the governed pipeline, and per-job traces of what each node did and why.

Owner, 22 Dec 2026: "open telemetry, langgraph (... for visualizing why steps of the LLM thinking, hub, multiagent and
or specialized agents) with history ... as much detail as possible so that the LLM can callback the previous solution
with a diffrent parameter ... if not make something simillar to what i describe instead that can fit into our system".

The runtime stays Janus's own guarded orchestrator. This module only observes it:

* ``PIPELINE`` is the static graph (nodes and edges, LangGraph vocabulary), exported as Mermaid or JSON.
* ``run_trace(job_id, attempt, owner)`` opens a trace for one job attempt; ``step(node, **fields)`` and
  ``record(node, **fields)`` add spans to it from anywhere below (a ContextVar carries it). Outside a trace both are
  no-ops, so tests and background work are unaffected.
* Spans carry OpenTelemetry GenAI semantic-convention names (``gen_ai.operation.name``, ``gen_ai.request.model``,
  ``gen_ai.usage.input_tokens`` ...) so the same records export over OTLP to any open-source viewer later.
* Finished traces are appended to one JSONL file per owner, owner-only file modes. Fields are allowlisted: names,
  counts, durations, statuses and reason codes. Request text, arguments, answers and provider output are never kept.

An observer failure never changes the job: every write is best effort.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "janus-run-trace.v1"

# The governed pipeline, in order. Every node is code Janus already runs; none is optional authority.
NODES: tuple[tuple[str, str], ...] = (
    ("request", "The owner's message reaches the AI"),
    ("calculator", "Trusted exact calculation, answered before routing"),
    ("selector", "Deterministic candidate selection (search over the trusted catalog)"),
    ("router", "The hub model plans delegations from the disclosed capabilities"),
    ("repair", "One bounded repair generation when the trusted contract rejects the plan"),
    ("target_resolution", "Proxmox targets looked up in the owner's live inventory"),
    ("specialist", "A specialist model proposes one tool call"),
    ("semantic_guard", "The proposal is checked against the validated intent"),
    ("gateway", "Tool gateway: policy, approval requirement, governed execution"),
    ("approval", "The owner approves or rejects the exact change"),
    ("tool", "The tool runs against the real provider"),
    ("synthesis", "The answer is written from the tools' own results"),
    ("answer", "The result is returned to Phoenix"),
)
EDGES: tuple[tuple[str, str, str], ...] = (
    ("request", "calculator", "always"),
    ("calculator", "answer", "exact calculation"),
    ("calculator", "selector", "not a calculation"),
    ("selector", "router", "candidates or full catalog"),
    ("router", "repair", "plan rejected by the trusted contract"),
    ("repair", "target_resolution", "repaired plan"),
    ("router", "target_resolution", "valid plan"),
    ("router", "synthesis", "no delegation (conversation)"),
    ("target_resolution", "specialist", "per delegation"),
    ("specialist", "semantic_guard", "proposed tool call"),
    ("semantic_guard", "gateway", "allowed"),
    ("semantic_guard", "synthesis", "denied"),
    ("gateway", "approval", "change needs the owner"),
    ("gateway", "tool", "read or approved"),
    ("approval", "tool", "approved"),
    ("approval", "synthesis", "rejected"),
    ("tool", "synthesis", "result"),
    ("synthesis", "answer", "always"),
)
NODE_NAMES = frozenset(name for name, _ in NODES)

# Allowlisted span fields: name -> accepted type(s). Anything else is dropped, so no free text can leak in.
_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    "status": (str,), "reason": (str,), "agent": (str,), "tool": (str,), "stage": (str,), "adapter": (str,),
    "model": (str,), "outcome": (str,), "decision": (str,), "error_type": (str,), "repair_of": (str,),
    "candidates": (int,), "capabilities": (int,), "confidence": (int, float), "widening": (int,), "fallback": (bool,),
    "input_tokens": (int,), "output_tokens": (int,), "token_budget": (int,), "dropped_messages": (int,),
    "first_token_ms": (int, float), "queue_ms": (int, float), "recalled": (bool,), "approval_required": (bool,),
}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,79}")
# Model identifiers carry a provider prefix ("cc/claude-sonnet-5-5", "org/model"); still one token, never prose.
_MODEL = re.compile(r"[a-z0-9][a-z0-9_.:/-]{0,119}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_OTEL_NAMES = {"model": "gen_ai.request.model", "input_tokens": "gen_ai.usage.input_tokens",
               "output_tokens": "gen_ai.usage.output_tokens", "agent": "gen_ai.agent.name",
               "tool": "gen_ai.tool.name", "stage": "janus.stage", "status": "janus.status", "reason": "janus.reason"}
MAX_SPANS = 200


def _clean(fields: dict[str, Any]) -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for key, value in fields.items():
        kinds = _FIELD_TYPES.get(key)
        if kinds is None or value is None or isinstance(value, bool) and bool not in kinds:
            continue
        if not isinstance(value, kinds):
            continue
        if isinstance(value, str):
            value = value.strip().lower()
            if not (_MODEL if key == "model" else _TOKEN).fullmatch(value):
                continue
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if value != value or value < 0 or value > 1e12:
                continue
        kept[key] = value
    return kept


@dataclass
class Span:
    node: str
    started_ms: float
    duration_ms: float | None = None
    fields: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"node": self.node, "started_ms": round(self.started_ms, 1),
                "duration_ms": None if self.duration_ms is None else round(self.duration_ms, 1), **self.fields}


@dataclass
class RunTrace:
    job_id: str
    attempt: int
    owner: str
    started: float = field(default_factory=time.monotonic)
    started_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    spans: list[Span] = field(default_factory=list)
    truncated: bool = False

    def add(self, node: str, started: float, duration: float | None, fields: dict[str, Any]) -> None:
        if node not in NODE_NAMES:
            return
        if len(self.spans) >= MAX_SPANS:
            self.truncated = True
            return
        self.spans.append(Span(node, (started - self.started) * 1000,
                               None if duration is None else duration * 1000, _clean(fields)))

    def as_dict(self, status: str | None = None) -> dict[str, Any]:
        return {"schema": SCHEMA, "trace_id": uuid.uuid4().hex, "job_id": self.job_id, "attempt": self.attempt,
                "started_at": self.started_at, "status": _clean({"status": status}).get("status"),
                "duration_ms": round((time.monotonic() - self.started) * 1000, 1), "truncated": self.truncated,
                "spans": [span.as_dict() for span in self.spans]}


_current: ContextVar[RunTrace | None] = ContextVar("janus_run_trace", default=None)
_write_lock = threading.Lock()


def current() -> RunTrace | None:
    return _current.get()


def record(node: str, **fields: Any) -> None:
    """One instantaneous span on the current trace; a no-op outside a trace. Never raises."""
    trace = _current.get()
    if trace is None:
        return
    try:
        trace.add(node, time.monotonic(), None, fields)
    except Exception:
        pass


@contextmanager
def step(node: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """A timed span; the yielded dict may receive more allowlisted fields before the step ends."""
    trace = _current.get()
    extra: dict[str, Any] = {}
    started = time.monotonic()
    try:
        yield extra
    finally:
        if trace is not None:
            try:
                trace.add(node, started, time.monotonic() - started, {**fields, **extra})
            except Exception:
                pass


def _owner_file(root: Path, owner: str) -> Path | None:
    if not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", owner):
        return None
    return root / f"{owner}.jsonl"


@contextmanager
def run_trace(root: Any, job_id: str, attempt: int, owner: str | None) -> Iterator[RunTrace | None]:
    """Trace one job attempt. With no store or no valid identity, nothing is traced (and nothing breaks)."""
    store = _store_path(root)
    if (store is None or not isinstance(job_id, str) or not _HEX32.fullmatch(job_id)
            or type(attempt) is not int or attempt < 1 or not isinstance(owner, str)
            or _owner_file(store, owner) is None):
        yield None
        return
    trace = RunTrace(job_id, attempt, owner)
    token = _current.set(trace)
    status = {"value": None}
    try:
        yield trace
    except BaseException:
        status["value"] = "error"
        raise
    finally:
        _current.reset(token)
        finish(store, trace, status["value"] or _final_status(trace))


def _store_path(root: Any) -> Path | None:
    """The trace store as a Path, or None (tracing off) for anything that is not a usable path."""
    if isinstance(root, Path):
        return root
    if isinstance(root, str) and root.strip():
        return Path(root)
    return None


def _final_status(trace: RunTrace) -> str:
    answers = [span for span in trace.spans if span.node == "answer"]
    return answers[-1].fields.get("status", "unknown") if answers else "unknown"


# Inference stage (subagents/llm/runtime/stages.py) -> graph node. Unlisted stages are not drawn.
_STAGE_NODES = {"CONTROL_ROUTING": "router", "CANDIDATE_NARROWING": "router", "SEMANTIC_ROUTING": "router",
                "SEMANTIC_ROUTING_BROAD": "router", "NETWORKING": "router", "NETWORKING_SELECTED": "router",
                "REPAIR": "repair", "SPECIALIST_REASONING": "specialist", "PRIMARY_RESPONSE": "synthesis",
                "SYNTHESIS": "synthesis"}


def record_inference(metric: Any) -> None:
    """One model generation as a timed span (from the single inference observation boundary). Never raises."""
    trace = _current.get()
    if trace is None:
        return
    try:
        stage = str(getattr(metric, "stage", "") or "")
        node = _STAGE_NODES.get(stage)
        if node is None:
            return
        total = float(getattr(metric, "total_seconds", 0.0) or 0.0)
        first = getattr(metric, "first_token_seconds", None)
        queued = getattr(metric, "queue_wait_seconds", None)
        fields = {"stage": stage, "model": getattr(metric, "model_key", None),
                  "adapter": getattr(metric, "adapter", None), "outcome": getattr(metric, "outcome", None),
                  "error_type": getattr(metric, "error_type", None), "repair_of": getattr(metric, "repair_of", None),
                  "agent": getattr(metric, "role", None),
                  "input_tokens": getattr(metric, "estimated_input_tokens", None),
                  "output_tokens": getattr(metric, "generated_tokens", None),
                  "token_budget": getattr(metric, "request_token_budget", None),
                  "dropped_messages": getattr(metric, "dropped_messages", None),
                  "first_token_ms": None if first is None else float(first) * 1000,
                  "queue_ms": None if queued is None else float(queued) * 1000}
        trace.add(node, time.monotonic() - max(total, 0.0), max(total, 0.0), fields)
    except Exception:
        pass


def finish(root: Path, trace: RunTrace, status: str | None) -> bool:
    """Append the trace to the owner's JSONL store (0600 file in a 0700 directory). Best effort."""
    path = _owner_file(root, trace.owner)
    if path is None:
        return False
    try:
        with _write_lock:
            root.mkdir(parents=True, exist_ok=True)
            os.chmod(root, 0o700)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(trace.as_dict(status), sort_keys=True, separators=(",", ":")) + "\n")
        return True
    except Exception:
        return False


def read_traces(root: Path, owner: str, *, limit: int = 50, job_id: str | None = None) -> list[dict[str, Any]]:
    """The owner's newest traces (newest first), optionally one job's attempts; only that owner's file is read."""
    path = _owner_file(Path(root), owner)
    if path is None or not path.exists():
        return []
    limit = max(1, min(200, int(limit)))
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("schema") != SCHEMA or (job_id is not None and row.get("job_id") != job_id):
                continue
            rows.append(row)
    return list(reversed(rows))[:limit]


def otel_attributes(span: dict[str, Any]) -> dict[str, Any]:
    """A span's fields under OpenTelemetry GenAI semantic-convention names (for an OTLP exporter)."""
    attributes = {"janus.node": span.get("node")}
    for key, value in span.items():
        if key in {"node", "started_ms", "duration_ms"}:
            continue
        attributes[_OTEL_NAMES.get(key, f"janus.{key}")] = value
    if span.get("node") in {"router", "repair", "specialist", "synthesis"}:
        attributes["gen_ai.operation.name"] = "chat"
    elif span.get("node") == "tool":
        attributes["gen_ai.operation.name"] = "execute_tool"
    return attributes


def mermaid() -> str:
    """The static pipeline graph as Mermaid flowchart text."""
    lines = ["flowchart TD"]
    lines += [f'  {name}["{name}"]' for name, _ in NODES]
    lines += [f"  {source} -->|{label}| {target}" for source, target, label in EDGES]
    return "\n".join(lines)


def graph_json() -> dict[str, Any]:
    return {"schema": "janus-run-graph.v1",
            "nodes": [{"id": name, "description": description} for name, description in NODES],
            "edges": [{"source": source, "target": target, "when": label} for source, target, label in EDGES]}
