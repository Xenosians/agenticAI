"""Janus run graph: an explicit graph of the governed pipeline, and per-job traces of what each node did and why.

Owner, 22 Dec 2026: "open telemetry, langgraph (... for visualizing why steps of the LLM thinking, hub, multiagent and
or specialized agents) with history ... if not make something simillar to what i describe instead that can fit into our
system"; 28 Dec 2026: the graph is its own dashboard, combined with OpenTelemetry.

The runtime stays Janus's own guarded orchestrator. This module only observes it:

* ``PIPELINE`` (``NODES`` and ``EDGES``) is the static graph, LangGraph vocabulary, exported as Mermaid or JSON.
* ``run_trace(root, job_id, attempt, owner)`` opens a trace for one job attempt. ``step(node, **fields)`` is a timed
  span, ``record(node, **fields)`` an instantaneous one; both nest under the step they run in, also across parallel
  specialists (ContextVars carry the trace and the parent). Outside a trace both are no-ops.
* ``approval_trace(root, owner, approval_id)`` adds the owner's later decision, and what it ran, to the trace of the
  job that proposed the change.
* Traces and spans carry OpenTelemetry ids and GenAI semantic-convention names, so ``otlp`` exports the same records
  to any OpenTelemetry viewer.
* Traces are kept in one JSONL file per owner, owner-only file modes, the newest within ``MAX_STORE_BYTES``. Fields are
  allowlisted: names, counts, durations, statuses, ids and reason codes. Request text, arguments, answers and provider
  output are never kept.

An observer failure never changes the job: every write is best effort.
"""
from __future__ import annotations

import asyncio
import calendar
import hashlib
import json
import os
import re
import secrets
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "janus-run-trace.v1"
# A later part of a stored trace: the owner's decision on a change it proposed, and what that ran.
CONTINUATION_SCHEMA = "janus-run-trace-continuation.v1"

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
    ("request", "calculator", "a new request"),
    ("request", "selector", "a reply to Janus's question"),
    ("request", "router", "a reviewed workflow"),
    ("calculator", "answer", "exact calculation"),
    ("calculator", "selector", "not a calculation"),
    ("calculator", "router", "full catalog, nothing narrowed"),
    ("selector", "router", "candidates or full catalog"),
    ("router", "repair", "plan rejected by the trusted contract"),
    ("router", "target_resolution", "valid plan"),
    ("router", "synthesis", "no delegation (conversation)"),
    ("router", "answer", "no valid plan"),
    ("repair", "target_resolution", "repaired plan"),
    ("repair", "synthesis", "no delegation after the repair"),
    ("repair", "answer", "still no valid plan"),
    ("target_resolution", "specialist", "per delegation"),
    ("target_resolution", "synthesis", "a question for the owner"),
    ("specialist", "semantic_guard", "proposed tool call"),
    ("specialist", "synthesis", "no usable call"),
    ("semantic_guard", "gateway", "allowed"),
    ("semantic_guard", "synthesis", "denied"),
    ("gateway", "approval", "change needs the owner"),
    ("gateway", "tool", "read"),
    ("gateway", "synthesis", "refused, or waiting for the owner"),
    ("approval", "tool", "approved"),
    ("approval", "answer", "rejected, or refused before it ran"),
    ("tool", "synthesis", "result"),
    ("tool", "answer", "approved change finished"),
    ("synthesis", "answer", "always"),
)
NODE_NAMES = frozenset(name for name, _ in NODES)
_EDGE_PAIRS = frozenset((source, target) for source, target, _ in EDGES)

# Allowlisted span fields: name -> accepted type(s). Anything else is dropped, so no free text can leak in.
_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    "status": (str,), "reason": (str,), "agent": (str,), "tool": (str,), "stage": (str,), "adapter": (str,),
    "model": (str,), "provider": (str,), "outcome": (str,), "decision": (str,), "error_type": (str,),
    "repair_of": (str,), "approval_id": (str,),
    "candidates": (int,), "capabilities": (int,), "confidence": (int, float), "widening": (int,), "fallback": (bool,),
    "input_tokens": (int,), "output_tokens": (int,), "estimated": (bool,), "token_budget": (int,),
    "dropped_messages": (int,), "first_token_ms": (int, float), "queue_ms": (int, float), "recalled": (bool,),
    "approval_required": (bool,),
}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,79}")
# Model identifiers carry a provider prefix ("cc/claude-sonnet-5-5", "org/model"); still one token, never prose.
_MODEL = re.compile(r"[a-z0-9][a-z0-9_.:/-]{0,119}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
MAX_SPANS = 200
# About 1,500 runs per owner. The oldest are dropped when a new run would pass it.
MAX_STORE_BYTES = 4 * 1024 * 1024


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
    span_id: str
    parent_id: str
    started_ms: float
    duration_ms: float | None = None
    fields: dict[str, Any] = field(default_factory=dict)
    # A step that has not ended yet; seen only while its job runs.
    open: bool = False

    def close(self, seconds: float, fields: dict[str, Any]) -> None:
        self.open = False
        self.duration_ms = seconds * 1000
        self.fields.update(_clean(fields))

    def as_dict(self) -> dict[str, Any]:
        row = {"node": self.node, "span_id": self.span_id, "parent_id": self.parent_id,
               "started_ms": round(self.started_ms, 1),
               "duration_ms": None if self.duration_ms is None else round(self.duration_ms, 1), **self.fields}
        if self.open:
            row["open"] = True
        return row


@dataclass
class RunTrace:
    job_id: str
    attempt: int
    owner: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # The parent of every top-level step: the job itself, or for a continuation the gateway step that asked the owner.
    root_span_id: str = field(default_factory=lambda: secrets.token_hex(8))
    continuation: bool = False
    started: float = field(default_factory=time.monotonic)
    started_unix_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    spans: list[Span] = field(default_factory=list)
    truncated: bool = False

    def add(self, node: str, started: float, duration: float | None, fields: dict[str, Any], *,
            parent: str | None = None, still_open: bool = False) -> Span | None:
        if node not in NODE_NAMES:
            return None
        if len(self.spans) >= MAX_SPANS:
            self.truncated = True
            return None
        span = Span(node, secrets.token_hex(8), parent or self.root_span_id,
                    max(0.0, (started - self.started) * 1000), None if duration is None else duration * 1000,
                    _clean(fields), still_open)
        self.spans.append(span)
        return span

    def as_dict(self, status: str | None = None) -> dict[str, Any]:
        """The stored row; steps are listed in the order they started."""
        return {"schema": CONTINUATION_SCHEMA if self.continuation else SCHEMA, "trace_id": self.trace_id,
                "parent_span_id" if self.continuation else "root_span_id": self.root_span_id,
                "job_id": self.job_id, "attempt": self.attempt,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started_unix_ms // 1000)),
                "started_unix_ms": self.started_unix_ms, "status": _clean({"status": status}).get("status"),
                "duration_ms": round((time.monotonic() - self.started) * 1000, 1), "truncated": self.truncated,
                "spans": [span.as_dict() for span in sorted(self.spans, key=lambda span: span.started_ms)]}


_current: ContextVar[RunTrace | None] = ContextVar("janus_run_trace", default=None)
_parent: ContextVar[str | None] = ContextVar("janus_run_step", default=None)
_write_lock = threading.Lock()
# Traces whose job is still running (id -> store, trace), so its steps so far can be read.
_running: dict[int, tuple[Path, RunTrace]] = {}


def current() -> RunTrace | None:
    return _current.get()


def _reset(variable: ContextVar, token: Token) -> None:
    try:
        variable.reset(token)
    except ValueError:
        pass  # Closed from another context; the observer never raises into the job.


def record(node: str, **fields: Any) -> None:
    """One instantaneous span on the current trace; a no-op outside a trace. Never raises."""
    trace = _current.get()
    if trace is None:
        return
    try:
        trace.add(node, time.monotonic(), None, fields, parent=_parent.get())
    except Exception:
        pass


@contextmanager
def step(node: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """A timed span; what is recorded inside it nests under it.

    The yielded dict may receive more allowlisted fields before the step ends. An exception marks the step and
    propagates unchanged.
    """
    trace = _current.get()
    extra: dict[str, Any] = {}
    span = token = None
    started = time.monotonic()
    if trace is not None:
        try:
            span = trace.add(node, started, None, fields, parent=_parent.get(), still_open=True)
        except Exception:
            span = None
        if span is not None:
            token = _parent.set(span.span_id)
    try:
        yield extra
    except BaseException as exc:
        extra["status"] = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
        extra["error_type"] = type(exc).__name__
        raise
    finally:
        if token is not None:
            _reset(_parent, token)
        if span is not None:
            try:
                span.close(time.monotonic() - started, extra)
            except Exception:
                pass


def _owner_file(root: Path, owner: Any) -> Path | None:
    if not isinstance(owner, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", owner):
        return None
    return root / f"{owner}.jsonl"


def _store_path(root: Any) -> Path | None:
    """The trace store as a Path, or None (tracing off) for anything that is not a usable path."""
    if isinstance(root, Path):
        return root
    if isinstance(root, str) and root.strip():
        return Path(root)
    return None


@contextmanager
def run_trace(root: Any, job_id: str, attempt: int, owner: str | None) -> Iterator[RunTrace | None]:
    """Trace one job attempt. With no store or no valid identity, nothing is traced (and nothing breaks)."""
    store = _store_path(root)
    if (store is None or not isinstance(job_id, str) or not _HEX32.fullmatch(job_id)
            or type(attempt) is not int or attempt < 1 or not isinstance(owner, str)
            or _owner_file(store, owner) is None):
        yield None
        return
    yield from _traced(store, RunTrace(job_id, attempt, owner))


@contextmanager
def approval_trace(root: Any, owner: Any, approval_id: Any) -> Iterator[RunTrace | None]:
    """The owner's decision on a proposed change, as a later part of the trace of the job that proposed it.

    It nests under the gateway step that asked. A proposal this owner's store does not hold is not traced, and nothing
    is kept unless an ``approval`` step was recorded: a refused confirmation or a replayed answer decided nothing.
    """
    store = _store_path(root)
    try:
        proposal = _proposal(store, owner, approval_id)
    except Exception:
        proposal = None
    if store is None or proposal is None:
        yield None
        return
    row, gateway_id = proposal
    yield from _traced(store, RunTrace(row["job_id"], row["attempt"], owner, trace_id=row["trace_id"],
                                       root_span_id=gateway_id, continuation=True))


def _traced(store: Path, trace: RunTrace) -> Iterator[RunTrace]:
    current_token, parent_token = _current.set(trace), _parent.set(None)
    _running[id(trace)] = (store, trace)
    status = None
    try:
        yield trace
    except BaseException as exc:
        status = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
        raise
    finally:
        _reset(_parent, parent_token)
        _reset(_current, current_token)
        if not trace.continuation or any(span.node == "approval" for span in trace.spans):
            finish(store, trace, status or _final_status(trace))
        _running.pop(id(trace), None)


def _final_status(trace: RunTrace) -> str:
    answers = [span for span in trace.spans if span.node == "answer"]
    return answers[-1].fields.get("status", "unknown") if answers else "unknown"


# Inference stage (subagents/llm/runtime/stages.py) -> graph node. Unlisted stages are not drawn. A repair is drawn on
# the node whose output it repairs: the hub's plan, or a specialist's call.
_SPECIALIST_STAGES = frozenset({"SPECIALIST_REASONING", "NETWORKING", "NETWORKING_SELECTED"})
_STAGE_NODES = {"CONTROL_ROUTING": "router", "CANDIDATE_NARROWING": "router", "SEMANTIC_ROUTING": "router",
                "SEMANTIC_ROUTING_BROAD": "router", "REPAIR": "repair", "PRIMARY_RESPONSE": "synthesis",
                "SYNTHESIS": "synthesis", **{stage: "specialist" for stage in _SPECIALIST_STAGES}}


def record_inference(metric: Any) -> None:
    """One model generation as a timed span (from the single inference observation boundary). Never raises.

    The model is the one that answered (``answered_by``), which for a selected connection is not the registered local
    key. Token counts are the ones the model or provider reported; an input count without one is Janus's own estimate
    and says so.
    """
    trace = _current.get()
    if trace is None:
        return
    try:
        stage = str(getattr(metric, "stage", "") or "")
        repair_of = getattr(metric, "repair_of", None)
        node = "specialist" if stage == "REPAIR" and repair_of in _SPECIALIST_STAGES else _STAGE_NODES.get(stage)
        if node is None:
            return
        total = max(float(getattr(metric, "total_seconds", 0.0) or 0.0), 0.0)
        first = getattr(metric, "first_token_seconds", None)
        queued = getattr(metric, "queue_wait_seconds", None)
        read, written = getattr(metric, "input_tokens", None), getattr(metric, "output_tokens", None)
        estimate = getattr(metric, "estimated_input_tokens", None)
        fields = {"stage": stage, "model": getattr(metric, "answered_by", None) or getattr(metric, "model_key", None),
                  "provider": getattr(metric, "provider", None),
                  "adapter": getattr(metric, "adapter", None), "outcome": getattr(metric, "outcome", None),
                  "error_type": getattr(metric, "error_type", None), "repair_of": repair_of,
                  "agent": getattr(metric, "role", None),
                  "input_tokens": estimate if read is None else read,
                  "estimated": True if read is None and estimate is not None else None,
                  "output_tokens": getattr(metric, "generated_tokens", None) if written is None else written,
                  "token_budget": getattr(metric, "request_token_budget", None),
                  "dropped_messages": getattr(metric, "dropped_messages", None),
                  "first_token_ms": None if first is None else float(first) * 1000,
                  "queue_ms": None if queued is None else float(queued) * 1000}
        trace.add(node, time.monotonic() - total, total, fields, parent=_parent.get())
    except Exception:
        pass


def finish(root: Path, trace: RunTrace, status: str | None) -> bool:
    """Append the trace to the owner's JSONL store (0600 file in a 0700 directory). Best effort."""
    path = _owner_file(root, trace.owner)
    if path is None:
        return False
    try:
        line = (json.dumps(trace.as_dict(status), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        with _write_lock:
            root.mkdir(parents=True, exist_ok=True)
            os.chmod(root, 0o700)
            if path.exists() and path.stat().st_size + len(line) > MAX_STORE_BYTES:
                _keep_newest(path, MAX_STORE_BYTES // 2 - len(line))
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab") as handle:
                handle.write(line)
        return True
    except Exception:
        return False


def _keep_newest(path: Path, budget: int) -> None:
    """Rewrite the store with its newest rows only (atomic, owner-only like the store itself)."""
    kept, used = [], 0
    for line in reversed(path.read_bytes().splitlines(keepends=True)):
        used += len(line)
        if used > budget:
            break
        kept.append(line)
    replacement = path.with_suffix(".tmp")
    with os.fdopen(os.open(replacement, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as handle:
        handle.writelines(reversed(kept))
    os.replace(replacement, path)


def _newest_rows(path: Path, containing: str | None) -> Iterator[dict[str, Any]]:
    """The store's rows, newest first; a line that is not a JSON object is skipped."""
    if not path.exists():
        return
    needle = None if containing is None else containing.encode("utf-8")
    for line in reversed(path.read_bytes().splitlines()):
        if needle is not None and needle not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            yield row


def _proposal(store: Path | None, owner: Any, approval_id: Any) -> tuple[dict[str, Any], str] | None:
    """The owner's stored row whose gateway step asked for this approval, and that step's id."""
    path = None if store is None else _owner_file(store, owner)
    if path is None or not isinstance(approval_id, str) or not _TOKEN.fullmatch(approval_id):
        return None
    for row in _newest_rows(path, approval_id):
        for span in row.get("spans", []):
            if span.get("node") == "gateway" and span.get("approval_id") == approval_id and span.get("span_id"):
                return row, span["span_id"]
    return None


def read_traces(root: Path, owner: str, *, limit: int = 50, job_id: str | None = None) -> list[dict[str, Any]]:
    """The owner's newest traces (newest first), optionally one job's attempts; only that owner's file is read.

    Each row gains ``edges`` (the graph edges it took) and ``continuations`` (the owner's later decisions and what they
    ran, oldest first). A job still running comes first with its steps so far and the status ``running``.
    """
    store = Path(root)
    path = _owner_file(store, owner)
    if path is None:
        return []
    limit = max(1, min(200, int(limit)))
    # Taken before the file is read: a job that ends in between is in both, and its stored row wins.
    running = [trace for kept, trace in list(_running.values())
               if kept == store and trace.owner == owner and job_id in (None, trace.job_id)]
    rows: list[dict[str, Any]] = []
    parts: dict[Any, dict[Any, dict[str, Any]]] = {}
    for row in _newest_rows(path, job_id):
        if row.get("schema") == CONTINUATION_SCHEMA:
            parts.setdefault(row.get("trace_id"), {})[row.get("parent_span_id")] = row
        elif row.get("schema") == SCHEMA and job_id in (None, row.get("job_id")):
            rows.append(row)
            if len(rows) == limit:
                break
    stored = {row.get("trace_id") for row in rows}
    current_rows = []
    for trace in running:
        if trace.continuation:
            parts.setdefault(trace.trace_id, {}).setdefault(trace.root_span_id, trace.as_dict("running"))
        elif trace.trace_id not in stored:
            current_rows.append(trace.as_dict("running"))
    return [_joined(row, list(parts.get(row.get("trace_id"), {}).values()))
            for row in [*reversed(current_rows), *rows][:limit]]


def _joined(row: dict[str, Any], parts: list[dict[str, Any]]) -> dict[str, Any]:
    row = _with_ids(row)
    parts = sorted(parts, key=lambda part: part["started_unix_ms"])
    return {**row, "continuations": parts,
            "edges": _edges([span for part in (row, *parts) for span in part["spans"]])}


def _with_ids(row: dict[str, Any]) -> dict[str, Any]:
    """A row stored before spans had ids (22 Dec 2026) gets stable ones derived from its trace id."""
    if row.get("root_span_id"):
        return row

    def derived(name: object) -> str:
        return hashlib.sha256(f"{row.get('trace_id')}:{name}".encode("utf-8")).hexdigest()[:16]

    try:
        started = calendar.timegm(time.strptime(str(row.get("started_at")), "%Y-%m-%dT%H:%M:%SZ")) * 1000
    except ValueError:
        started = 0
    root = derived("root")
    return {**row, "root_span_id": root, "started_unix_ms": started,
            "spans": [{**span, "span_id": derived(index), "parent_id": root}
                      for index, span in enumerate(row.get("spans", []))]}


def _edges(spans: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The graph edges these steps took: each step is joined to the step that led to it.

    That is the latest earlier step with an edge into it, first within the same branch (one specialist's own steps),
    so parallel specialists are not mixed up. An answer is written from every specialist, so each one's last step leads
    to it. A gateway that asked the owner leads to the approval before the owner has decided.
    """
    by_id = {span["span_id"]: span for span in spans}

    def branch(span: dict[str, Any]) -> dict[str, Any]:
        for _ in spans:
            above = by_id.get(span["parent_id"])
            if above is None:
                break
            span = above
        return span

    branches = [branch(span) for span in spans]
    taken: set[tuple[str, str]] = set()
    for index, span in enumerate(spans):
        node = span["node"]
        if node == "gateway" and span.get("approval_required"):
            taken.add(("gateway", "approval"))
        earlier = [place for place in range(index) if (spans[place]["node"], node) in _EDGE_PAIRS]
        if not earlier:
            continue
        own = [place for place in earlier if branches[place] is branches[index]]
        sources = [(own or earlier)[-1]]
        if not own and node == "synthesis":
            last_of_each = {id(branches[place]): place for place in earlier if branches[place]["node"] == "specialist"}
            sources = list(last_of_each.values()) or sources
        taken.update((spans[place]["node"], node) for place in sources)
    return [{"source": source, "target": target} for source, target, _ in EDGES if (source, target) in taken]


# --- OpenTelemetry ----------------------------------------------------------------------------------------------------

_OTEL_NAMES = {"model": "gen_ai.request.model", "provider": "gen_ai.provider.name",
               "input_tokens": "gen_ai.usage.input_tokens", "output_tokens": "gen_ai.usage.output_tokens",
               "agent": "gen_ai.agent.name", "tool": "gen_ai.tool.name", "error_type": "error.type"}
_SPAN_IDENTITY = frozenset({"node", "span_id", "parent_id", "started_ms", "duration_ms", "open"})
_MODEL_NODES = frozenset({"router", "repair", "specialist", "synthesis"})
_FAILED = frozenset({"error", "partial_error", "failed", "outcome_unknown", "unresolved"})
_INTERNAL, _CLIENT = 1, 3


def _operation(span: dict[str, Any]) -> tuple[str, Any] | None:
    """The GenAI operation of a span and its subject; None for Janus's own governance steps."""
    if span.get("node") in _MODEL_NODES and span.get("model"):
        return "chat", span["model"]
    if span.get("node") == "specialist":
        return "invoke_agent", span.get("agent")
    if span.get("node") == "tool":
        return "execute_tool", span.get("tool")
    return None


def otel_attributes(span: dict[str, Any]) -> dict[str, Any]:
    """A span's fields under OpenTelemetry GenAI semantic-convention names."""
    attributes = {"janus.node": span.get("node")}
    for key, value in span.items():
        if key not in _SPAN_IDENTITY:
            attributes[_OTEL_NAMES.get(key, f"janus.{key}")] = value
    operation = _operation(span)
    if operation is not None:
        attributes["gen_ai.operation.name"] = operation[0]
    return attributes


def _otlp_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    return {"doubleValue": value} if isinstance(value, float) else {"stringValue": str(value)}


def _otlp_span(trace_id: str, span_id: str, parent_id: str | None, name: str, kind: int, started_ns: int,
               duration_ms: float | None, attributes: dict[str, Any], failed: bool) -> dict[str, Any]:
    return {"traceId": trace_id, "spanId": span_id, **({"parentSpanId": parent_id} if parent_id else {}),
            "name": name, "kind": kind, "startTimeUnixNano": str(started_ns),
            "endTimeUnixNano": str(started_ns + int((duration_ms or 0) * 1_000_000)),
            "attributes": [{"key": key, "value": _otlp_value(value)} for key, value in attributes.items()
                           if value is not None],
            "status": {"code": 2 if failed else 0}}


def otlp(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Traces from ``read_traces`` as one OTLP/JSON ``ExportTraceServiceRequest``.

    That is the body an OpenTelemetry collector or viewer accepts on ``/v1/traces``: ids in hex, enums as numbers,
    64-bit integers as strings (OTLP 1.x, JSON Protobuf encoding).
    """
    spans = []
    for row in rows:
        spans.append(_otlp_span(
            row["trace_id"], row["root_span_id"], None, "invoke_agent janus", _INTERNAL,
            row["started_unix_ms"] * 1_000_000, row.get("duration_ms"),
            {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "janus", "janus.job_id": row.get("job_id"),
             "janus.attempt": row.get("attempt"), "janus.status": row.get("status"),
             "janus.truncated": row.get("truncated")}, row.get("status") in _FAILED))
        for part in (row, *row.get("continuations", [])):
            for span in part["spans"]:
                operation = _operation(span)
                subject = operation[1] if operation else None
                name = span["node"] if operation is None else operation[0] + (f" {subject}" if subject else "")
                outside = operation is not None and operation[0] == "chat" and span.get("adapter") != "local"
                spans.append(_otlp_span(
                    row["trace_id"], span["span_id"], span["parent_id"], name, _CLIENT if outside else _INTERNAL,
                    part["started_unix_ms"] * 1_000_000 + int(span["started_ms"] * 1_000_000), span.get("duration_ms"),
                    otel_attributes(span), bool(span.get("error_type")) or span.get("status") in _FAILED))
    return {"resourceSpans": [{
        "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "janus-ai"}}]},
        "scopeSpans": [{"scope": {"name": "janus.run_graph", "version": "1"}, "spans": spans}]}]}


def mermaid() -> str:
    """The static pipeline graph as Mermaid flowchart text (a label with punctuation is quoted)."""
    lines = ["flowchart TD"]
    lines += [f'  {name}["{name}"]' for name, _ in NODES]
    lines += [f"  {source} -->|{label if label.replace(' ', '').isalnum() else json.dumps(label)}| {target}"
              for source, target, label in EDGES]
    return "\n".join(lines)


def graph_json() -> dict[str, Any]:
    return {"schema": "janus-run-graph.v1",
            "nodes": [{"id": name, "description": description} for name, description in NODES],
            "edges": [{"source": source, "target": target, "when": label} for source, target, label in EDGES]}
