"""Janus run graph (services/run_graph.py): the static pipeline graph, per-job traces, the owner-only store, and the
allowlist that keeps request text, arguments and answers out of a trace."""
import json
import os
import stat

import pytest

from services import run_graph

JOB = "a" * 32


def test_the_graph_names_every_governed_node_and_only_known_edges():
    names = {name for name, _ in run_graph.NODES}
    assert {"selector", "router", "repair", "specialist", "semantic_guard", "gateway", "approval", "tool"} <= names
    for source, target, label in run_graph.EDGES:
        assert source in names and target in names and label
    mermaid = run_graph.mermaid()
    assert mermaid.startswith("flowchart TD") and "semantic_guard -->|allowed| gateway" in mermaid
    assert run_graph.graph_json()["schema"] == "janus-run-graph.v1"


def test_spans_outside_a_trace_are_no_ops():
    run_graph.record("router", stage="semantic_routing")
    with run_graph.step("tool", tool="ticket_get") as extra:
        extra["status"] = "completed"
    assert run_graph.current() is None


def test_one_job_trace_is_written_to_its_owners_store_with_timed_spans(tmp_path):
    with run_graph.run_trace(tmp_path, JOB, 1, "owner-one") as trace:
        run_graph.record("selector", candidates=2, capabilities=3, confidence=0.82, fallback=False, reason="matched")
        with run_graph.step("router", stage="semantic_routing", model="cc/claude-sonnet-5-5") as extra:
            extra["input_tokens"] = 2200
        run_graph.record("specialist", agent="proxmox-specialist", tool="proxmox_guest_status")
        run_graph.record("answer", status="success")
    assert trace is not None
    rows = run_graph.read_traces(tmp_path, "owner-one")
    assert len(rows) == 1
    row = rows[0]
    assert row["schema"] == run_graph.SCHEMA and row["job_id"] == JOB and row["attempt"] == 1
    assert row["status"] == "success"
    assert [span["node"] for span in row["spans"]] == ["selector", "router", "specialist", "answer"]
    router = row["spans"][1]
    assert router["input_tokens"] == 2200 and router["model"] == "cc/claude-sonnet-5-5"
    assert router["duration_ms"] is not None and row["spans"][0]["duration_ms"] is None


def test_free_text_and_unknown_fields_never_enter_a_trace(tmp_path):
    with run_graph.run_trace(tmp_path, JOB, 1, "owner-one"):
        run_graph.record("router", reason="Reset the password for alice to Hunter2!", stage="semantic_routing",
                         arguments={"user_id": "alice"}, answer="secret text", request="Reset alice",
                         model="a model with spaces", tool="../../etc/passwd")
        run_graph.record("tool", tool="reset_password", candidates=-3, confidence=float("nan"))
        run_graph.record("not-a-node", status="success")
    text = (tmp_path / "owner-one.jsonl").read_text(encoding="utf-8")
    assert "alice" not in text and "Hunter2" not in text and "secret" not in text and "passwd" not in text
    row = json.loads(text)
    spans = row["spans"]
    identity = [{"span_id": span["span_id"], "parent_id": row["root_span_id"], "started_ms": span["started_ms"],
                 "duration_ms": None} for span in spans]
    assert spans == [{"node": "router", "stage": "semantic_routing", **identity[0]},
                     {"node": "tool", "tool": "reset_password", **identity[1]}]


def test_each_owner_reads_only_their_own_traces(tmp_path):
    for owner in ("owner-one", "owner-two"):
        with run_graph.run_trace(tmp_path, JOB, 1, owner):
            run_graph.record("answer", status="success")
    assert len(run_graph.read_traces(tmp_path, "owner-one")) == 1
    assert run_graph.read_traces(tmp_path, "../owner-two") == []
    assert run_graph.read_traces(tmp_path, "nobody") == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_the_store_is_owner_only(tmp_path):
    root = tmp_path / "traces"
    with run_graph.run_trace(root, JOB, 1, "owner-one"):
        run_graph.record("answer", status="success")
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "owner-one.jsonl").stat().st_mode) == 0o600


@pytest.mark.parametrize("root, job, attempt, owner", [
    (None, JOB, 1, "owner-one"), ("x", "not-hex", 1, "owner-one"), ("x", JOB, 0, "owner-one"),
    ("x", JOB, 1, None), ("x", JOB, 1, "../escape"),
])
def test_without_a_store_or_a_valid_identity_nothing_is_traced(tmp_path, root, job, attempt, owner):
    store = tmp_path if root == "x" else root
    with run_graph.run_trace(store, job, attempt, owner) as trace:
        run_graph.record("answer", status="success")
    assert trace is None
    assert not list(tmp_path.glob("*.jsonl"))


def test_a_failing_job_still_writes_its_trace_and_the_error_propagates(tmp_path):
    with pytest.raises(RuntimeError):
        with run_graph.run_trace(tmp_path, JOB, 2, "owner-one"):
            run_graph.record("router", stage="semantic_routing")
            raise RuntimeError("provider down")
    row = run_graph.read_traces(tmp_path, "owner-one")[0]
    assert row["status"] == "error" and row["attempt"] == 2


def test_a_store_that_cannot_be_written_never_breaks_the_job(tmp_path):
    blocker = tmp_path / "file-not-dir"
    blocker.write_text("x", encoding="utf-8")
    with run_graph.run_trace(blocker, JOB, 1, "owner-one"):
        run_graph.record("answer", status="success")


@pytest.mark.parametrize("root", [object(), 42, b"\xff/not-a-path"])
def test_a_root_that_is_not_a_path_turns_tracing_off_and_never_breaks_the_job(root):
    ran = []
    with run_graph.run_trace(root, JOB, 1, "owner-one") as trace:
        ran.append(True)
    assert trace is None and ran == [True]


def test_spans_are_capped_and_the_trace_says_so(tmp_path):
    with run_graph.run_trace(tmp_path, JOB, 1, "owner-one"):
        for _ in range(run_graph.MAX_SPANS + 5):
            run_graph.record("tool", tool="ticket_get")
    row = run_graph.read_traces(tmp_path, "owner-one")[0]
    assert len(row["spans"]) == run_graph.MAX_SPANS and row["truncated"] is True


def test_otel_attribute_names_follow_the_genai_conventions():
    attributes = run_graph.otel_attributes({"node": "router", "started_ms": 1.0, "duration_ms": 2.0,
                                            "model": "cc/claude-sonnet-5-5", "input_tokens": 10, "status": "ok"})
    assert attributes["gen_ai.request.model"] == "cc/claude-sonnet-5-5"
    assert attributes["gen_ai.usage.input_tokens"] == 10
    assert attributes["gen_ai.operation.name"] == "chat" and attributes["janus.node"] == "router"
    assert run_graph.otel_attributes({"node": "tool", "tool": "ticket_get"})["gen_ai.operation.name"] == "execute_tool"


def test_one_jobs_attempts_can_be_read_alone(tmp_path):
    other = "b" * 32
    for job in (JOB, other, JOB):
        with run_graph.run_trace(tmp_path, job, 1, "owner-one"):
            run_graph.record("answer", status="success")
    assert len(run_graph.read_traces(tmp_path, "owner-one", job_id=JOB)) == 2
    assert len(run_graph.read_traces(tmp_path, "owner-one", limit=1)) == 1
