"""The run graph as an OpenTelemetry trace (owner, 22 and 28 Dec 2026: "the graph ... is another dashboard, open
telemetry too like combined those two"): stable ids, nesting, the edges a run took, the owner's later decision in the
same trace, bounded storage, and the OTLP export that any OpenTelemetry viewer reads."""
import asyncio
import json
import os
import re
import stat
from types import SimpleNamespace

import pytest

from services import run_graph

JOB, OTHER_JOB = "a" * 32, "b" * 32
OWNER, APPROVAL = "owner-one", "1a2b3c4d"


def read_one(tmp_path, owner=OWNER):
    [row] = run_graph.read_traces(tmp_path, owner)
    return row


def edges(row):
    return {(edge["source"], edge["target"]) for edge in row["edges"]}


def metric(stage, **extra):
    values = dict(stage=stage, model_key="hub-main", adapter="http", outcome="success", error_type=None, repair_of=None,
                  role=None, estimated_input_tokens=2100, generated_tokens=None, total_seconds=0.0)
    return SimpleNamespace(**{**values, **extra})


def read_job(tmp_path):
    """A read: routed, one specialist, allowed, run, written up."""
    with run_graph.run_trace(tmp_path, JOB, 1, OWNER) as trace:
        run_graph.record("request")
        run_graph.record("calculator", outcome="not_a_calculation")
        run_graph.record("selector", candidates=1, capabilities=2)
        run_graph.record_inference(metric("SEMANTIC_ROUTING"))
        run_graph.record("target_resolution", outcome="not_needed")
        with run_graph.step("specialist", agent="jira-specialist") as specialist:
            run_graph.record_inference(metric("SPECIALIST_REASONING", role="jira-specialist"))
            run_graph.record("semantic_guard", tool="ticket_get", status="allowed")
            with run_graph.step("gateway", tool="ticket_get") as gateway:
                with run_graph.step("tool", tool="ticket_get") as tool:
                    tool["status"] = "success"
                gateway["status"] = "success"
            specialist["status"] = "success"
        with run_graph.step("synthesis"):
            run_graph.record_inference(metric("SYNTHESIS"))
        run_graph.record("answer", status="success")
    return trace


def propose(tmp_path, job=JOB, owner=OWNER, approval=APPROVAL):
    """A change: the job ends with a proposal that waits for the owner."""
    with run_graph.run_trace(tmp_path, job, 1, owner):
        run_graph.record("request")
        with run_graph.step("specialist", agent="proxmox-specialist"):
            run_graph.record("semantic_guard", tool="proxmox_guest_start", status="allowed")
            run_graph.record("gateway", tool="proxmox_guest_start", status="approval_required",
                             approval_required=True, approval_id=approval)
        run_graph.record("synthesis", outcome="approval_notice")
        run_graph.record("answer", status="approval_required")


def test_a_trace_and_its_spans_carry_opentelemetry_ids_and_nest(tmp_path):
    trace = read_job(tmp_path)
    row = read_one(tmp_path)
    assert row["trace_id"] == trace.trace_id and re.fullmatch(r"[0-9a-f]{32}", row["trace_id"])
    assert [span["node"] for span in row["spans"]] == [
        "request", "calculator", "selector", "router", "target_resolution", "specialist", "specialist",
        "semantic_guard", "gateway", "tool", "synthesis", "synthesis", "answer"]
    ids = [row["root_span_id"], *(span["span_id"] for span in row["spans"])]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[0-9a-f]{16}", value) for value in ids)
    specialist, generation, guard, gateway, tool = row["spans"][5:10]
    assert row["spans"][0]["parent_id"] == specialist["parent_id"] == row["spans"][-1]["parent_id"] == row["root_span_id"]
    assert {generation["parent_id"], guard["parent_id"], gateway["parent_id"]} == {specialist["span_id"]}
    assert tool["parent_id"] == gateway["span_id"]
    assert specialist["duration_ms"] is not None and specialist["status"] == "success"


def test_parallel_specialists_keep_their_own_steps(tmp_path):
    async def specialist(agent, tool):
        with run_graph.step("specialist", agent=agent):
            await asyncio.sleep(0)
            with run_graph.step("gateway", tool=tool):
                await asyncio.sleep(0)
                run_graph.record("tool", tool=tool)

    async def job():
        with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
            await asyncio.gather(asyncio.create_task(specialist("jira-specialist", "ticket_get")),
                                 asyncio.create_task(specialist("git-specialist", "git_log")))

    asyncio.run(job())
    spans = read_one(tmp_path)["spans"]
    by_id = {span["span_id"]: span for span in spans}
    for tool, agent in (("ticket_get", "jira-specialist"), ("git_log", "git-specialist")):
        call = next(span for span in spans if span["node"] == "tool" and span["tool"] == tool)
        assert by_id[by_id[call["parent_id"]]["parent_id"]]["agent"] == agent


def test_a_cancelled_job_says_cancelled_not_error(tmp_path):
    with pytest.raises(asyncio.CancelledError):
        with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
            raise asyncio.CancelledError
    assert read_one(tmp_path)["status"] == "cancelled"


def test_a_generation_names_the_model_that_answered_and_the_tokens_it_reported(tmp_path):
    """Live, 22 Dec 2026: a step an external model wrote was recorded as the local hub, with an estimate and no output."""
    with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
        run_graph.record_inference(metric("SEMANTIC_ROUTING", answered_by="cc/claude-sonnet-5-5", provider="custom",
                                          input_tokens=2315, output_tokens=212))
        run_graph.record_inference(metric("SEMANTIC_ROUTING"))
    reported, estimated = read_one(tmp_path)["spans"]
    assert (reported["model"], reported["provider"]) == ("cc/claude-sonnet-5-5", "custom")
    assert (reported["input_tokens"], reported["output_tokens"]) == (2315, 212) and "estimated" not in reported
    assert (estimated["model"], estimated["input_tokens"], estimated["estimated"]) == ("hub-main", 2100, True)
    assert "output_tokens" not in estimated


@pytest.mark.parametrize("stage, repair_of, node", [
    ("NETWORKING", None, "specialist"), ("NETWORKING_SELECTED", None, "specialist"),
    ("REPAIR", "SPECIALIST_REASONING", "specialist"), ("REPAIR", "NETWORKING", "specialist"),
    ("REPAIR", "CONTROL_ROUTING", "repair"), ("REPAIR", "SEMANTIC_ROUTING_BROAD", "repair"),
    ("PRIMARY_RESPONSE", None, "synthesis"),
])
def test_a_generation_is_drawn_on_the_node_that_asked_for_it(tmp_path, stage, repair_of, node):
    with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
        run_graph.record_inference(metric(stage, repair_of=repair_of))
    assert [span["node"] for span in read_one(tmp_path)["spans"]] == [node]


def test_a_read_follows_the_graph_from_request_to_answer(tmp_path):
    read_job(tmp_path)
    assert edges(read_one(tmp_path)) == {
        ("request", "calculator"), ("calculator", "selector"), ("selector", "router"), ("router", "target_resolution"),
        ("target_resolution", "specialist"), ("specialist", "semantic_guard"), ("semantic_guard", "gateway"),
        ("gateway", "tool"), ("tool", "synthesis"), ("synthesis", "answer")}


@pytest.mark.parametrize("nodes, expected", [
    ([("calculator", {"outcome": "arithmetic"})], {("calculator", "answer")}),
    ([("calculator", {}), ("selector", {}), ("router", {}), ("synthesis", {"outcome": "conversation"})],
     {("router", "synthesis"), ("synthesis", "answer")}),
    ([("selector", {}), ("router", {}), ("repair", {}), ("target_resolution", {}), ("synthesis", {})],
     {("router", "repair"), ("repair", "target_resolution"), ("target_resolution", "synthesis")}),
    ([("selector", {}), ("router", {}), ("repair", {})], {("router", "repair"), ("repair", "answer")}),
])
def test_other_ways_through_the_graph(tmp_path, nodes, expected):
    with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
        for node, fields in nodes:
            run_graph.record(node, **fields)
        run_graph.record("answer", status="success")
    found = edges(read_one(tmp_path))
    assert expected <= found and ("router", "target_resolution") not in found


@pytest.mark.parametrize("nodes, expected", [
    # A reviewed workflow brings its own plan; a reply to Janus's question is not a calculation; the standard prompt
    # narrows nothing.
    (["request", "router", "target_resolution"], {("request", "router"), ("router", "target_resolution")}),
    (["request", "selector", "router"], {("request", "selector"), ("selector", "router")}),
    (["request", "calculator", "router"], {("request", "calculator"), ("calculator", "router")}),
])
def test_a_run_that_skips_a_step_has_no_gap(tmp_path, nodes, expected):
    with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
        for node in nodes:
            run_graph.record(node)
    assert edges(read_one(tmp_path)) == expected


def test_every_edge_a_run_can_report_is_on_the_static_graph(tmp_path):
    read_job(tmp_path)
    assert edges(read_one(tmp_path)) <= {(source, target) for source, target, _ in run_graph.EDGES}


def test_the_owners_later_decision_joins_the_trace_of_the_job_that_proposed_it(tmp_path):
    propose(tmp_path)
    waiting = read_one(tmp_path)
    assert ("gateway", "approval") in edges(waiting) and waiting["continuations"] == []

    with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
        run_graph.record("approval", status="approved")
        with run_graph.step("tool", tool="proxmox_guest_start") as tool:
            tool["status"] = "success"
        run_graph.record("answer", status="succeeded")
    row = read_one(tmp_path)
    [part] = row["continuations"]
    gateway = next(span for span in row["spans"] if span["node"] == "gateway")
    assert [span["node"] for span in part["spans"]] == ["approval", "tool", "answer"]
    assert {span["parent_id"] for span in part["spans"]} == {gateway["span_id"]}
    assert (row["status"], part["status"], part["trace_id"]) == ("approval_required", "succeeded", row["trace_id"])
    assert part["started_unix_ms"] >= row["started_unix_ms"]
    assert {("approval", "tool"), ("tool", "answer")} <= edges(row)


def test_a_rejection_is_one_step_and_runs_nothing(tmp_path):
    propose(tmp_path)
    with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
        run_graph.record("approval", status="rejected")
        run_graph.record("answer", status="rejected")
    row = read_one(tmp_path)
    assert ("approval", "answer") in edges(row) and ("approval", "tool") not in edges(row)


@pytest.mark.parametrize("owner, approval", [
    ("owner-two", APPROVAL), (OWNER, "99999999"), (None, APPROVAL), (OWNER, "../x"), (OWNER, None), (OWNER, ""),
])
def test_a_decision_without_a_known_proposal_of_that_owner_is_not_traced(tmp_path, owner, approval):
    propose(tmp_path)
    with run_graph.approval_trace(tmp_path, owner, approval) as trace:
        run_graph.record("approval", status="approved")
    assert trace is None and read_one(tmp_path)["continuations"] == []


def test_a_click_that_decided_nothing_leaves_no_step_but_an_interrupted_change_does(tmp_path):
    """The approval authority records the decision when it claims it, so a wrong typed name or a repeated click, which
    claim nothing, never look like a decision."""
    propose(tmp_path)
    with pytest.raises(ValueError):
        with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
            raise ValueError("the typed name does not match")
    with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
        run_graph.record("answer", status="succeeded")  # a replayed answer
    assert read_one(tmp_path)["continuations"] == []
    with pytest.raises(RuntimeError):
        with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
            run_graph.record("approval", status="approved")
            with run_graph.step("tool", tool="proxmox_guest_start"):
                raise RuntimeError("connection lost")
    assert read_one(tmp_path)["continuations"][0]["status"] == "error"


def test_an_unreadable_store_never_stops_an_approval(tmp_path):
    (tmp_path / f"{OWNER}.jsonl").mkdir()
    ran = []
    with run_graph.approval_trace(tmp_path, OWNER, APPROVAL) as trace:
        ran.append(True)
    assert trace is None and ran == [True]


def test_a_running_job_shows_its_steps_so_far_and_is_listed_once_when_it_ends(tmp_path):
    read_job(tmp_path)
    with run_graph.run_trace(tmp_path, OTHER_JOB, 1, OWNER):
        run_graph.record("request")
        with run_graph.step("specialist", agent="jira-specialist"):
            now, before = run_graph.read_traces(tmp_path, OWNER)
            assert (now["job_id"], now["status"], before["job_id"]) == (OTHER_JOB, "running", JOB)
            assert [(span["node"], span.get("open", False)) for span in now["spans"]] == [
                ("request", False), ("specialist", True)]
            assert run_graph.read_traces(tmp_path, "owner-two") == []
            assert run_graph.read_traces(tmp_path / "other", OWNER) == []
        run_graph.record("answer", status="success")
    rows = run_graph.read_traces(tmp_path, OWNER)
    assert [row["job_id"] for row in rows] == [OTHER_JOB, JOB] and rows[0]["status"] == "success"
    assert not any(span.get("open") for row in rows for span in row["spans"])


def test_a_change_being_run_after_its_approval_shows_as_running(tmp_path):
    propose(tmp_path)
    with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
        run_graph.record("approval", status="approved")
        with run_graph.step("tool", tool="proxmox_guest_start"):
            [part] = read_one(tmp_path)["continuations"]
            assert part["status"] == "running" and part["spans"][-1]["open"] is True
    assert len(read_one(tmp_path)["continuations"]) == 1


def test_an_answer_written_from_several_specialists_joins_each_ones_last_step(tmp_path):
    with run_graph.run_trace(tmp_path, JOB, 1, OWNER):
        run_graph.record("target_resolution", outcome="not_needed")
        with run_graph.step("specialist", agent="jira-specialist"):
            run_graph.record("semantic_guard", tool="ticket_get", status="allowed")
            with run_graph.step("gateway", tool="ticket_get"):
                run_graph.record("tool", tool="ticket_get")
        with run_graph.step("specialist", agent="git-specialist"):
            run_graph.record("semantic_guard", tool="git_push", status="denied")
        run_graph.record("synthesis", outcome="deterministic")
    assert {("tool", "synthesis"), ("semantic_guard", "synthesis")} <= edges(read_one(tmp_path))


def attributes(span):
    return {item["key"]: next(iter(item["value"].values())) for item in span["attributes"]}


def test_the_export_is_otlp_json_that_any_opentelemetry_viewer_reads(tmp_path):
    read_job(tmp_path)
    propose(tmp_path, job=OTHER_JOB)
    with run_graph.approval_trace(tmp_path, OWNER, APPROVAL):
        run_graph.record("approval", status="approved")
        with run_graph.step("tool", tool="proxmox_guest_start") as tool:
            tool["status"] = "outcome_unknown"
            tool["error_type"] = "mcp_call_unconfirmed"
    changed, read = run_graph.read_traces(tmp_path, OWNER)
    export = json.loads(json.dumps(run_graph.otlp([read, changed])))
    [resource] = export["resourceSpans"]
    assert {"key": "service.name", "value": {"stringValue": "janus-ai"}} in resource["resource"]["attributes"]
    spans = resource["scopeSpans"][0]["spans"]
    first = [span for span in spans if span["traceId"] == read["trace_id"]]
    assert len(first) == len(read["spans"]) + 1
    root = next(span for span in first if span["spanId"] == read["root_span_id"])
    assert root["name"] == "invoke_agent janus" and "parentSpanId" not in root
    assert attributes(root)["janus.job_id"] == JOB
    names = [span["name"] for span in first]
    assert {"chat hub-main", "invoke_agent jira-specialist", "execute_tool ticket_get", "gateway"} <= set(names)
    for span in spans:
        assert re.fullmatch(r"[0-9a-f]{32}", span["traceId"]) and re.fullmatch(r"[0-9a-f]{16}", span["spanId"])
        assert span["kind"] in {1, 3} and span["status"]["code"] in {0, 2}
        assert span["startTimeUnixNano"].isdigit() and int(span["endTimeUnixNano"]) >= int(span["startTimeUnixNano"])
    generation = next(span for span in first if span["name"] == "chat hub-main")
    assert generation["kind"] == 3
    assert {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "2100"}} in generation["attributes"]
    # The change the owner approved later is in the proposing job's trace; its unconfirmed tool call is an error.
    late = next(span for span in spans if span["name"] == "execute_tool proxmox_guest_start")
    assert late["traceId"] == changed["trace_id"] and late["status"]["code"] == 2
    assert attributes(late)["error.type"] == "mcp_call_unconfirmed"


def test_a_trace_stored_before_ids_existed_still_reads_and_exports(tmp_path):
    old = {"schema": run_graph.SCHEMA, "trace_id": "c" * 32, "job_id": JOB, "attempt": 1, "status": "success",
           "started_at": "2026-12-22T07:59:00Z", "duration_ms": 1500.0, "truncated": False,
           "spans": [{"node": "router", "started_ms": 1.0, "duration_ms": 900.0, "model": "hub-main"},
                     {"node": "answer", "started_ms": 1500.0, "duration_ms": None, "status": "success"}]}
    (tmp_path / f"{OWNER}.jsonl").write_text(json.dumps(old) + "\n", encoding="utf-8")
    spans = run_graph.otlp(run_graph.read_traces(tmp_path, OWNER))["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len({span["spanId"] for span in spans}) == 3
    assert spans == run_graph.otlp(run_graph.read_traces(tmp_path, OWNER))["resourceSpans"][0]["scopeSpans"][0]["spans"]


def test_the_store_keeps_the_newest_runs_within_its_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(run_graph, "MAX_STORE_BYTES", 6000)
    for index in range(40):
        with run_graph.run_trace(tmp_path, f"{index:032x}", 1, OWNER):
            run_graph.record("answer", status="success")
    path = tmp_path / f"{OWNER}.jsonl"
    kept = [row["job_id"] for row in run_graph.read_traces(tmp_path, OWNER, limit=200)]
    assert path.stat().st_size <= 6000
    assert kept[0] == f"{39:032x}" and 1 < len(kept) < 40 and kept == sorted(kept, reverse=True)
    assert [item.name for item in tmp_path.iterdir()] == [path.name]
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
