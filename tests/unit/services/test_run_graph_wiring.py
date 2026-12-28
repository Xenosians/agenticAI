"""Every model generation reaches the run graph through the single inference observation boundary. The other seams are
exercised end to end in test_run_graph_pipeline.py."""
from types import SimpleNamespace

from services import run_graph

JOB = "d" * 32


def _metric(stage, **extra):
    base = dict(stage=stage, model_key="cc/claude-sonnet-5-5", adapter="external", outcome="success",
                error_type=None, repair_of=None, role=None, estimated_input_tokens=2100, generated_tokens=180,
                request_token_budget=8000, dropped_messages=0, first_token_seconds=0.4, queue_wait_seconds=0.01,
                total_seconds=1.5)
    base.update(extra)
    return SimpleNamespace(**base)


def test_each_generation_becomes_a_timed_span_on_its_graph_node(tmp_path):
    with run_graph.run_trace(tmp_path, JOB, 1, "owner-one"):
        run_graph.record_inference(_metric("SEMANTIC_ROUTING"))
        run_graph.record_inference(_metric("REPAIR", repair_of="SEMANTIC_ROUTING"))
        run_graph.record_inference(_metric("SPECIALIST_REASONING", role="proxmox-specialist"))
        run_graph.record_inference(_metric("SYNTHESIS", generated_tokens=320))
        run_graph.record_inference(_metric("SOMETHING_NEW"))
    spans = run_graph.read_traces(tmp_path, "owner-one")[0]["spans"]
    assert [span["node"] for span in spans] == ["router", "repair", "specialist", "synthesis"]
    router = spans[0]
    assert router["input_tokens"] == 2100 and router["output_tokens"] == 180 and router["duration_ms"] == 1500.0
    assert router["first_token_ms"] == 400.0 and router["model"] == "cc/claude-sonnet-5-5"
    assert spans[1]["repair_of"] == "semantic_routing"
    assert spans[2]["agent"] == "proxmox-specialist"


def test_a_broken_metric_never_raises():
    run_graph.record_inference(object())
    run_graph.record_inference(None)


def test_the_inference_boundary_feeds_the_run_graph(tmp_path):
    import subagents.llm.runtime.inference as inference
    assert inference.record_inference is run_graph.record_inference
