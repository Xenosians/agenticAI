"""Run graph routes (api/run_graph.py): internal-token only, owner-scoped trace reads, graph export."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.run_graph as routes
from services import run_graph

TOKEN = "internal-test-token"
JOB = "c" * 32


@pytest.fixture
def client(tmp_path, monkeypatch):
    settings = SimpleNamespace(run_graph_dir=tmp_path, require_internal_job_token=lambda: TOKEN)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr("api.extensions.get_settings", lambda: settings)
    app = FastAPI()
    app.include_router(routes.router)
    for owner in ("owner-one", "owner-two"):
        with run_graph.run_trace(tmp_path, JOB, 1, owner):
            run_graph.record("router", stage="semantic_routing", input_tokens=900)
            run_graph.record("answer", status="success")
    return TestClient(app), settings


def test_routes_require_the_internal_token(client):
    test_client, _ = client
    assert test_client.get("/internal/v1/run-graph").status_code == 401
    assert test_client.get("/internal/v1/run-graph/traces", params={"owner": "owner-one"}).status_code == 401
    assert test_client.get("/internal/v1/run-graph/traces", params={"owner": "owner-one"},
                           headers={"x-internal-token": "wrong"}).status_code == 401


def test_the_graph_is_exported_with_mermaid_text(client):
    test_client, _ = client
    body = test_client.get("/internal/v1/run-graph", headers={"x-internal-token": TOKEN}).json()
    assert body["schema"] == "janus-run-graph.v1" and body["mermaid"].startswith("flowchart TD")
    assert {"source": "semantic_guard", "target": "gateway", "when": "allowed"} in body["edges"]


def test_an_owner_reads_only_their_own_traces(client):
    test_client, _ = client
    body = test_client.get("/internal/v1/run-graph/traces", params={"owner": "owner-one"},
                           headers={"x-internal-token": TOKEN}).json()
    assert body["enabled"] is True and len(body["traces"]) == 1
    assert body["traces"][0]["spans"][0]["input_tokens"] == 900
    other = test_client.get("/internal/v1/run-graph/traces", params={"owner": "nobody"},
                            headers={"x-internal-token": TOKEN}).json()
    assert other["traces"] == []


def test_a_bad_job_id_or_missing_owner_is_refused(client):
    test_client, _ = client
    headers = {"x-internal-token": TOKEN}
    assert test_client.get("/internal/v1/run-graph/traces", params={"owner": "owner-one", "job_id": "zz"},
                           headers=headers).status_code == 422
    assert test_client.get("/internal/v1/run-graph/traces", headers=headers).status_code == 422
    one = test_client.get("/internal/v1/run-graph/traces", params={"owner": "owner-one", "job_id": JOB},
                          headers=headers).json()
    assert len(one["traces"]) == 1


def test_one_jobs_trace_is_exported_as_opentelemetry_data(client):
    test_client, settings = client
    url, headers = "/internal/v1/run-graph/otlp", {"x-internal-token": TOKEN}
    assert test_client.get(url, params={"owner": "owner-one", "job_id": JOB}).status_code == 401

    def spans(owner):
        body = test_client.get(url, params={"owner": owner, "job_id": JOB}, headers=headers).json()
        return body["resourceSpans"][0]["scopeSpans"][0]["spans"]

    assert [span["name"] for span in spans("owner-one")] == ["invoke_agent janus", "router", "answer"]
    assert len({span["traceId"] for span in spans("owner-one")}) == 1 and spans("nobody") == []
    for job_id in ("zz", JOB + "0", JOB.upper(), None):
        params = {"owner": "owner-one", **({"job_id": job_id} if job_id else {})}
        assert test_client.get(url, params=params, headers=headers).status_code == 422
    settings.run_graph_dir = None
    assert spans("owner-one") == []


def test_with_tracing_off_the_list_is_empty_and_says_so(client):
    test_client, settings = client
    settings.run_graph_dir = None
    body = test_client.get("/internal/v1/run-graph/traces", params={"owner": "owner-one"},
                           headers={"x-internal-token": TOKEN}).json()
    assert body == {"enabled": False, "traces": []}
