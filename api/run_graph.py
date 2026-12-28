"""Janus run graph over the internal API (services/run_graph.py).

Phoenix authenticates the owner and calls these routes with the internal token:

* ``GET /internal/v1/run-graph`` returns the static pipeline graph (nodes, edges, Mermaid text).
* ``GET /internal/v1/run-graph/traces?owner=...&job_id=...&limit=...`` returns that owner's newest traces.
* ``GET /internal/v1/run-graph/otlp?owner=...&job_id=...`` returns one job's traces as an OTLP/JSON
  ``ExportTraceServiceRequest``, the body any OpenTelemetry collector or viewer accepts on ``/v1/traces``.

They read only the named owner's own store and change nothing. A trace holds names, counts, durations, statuses, ids
and reason codes, never request text, arguments or answers. With tracing off (no ``RUN_GRAPH_DIR``) the trace list is
empty and says so.
"""
from __future__ import annotations

import re

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from api.extensions import internal_owner, require_internal
from config.settings import get_settings
from services import run_graph

router = APIRouter()
JOB_ID = re.compile(r"[0-9a-f]{32}")


@router.get("/internal/v1/run-graph")
def pipeline_graph(request: Request):
    require_internal(request)
    return {**run_graph.graph_json(), "mermaid": run_graph.mermaid()}


@router.get("/internal/v1/run-graph/traces")
def owner_traces(request: Request, job_id: str | None = Query(default=None, max_length=32),
                 limit: int = Query(default=20, ge=1, le=200)):
    owner = internal_owner(request)
    if job_id is not None and not JOB_ID.fullmatch(job_id):
        return JSONResponse(status_code=422, content={"error": "job_id_invalid"})
    root = get_settings().run_graph_dir
    if root is None:
        return {"enabled": False, "traces": []}
    return {"enabled": True, "traces": run_graph.read_traces(root, owner, limit=limit, job_id=job_id)}


@router.get("/internal/v1/run-graph/otlp")
def job_export(request: Request, job_id: str = Query(max_length=32)):
    owner = internal_owner(request)
    if not JOB_ID.fullmatch(job_id):
        return JSONResponse(status_code=422, content={"error": "job_id_invalid"})
    root = get_settings().run_graph_dir
    return run_graph.otlp([] if root is None else run_graph.read_traces(root, owner, job_id=job_id))
