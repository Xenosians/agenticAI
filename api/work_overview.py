"""Work overviews for the browser: the IT asset inventory and the Jira ticket queue, read-only.

Owner decisions of 4 Dec 2026 (verbatim choices):
- Tasks: "Tickets assigned to you plus unassigned open ones in your service-desk projects, newest first,
  filterable by status/project; each opens a detail with 'Work on it'".
- IT assets: "Rename it 'IT assets': the asset inventory (search, owner, status) on top, your Proxmox/Tailscale
  connections below as 'Server connections'".

Phoenix authenticates the owner and calls these routes with the internal token. They return the same normalized
records the ticket and asset tools return (no credentials, no provider bodies) and change nothing. The ticket query
is built here from fixed clauses; a status or project filter enters only as a quoted literal or a checked key.

Work on a ticket ("Janus shows the plan and the exact request it will run; a 'Do it' button sends that request
(editable first), then the usual approvals"): /internal/v1/tickets/{key}/work-plan reads the ticket and its comments
here, without a routing step, and returns a one-line plan and a request the owner may edit and send
(services/work_plan.py). It changes nothing.
"""
from __future__ import annotations

import re

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from api.extensions import internal_owner, require_internal

router = APIRouter()
TICKET_LIMIT = 25
ASSET_LIMIT = 25
PROJECT_KEY = re.compile(r"[A-Z][A-Z0-9_]{0,9}")
# Mine, plus nobody's in a service-desk project: the queue the owner can pick up.
QUEUE_SCOPE = '(assignee = currentUser() OR (assignee is EMPTY AND projectType = "service_desk"))'


def require_ready_runtime(request: Request):
    from api.app import require_ready_runtime as ready

    return ready(request)


def ticket_service_for(settings):
    """The deployment's ticket service when it is Jira, else None (the queue needs a real tracker)."""
    if getattr(settings, "ticketing_backend", None) != "jira":
        return None
    from services.ticketing.factory import build_ticket_service

    return build_ticket_service(settings)


def asset_service_for(settings):
    if getattr(settings, "asset_backend", "unconfigured") == "unconfigured":
        return None
    from services.assets.factory import build_asset_service

    return build_asset_service(settings)


def _text(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


def _jql_literal(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def queue_jql(status: str | None, project: str | None) -> str | None:
    """The queue's JQL, or None when the project filter is not a Jira project key."""
    clauses = [QUEUE_SCOPE]
    if project is not None:
        project = project.upper()
        if not PROJECT_KEY.fullmatch(project):
            return None
        clauses.append(f"project = {_jql_literal(project)}")
    clauses.append(f"status = {_jql_literal(status)}" if status is not None else "statusCategory != Done")
    return " AND ".join(clauses) + " ORDER BY created DESC"


@router.get("/internal/v1/tickets/overview")
def tickets_overview(request: Request, status: str | None = Query(default=None, max_length=100),
                     project: str | None = Query(default=None, max_length=20)):
    """The owner's ticket queue: up to 25 tickets, newest first."""
    owner = internal_owner(request)
    runtime = require_ready_runtime(request)
    jql = queue_jql(_text(status), _text(project))
    if jql is None:
        return JSONResponse(status_code=422, content={"error": "tickets_filter_invalid"})
    from services.provider_links import as_owner

    with as_owner(owner):
        try:
            service = ticket_service_for(runtime.settings)
        except RuntimeError:
            return JSONResponse(status_code=503, content={"error": "tickets_not_configured"})
        if service is None:
            return JSONResponse(status_code=503, content={"error": "tickets_not_configured"})
        try:
            result = service._search_jql(jql, limit=TICKET_LIMIT)
        finally:
            service.close()
    if not result.ok:
        return JSONResponse(status_code=502, content={"error": "tickets_read_failed",
                                                      "message": result.error or "Jira could not be read."})
    return {"ok": True, "schema": "tickets-overview.v1",
            "tickets": [record.model_dump() for record in result.tickets],
            "count": result.count, "truncated": result.truncated}


@router.get("/internal/v1/assets/overview")
def assets_overview(request: Request, text: str | None = Query(default=None, max_length=200),
                    status: str | None = Query(default=None, max_length=100),
                    owner_id: str | None = Query(default=None, max_length=100),
                    asset_type: str | None = Query(default=None, max_length=100)):
    """The IT asset inventory: up to 25 records, filtered by text, status, owner or type."""
    from services.assets.types import AssetSearchQuery

    require_internal(request)
    runtime = require_ready_runtime(request)
    service = asset_service_for(runtime.settings)
    if service is None:
        return JSONResponse(status_code=503, content={"error": "assets_not_configured"})
    try:
        query = AssetSearchQuery(text=_text(text), status=_text(status), owner_id=_text(owner_id),
                                 asset_type=_text(asset_type), limit=ASSET_LIMIT)
    except ValueError:
        return JSONResponse(status_code=422, content={"error": "assets_filter_invalid"})
    result = service.search_assets(query)
    if not result.ok:
        return JSONResponse(status_code=502, content={"error": "assets_read_failed",
                                                      "message": result.error or "The inventory could not be read."})
    return {"ok": True, "schema": "assets-overview.v1",
            "assets": [asset.model_dump() for asset in result.assets],
            "count": result.count, "truncated": result.truncated}


async def draft_with_owner_model(runtime, owner: str, messages: list[dict[str, str]]) -> str:
    """The plan draft on the owner's chosen chat model, or the local hub, at chat-answer priority."""
    from services.extensions.context import owner_execution
    from subagents.llm.runtime.scheduler import InferencePriority, job_turn
    from subagents.llm.runtime.stages import InferenceStage
    from services.work_plan import MAX_NEW_TOKENS

    with owner_execution(owner, messages[-1]["content"]):
        # Plans on the local model take turns with chat jobs, like any job step.
        with job_turn():
            return await runtime.inference.generate(
                stage=InferenceStage.PRIMARY_RESPONSE, model_key=runtime.settings.hub_model_key,
                messages=messages, max_new_tokens=MAX_NEW_TOKENS, priority=InferencePriority.PRIMARY_RESPONSE,
            )


def _capabilities(runtime) -> dict[str, tuple[str, ...]] | None:
    """What Janus can do, for a draft; None for a runtime without a hub."""
    from subagents.core.orchestration.standard_names import capability_needs

    registry = getattr(getattr(getattr(runtime, "hub", None), "router", None), "registry", None)
    return capability_needs(registry) if registry is not None else None


async def draft_work_plan_for(runtime, owner: str, ticket_key: str) -> dict:
    """Read one ticket and its comments and draft its plan; a refusal raises WorkPlanRefused.

    Shared by the browser's work-plan route and the owner's auto-work queue, so an enqueue drafted from chat and
    one drafted from Tasks are the same trusted read with the same refusals.
    """
    from services.work_plan import WorkPlanRefused, build_work_plan, checked_key

    try:
        key = checked_key(ticket_key)
    except WorkPlanRefused:
        raise
    from services.provider_links import as_owner

    with as_owner(owner):
        try:
            service = ticket_service_for(runtime.settings)
        except RuntimeError:
            raise WorkPlanRefused("tickets_not_configured", "Jira is not connected to this Janus.", status=503)
    if service is None:
        raise WorkPlanRefused("tickets_not_configured", "Jira is not connected to this Janus.", status=503)

    async def draft(messages):
        return await draft_with_owner_model(runtime, owner, messages)

    async def machine_names(text):
        from subagents.core.orchestration.target_resolution import known_machine_names, read_known_names

        with as_owner(owner):
            return await read_known_names(known_machine_names, text)

    try:
        return await build_work_plan(service, key, draft, _capabilities(runtime), machine_names)
    finally:
        service.close()


@router.get("/internal/v1/tickets/{ticket_key}/work-plan")
async def ticket_work_plan(request: Request, ticket_key: str):
    """Read one ticket and its comments, then draft a one-line plan and the request "Do it" would send."""
    from services.work_plan import WorkPlanRefused

    owner = internal_owner(request)
    runtime = require_ready_runtime(request)
    try:
        return await draft_work_plan_for(runtime, owner, ticket_key)
    except WorkPlanRefused as refused:
        content = {"error": refused.code}
        if refused.code == "tickets_read_failed":
            content["message"] = str(refused)
        return JSONResponse(status_code=refused.status, content=content)
