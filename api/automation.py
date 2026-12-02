"""Phoenix-to-AI view of Janus's automatic actions (owner direction 3 Dec 2026: autonomous, within boundaries,
everything recorded and undoable).

Read what Janus did on its own (newest first), pause or resume every automatic action, and undo one action
that carries an undo (today: a specialist promotion). Phoenix authenticates the owner and calls these routes
with the internal token. A canary rollback is the safety net and runs even while paused.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from api.extensions import require_internal

router = APIRouter()


def require_ready_runtime(request: Request):
    from api.app import require_ready_runtime as ready

    return ready(request)


class OwnerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = Field(min_length=1, max_length=200)


class PauseBody(OwnerBody):
    reason: str = Field(min_length=1, max_length=300)


class UndoBody(OwnerBody):
    action_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-f0-9]+$")


def _service(request: Request):
    require_internal(request)
    service = getattr(require_ready_runtime(request), "continual_automation_service", None)
    if service is None or getattr(service, "ledger", None) is None:
        raise HTTPException(503, "automation_unavailable")
    return service


def _public(row: dict) -> dict:
    """A ledger row for the owner: the undo's internals stay on the AI; only whether one exists."""
    return {**{key: value for key, value in row.items() if key != "undo"}, "undoable": bool(row.get("undo"))}


@router.get("/internal/v1/automation")
def automation_ledger(request: Request):
    service = _service(request)
    return {"paused": service.ledger.paused(), "recent": [_public(row) for row in service.ledger.recent(100)]}


@router.post("/internal/v1/automation/pause")
def pause_automation(body: PauseBody, request: Request):
    service = _service(request)
    service.ledger.pause(by=body.owner, reason=body.reason)
    return {"paused": service.ledger.paused()}


@router.post("/internal/v1/automation/resume")
def resume_automation(body: OwnerBody, request: Request):
    service = _service(request)
    service.ledger.resume(by=body.owner)
    return {"paused": service.ledger.paused()}


@router.post("/internal/v1/automation/undo")
def undo_automatic_action(body: UndoBody, request: Request):
    service = _service(request)
    outcome = service.undo_automatic_action(body.action_id, by=body.owner)
    if not outcome.get("ok"):
        raise HTTPException(404 if outcome.get("error") == "not_found" else 409, outcome.get("error"))
    return outcome
