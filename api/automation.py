"""Phoenix-to-AI view of Janus's automatic actions (owner direction 3 Dec 2026: autonomous, within boundaries,
everything recorded and undoable).

Read what Janus did on its own (newest first) and what it runs next (the board, FR-141), pause or resume every
automatic action, and undo one action that carries an undo (today: a specialist promotion). Phoenix authenticates
the account and calls these routes with the internal token, naming the signed-in account as ``owner``. The
automation belongs to one account, the machine owner it was configured for (SRS 2.0 owner automation): every other
account is refused with ``automation_owner_only``, and with no configured owner nobody steers it. A canary rollback
is the safety net and runs even while paused.
"""
from __future__ import annotations

import secrets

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


def _service(request: Request, owner: str):
    """The automation service, for its own owner only."""
    require_internal(request)
    service = getattr(require_ready_runtime(request), "continual_automation_service", None)
    if service is None or getattr(service, "ledger", None) is None:
        raise HTTPException(503, "automation_unavailable")
    configured = service.automation_owner()
    if not configured or not secrets.compare_digest(configured.encode(), owner.encode()):
        raise HTTPException(403, "automation_owner_only")
    return service


def _public(row: dict) -> dict:
    """A ledger row for the owner: the undo's internals stay on the AI; only whether one exists."""
    return {**{key: value for key, value in row.items() if key != "undo"}, "undoable": bool(row.get("undo"))}


def _query_owner(request: Request) -> str:
    """The ``owner`` a read names, checked only after the internal token (an unauthenticated read is a 401)."""
    owner = request.query_params.get("owner", "")
    if not 1 <= len(owner) <= 200:
        raise HTTPException(422, "owner_required")
    return owner


def _reader(request: Request):
    require_internal(request)
    return _service(request, _query_owner(request))


@router.get("/internal/v1/automation")
def automation_ledger(request: Request):
    service = _reader(request)
    return {"paused": service.ledger.paused(), "recent": [_public(row) for row in service.ledger.recent(100)]}


@router.get("/internal/v1/automation/board")
def automation_board(request: Request):
    """The owner's Automation board: the ledger, what runs next and the latest result of each kind of work."""
    service = _reader(request)
    return {"owner": True, "paused": service.ledger.paused(),
            "recent": [_public(row) for row in service.ledger.recent(100)], **service.board()}


@router.post("/internal/v1/automation/pause")
def pause_automation(body: PauseBody, request: Request):
    service = _service(request, body.owner)
    service.ledger.pause(by=body.owner, reason=body.reason)
    return {"paused": service.ledger.paused()}


@router.post("/internal/v1/automation/resume")
def resume_automation(body: OwnerBody, request: Request):
    service = _service(request, body.owner)
    service.ledger.resume(by=body.owner)
    return {"paused": service.ledger.paused()}


@router.post("/internal/v1/automation/undo")
def undo_automatic_action(body: UndoBody, request: Request):
    service = _service(request, body.owner)
    outcome = service.undo_automatic_action(body.action_id, by=body.owner)
    if not outcome.get("ok"):
        raise HTTPException(404 if outcome.get("error") == "not_found" else 409, outcome.get("error"))
    return outcome
