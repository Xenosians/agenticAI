"""The owner's ticket auto-work queue: settings, entries, and the Phoenix dispatch lease.

Owner direction, 15 December 2026: tickets run through a durable queue with bounded retries, and the owner switches
the queue and automatic completion on or off from chat or the browser. The durable queue state belongs to
``services/ticket_queue.py``; this module is the only network-facing layer:

* owner routes (``/internal/v1/ticket-queue...``) are called by Phoenix after it authenticates the signed-in
  account, and the machine owner is the only account they answer for;
* claim, bind and release are the internal dispatch protocol used by Phoenix's queue worker. A claim carries the
  deterministic ``submission_id`` and ``chat_id`` that make a lost dispatch reply recoverable by the same job;
* nothing public ever contains a claim token, a submission id or a secret.

The queue itself calls no provider. Its completion callback is built in the AI lifespan from
``services/ticket_queue_completion.py``.
"""
from __future__ import annotations

import re
import secrets
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from api.extensions import internal_owner, require_internal
from services.ticket_queue import TicketQueue, TicketQueueError

router = APIRouter()

OWNER = Field(min_length=1, max_length=200)
ENTRY_ID = re.compile(r"[a-f0-9]{12}")
CLAIM_TOKEN = re.compile(r"[a-f0-9]{32}")
JOB_ID = re.compile(r"[a-f0-9]{1,64}")
CHAT_ID = re.compile(r"[a-f0-9]{32}")


def require_ready_runtime(request: Request):
    from api.app import require_ready_runtime as ready

    return ready(request)


def queue_for(runtime) -> TicketQueue:
    queue = getattr(runtime, "ticket_queue", None)
    if not isinstance(queue, TicketQueue):
        raise TicketQueueError("ticket_queue_unavailable", "The ticket auto-work queue is not available.",
                               status=503)
    return queue


def _error(status: int, code: str, message: str | None = None) -> JSONResponse:
    content: dict[str, Any] = {"error": code}
    if message:
        content["message"] = message
    return JSONResponse(status_code=status, content=content)


def _queue_error(refused: TicketQueueError) -> JSONResponse:
    return _error(refused.status, refused.code, str(refused))


class OwnerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = OWNER


class ConfigureBody(OwnerBody):
    enabled: bool | None = None
    auto_complete: bool | None = None
    paused: bool | None = None
    max_attempts: int | None = Field(default=None, ge=1, le=5)
    retry_delay_seconds: int | None = Field(default=None, ge=5, le=3600)
    done_status: str | None = Field(default=None, min_length=1, max_length=60)


class EnqueueBody(OwnerBody):
    ticket_key: str = Field(min_length=1, max_length=40)
    request: str = Field(default="", max_length=600)
    plan: str = Field(default="", max_length=240)
    summary: str = Field(default="", max_length=300)
    max_attempts: int | None = Field(default=None, ge=1, le=5)


class EntryActionBody(OwnerBody):
    entry_id: str = Field(min_length=12, max_length=12)


class ClaimBindBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_token: str = Field(min_length=32, max_length=32)
    job_id: str = Field(min_length=1, max_length=64)
    chat_id: str = Field(min_length=32, max_length=32)


class ClaimReleaseBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_token: str = Field(min_length=32, max_length=32)
    reason: str = Field(default="", max_length=300)


def _automation_paused(runtime) -> bool:
    """The machine-wide automation pause also stops the queue from claiming new work."""
    service = getattr(runtime, "continual_automation_service", None)
    ledger = getattr(service, "ledger", None)
    paused = getattr(ledger, "paused", None)
    if not callable(paused):
        return False
    try:
        return paused() is not None
    except Exception:
        # An unreadable pause file still pauses (the ledger's own rule); fail closed here too.
        return True


async def enqueue_ticket(
    runtime,
    owner: str,
    ticket_key: str,
    *,
    request: str = "",
    plan: str = "",
    summary: str = "",
    max_attempts: int | None = None,
    by: str | None = None,
) -> dict:
    """Add one ticket for the queue; without an exact request, draft the plan first in trusted code."""
    from services.work_plan import WorkPlanRefused

    queue = queue_for(runtime)
    request = " ".join(str(request or "").split())
    if not request:
        from api.work_overview import draft_work_plan_for

        drafted = await draft_work_plan_for(runtime, owner, ticket_key)
        request = str(drafted.get("request") or "").strip()
        plan = str(drafted.get("plan") or "").strip()
        ticket = drafted.get("ticket") if isinstance(drafted.get("ticket"), dict) else {}
        summary = str(ticket.get("summary") or "").strip()
        if not request:
            raise WorkPlanRefused(
                "work_plan_needs_owner",
                plan or f"Write one thing Janus should do for {ticket_key}.",
                status=422,
            )
    return queue.enqueue(owner, ticket_key, request=request, plan=plan, summary=summary,
                         max_attempts=max_attempts, by=by or owner)


def owner_status(runtime, owner: str) -> dict:
    """The queue as the owner reads it, plus the machine-wide automation pause (never a claim secret)."""
    queue = queue_for(runtime)
    status = queue.status(owner)
    status["automation_paused"] = _automation_paused(runtime)
    return status


async def queue_command_result(runtime, payload):
    """Run one exact owner chat command before model routing; None for an ordinary message.

    Returns a HubResult-shaped value (the caller imports it lazily to keep this module free of orchestrator
    imports). The sender must be the machine owner exactly as the queue was configured.
    """
    from services.ticket_queue_commands import HELP_TEXT, parse_ticket_queue_command
    from subagents.core.definitions.types import HubResult

    parsed = parse_ticket_queue_command(payload.message)
    if parsed is None:
        return None
    action, arguments = parsed

    try:
        queue = queue_for(runtime)
    except TicketQueueError:
        return HubResult(status="error", user_request=payload.message,
                         answer="The ticket auto-work queue is not available.", error="ticket_queue_unavailable")

    owner = payload.user_id
    if not queue.owner or not secrets.compare_digest(queue.owner.encode(), owner.encode()):
        return HubResult(status="denied", user_request=payload.message,
                         answer="Only the machine owner can control ticket auto-work.",
                         error="ticket_queue_owner_only")

    try:
        if action == "help":
            answer = HELP_TEXT
        elif action == "status":
            answer = _status_text(queue.status(owner))
        elif action == "configure":
            state = queue.configure(owner, by=owner, **arguments)
            answer = _configured_text(state, arguments)
        elif action == "max_attempts":
            state = queue.configure(owner, by=owner, max_attempts=arguments["value"])
            answer = f"Ticket auto-work tries each ticket up to {state['max_attempts']} times."
        elif action == "enqueue":
            entry = await enqueue_ticket(runtime, owner, arguments["ticket_key"], by=owner)
            answer = (f"{entry['ticket_key']} is in the auto-work queue. Janus will run: {entry['request']}"
                      if state_running(queue.status(owner))
                      else f"{entry['ticket_key']} is in the auto-work queue; it starts when you turn auto work on.")
        elif action in {"retry", "cancel", "complete"}:
            answer = _entry_action(queue, owner, action, arguments["ticket_key"])
        else:  # pragma: no cover - the parser owns this closed set
            return None
    except TicketQueueError as refused:
        return HubResult(status="denied", user_request=payload.message, answer=str(refused), error=refused.code)
    except Exception as refused:  # a drafting/provider refusal is a truthful answer, never a crashed job
        code = getattr(refused, "code", None)
        if code is None:
            return HubResult(status="error", user_request=payload.message,
                             answer="Janus could not run that queue command just now.", error="ticket_queue_failed")
        return HubResult(status="denied", user_request=payload.message, answer=str(refused), error=code)

    return HubResult(status="success", user_request=payload.message, answer=answer)


def state_running(state: dict) -> bool:
    return bool(state.get("running"))


def _status_text(state: dict) -> str:
    if not state.get("owner_configured", True):
        return "Ticket auto-work has no configured owner, so it stays off."
    if not state.get("enabled"):
        status = "off"
    elif state.get("paused"):
        status = "paused"
    else:
        status = "on"
    counts = state.get("counts") or {}
    active = sum(int(counts.get(name, 0)) for name in
                 ("queued", "claimed", "dispatched", "awaiting_approval", "retry_wait", "needs_owner", "completing"))
    return (f"Ticket auto-work is {status}. Auto-complete is "
            f"{'on' if state.get('auto_complete') else 'off'}; up to {state.get('max_attempts')} tries per ticket; "
            f"{active} active entr{'y' if active == 1 else 'ies'}.")


def _configured_text(state: dict, arguments: dict) -> str:
    if "enabled" in arguments:
        if arguments["enabled"]:
            return "Ticket auto-work is on." if state.get("running") else \
                "Ticket auto-work is enabled; resume it to start claiming tickets."
        return "Ticket auto-work is off."
    if "auto_complete" in arguments:
        return f"Ticket auto-complete is {'on' if state.get('auto_complete') else 'off'}."
    if "paused" in arguments:
        return "Ticket auto-work is paused." if state.get("paused") else "Ticket auto-work is running."
    return _status_text(state)


def _entry_action(queue: TicketQueue, owner: str, action: str, ticket_key: str) -> str:
    entry = queue.latest_for_ticket(owner, ticket_key)
    if entry is None:
        return f"{ticket_key} is not in the auto-work queue."
    if action == "retry":
        queue.retry(owner, entry["id"], by=owner)
        return f"{ticket_key} will run again from the auto-work queue."
    if action == "cancel":
        queue.cancel(owner, entry["id"], by=owner)
        return f"{ticket_key} was removed from the auto-work queue."
    queue.complete(owner, entry["id"], by=owner)
    return f"{ticket_key} was marked complete."


def queue_job_outcome(result_dict: dict) -> tuple[str, str | None, bool]:
    """The queue status for one finished AI job.

    A completed chat answer is not completed work: only a governed tool action with verified change evidence may
    let the queue close a ticket. Anything ambiguous becomes ``needs_owner``; an ordinary failure retries within
    the owner's bound.
    """
    from api.app import completion_status

    status = completion_status(result_dict)
    if status == "completed" and not _verified_action(result_dict):
        return "no_action", None, False
    if status in {"denied", "outcome_unknown"}:
        return status, result_dict.get("error") or result_dict.get("answer"), False
    if status == "waiting_approval":
        return status, None, False
    return status, result_dict.get("error") or result_dict.get("answer"), True


def _verified_action(result_dict: dict) -> bool:
    results = result_dict.get("results")
    if not isinstance(results, list):
        return False
    for row in results:
        if not isinstance(row, dict) or row.get("status") != "success" or not row.get("proposed_tool"):
            continue
        tool_result = row.get("tool_result")
        if not isinstance(tool_result, dict):
            continue
        if tool_result.get("mutation_performed") is True or tool_result.get("changed") is True \
                or tool_result.get("verification_ok") is True:
            return True
    return False


# ============================================================
# Owner routes (Phoenix names the authenticated account)
# ============================================================


@router.get("/internal/v1/ticket-queue")
def read_ticket_queue(request: Request):
    owner = internal_owner(request)
    runtime = require_ready_runtime(request)
    try:
        return owner_status(runtime, owner)
    except TicketQueueError as refused:
        return _queue_error(refused)


@router.post("/internal/v1/ticket-queue/config")
def configure_ticket_queue(body: ConfigureBody, request: Request):
    require_internal(request)
    runtime = require_ready_runtime(request)
    try:
        queue = queue_for(runtime)
        state = queue.configure(
            body.owner,
            by=body.owner,
            enabled=body.enabled,
            auto_complete=body.auto_complete,
            paused=body.paused,
            max_attempts=body.max_attempts,
            retry_delay_seconds=body.retry_delay_seconds,
            done_status=body.done_status,
        )
        state["automation_paused"] = _automation_paused(runtime)
        return state
    except TicketQueueError as refused:
        return _queue_error(refused)


@router.post("/internal/v1/ticket-queue/enqueue")
async def enqueue_ticket_entry(body: EnqueueBody, request: Request):
    require_internal(request)
    runtime = require_ready_runtime(request)
    from services.work_plan import WorkPlanRefused

    try:
        entry = await enqueue_ticket(runtime, body.owner, body.ticket_key, request=body.request,
                                     plan=body.plan, summary=body.summary,
                                     max_attempts=body.max_attempts, by=body.owner)
        return {"ok": True, "entry": entry}
    except TicketQueueError as refused:
        return _queue_error(refused)
    except WorkPlanRefused as refused:
        return _error(refused.status, refused.code, str(refused) if refused.code == "work_plan_needs_owner" else None)


async def _entry_route(request: Request, body: EntryActionBody, action: str) -> JSONResponse | dict:
    require_internal(request)
    runtime = require_ready_runtime(request)
    try:
        queue = queue_for(runtime)
        if action == "retry":
            return queue.retry(body.owner, body.entry_id, by=body.owner)
        if action == "cancel":
            return queue.cancel(body.owner, body.entry_id, by=body.owner)
        return queue.complete(body.owner, body.entry_id, by=body.owner)
    except TicketQueueError as refused:
        return _queue_error(refused)


@router.post("/internal/v1/ticket-queue/entries/retry")
async def retry_entry(body: EntryActionBody, request: Request):
    return await _entry_route(request, body, "retry")


@router.post("/internal/v1/ticket-queue/entries/cancel")
async def cancel_entry(body: EntryActionBody, request: Request):
    return await _entry_route(request, body, "cancel")


@router.post("/internal/v1/ticket-queue/entries/complete")
async def complete_entry(body: EntryActionBody, request: Request):
    return await _entry_route(request, body, "complete")


# ============================================================
# Phoenix dispatch protocol (internal token only)
# ============================================================


@router.post("/internal/v1/ticket-queue/claim")
def claim_ticket_queue(request: Request):
    """The next due entry as a leased claim, or null while the queue is off, paused or empty."""
    require_internal(request)
    runtime = require_ready_runtime(request)
    try:
        queue = queue_for(runtime)
    except TicketQueueError as refused:
        return _queue_error(refused)
    if _automation_paused(runtime):
        return {"claim": None, "paused": True}
    return {"claim": queue.claim(), "paused": False}


@router.post("/internal/v1/ticket-queue/bind")
def bind_ticket_queue(body: ClaimBindBody, request: Request):
    """Bind a claim to the durable job Phoenix created for it, before dispatch."""
    require_internal(request)
    runtime = require_ready_runtime(request)
    if not CLAIM_TOKEN.fullmatch(body.claim_token) or not JOB_ID.fullmatch(body.job_id) \
            or not CHAT_ID.fullmatch(body.chat_id):
        return _error(422, "claim_invalid")
    try:
        return queue_for(runtime).bind(body.claim_token, job_id=body.job_id, chat_id=body.chat_id)
    except TicketQueueError as refused:
        return _queue_error(refused)


@router.post("/internal/v1/ticket-queue/release")
def release_ticket_queue(body: ClaimReleaseBody, request: Request):
    """Return an unbound claim to the queue after Phoenix could not create its job."""
    require_internal(request)
    runtime = require_ready_runtime(request)
    if not CLAIM_TOKEN.fullmatch(body.claim_token):
        return _error(422, "claim_invalid")
    try:
        return queue_for(runtime).release(body.claim_token, reason=body.reason)
    except TicketQueueError as refused:
        return _queue_error(refused)
