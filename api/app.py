
from services.lua_adapters.http_clients import async_client as lua_async_http_client, close_shared_clients
from contextlib import (
    asynccontextmanager,
)

import asyncio
import os
import uuid

from dataclasses import (
    asdict,
)

from typing import (
    Any,
    Literal,
)

import httpx

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    status,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictInt,
    model_validator,
)

from agent.approvals import (
    ApprovalManager,
    confirmation_text,
)

from agent.approval_store import (
    ApprovalStore,
)

from agent.completion_outbox import (
    CompletionOutbox,
    OutboxEntry,
)

from agent.mcp_client import (
    MCPRuntime,
)

from api.runtime import (
    ApplicationRuntime,
)

from learning.integrations.approval_execution import (
    capture_approval_execution_evidence,
)

from learning.continual.automation.service import (
    ContinualAutomationService,
)

from config import (
    Settings,
)

from subagents.llm.runtime.stages import InferenceStage

from subagents.core.orchestration.conversation_context import (
    normalize_conversation_context,
)

from subagents.core.tooling.gateway import (
    ToolGateway,
)

from subagents.hub import (
    build_hub,
)

from subagents.llm.runtime.inference import (
    InferenceCoordinator,
)

from subagents.llm.runtime.model_manager import (
    ModelManager,
)

from subagents.llm.runtime.scheduler import (
    GpuScheduler,
)

from services import run_graph
from services.integration_readiness import integration_readiness
from services.openwrt import openwrt_integration_status


# ============================================================
# Request models
# ============================================================


from agent.onboarding import WorkflowContinuation
from agent.requested_workflow import RequestedWorkflowContract, verify_workflow_binding


class ApprovalProtocolResponse(BaseModel):
    approval_id: str
    protocol_status: Literal["processed"]
    execution_status: Literal["succeeded", "failed", "unresolved", "rejected"]
    approval_status: Literal["approved", "failed", "executing", "rejected"]
    replayed: bool
    result: dict[str, Any] | None
    error: str | None
    continuation: WorkflowContinuation | None = None


class AgentRunRequest(
    BaseModel
):
    user_id: str = Field(
        min_length=1
    )

    message: str = Field(
        min_length=1
    )


class ConversationTurn(
    BaseModel
):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(
        pattern="^(user|assistant)$"
    )

    content: str = Field(
        min_length=1
    )

    # Phoenix attaches this only to assistant turns, by projecting the
    # structured results saved with an earlier job in this same conversation.
    # It is evidence for the primary answer only, never tool authority.
    result_evidence: dict[str, Any] | None = None

    # Phoenix sets this on an earlier answer that cites the owner's reference
    # passages, so a model that may not receive them does not get it back.
    quotes_reference_data: StrictBool = False

    @model_validator(mode="after")
    def result_evidence_is_assistant_only(self):
        if self.role == "user" and "result_evidence" in self.model_fields_set:
            raise ValueError("Prior result evidence is only valid on assistant context turns.")
        if self.role == "user" and "quotes_reference_data" in self.model_fields_set:
            raise ValueError("Only an assistant context turn can quote reference data.")
        return self


class JobExecuteRequest(
    BaseModel
):
    # As strict as Phoenix's schema (contracts/v1/internal/ai-job-execute-request.schema.json): a field this AI does
    # not know is refused, never ignored. A new field goes into the AI first.
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        min_length=1
    )

    attempt: StrictInt = Field(
        ge=1
    )

    user_id: str = Field(
        min_length=1
    )

    message: str = Field(
        min_length=1
    )

    context: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=24,
    )
    workflow_contract: RequestedWorkflowContract | None = None
    workflow_contract_hash: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    submission_id: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    )

    @model_validator(mode="after")
    def validate_workflow_binding(self):
        verify_workflow_binding(self.workflow_contract, self.workflow_contract_hash)
        if self.submission_id is None and "submission_id" in self.model_fields_set:
            raise ValueError("submission_id is left out when there is none, never null")
        return self


# ============================================================
# Runtime access
# ============================================================


def application_runtime(
    app: FastAPI,
) -> ApplicationRuntime:
    runtime = getattr(
        app.state,
        "runtime",
        None,
    )

    if not isinstance(
        runtime,
        ApplicationRuntime,
    ):
        raise RuntimeError(
            "AI application runtime "
            "has not been initialized."
        )

    return runtime


def require_ready_runtime(
    request: Request,
) -> ApplicationRuntime:
    runtime = (
        application_runtime(
            request.app
        )
    )

    if not runtime.ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "AI runtime is not ready."
            ),
        )

    return runtime


# ============================================================
# Completion payload helpers
# ============================================================


def completion_status(
    result_dict: dict[
        str,
        Any,
    ],
) -> str:
    hub_status = (
        result_dict.get(
            "status"
        )
    )

    if (
        hub_status
        == "approval_required"
    ):
        return (
            "waiting_approval"
        )

    if hub_status in {"denied", "outcome_unknown"}:
        return hub_status

    if hub_status in {
        "success",
        "no_route",
    }:
        return (
            "completed"
        )

    return (
        "failed"
    )


def selected_agent(
    result_dict: dict[
        str,
        Any,
    ],
) -> str | None:
    routes = (
        result_dict.get(
            "routes"
        )
    )

    if (
        isinstance(
            routes,
            list,
        )
        and routes
        and isinstance(
            routes[0],
            str,
        )
    ):
        return (
            routes[0]
        )

    return None


def proposed_tool(
    result_dict: dict[
        str,
        Any,
    ],
) -> dict[
    str,
    Any,
] | None:
    results = (
        result_dict.get(
            "results"
        )
    )

    if not isinstance(
        results,
        list,
    ):
        return None

    for result in results:
        if not isinstance(
            result,
            dict,
        ):
            continue

        tool_name = (
            result.get(
                "proposed_tool"
            )
        )

        if not tool_name:
            continue

        # An approval executes exactly its saved arguments, including trusted
        # policy facts the specialist did not propose. The reviewer approves
        # this proposal, so it must show that exact action.
        arguments = (
            result.get(
                "approval_arguments"
            )
        )

        if not isinstance(
            arguments,
            dict,
        ):
            arguments = (
                result.get(
                    "proposed_arguments"
                )
                or {}
            )

        proposal = {
            "tool":
                tool_name,

            "arguments":
                arguments,

            "approval_id":
                result.get(
                    "approval_id"
                ),
        }

        # A destructive action is approved only with its target's name typed
        # by the owner; the card shows what to type, taken from the frozen
        # approval arguments by the same rule the approval authority checks.
        confirmation = (
            confirmation_text(
                tool_name,
                arguments,
            )
            if result.get("approval_id")
            else None
        )

        if confirmation:
            proposal[
                "confirmation_text"
            ] = confirmation

        # Values Janus composed, not written by the owner, are marked
        # "generated" on the approval card (owner decisions 4-5 Dec 2026,
        # empty values slice 2). Only for an approval, never a target.
        if result.get("approval_id"):
            from subagents.core.tooling.generated_values import generated_arguments
            from tools.registry import get_tool

            generated = generated_arguments(
                get_tool(tool_name) or {},
                arguments,
                str(result_dict.get("user_request") or ""),
            )
            if generated:
                proposal["generated_arguments"] = generated

        return proposal

    return None


def completion_payload(
    payload: JobExecuteRequest,
    result_dict: dict[
        str,
        Any,
    ],
) -> dict[
    str,
    Any,
]:
    final_status = (
        completion_status(
            result_dict
        )
    )

    callback: dict[
        str,
        Any,
    ] = {
        "contract_version": 2,
        "attempt":
            payload.attempt,

        "status":
            final_status,

        "selected_agent":
            selected_agent(
                result_dict
            ),

        "proposed_tool":
            proposed_tool(
                result_dict
            ),
    }

    if final_status in {
        "completed",
        "waiting_approval",
    }:
        callback[
            "result"
        ] = result_dict

    else:
        callback[
            "error"
        ] = (
            result_dict.get(
                "error"
            )
            # A denied or failed request's answer is composed only from
            # the trusted reasons of the steps that stopped it.
            or result_dict.get(
                "answer"
            )
            or (
                "AI job finished with "
                "status="
                f"{result_dict.get('status')}"
            )
        )

    return callback


def failure_text(exc: Exception) -> str:
    """The words written for the user, or one fixed sentence; execute_job logs the exception itself."""
    from services.extensions.diagnostics import public_text

    return public_text(exc)


def failure_payload(
    payload: JobExecuteRequest,
    exc: Exception,
) -> dict[
    str,
    Any,
]:
    return {
        "attempt":
            payload.attempt,

        "status":
            "failed",

        "error":
            failure_text(
                exc
            ),

        "selected_agent":
            None,

        "proposed_tool":
            None,
    }


# ============================================================
# Durable completion persistence
# ============================================================


def persist_completion(
    runtime: ApplicationRuntime,
    payload: JobExecuteRequest,
    callback_payload: dict[
        str,
        Any,
    ],
) -> None:
    runtime.completion_outbox.put(
        payload.job_id,
        payload.attempt,
        callback_payload,
    )

    print(
        "[OUTBOX] Persisted "
        f"job_id={payload.job_id} "
        f"attempt={payload.attempt}"
    )

    runtime.outbox_wakeup.set()


async def record_queue_outcome(
    runtime: ApplicationRuntime,
    payload: JobExecuteRequest,
    *,
    result_dict: dict[str, Any] | None = None,
    status: str | None = None,
    error: str | None = None,
    retryable: bool = True,
) -> None:
    """Tell the ticket queue how this job ended; it is never allowed to change the job's own outcome.

    A verified success may close the ticket when the owner's auto-complete switch is on. Jira work is blocking, so
    the queue runs in a thread; auto-complete then never stalls the event loop's heartbeats or responses.
    """
    queue = getattr(runtime, "ticket_queue", None)
    if queue is None or not payload.submission_id:
        return
    try:
        facts: dict[str, Any] = {}
        if result_dict is not None:
            from api.ticket_queue import queue_job_facts

            # Evidence, a verified change and a planned change decide finished work (owner, 15 Dec 2026).
            ticket = await asyncio.to_thread(queue.ticket_of, payload.submission_id, payload.job_id)
            status, error, retryable, evidence, changed, planned = queue_job_facts(result_dict, ticket)
            facts = {"evidence": evidence, "changed": changed, "planned_change": planned}
        await asyncio.to_thread(
            queue.outcome,
            submission_id=payload.submission_id,
            job_id=payload.job_id,
            status=status or "failed",
            error=error,
            retryable=retryable,
            **facts,
        )
    except Exception as queue_exc:
        print(
            "[TICKET_QUEUE] outcome record failed "
            f"job_id={payload.job_id} "
            f"error={type(queue_exc).__name__}"
        )


async def record_queue_approval(runtime: ApplicationRuntime, approval, response: dict[str, Any]) -> None:
    """Tell the ticket queue how a waiting approval ended.

    A continuation means the approved step was only the first of a dependent plan; the queue never treats that
    partial plan as finished work, so it becomes ``needs_owner`` instead of auto-completing the ticket.
    """
    queue = getattr(runtime, "ticket_queue", None)
    if queue is None or approval is None or not getattr(approval, "submission_id", None):
        return
    execution_status = str(response.get("execution_status") or "unresolved")
    if response.get("continuation") is not None:
        execution_status = "unresolved"
    # The approved change's own result line (its tool's formatted answer) joins the ticket's evidence.
    evidence: list[str] = []
    result = response.get("result")
    if execution_status == "succeeded" and isinstance(result, dict):
        from services.ticket_result_comment import approval_evidence_line

        line = approval_evidence_line(getattr(approval, "tool", None), result)
        evidence = [line] if line else []
    try:
        await asyncio.to_thread(
            queue.approval,
            approval.submission_id,
            execution_status=execution_status,
            error=response.get("error"),
            evidence=evidence,
        )
    except Exception as queue_exc:
        print(
            "[TICKET_QUEUE] approval record failed "
            f"approval_id={getattr(approval, 'approval_id', None)} "
            f"error={type(queue_exc).__name__}"
        )


# ============================================================
# Phoenix transport helpers
# ============================================================


def response_body(
    response: httpx.Response,
) -> Any:
    try:
        return (
            response.json()
        )

    except ValueError:
        return (
            response.text
        )


# ============================================================
# Durable job heartbeat
# ============================================================


# Phoenix answers that end this attempt's lease ownership, on either transport.
TERMINAL_HEARTBEAT_ERRORS = frozenset({
    "job_not_found",
    "stale_attempt",
    "job_not_processing",
    "lease_expired",
    "lease_missing",
})


def valid_heartbeat_ack(
    *,
    job_id: str,
    attempt: int,
    body: Any,
) -> bool:
    if not isinstance(
        body,
        dict,
    ):
        return False

    if (
        body.get(
            "job_id"
        )
        != job_id
    ):
        return False

    if (
        body.get(
            "attempt"
        )
        != attempt
    ):
        return False

    if (
        body.get(
            "status"
        )
        != "processing"
    ):
        return False

    lease_expires_at = (
        body.get(
            "lease_expires_at"
        )
    )

    return (
        isinstance(
            lease_expires_at,
            str,
        )
        and bool(
            lease_expires_at.strip()
        )
    )


async def send_job_heartbeat(
    runtime: ApplicationRuntime,
    job_id: str,
    attempt: int,
    *,
    source: str = "execution",
    heartbeat_id: str = "-",
    sequence: int | None = None,
) -> bool:
    settings = (
        runtime.settings
    )

    context = (
        f"job_id={job_id} "
        f"attempt={attempt} "
        f"source={source} "
        f"heartbeat_id={heartbeat_id}"
    )

    if sequence is not None:
        context += (
            f" sequence={sequence}"
        )

    from services.job_progress import renew_lease

    # The attempt's joined progress socket carries the renewal as a two-way
    # request/reply. No joined socket, no reply, or an answer that is not a
    # lease decision falls back to the HTTP heartbeat below.
    reply = await renew_lease(job_id, attempt)
    if reply is not None:
        socket_body = reply.get("response")
        if reply.get("status") == "ok" and valid_heartbeat_ack(job_id=job_id, attempt=attempt, body=socket_body):
            print("[HEARTBEAT] Lease renewed " f"{context} transport=websocket")
            return True
        if isinstance(socket_body, dict) and socket_body.get("error") in TERMINAL_HEARTBEAT_ERRORS:
            print("[HEARTBEAT] Lease ownership ended " f"{context} transport=websocket response={socket_body}")
            return False

    url = (
        f"{settings.require_phoenix_base_url()}"
        f"/api/internal/v1/jobs/"
        f"{job_id}"
        "/heartbeat"
    )

    headers = {
        "x-internal-token":
            settings
            .require_internal_job_token(),
    }

    try:
        response = (
            await
            runtime
            .phoenix_client
            .post(
                url,
                headers=headers,
                json={
                    "attempt":
                        attempt,
                },
            )
        )

    except Exception as exc:
        print(
            "[HEARTBEAT] Delivery failed "
            f"{context} "
            f"error={exc!r}"
        )

        # A transient heartbeat transport error does not itself establish that
        # Phoenix revoked the execution lease.
        return True

    body = (
        response_body(
            response
        )
    )

    if (
        200
        <= response.status_code
        < 300
    ):
        if valid_heartbeat_ack(
            job_id=job_id,
            attempt=attempt,
            body=body,
        ):
            print(
                "[HEARTBEAT] Lease renewed "
                f"{context} transport=http"
            )

        else:
            print(
                "[HEARTBEAT] Invalid success response "
                f"{context} "
                f"response={body!r}"
            )

        return True

    if (
        response.status_code
        in {
            404,
            409,
        }
        and isinstance(
            body,
            dict,
        )
        and body.get(
            "error"
        )
        in TERMINAL_HEARTBEAT_ERRORS
    ):
        print(
            "[HEARTBEAT] Lease ownership ended "
            f"{context} "
            f"response={body}"
        )

        return False

    print(
        "[HEARTBEAT] Renewal rejected "
        f"{context} "
        f"status={response.status_code} "
        f"response={body!r}"
    )

    return True


async def job_heartbeat_worker(
    runtime: ApplicationRuntime,
    payload: JobExecuteRequest,
) -> None:
    heartbeat_id = (
        uuid.uuid4()
        .hex[
            :12
        ]
    )

    print(
        "[HEARTBEAT] Worker started "
        f"job_id={payload.job_id} "
        f"attempt={payload.attempt} "
        "source=execution "
        f"heartbeat_id={heartbeat_id}"
    )

    sequence = 0

    try:
        while True:
            sequence += 1

            should_continue = (
                await send_job_heartbeat(
                    runtime,
                    payload.job_id,
                    payload.attempt,
                    source="execution",
                    heartbeat_id=heartbeat_id,
                    sequence=sequence,
                )
            )

            if not should_continue:
                print(
                    "[HEARTBEAT] Worker ended "
                    f"job_id={payload.job_id} "
                    f"attempt={payload.attempt} "
                    "source=execution "
                    f"heartbeat_id={heartbeat_id} "
                    "reason=lease_ownership_ended"
                )

                return

            await asyncio.sleep(
                runtime
                .settings
                .job_heartbeat_interval_seconds
            )

    except asyncio.CancelledError:
        print(
            "[HEARTBEAT] Worker stopped "
            f"job_id={payload.job_id} "
            f"attempt={payload.attempt} "
            "source=execution "
            f"heartbeat_id={heartbeat_id} "
            "reason=cancelled"
        )

        raise


# ============================================================
# Completion acknowledgement validation
# ============================================================


def valid_completion_ack(
    *,
    entry: OutboxEntry,
    body: Any,
) -> bool:
    """
    Validate a Phoenix completion acknowledgement before deleting
    the durable local outbox entry.

    For an acknowledgement of "applied", Phoenix must report the
    exact status sent by AI.

    For "duplicate", Phoenix may report a different durable
    terminal/completion status because an earlier completion or
    fail-closed recovery may already have won.
    """

    if not isinstance(
        body,
        dict,
    ):
        return False

    if (
        body.get(
            "job_id"
        )
        != entry.job_id
    ):
        return False

    acknowledgement = (
        body.get(
            "acknowledgement"
        )
    )

    if acknowledgement not in {
        "applied",
        "duplicate",
    }:
        return False

    durable_status = (
        body.get(
            "status"
        )
    )

    version = entry.payload.get("contract_version", 1)
    if type(version) is not int or version not in (1, 2) or body.get("contract_version", 1) != version:
        return False

    valid_statuses = {
        "completed",
        "waiting_approval",
        "failed",
        "reconciliation_required",
    }

    if version == 2:
        valid_statuses.discard("reconciliation_required")
        valid_statuses.update({"denied", "outcome_unknown"})
        # The owner cancelled first: Phoenix kept the cancel and only
        # recognizes this completion, so "applied" stays impossible below.
        valid_statuses.add("cancelled")

    if (
        durable_status
        not in valid_statuses
    ):
        return False

    expected_status = (
        entry.payload.get(
            "status"
        )
    )

    if (
        acknowledgement
        == "applied"
        and durable_status
        != expected_status
    ):
        return False

    return True


# ============================================================
# Phoenix completion delivery
# ============================================================

RESULT_NOT_SAVED = (
    "The result of this request could not be saved, so Janus cannot say whether anything was changed. "
    "Check the current state before you ask again."
)


def refused_for_good(status_code: int, body: Any) -> bool:
    """Whether Phoenix can never accept this completion. It is always sent unchanged, so the answer would not change.

    A 404 counts only when Phoenix itself says the job does not exist: a missing route is a deployment in progress.
    """
    if status_code == 404:
        return isinstance(body, dict) and body.get("error") == "job_not_found"
    return status_code in {413, 422}


async def close_refused_completion(runtime, entry: OutboxEntry, status_code: int, body: Any, *, url, headers) -> None:
    """Stop sending a refused completion and tell the chat at once, instead of when the job's lease runs out."""
    reason = body.get("error") if isinstance(body, dict) else None
    runtime.completion_outbox.mark_refused(entry.job_id, entry.attempt, f"HTTP {status_code}: {body!r}")
    print(
        "[OUTBOX] Completion refused for good "
        f"job_id={entry.job_id} attempt={entry.attempt} status={status_code} reason={reason!r}"
    )
    if status_code == 404:
        return
    # Sent once and never kept: if this fails too, Phoenix closes the job itself when the lease runs out.
    closing = {"contract_version": 2, "attempt": entry.attempt, "status": "outcome_unknown",
               "selected_agent": None, "proposed_tool": None, "error": RESULT_NOT_SAVED}
    try:
        response = await runtime.phoenix_client.post(url, headers=headers, json=closing)
        print(f"[OUTBOX] Closed job_id={entry.job_id} without its result status={response.status_code}")
    except Exception as exc:
        print(f"[OUTBOX] Could not close job_id={entry.job_id} error={type(exc).__name__}")


async def deliver_outbox_entry(
    runtime: ApplicationRuntime,
    entry: OutboxEntry,
) -> bool:
    settings = (
        runtime.settings
    )

    url = (
        f"{settings.require_phoenix_base_url()}"
        f"/api/internal/v1/jobs/"
        f"{entry.job_id}"
        "/completion"
    )

    headers = {
        "x-internal-token":
            settings
            .require_internal_job_token(),
    }

    try:
        response = (
            await
            runtime
            .phoenix_client
            .post(
                url,
                headers=(
                    headers
                ),
                json=(
                    entry.payload
                ),
            )
        )

    except Exception as exc:
        error = (
            repr(
                exc
            )
        )

        runtime.completion_outbox.mark_delivery_attempt(
            entry.job_id,
            entry.attempt,
            error,
        )

        print(
            "[OUTBOX] Delivery failed "
            f"job_id={entry.job_id} "
            f"attempt={entry.attempt} "
            f"error={error}"
        )

        return False

    body = (
        response_body(
            response
        )
    )

    # --------------------------------------------------------
    # Valid Phoenix completion ACK
    # --------------------------------------------------------

    if (
        200
        <= response.status_code
        < 300
    ):
        if valid_completion_ack(
            entry=(
                entry
            ),
            body=(
                body
            ),
        ):
            runtime.completion_outbox.delete(
                entry.job_id,
                entry.attempt,
            )

            print(
                "[OUTBOX] Delivery ACK "
                f"job_id={entry.job_id} "
                f"attempt={entry.attempt} "
                f"response={body}"
            )

            return True

        error = (
            "Invalid Phoenix completion ACK: "
            f"{body!r}"
        )

        runtime.completion_outbox.mark_delivery_attempt(
            entry.job_id,
            entry.attempt,
            error,
        )

        print(
            "[OUTBOX] Invalid completion ACK "
            f"job_id={entry.job_id} "
            f"attempt={entry.attempt} "
            f"response={body!r}"
        )

        return False

    # --------------------------------------------------------
    # Stale attempt
    #
    # Phoenix has durably moved to another execution attempt.
    # This exact completion is obsolete.
    # --------------------------------------------------------

    if (
        response.status_code
        == 409
        and isinstance(
            body,
            dict,
        )
        and body.get(
            "error"
        )
        == "stale_attempt"
    ):
        runtime.completion_outbox.delete(
            entry.job_id,
            entry.attempt,
        )

        print(
            "[OUTBOX] Discarded stale completion "
            f"job_id={entry.job_id} "
            f"attempt={entry.attempt} "
            f"response={body}"
        )

        return True

    if refused_for_good(response.status_code, body):
        await close_refused_completion(runtime, entry, response.status_code, body, url=url, headers=headers)
        return False

    error = (
        f"HTTP {response.status_code}: "
        f"{body!r}"
    )

    runtime.completion_outbox.mark_delivery_attempt(
        entry.job_id,
        entry.attempt,
        error,
    )

    print(
        "[OUTBOX] Delivery rejected "
        f"job_id={entry.job_id} "
        f"attempt={entry.attempt} "
        f"status={response.status_code} "
        f"response={body}"
    )

    return False

# ============================================================
# Durable outbox worker
# ============================================================


async def outbox_delivery_worker(
    runtime: ApplicationRuntime,
) -> None:
    print(
        "[OUTBOX] Delivery worker started "
        "pending="
        f"{runtime.completion_outbox.count()}"
    )

    try:
        while True:
            try:
                for entry in runtime.completion_outbox.list_pending(limit=runtime.settings.outbox_batch_size):
                    await send_job_heartbeat(
                        runtime,
                        entry.job_id,
                        entry.attempt,
                        source="outbox_completion",
                        heartbeat_id=f"outbox-{entry.attempt}",
                    )
                    await deliver_outbox_entry(runtime, entry)
            except Exception as exc:
                # A locked or full disk ends this pass, never the worker: every later job needs it.
                print(f"[OUTBOX] Delivery pass failed error={exc!r}")

            try:
                await asyncio.wait_for(
                    runtime
                    .outbox_wakeup
                    .wait(),
                    timeout=(
                        runtime
                        .settings
                        .outbox_retry_seconds
                    ),
                )

            except asyncio.TimeoutError:
                pass

            finally:
                runtime.outbox_wakeup.clear()

    except asyncio.CancelledError:
        print(
            "[OUTBOX] Delivery worker stopped"
        )

        raise


# ============================================================
# Background durable-job execution
# ============================================================


def run_graph_store(runtime):
    """Where run-graph traces are kept; None (tracing off) for a runtime without the setting."""
    return getattr(getattr(runtime, "settings", None), "run_graph_dir", None)


async def execute_job(
    runtime: ApplicationRuntime,
    payload: JobExecuteRequest,
) -> None:
    job_id = (
        payload.job_id
    )

    heartbeat_task = (
        asyncio.create_task(
            job_heartbeat_worker(
                runtime,
                payload,
            )
        )
    )

    # Phoenix no longer holds this attempt's lease (cancelled, failed closed
    # or superseded): stop the attempt, even if no stop request reaches here.
    execution_task = asyncio.current_task()
    heartbeat_task.add_done_callback(
        lambda done: execution_task.cancel()
        if not done.cancelled() and done.exception() is None and not execution_task.done()
        else None
    )

    try:
        print(
            "[JOB] Starting "
            f"job_id={job_id} "
            f"attempt={payload.attempt}"
        )

        conversation_context = (
            normalize_conversation_context(
                [
                    turn.model_dump()
                    for turn in payload.context
                ],
                max_turns=24,
            )
        )

        from services.extensions.context import (
            answer_local_fallbacks, answer_references, answer_skills, owner_execution, private_request,
        )
        from services.job_progress import job_progress
        from subagents.llm.runtime.scheduler import job_turn
        from api.ticket_queue import queue_command_result

        references: list = []
        skills: dict = {}
        fallbacks: list = []
        private = False
        workflow = None

        # Exact owner commands for the ticket auto-work queue ("auto work on", "queue SUP-31", ...) are handled
        # in trusted code before model routing; an ordinary message that merely mentions the queue runs normally.
        command_result = await queue_command_result(runtime, payload)
        if command_result is not None:
            result = command_result
            print(
                "[JOB] Ticket queue command handled "
                f"job_id={job_id} "
                f"status={getattr(result, 'status', None)}"
            )
        else:
            async with job_progress(runtime.settings, job_id, payload.attempt):
                with run_graph.run_trace(run_graph_store(runtime), job_id, payload.attempt, payload.user_id), \
                        owner_execution(payload.user_id, payload.message,
                                        submission_id=payload.submission_id) as (profile, has_dataset):
                    run_graph.record("request")
                    workflow_options = (
                        {"workflow_contract": payload.workflow_contract}
                        if payload.workflow_contract is not None else {}
                    )
                    # Jobs on the local model take turns (GpuScheduler.job_turns).
                    with job_turn():
                        result = await runtime.hub.run(
                            payload.message, context=conversation_context, **workflow_options,
                        )
                    run_graph.record("answer", status=getattr(result, "status", None))
                    # Citations of the reference passages a model was actually given,
                    # and the owner's skills that guided the answer.
                    references = answer_references()
                    skills = answer_skills()
                    # Steps that ran on the local model because the selected connection could not be reached.
                    fallbacks = answer_local_fallbacks()
                    private = private_request(profile, has_dataset)
                    from api.workflows import persist_workflow_continuation
                    workflow = persist_workflow_continuation(runtime, payload, result)

        result_dict = (
            asdict(
                result
            )
        )

        if workflow is not None:
            result_dict["workflow"] = workflow

        if references:
            result_dict["references"] = references

        if skills:
            result_dict["skills"] = skills

        if fallbacks:
            result_dict["local_fallbacks"] = fallbacks

        print(
            "[JOB] AI finished "
            f"job_id={job_id} "
            f"attempt={payload.attempt} "
            "status="
            f"{result_dict.get('status')}"
        )

        # ========================================================
        # SPECIALIST CANARIES
        #
        # Every finished job, captured or not, reports its steps'
        # agents and outcome codes to the canaries of specialists
        # Janus promoted itself (no request text is kept). A failure
        # here never changes the job's outcome.
        # ========================================================

        try:
            continual = runtime.continual_automation_service
            observe = getattr(continual, "observe_job_outcome", None)
            if callable(observe):
                observe(result)
        except Exception as canary_exc:
            print(
                "[CONTINUAL] canary observation failed "
                f"job_id={job_id} "
                f"error={type(canary_exc).__name__}"
            )

        # ========================================================
        # LEARNING TRAJECTORY
        #
        # Learning capture is best-effort observability.
        #
        # Failure to record learning data must never change the
        # authoritative outcome of the user's job.
        # ========================================================

        try:
            # Jobs on the owner's own model connection, dataset or skills are
            # private and are never captured for training (docs/user-extensions.md).
            trajectory = None if private else (
                runtime
                .trajectory_recorder
                .record(
                    job_id=(
                        job_id
                    ),

                    attempt=(
                        payload.attempt
                    ),

                    result=(
                        result
                    ),
                )
            )

            if trajectory is not None:
                print(
                    "[LEARNING] Captured trajectory "
                    "trajectory_id="
                    f"{trajectory.get('trajectory_id')} "
                    f"job_id={job_id}"
                )

                continual = (
                    runtime
                    .continual_automation_service
                )

                if isinstance(
                    continual,
                    ContinualAutomationService,
                ):
                    continual.enqueue_trajectory(
                        trajectory
                    )

        except Exception as learning_exc:
            print(
                "[LEARNING] Trajectory capture failed "
                f"job_id={job_id} "
                f"error={learning_exc!r}"
            )

        callback_payload = (
            completion_payload(
                payload,
                result_dict,
            )
        )

        persist_completion(
            runtime,
            payload,
            callback_payload,
        )
        await record_queue_outcome(runtime, payload, result_dict=result_dict)
        if result_dict.get("status") not in {"approval_required", "waiting_approval", "awaiting_approval"}:
            release_submission_credential(runtime, payload.user_id, payload.submission_id)

    except asyncio.CancelledError:
        print(
            "[JOB] Cancelled "
            f"job_id={job_id} "
            f"attempt={payload.attempt}"
        )
        await record_queue_outcome(runtime, payload, status="cancelled", error="job_cancelled", retryable=False)

        raise

    except Exception as exc:
        print(
            "[JOB] Failed "
            f"job_id={job_id} "
            f"attempt={payload.attempt} "
            f"error={exc!r}"
        )

        try:
            callback_payload = (
                failure_payload(
                    payload,
                    exc,
                )
            )

            persist_completion(
                runtime,
                payload,
                callback_payload,
            )
            await record_queue_outcome(
                runtime,
                payload,
                status="failed",
                error=type(exc).__name__,
                retryable=True,
            )
            release_submission_credential(runtime, payload.user_id, payload.submission_id)

        except Exception as outbox_exc:
            print(
                "[OUTBOX] CRITICAL: "
                "failed to persist failure "
                "completion "
                f"job_id={job_id} "
                f"attempt={payload.attempt} "
                f"error={outbox_exc!r}"
            )

    finally:
        heartbeat_task.cancel()

        await asyncio.gather(
            heartbeat_task,
            return_exceptions=True,
        )

        runtime.active_jobs.pop(
            job_id,
            None,
        )

def schedule_job(
    runtime: ApplicationRuntime,
    payload: JobExecuteRequest,
) -> asyncio.Task:
    task = (
        asyncio.create_task(
            execute_job(
                runtime,
                payload,
            )
        )
    )

    runtime.active_jobs[
        payload.job_id
    ] = task

    # The attempt each task runs, so a cancel stops only that attempt.
    runtime.active_attempts[payload.job_id] = payload.attempt
    task.add_done_callback(
        lambda _: runtime.active_attempts.pop(payload.job_id, None)
        if runtime.active_jobs.get(payload.job_id) in (None, task) else None
    )

    return task


def release_submission_credential(runtime, owner: str | None, submission_id: str | None) -> None:
    """Remove a one-request secret after its last approval is settled."""
    if not owner or not submission_id:
        return
    try:
        approvals = runtime.approvals.store
        still_in_use = any(
            row.owner == owner and row.submission_id == submission_id
            for row in approvals.list_pending() + approvals.list_executing()
        )
        if still_in_use:
            return
        from services.extensions.credential_leases import CredentialLeases
        from services.extensions.service import extension_store
        CredentialLeases(extension_store()).remove_for_submission(owner, submission_id)
    except Exception as exc:
        # Cleanup is best effort; the lease is owner/request-bound and expires.
        print(f"[CREDENTIAL] One-request cleanup deferred error={type(exc).__name__}")


def stop_job_attempt(
    runtime: ApplicationRuntime,
    job_id: str,
    attempt: int,
) -> str:
    """Stop the task running exactly this attempt; Phoenix already saved the cancel.

    A cancelled task sends no completion. Its local-model turn and read-ahead
    steps end with it. An approval it already proposed stays pending in the
    approval store and is never executed without the owner's decision.
    """
    task = runtime.active_jobs.get(job_id)
    if task is None or task.done() or runtime.active_attempts.get(job_id) != attempt:
        return "not_running"
    task.cancel()
    return "stopping"


# ============================================================
# Application lifecycle
# ============================================================


@asynccontextmanager
async def lifespan(
    app: FastAPI,
):
    app.state.runtime = None

    # Deployment policy loading belongs to startup, not schema/module imports.
    from config.settings import export_process_env_from_dotenv
    export_process_env_from_dotenv()

    settings = (
        Settings()
    )

    settings.require_phoenix_base_url()
    settings.require_internal_job_token()

    outbox_path = (
        settings.resolve_runtime_path(
            settings
            .completion_outbox_path
        )
    )

    completion_outbox = (
        CompletionOutbox(
            outbox_path
        )
    )

    completion_outbox.initialize()

    outbox_wakeup = (
        asyncio.Event()
    )

    phoenix_client = (
        lua_async_http_client(
            timeout=(
                settings
                .phoenix_http_timeout_seconds
            ),
        )
    )

    mcp = (
        MCPRuntime()
    )

    approval_store_path = (
        settings.resolve_runtime_path(
            settings
            .approval_store_path
        )
    )

    approval_store = (
        ApprovalStore(
            approval_store_path
        )
    )

    approval_store.initialize()

    # Zero trust for every change (owner decisions 20 and 26 Nov 2026): the Lua change guard judges each
    # change when it is proposed (ToolGateway) and again right before an approved change runs.
    from services.change_admission import admit_change

    # Specialists Janus promoted itself bring their model profiles (base profile + promoted adapter); they
    # are added before the model manager registers the profiles (learning/continual/automation/promotion.py).
    from learning.continual.automation.promotion import apply_promotions

    promoted_profiles = apply_promotions(settings)
    if promoted_profiles:
        print(f"[API] Promoted specialist profiles: {', '.join(promoted_profiles)}")

    approvals = (
        ApprovalManager(
            store=(
                approval_store
            ),
            mcp=(
                mcp
            ),
            change_guard=admit_change,
        )
    )

    model_manager = (
        ModelManager(
            settings=(
                settings
            )
        )
    )

    gpu_scheduler = (
        GpuScheduler()
    )

    inference = (
        InferenceCoordinator(
            model_manager=(
                model_manager
            ),
            scheduler=(
                gpu_scheduler
            ),
            local_fallback=settings.local_model_fallback,
            local_models=bool(settings.model_profiles),
        )
    )

    tool_gateway = (
        ToolGateway(
            approval_creator=(
                approvals
                .create_approval
            ),
            mcp=(
                mcp
            ),
            change_guard=admit_change,
            changes_last_hour=lambda owner: approval_store.changes_since(owner=owner, seconds=3600),
        )
    )

    runtime: (
        ApplicationRuntime | None
    ) = None

    try:
        await mcp.start()

        print(
            "[API] Loading AI runtime..."
        )

        if settings.model_profiles:
            await inference.warm(
                settings.hub_model_key,
                stage=InferenceStage.CONTROL_ROUTING,
            )
        else:
            print("[API] No local model is configured: every model step runs on the user's connection.")

        hub = (
            build_hub(
                settings=(
                    settings
                ),
                model_manager=(
                    model_manager
                ),
                inference=(
                    inference
                ),
                tool_gateway=(
                    tool_gateway
                ),
                # The live service only: an unusable specialist answer gets one try on the hub model.
                hub_fallback=True,
            )
        )

        runtime = (
            ApplicationRuntime(
                settings=(
                    settings
                ),
                completion_outbox=(
                    completion_outbox
                ),
                outbox_wakeup=(
                    outbox_wakeup
                ),
                phoenix_client=(
                    phoenix_client
                ),
                mcp=(
                    mcp
                ),
                approvals=(
                    approvals
                ),
                model_manager=(
                    model_manager
                ),
                gpu_scheduler=(
                    gpu_scheduler
                ),
                inference=(
                    inference
                ),
                tool_gateway=(
                    tool_gateway
                ),
                hub=(
                    hub
                ),
            )
        )

        app.state.runtime = (
            runtime
        )

        runtime.outbox_task = (
            asyncio.create_task(
                outbox_delivery_worker(
                    runtime
                )
            )
        )

        runtime.continual_automation_service = (
            ContinualAutomationService(
                runtime=runtime
            )
        )

        # Owner-controlled ticket auto-work queue: durable state beside the automation ledger, claims for
        # Phoenix's queue worker, and trusted Jira completion (verified transition, never a bare status write).
        # The result comment is a verified Jira comment (owner, 15 Dec 2026: "Reads and ticket comments run on
        # their own"); open tickets labelled for Janus enter the queue by themselves (services/ticket_intake.py).
        from services.ticket_queue import TicketQueue
        from services.ticket_queue_completion import comment_ticket_with_jira, complete_ticket_with_jira

        ticket_queue_owner = runtime.continual_automation_service.automation_owner()
        ticket_queue: TicketQueue | None = None

        def complete_ticket(entry):
            return complete_ticket_with_jira(
                settings,
                ticket_queue_owner,
                entry["ticket_key"],
                ticket_queue.done_status if ticket_queue is not None else "Done",
            )

        def comment_ticket(entry, text):
            return comment_ticket_with_jira(settings, ticket_queue_owner, entry["ticket_key"], text)

        ticket_queue = TicketQueue(
            runtime.continual_automation_service.ledger.directory / "ticket-queue.json",
            owner=ticket_queue_owner,
            completer=complete_ticket,
            commenter=comment_ticket,
            ledger=runtime.continual_automation_service.ledger,
        )
        runtime.ticket_queue = ticket_queue
        from api.ticket_queue import build_standing_approval, ticket_intake_worker

        # Queued work comments on its own ticket without asking; every other change still waits for the owner.
        tool_gateway.standing_approval = build_standing_approval(runtime)
        runtime.ticket_intake_task = asyncio.create_task(ticket_intake_worker(runtime))

        if (
            runtime
            .continual_automation_service
            .enabled
        ):
            runtime.continual_automation_task = (
                asyncio.create_task(
                    runtime
                    .continual_automation_service
                    .run_forever()
                )
            )

        runtime.ready = (
            True
        )

        print(
            "[API] AI runtime ready."
        )

        yield

    finally:
        if runtime is not None:
            runtime.ready = (
                False
            )

        if runtime is not None:
            active_tasks = list(
                runtime
                .active_jobs
                .values()
            )

            for task in (
                active_tasks
            ):
                task.cancel()

            if active_tasks:
                await asyncio.gather(
                    *active_tasks,
                    return_exceptions=True,
                )

            runtime.active_jobs.clear()

        if (
            runtime is not None
            and runtime.continual_automation_service
            is not None
        ):
            try:
                runtime.continual_automation_service.request_stop()
            except Exception:
                pass

        if (
            runtime is not None
            and runtime.continual_automation_task
            is not None
        ):
            runtime.continual_automation_task.cancel()

            await asyncio.gather(
                runtime.continual_automation_task,
                return_exceptions=True,
            )

            runtime.continual_automation_task = None

        intake_task = getattr(runtime, "ticket_intake_task", None) if runtime is not None else None
        if intake_task is not None:
            intake_task.cancel()
            await asyncio.gather(intake_task, return_exceptions=True)
            runtime.ticket_intake_task = None

        if (
            runtime is not None
            and runtime.outbox_task
            is not None
        ):
            runtime.outbox_task.cancel()

            await asyncio.gather(
                runtime.outbox_task,
                return_exceptions=True,
            )

            runtime.outbox_task = (
                None
            )

        await phoenix_client.aclose()

        await close_shared_clients()

        await mcp.stop()

        app.state.runtime = (
            None
        )

        print(
            "[API] AI runtime stopped."
        )


# ============================================================
# FastAPI application
# ============================================================


def _api_docs_enabled() -> bool:
    return os.getenv("AI_DOCS_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


app = FastAPI(
    title="ITSM AI Service",
    version="0.1.0",
    lifespan=lifespan,
    # The service is internal. Interactive API documentation is an
    # operator aid, not a public surface; enable it explicitly for a
    # debugging session.
    docs_url="/docs" if _api_docs_enabled() else None,
    redoc_url="/redoc" if _api_docs_enabled() else None,
    openapi_url="/openapi.json" if _api_docs_enabled() else None,
)


# ============================================================
# Health endpoints
# ============================================================


@app.get(
    "/health"
)
async def health(
) -> dict[
    str,
    str,
]:
    return {
        "status":
            "ok",

        "service":
            "itsm-ai",
    }


@app.get(
    "/ready"
)
async def ready(
    request: Request,
) -> dict[
    str,
    str,
]:
    runtime = getattr(
        request.app.state,
        "runtime",
        None,
    )

    if (
        not isinstance(
            runtime,
            ApplicationRuntime,
        )
        or not runtime.ready
    ):
        raise HTTPException(
            status_code=503,
            detail=(
                "AI runtime is not ready."
            ),
        )

    return {
        "status":
            "ready",

        "service":
            "itsm-ai",
    }


# ============================================================
# Transitional synchronous endpoint
# ============================================================


@app.post(
    "/v1/agent/run"
)
async def run_agent(
    payload: AgentRunRequest,
    request: Request,
) -> dict:
    from api.extensions import require_internal
    require_internal(request)
    runtime = (
        require_ready_runtime(
            request
        )
    )

    from services.extensions.context import owner_execution
    from subagents.llm.runtime.scheduler import job_turn
    with owner_execution(payload.user_id, payload.message), job_turn():
        result = await runtime.hub.run(payload.message)

    if getattr(result, "_pending_onboarding", None) is not None:
        await runtime.approvals.reject_approval(result.results[0].approval_id)
        raise HTTPException(status_code=409, detail="Use durable jobs for dependent operations.")

    return {
        "request_id":
            uuid.uuid4().hex,

        "user_id":
            payload.user_id,

        **asdict(
            result
        ),
    }


# ============================================================
# Durable async execution endpoint
# Handshake #1
# ============================================================


@app.post(
    "/v1/jobs/execute",
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
async def execute_durable_job(
    payload: JobExecuteRequest,
    request: Request,
) -> dict:
    from api.extensions import require_internal
    require_internal(request)
    runtime = (
        require_ready_runtime(
            request
        )
    )

    existing_task = (
        runtime
        .active_jobs
        .get(
            payload.job_id
        )
    )

    if (
        existing_task
        is not None
        and not existing_task.done()
    ):
        return {
            "job_id":
                payload.job_id,

            "attempt":
                payload.attempt,

            "status":
                "accepted",

            "duplicate":
                True,
        }

    schedule_job(
        runtime,
        payload,
    )

    return {
        "job_id":
            payload.job_id,

        "attempt":
            payload.attempt,

        "status":
            "accepted",

        "duplicate":
            False,
    }


# ============================================================
# Owner cancel of a running attempt
# ============================================================


class JobCancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    attempt: StrictInt = Field(ge=1)


@app.post(
    "/v1/jobs/{job_id}/cancel"
)
async def cancel_durable_job(
    job_id: str,
    payload: JobCancelRequest,
    request: Request,
) -> dict:
    from api.extensions import require_internal
    require_internal(request)
    runtime = require_ready_runtime(request)
    return {
        "job_id": job_id,
        "attempt": payload.attempt,
        "status": stop_job_attempt(runtime, job_id, payload.attempt),
    }


# ============================================================
# Approval execution
# ============================================================


def _approval_result_error(
    approval_result: dict[str, object],
) -> str | None:
    direct = approval_result.get("error")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    result = approval_result.get("result")
    if isinstance(result, dict):
        nested = result.get("error") or result.get("message")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()

    return None


def _with_tool_answer(
    approval: dict[str, object],
    execution_result: dict[str, object] | None,
) -> dict[str, object] | None:
    """A succeeded change's result with its tool's own answer for the chat (6 Dec 2026).

    Phoenix writes ``result.answer`` into the conversation; without it every
    approved change read "Approved action executed successfully." whatever the
    tool returned. The durable evidence is never changed: the answer is added
    to a copy, and a tool without a formatter, or one that cannot read the
    result, leaves the answer to Phoenix.
    """
    if not isinstance(execution_result, dict) or "answer" in execution_result:
        return execution_result
    from tools.registry import get_tool
    tool = get_tool(str(approval.get("tool") or "")) or {}
    formatter = tool.get("result_formatter")
    if formatter is None:
        return execution_result
    try:
        answer = formatter(execution_result)
    except Exception:
        return execution_result
    if not isinstance(answer, str) or not answer.strip():
        return execution_result
    return {**execution_result, "answer": answer.strip()}


def build_approval_protocol_payload(
    approval_id: str,
    approval_result: dict[str, object],
) -> dict[str, object]:
    """Build the explicit cross-service approval outcome contract.

    HTTP success means the approval protocol request was processed.
    It does not mean the approved side effect succeeded.

    execution_status is authoritative for Phoenix:
      succeeded  -> completed
      failed     -> failed
      unresolved -> reconciliation_required
      rejected   -> denied (human decision; no execution)
    """

    approval = approval_result.get("approval")
    if not isinstance(approval, dict):
        raise ValueError(
            "Approval execution did not return durable approval state."
        )

    approval_status = approval.get("status")
    status_map = {
        "approved": "succeeded",
        "failed": "failed",
        "executing": "unresolved",
        "rejected": "rejected",
    }
    execution_status = status_map.get(approval_status)
    if execution_status is None:
        raise ValueError(
            "Approval execution returned a non-terminal authority state: "
            f"{approval_status!r}."
        )

    execution_result = approval_result.get("result")
    if execution_result is not None and not isinstance(execution_result, dict):
        raise ValueError(
            "Approval execution result must be an object or null."
        )
    if execution_status == "succeeded":
        execution_result = _with_tool_answer(approval, execution_result)

    error = _approval_result_error(approval_result)
    if execution_status == "failed" and error is None:
        error = "Approved action execution failed."
    if execution_status == "unresolved" and error is None:
        error = (
            "Approved action outcome is unresolved. Automatic retry is "
            "disabled pending trusted reconciliation."
        )
    if execution_status == "rejected" and error is None:
        error = "Action rejected by the user. No tool was executed."

    return {
        "approval_id": approval_id,
        "protocol_status": "processed",
        "execution_status": execution_status,
        "approval_status": approval_status,
        "replayed": approval_result.get("replayed") is True,
        "result": execution_result,
        "error": error,
    }


@app.post(
    "/v1/approvals/"
    "{approval_id}/approve",
    response_model=ApprovalProtocolResponse,
    response_model_exclude_unset=True,
)
async def approve(
    approval_id: str,
    request: Request,
) -> dict:
    from api.extensions import require_internal
    require_internal(request)
    runtime = require_ready_runtime(request)
    approval_before = runtime.approvals.store.get(approval_id)

    # A destructive approval carries the target name its owner typed. The
    # approval authority compares it with the frozen name; a missing or
    # different value never claims or executes the action.
    confirm_name = None
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type == "application/json":
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            body = None
        if isinstance(body, dict) and "confirm_name" in body:
            value = body["confirm_name"]
            if not isinstance(value, str):
                raise HTTPException(status_code=422, detail="confirm_name must be a string")
            confirm_name = value

    owner = approval_before.owner if approval_before is not None else None
    with run_graph.approval_trace(run_graph_store(runtime), owner, approval_id):
        return await _approve_and_continue(runtime, approval_before, approval_id, confirm_name)


async def _approve_and_continue(runtime, approval_before, approval_id: str, confirm_name: str | None) -> dict:
    """Run the approved change, record its evidence and continue the workflow it belongs to."""
    approval_result = (
        await runtime.approvals.approve_approval(
            approval_id,
            confirm_name=confirm_name,
        )
    )

    confirmation_error = approval_result.get("error_code")
    if confirmation_error in {"confirmation_required", "confirmation_mismatch"}:
        raise HTTPException(
            status_code=409,
            detail={"code": confirmation_error, "message": approval_result.get("error")},
        )

    # Learning remains observational only.
    try:
        evidence_records = capture_approval_execution_evidence(
            hooks=runtime.learning_hooks,
            trajectory_path=runtime.trajectory_recorder.path,
            approval_id=approval_id,
            approval_result=approval_result,
        )
        if evidence_records:
            print(
                "[LEARNING] Captured approval execution "
                f"approval_id={approval_id} "
                f"context_records={len(evidence_records)}"
            )
    except Exception as exc:
        print(
            "[LEARNING] Approval execution evidence capture failed "
            f"approval_id={approval_id} error={exc!r}"
        )

    # Known durable execution outcomes are protocol success (HTTP 2xx).
    # Malformed/non-authoritative state remains a protocol failure (409).
    try:
        protocol_payload = build_approval_protocol_payload(
            approval_id,
            approval_result,
        )
        from api.workflows import continue_after_approval
        continued = await continue_after_approval(runtime, approval_id, protocol_payload)
        run_graph.record("answer", status=protocol_payload["execution_status"])
        await record_queue_approval(runtime, approval_before, continued)
        if approval_before is not None:
            release_submission_credential(runtime, approval_before.owner, approval_before.submission_id)
        return continued
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc


@app.post(
    "/v1/approvals/{approval_id}/reject",
    response_model=ApprovalProtocolResponse,
    response_model_exclude_unset=True,
)
async def reject(approval_id: str, request: Request) -> dict:
    from api.extensions import require_internal
    require_internal(request)
    runtime = require_ready_runtime(request)
    approval_before = runtime.approvals.store.get(approval_id)
    owner = approval_before.owner if approval_before is not None else None
    with run_graph.approval_trace(run_graph_store(runtime), owner, approval_id):
        approval_result = await runtime.approvals.reject_approval(approval_id)
        run_graph.record("answer", status="rejected")
    try:
        response = build_approval_protocol_payload(approval_id, approval_result)
        await record_queue_approval(runtime, approval_before, response)
        if approval_before is not None:
            release_submission_credential(runtime, approval_before.owner, approval_before.submission_id)
        return response
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get(
    "/v1/approvals/{approval_id}",
    response_model=ApprovalProtocolResponse,
    response_model_exclude_unset=True,
)
async def approval_outcome(approval_id: str, request: Request) -> dict:
    """The durable outcome of an approval already decided, read only (1 Dec 2026).

    Phoenix gives an approval call 300 s; a long approved change (an image download) can outlast that, so
    Phoenix records ``outcome_unknown`` while the AI finishes and stores the real outcome. This read lets
    Phoenix reconcile from the AI's durable record. It never decides, claims or executes: a pending approval
    has no outcome and is refused (409); an unknown one is 404.
    """
    from agent.approvals import _durable_decision_result
    from api.extensions import require_internal
    require_internal(request)
    runtime = require_ready_runtime(request)
    approval = runtime.approvals.store.get(approval_id)
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval not found.")
    approval_result = _durable_decision_result(approval)
    if approval_result is None:
        raise HTTPException(status_code=409, detail="The approval has not been decided yet.")
    try:
        return build_approval_protocol_payload(approval_id, approval_result)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/v1/integrations")
async def integration_status(request: Request):
    # Setup readiness from configuration (FR-081); never a provider check.
    from api.extensions import require_internal

    require_internal(request)
    runtime = require_ready_runtime(request)
    openwrt = openwrt_integration_status(runtime.settings)
    rows = []
    for row in integration_readiness(runtime.settings):
        if row["id"] == "openwrt":
            row = {**row, "host": openwrt["host"], "verify_tls": openwrt["verify_tls"]}
        rows.append(row)
    return {"integrations": rows}


from api.extensions import router as extension_router
app.include_router(extension_router)
from api.proxmox_actions import router as proxmox_router
app.include_router(proxmox_router)
from api.tailnet_overview import router as tailnet_router
app.include_router(tailnet_router)
from api.work_overview import router as work_overview_router  # noqa: E402
app.include_router(work_overview_router)
from api.ticket_queue import router as ticket_queue_router  # noqa: E402
app.include_router(ticket_queue_router)
from api.learning import router as learning_router
app.include_router(learning_router)
from api.engineering import router as engineering_router
app.include_router(engineering_router)
from api.automation import router as automation_router  # noqa: E402
app.include_router(automation_router)
from api.workflow_check import router as workflow_check_router  # noqa: E402
app.include_router(workflow_check_router)
from api.run_graph import router as run_graph_router  # noqa: E402
app.include_router(run_graph_router)
