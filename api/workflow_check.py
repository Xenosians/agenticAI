"""Whether a reviewed workflow can run, asked by Phoenix before it saves one (owner decision 8 Dec 2026: offer only
chains Janus can run; SRS 2.0 FR-084).

The answer comes from ``admit_requested_workflow``, the admission every run of the workflow passes, against the
specialists registered now, so a workflow Phoenix saves is one a run will admit. Refusals cross as a fixed code and a
fixed sentence the editor can show; the admission's own wording, capability metadata and owners stay here. Nothing is
executed, stored or generated.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from agent.requested_workflow import RequestedWorkflowContract, admit_requested_workflow
from api.extensions import require_internal

router = APIRouter()

# Each refusal the admission can raise, by the words it uses, mapped to a public code and sentence. The first match
# wins; an unknown refusal is "workflow_not_runnable", so a new admission rule is still refused, never let through.
REFUSALS = (
    ("not declared by the capability", "workflow_dependency_not_supported",
     "This step can't wait for that one: Janus runs it only after a step it is declared to follow."),
    ("durable continuation engine", "workflow_dependency_not_supported",
     "Only one step may wait for another, and only in a workflow of exactly those two steps."),
    ("registered specialist owner", "workflow_capability_unavailable",
     "A step uses a capability no specialist offers now."),
    ("multiple operations from one specialist", "workflow_steps_share_a_specialist",
     "Two steps would run on the same specialist; Janus runs one operation per specialist in a workflow."),
    ("trusted grounded argument fields", "workflow_argument_not_allowed",
     "A step names a target field it does not take. Fill in only the targets the step lists."),
)
NOT_RUNNABLE = ("workflow_not_runnable", "Janus can't run this workflow as it is. Check each step and its dependency.")
INVALID = ("workflow_invalid", "The workflow's steps or dependencies are not well formed.")


def require_ready_runtime(request: Request):
    from api.app import require_ready_runtime as ready

    return ready(request)


class CheckBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    definition: dict


def _refusal(code: str, message: str) -> HTTPException:
    return HTTPException(422, {"code": code, "message": message})


@router.post("/internal/v1/workflows/check")
def check_workflow(body: CheckBody, request: Request):
    require_internal(request)
    registry = require_ready_runtime(request).hub.runtime.agent_registry
    try:
        contract = RequestedWorkflowContract.model_validate(body.definition)
    except ValidationError:
        raise _refusal(*INVALID) from None
    try:
        admit_requested_workflow(contract, registry)
    except ValueError as error:
        reason = str(error)
        raise _refusal(*next(((code, message) for words, code, message in REFUSALS if words in reason),
                             NOT_RUNNABLE)) from None
    return {"runnable": True}
