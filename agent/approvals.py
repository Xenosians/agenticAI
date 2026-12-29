import asyncio
import uuid

from typing import (
    Callable,
)

from agent.approval_store import (
    ApprovalEntry,
    ApprovalStore,
)

from agent.mcp_client import (
    MCPRuntime,
)

from services import run_graph
from services.extensions.diagnostics import IN_THE_LOG

from tools.registry import (
    get_tool,
)


def confirmation_text(
    tool_name: str,
    arguments: dict,
) -> str | None:
    """
    The exact text the owner must type to approve a destructive action.

    Trusted capability metadata names the execution argument that carries
    the target's own name (for example the guest name frozen before
    approval). It is checked here, by the authority that runs the action,
    never by the page alone. Tools without it need no typed confirmation.
    """

    tool = get_tool(tool_name)

    if not isinstance(tool, dict):
        return None

    argument = tool.get("confirmation_argument")

    if not isinstance(argument, str) or not argument:
        return None

    value = arguments.get(argument)

    if not isinstance(value, str) or not value.strip():
        # A destructive tool without its target name cannot be approved.
        return ""

    return value


def approval_to_dict(
    approval: ApprovalEntry,
) -> dict:
    """
    Preserve the approval dictionary contract used by
    ToolGateway, FastAPI, and integration tests.
    """

    result = {
        "id":
            approval.approval_id,

        "tool":
            approval.tool,

        "arguments":
            approval.arguments,

        "risk":
            approval.risk,

        "status":
            approval.status,

        "result":
            approval.result,

        "owner":
            approval.owner,
    }

    confirmation = confirmation_text(approval.tool, approval.arguments)

    if confirmation is not None:
        # Only destructive approvals carry this; the page shows what to type.
        result["confirmation_text"] = confirmation

    return result


def execution_unresolved_result(
    approval: ApprovalEntry,
) -> dict:
    """
    Fail closed for an approval whose side-effect outcome is
    ambiguous.

    An executing approval is never automatically retried.
    """

    return {
        "ok":
            False,

        "approval":
            approval_to_dict(
                approval
            ),

        "result":
            approval.result,

        "replayed":
            True,

        "error": (
            f"Approval '{approval.approval_id}' "
            "is already executing or was interrupted "
            "during execution. Its side-effect outcome "
            "must be reconciled before retrying."
        ),
    }


def _durable_decision_result(
    approval: ApprovalEntry,
    *,
    replayed: bool = True,
) -> dict | None:
    """Report persisted authority without deciding or executing again."""
    if approval.status == "executing":
        return execution_unresolved_result(approval)
    if approval.status not in {"approved", "failed", "rejected"}:
        return None

    result = {
        "ok": approval.status == "approved",
        "approval": approval_to_dict(approval),
        "result": approval.result,
        "replayed": replayed,
    }
    if approval.status == "rejected":
        result["error"] = "Action rejected by the user. No tool was executed."
    elif approval.status == "failed":
        result["error"] = f"Approval '{approval.approval_id}' previously failed."
    return result


def _in_the_log(approval_id: str, error: Exception) -> str:
    """Log why an approved change has no recorded outcome; the chat only reads where to look."""
    print(f"[APPROVAL] Outcome not recorded approval_id={approval_id} error={error!r}")
    return IN_THE_LOG


class ApprovalManager:
    """
    Explicit lifecycle owner for durable approval execution.

    One application runtime normally owns one ApprovalManager.

    The manager owns:
    - the durable ApprovalStore
    - per-approval concurrency locks
    - the MCP execution dependency

    It does not use module-global mutable state.
    """

    def __init__(
        self,
        *,
        store: ApprovalStore,
        mcp: MCPRuntime,
        tool_lookup: Callable = (
            get_tool
        ),
        change_guard: Callable | None = None,
    ) -> None:
        self.store = (
            store
        )

        self.mcp = (
            mcp
        )

        self.tool_lookup = (
            tool_lookup
        )

        # The Lua change guard (services/change_admission.admit_change), judged again right before an
        # approved change runs. None only for scripts and tests that never run a live change.
        self.change_guard = (
            change_guard
        )

        self._locks: dict[
            str,
            asyncio.Lock,
        ] = {}

    def create_approval(
        self,
        tool_name: str,
        arguments: dict,
        risk: str | None = None,
    ) -> dict:
        """
        Create a durable approval proposal.

        The trusted tool registry remains the conservative
        policy fallback.
        """

        tool = (
            self.tool_lookup(
                tool_name
            )
        )

        if tool is None:
            raise ValueError(
                f"Unknown tool: {tool_name}"
            )

        if not tool[
            "requires_approval"
        ]:
            raise ValueError(
                f"Tool '{tool_name}' "
                "does not support approval."
            )

        effective_risk = (
            risk
            if risk is not None
            else tool[
                "risk"
            ]
        )

        if not isinstance(
            effective_risk,
            str,
        ):
            raise ValueError(
                "Approval risk must "
                "be a string."
            )

        approval_id = (
            uuid.uuid4()
            .hex[:8]
        )

        # The proposing account, set by the trusted host for its request; the
        # approved action later runs with that account's own connections.
        from services.extensions.context import current_owner, current_submission_id

        approval = (
            self.store.create(
                approval_id=(
                    approval_id
                ),
                tool=(
                    tool_name
                ),
                arguments=(
                    arguments
                ),
                risk=(
                    effective_risk
                ),
                owner=current_owner(),
                submission_id=current_submission_id(),
            )
        )

        return approval_to_dict(
            approval
        )

    def get_approval(
        self,
        approval_id: str,
    ) -> dict | None:
        approval = (
            self.store.get(
                approval_id
            )
        )

        if approval is None:
            return None

        return approval_to_dict(
            approval
        )

    def list_pending_approvals(
        self,
    ) -> list[dict]:
        return [
            approval_to_dict(
                approval
            )

            for approval
            in self.store.list_pending()
        ]

    async def approve_approval(
        self,
        approval_id: str,
        *,
        confirm_name: str | None = None,
    ) -> dict:
        approval = (
            self.store.get(
                approval_id
            )
        )

        if approval is None:
            return {
                "ok":
                    False,

                "error": (
                    f"Approval '{approval_id}' "
                    "not found."
                ),
            }

        # A destructive action needs the exact target name typed by the
        # owner. This check runs before the execution claim, so a missing or
        # wrong name leaves the approval pending and nothing is sent. A
        # durable decision already made is reported as it is (replay), never
        # asked again.
        required = confirmation_text(approval.tool, approval.arguments)
        if approval.status == "pending" and required is not None:
            if not isinstance(confirm_name, str) or not confirm_name:
                return {
                    "ok": False,
                    "approval": approval_to_dict(approval),
                    "error": (
                        "This action destroys or replaces a guest. Type the "
                        "guest's exact name to confirm it."
                    ),
                    "error_code": "confirmation_required",
                }
            if confirm_name != required or not required:
                return {
                    "ok": False,
                    "approval": approval_to_dict(approval),
                    "error": (
                        "The typed name does not match the approved target. "
                        "Nothing was changed; the approval is still pending."
                    ),
                    "error_code": "confirmation_mismatch",
                }

        lock = (
            self._locks.setdefault(
                approval_id,
                asyncio.Lock(),
            )
        )

        async with lock:
            return (
                await
                self._approve_locked(
                    approval_id
                )
            )

    async def reject_approval(self, approval_id: str) -> dict:
        # The store CAS, rather than this process's lock, arbitrates against
        # execution in another manager/process. A late rejection observes the
        # actual durable execution state and never claims it stopped a tool.
        rejected = self.store.reject_pending(approval_id)
        approval = self.store.get(approval_id)
        if approval is None:
            return {"ok": False, "error": f"Approval '{approval_id}' not found."}
        if rejected:
            run_graph.record("approval", tool=approval.tool, status="rejected")
        result = _durable_decision_result(approval, replayed=not rejected)
        if result is not None:
            return result
        return {
            "ok": False,
            "approval": approval_to_dict(approval),
            "error": f"Approval '{approval_id}' could not be rejected.",
        }

    async def _approve_locked(
        self,
        approval_id: str,
    ) -> dict:
        approval = (
            self.store.get(
                approval_id
            )
        )

        if approval is None:
            return {
                "ok":
                    False,

                "error": (
                    f"Approval '{approval_id}' "
                    "not found."
                ),
            }

        # ========================================================
        # DURABLE IDEMPOTENT REPLAY
        # ========================================================

        existing_result = _durable_decision_result(approval)
        if existing_result is not None:
            return existing_result

        if (
            approval.status
            != "pending"
        ):
            return {
                "ok":
                    False,

                "approval":
                    approval_to_dict(
                        approval
                    ),

                "error": (
                    f"Approval '{approval_id}' "
                    "has invalid status "
                    f"'{approval.status}'."
                ),
            }

        # ========================================================
        # DURABLE EXECUTION CLAIM
        #
        # pending -> executing happens before MCP touches the host.
        # ========================================================

        claimed = (
            self.store
            .claim_for_execution(
                approval_id
            )
        )

        if not claimed:
            return (
                self._claim_failure_result(
                    approval_id
                )
            )

        approval = (
            self.store.get(
                approval_id
            )
        )

        if approval is None:
            return {
                "ok":
                    False,

                "error": (
                    f"Approval '{approval_id}' "
                    "disappeared after "
                    "execution claim."
                ),
            }

        print(
            "\n[MCP Mutation] "
            f"{approval.tool} "
            f"{approval.arguments}"
        )

        # ========================================================
        # CHANGE GUARD, AGAIN RIGHT BEFORE THE CHANGE RUNS
        #
        # Zero trust: the target may have moved since the proposal
        # (a tag removed, the account's hourly limit reached). The
        # claim is already held, so a refusal is recorded once as a
        # failed approval and nothing is ever sent.
        # ========================================================

        refusal = await self._change_guard_refusal(approval)
        if refusal is None:
            refusal = self._machine_profile_refusal(approval)
        run_graph.record("approval", tool=approval.tool, status="approved" if refusal is None else "refused",
                         reason=None if refusal is None else refusal.get("error_code"))
        if refusal is not None:
            approval = self.store.mark_failed(approval_id, refusal)
            return {
                "ok": False,
                "approval": approval_to_dict(approval),
                "result": refusal,
                "replayed": False,
                "error": refusal["error"],
            }

        # ========================================================
        # EXECUTE EXACT PERSISTED ACTION
        # ========================================================

        try:
            # Run for the account that proposed it, never the deciding request's.
            owner_argument = {"owner": approval.owner} if approval.owner else {}
            if approval.submission_id:
                owner_argument["submission_id"] = approval.submission_id
            result = (
                await
                self.mcp.call_tool(
                    approval.tool,
                    approval.arguments,
                    **owner_argument,
                )
            )

        except Exception as exc:
            current = (
                self.store.get(
                    approval_id
                )
            )

            return {
                "ok":
                    False,

                "approval": (
                    approval_to_dict(
                        current
                    )
                    if current
                    is not None
                    else None
                ),

                "replayed":
                    False,

                "error": (
                    "Approval execution outcome "
                    "could not be confirmed. "
                    "The approval remains in "
                    "executing state and requires "
                    "reconciliation. "
                    + _in_the_log(approval_id, exc)
                ),
            }

        if not isinstance(
            result,
            dict,
        ):
            current = (
                self.store.get(
                    approval_id
                )
            )

            return {
                "ok":
                    False,

                "approval": (
                    approval_to_dict(
                        current
                    )
                    if current
                    is not None
                    else None
                ),

                "replayed":
                    False,

                "error": (
                    "Approval execution returned "
                    "an invalid result. "
                    "The approval remains in "
                    "executing state because the "
                    "side-effect outcome is unknown."
                ),
            }

        successful_statuses = {"executed", "success"}
        failed_statuses = {
            "denied", "error", "conflict", "incomplete", "rate_limited",
            "not_found", "unsupported", "failed",
        }
        ambiguous_statuses = {"outcome_unknown", "unknown"}
        status = result.get("status")
        verification = result.get("verification_ok")
        receipt_valid = (
            type(result.get("ok")) is bool
            and isinstance(status, str)
            and (
                (
                    result["ok"] is True
                    and status in successful_statuses
                    and (verification is None or verification is True)
                )
                or (result["ok"] is False and status in failed_statuses | ambiguous_statuses)
            )
        )
        if not receipt_valid:
            # A structured MCP value is not necessarily a domain receipt. The
            # SDK can wrap a primitive as {"result": ...} after a tool acted.
            # Preserve that evidence without declaring a known failure or
            # discarding the durable claim that prevents duplicate execution.
            result = {
                "ok": False,
                "status": "outcome_unknown",
                "error_code": "tool_receipt_invalid",
                "error": "The tool did not confirm a valid operation outcome.",
                "provider_receipt": result,
            }

        # ========================================================
        # AMBIGUOUS REMOTE MUTATION OUTCOME
        #
        # A provider may have received/applied the side effect even
        # though trusted code cannot determine the final state.
        #
        # DO NOT:
        #     mark failed
        #     return to pending
        #     automatically retry
        #
        # Keep the durable approval in executing state and persist
        # the provider evidence for later reconciliation.
        # ========================================================

        if (
            result.get(
                "status"
            )
            in ambiguous_statuses
        ):

            try:
                approval = (
                    self.store
                    .record_execution_result(
                        approval_id,
                        result,
                    )
                )

            except Exception as exc:
                current = (
                    self.store.get(
                        approval_id
                    )
                )

                return {
                    "ok":
                        False,

                    "approval": (
                        approval_to_dict(
                            current
                        )
                        if current
                        is not None
                        else None
                    ),

                    "result":
                        result,

                    "replayed":
                        False,

                    "error": (
                        "Approval execution reached an "
                        "ambiguous remote outcome. "
                        "Automatic retry is disabled. "
                        "The approval remains unresolved, "
                        "but the provider result could not "
                        "be durably recorded. "
                        + _in_the_log(approval_id, exc)
                    ),
                }

            return {
                "ok":
                    False,

                "approval":
                    approval_to_dict(
                        approval
                    ),

                "result":
                    result,

                "replayed":
                    False,

                "error": (
                    "Approval execution outcome is unresolved. "
                    "The approval remains in executing state "
                    "and automatic retry is disabled pending "
                    "trusted reconciliation."
                ),
            }

        execution_succeeded = (
            result.get(
                "ok"
            )
            is True
            and result.get(
                "status"
            )
            in successful_statuses
        )

        # ========================================================
        # DURABLE TERMINAL RESULT
        # ========================================================

        try:
            if execution_succeeded:
                approval = (
                    self.store
                    .mark_approved(
                        approval_id,
                        result,
                    )
                )

            else:
                approval = (
                    self.store
                    .mark_failed(
                        approval_id,
                        result,
                    )
                )

        except Exception as exc:
            current = (
                self.store.get(
                    approval_id
                )
            )

            return {
                "ok":
                    False,

                "approval": (
                    approval_to_dict(
                        current
                    )
                    if current
                    is not None
                    else None
                ),

                "result":
                    result,

                "replayed":
                    False,

                "error": (
                    "Approval execution finished "
                    "but its terminal state could "
                    "not be persisted. "
                    "Automatic retry is disabled. "
                    + _in_the_log(approval_id, exc)
                ),
            }

        return {
            "ok":
                execution_succeeded,

            "approval":
                approval_to_dict(
                    approval
                ),

            "result":
                result,

            "replayed":
                False,
        }

    @staticmethod
    def _machine_profile_refusal(approval: ApprovalEntry) -> dict | None:
        """A machine-only provider never runs for an account that may not use this machine's setup (owner,
        15 Dec 2026); checked again right before the change, so an approval made before the rule is refused too."""
        from services.machine_profile import machine_profile_refusal

        owner = approval.owner
        if not owner:
            return None
        refusal = machine_profile_refusal(approval.tool, owner)
        if refusal is None:
            return None
        return {**refusal, "error": f"{refusal['error']} Nothing was sent."}

    async def _change_guard_refusal(self, approval: ApprovalEntry) -> dict | None:
        """The guard's refusal as a denied tool result, or None when the change may run."""
        if self.change_guard is None:
            return None
        try:
            changes = self.store.changes_since(owner=approval.owner, seconds=3600)
            # The claim just made counts this change itself; the limit is on the changes before it.
            verdict = await asyncio.to_thread(
                self.change_guard, approval.tool, dict(approval.arguments), owner=approval.owner,
                phase="execute", changes_last_hour=max(0, changes - 1))
        except Exception:  # noqa: BLE001 - a guard that cannot judge refuses
            verdict = {"allowed": False, "code": "guard_unavailable",
                       "message": "The change guard could not judge this change, so it is refused.",
                       "policy_sha256": None}
        if isinstance(verdict, dict) and verdict.get("allowed") is True:
            return None
        verdict = verdict if isinstance(verdict, dict) else {}
        code = str(verdict.get("code") or "guard_unavailable")
        message = str(verdict.get("message") or "The change guard refused this change.")
        return {
            "ok": False,
            "status": "denied",
            "error_code": f"change_guard_{code}",
            "error": f"{message} Nothing was sent.",
            "change_guard": {"code": code, "policy_sha256": verdict.get("policy_sha256")},
        }

    def _claim_failure_result(
        self,
        approval_id: str,
    ) -> dict:
        approval = (
            self.store.get(
                approval_id
            )
        )

        if approval is None:
            return {
                "ok":
                    False,

                "error": (
                    f"Approval '{approval_id}' "
                    "not found after claim."
                ),
            }

        existing_result = _durable_decision_result(approval)
        if existing_result is not None:
            return existing_result

        return {
            "ok":
                False,

            "approval":
                approval_to_dict(
                    approval
                ),

            "error": (
                f"Approval '{approval_id}' "
                "could not be claimed."
            ),
        }
