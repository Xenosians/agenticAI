from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace

from typing import (
    Callable,
)

from config import (
    ModelProfileSettings,
    get_settings,
)

from learning.evidence.execution_provenance import (
    build_specialist_execution_provenance,
)

from learning.evidence.runtime_decisions import (
    capture_gateway_decision,
    capture_semantic_guard_decision,
)

from subagents.llm.runtime.stages import InferenceStage

from subagents.core.orchestration.conversation_context import (
    conversation_messages,
)

from subagents.core.tooling.capabilities import (
    build_agent_capability_catalog,
)

from subagents.core.definitions.registry import (
    AgentRegistry,
)

from subagents.core.orchestration.semantic_guard import (
    SemanticGuard,
)

from subagents.core.orchestration.semantic_binding import (
    bind_authoritative_grounded_arguments,
    determined_read_call,
)

from subagents.core.tooling.gateway import (
    ToolGateway,
    validate_quoted_arguments,
)

from subagents.core.tooling.argument_defaults import (
    apply_schema_defaults,
    fill_omitted_defaults,
)

from subagents.core.tooling.parser import (
    parse_tool_calls,
)

from subagents.core.definitions.types import (
    AgentResult,
    AgentTask,
)

from subagents.core.tooling.prompt import (
    build_worker_system_prompt,
)

from subagents.llm.runtime.inference import (
    InferenceEngine,
)

from subagents.llm.runtime.plan_constraint import (
    specialist_call,
)

from subagents.llm.runtime.scheduler import (
    InferencePriority,
)

from tools.capability_contract import (
    build_capability_contract,
)

from tools.registry import (
    format_approval_required,
    format_tool_result,
    get_tool,
)

from tools.presentation.registry import (
    build_tool_presentation,
)


ModelProfileResolver = Callable[
    [
        str,
    ],
    ModelProfileSettings,
]


REFUSAL_PREFIX = "I can't do that"
REFUSAL_MAX_CHARS = 400


def worker_refusal(
    response: str,
) -> str | None:
    """A worker's refusal in words (the worker prompt's REFUSALS rule): one
    line that starts with "I can't do that" and holds no call. Anything else
    that is not a call stays a parse error."""

    text = (
        response or ""
    ).strip()

    if (
        not text.startswith(REFUSAL_PREFIX)
        or "\n" in text
        or len(text) > REFUSAL_MAX_CHARS
        or "[" in text
        or "{" in text
    ):
        return None

    return text

# One hub-model try (FR-148) follows only a specialist failure that says the model wrote something unusable:
# output that is not exactly one tool call, or a call the checks refused for a value, target or capability the
# contract did not allow. Every code is one the canary already counts as the model's own failure
# (learning/continual/automation/canary.py MODEL_ATTRIBUTABLE_FAILURES); a refusal of the contract itself (a
# clarification, an effect) or anything after the gateway is never retried.
PROPOSAL_RETRY_CODES = frozenset({"tool_parse_error", "invalid_tool_call_count"})
CHECK_RETRY_CODES = frozenset({
    "grounding_failed",
    "semantic_argument_not_allowed",
    "semantic_argument_unbound",
    "semantic_grounded_argument_invalid",
    "semantic_tool_not_allowed",
    "semantic_tool_not_available",
})


class AgentRuntime:
    """
    Executes specialist tasks.

    The specialist receives:

        1. trusted capability-aware system prompt
        2. original user request
        3. optional Hub routing/task context
        4. optional exact semantic target bindings

    Hub instructions and semantic target bindings are descriptive
    task context only.

    SemanticIntent is never authorization.

    Exact semantic bindings are supplied to reduce model drift around
    user-grounded identifiers while SemanticGuard and ToolGateway
    independently remain authoritative.

    After the specialist proposes a tool call:

        specialist output
            ↓
        SemanticGuard
            ↓
        ToolGateway

    SemanticGuard verifies semantic consistency.

    ToolGateway remains authoritative for:
        authorization
        grounding
        policy
        approval
        execution

    Runtime provenance is captured before generation whenever a
    model-profile resolver is available.

    Exact SemanticGuard and ToolGateway decision metadata is
    captured as private learning evidence.

    Learning evidence:
        - does not authorize;
        - does not change policy;
        - does not change execution;
        - does not reach the model as authority.

    Provenance and learning capture remain deliberately non-fatal.
    """

    def __init__(
        self,
        agent_registry: AgentRegistry,
        inference: InferenceEngine,
        tool_gateway: ToolGateway,
        model_profile_resolver: (
            ModelProfileResolver
            | None
        ) = None,
        semantic_guard: (
            SemanticGuard
            | None
        ) = None,

        max_new_tokens: (
            int | None
        ) = None,
        determined_reads: bool = False,
        fallback_model_key: str | None = None,
        specialist_constraint: bool = False,
    ) -> None:

        # One second try on this model when a specialist's answer is unusable (live: a small model looped on a
        # quoted value until its budget ran out, or invented a value the user never gave). None in evaluation,
        # which measures the specialist alone. The codes that qualify: PROPOSAL_RETRY_CODES, CHECK_RETRY_CODES.
        self.fallback_model_key = fallback_model_key
        # On: a specialist generation is constrained to one canonical disclosed call or a refusal (17 Dec 2026).
        # Off by default until it wins the fixed test set (settings.hub_specialist_constraint).
        self.specialist_constraint = specialist_constraint

        self.agent_registry = (
            agent_registry
        )

        self.inference = (
            inference
        )

        self.tool_gateway = (
            tool_gateway
        )

        self.model_profile_resolver = (
            model_profile_resolver
        )

        self.semantic_guard = (
            semantic_guard
            if semantic_guard is not None
            else SemanticGuard()
        )
        # The production hub turns this on; evaluation and tests that measure
        # a model's proposal keep the specialist model step for every read.
        self.determined_reads = determined_reads

        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens
            is not None
            else (
                get_settings()
                .specialist_max_new_tokens
            )
        )

        if (
            not isinstance(
                self.max_new_tokens,
                int,
            )
            or self.max_new_tokens
            < 1
        ):

            raise ValueError(
                "Specialist max_new_tokens must "
                "be a positive integer."
            )

    async def run(
        self,
        task: AgentTask,
    ) -> AgentResult:
        from services.extensions.context import specialist_role

        # Inference for this task resolves the connection assigned to its
        # specialist role (if any) instead of the main selection.
        with specialist_role(task.agent_name):
            result = await self._run_task(task)

        # The hub wrote this step's call after the specialist's output could not be parsed: every outcome from
        # here on (success, a guard refusal, an approval) keeps the specialist's own failure for its canary.
        specialist_failure = (
            task.context.pop("_specialist_fallback", None)
            if isinstance(task.context, dict)
            else None
        )
        if isinstance(specialist_failure, dict):
            result = replace(result, specialist_fallback=specialist_failure)
        return result

    async def _propose(
        self,
        *,
        task: AgentTask,
        agent,
        messages: list[dict],
        inference_stage,
        selected_connection,
        capability_catalog=None,
    ) -> list[dict] | AgentResult:
        """The specialist model's proposal: exactly one parsed tool call, or the failure result."""

        # ========================================================
        # MODEL GENERATION
        # ========================================================

        if selected_connection is not None:
            task.execution_provenance = None

        try:
            scope = specialist_call(capability_catalog) if self.specialist_constraint else nullcontext()
            with scope:
                response = (
                    await
                    self.inference
                    .generate(
                        stage=inference_stage,
                        model_key=(
                            agent.model
                        ),

                        messages=(
                            messages
                        ),

                        max_new_tokens=(
                            self.max_new_tokens
                        ),

                        priority=(
                            InferencePriority
                            .SPECIALIST
                        ),
                    )
                )

        except Exception as exc:

            print(
                "[WORKER] Model generation failed "
                f"agent='{agent.name}' "
                f"error={exc!r}"
            )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status="error",

                    outcome_code=(
                        "model_generation_error"
                    ),

                    error=(
                        "Worker model failed: "
                        f"{exc}"
                    ),
                )
            )

        print(
            "\n===== SPECIALIST WORKER ====="
            f"\nAGENT: {agent.name}"
            f"\nUSER: {task.user_request}"
            f"\nROUTER_METADATA_AUDIT_ONLY: {task.instructions}"
            f"\nRAW: {response}"
            "\n============================="
        )

        # ========================================================
        # TOOL-CALL PARSING
        # ========================================================

        try:

            tool_calls = (
                parse_tool_calls(
                    response
                )
            )

        except ValueError as exc:

            refusal = worker_refusal(
                response
            )

            if refusal is not None:

                # The worker prompt's REFUSALS rule: one sentence, no call.
                # Nothing runs; the specialist's own reason is the answer.
                print(
                    "[WORKER] Specialist refused "
                    f"agent='{agent.name}'"
                )

                return (
                    AgentResult(
                        task_id=(
                            task.task_id
                        ),

                        agent_name=(
                            task.agent_name
                        ),

                        status="denied",

                        answer=(
                            refusal
                        ),

                        raw_model_output=(
                            response
                        ),

                        outcome_code=(
                            "worker_refused"
                        ),
                    )
                )

            print(
                "[WORKER] Tool-call parse failed "
                f"agent='{agent.name}' "
                f"error={exc}"
            )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status="error",

                    raw_model_output=(
                        response
                    ),

                    outcome_code=(
                        "tool_parse_error"
                    ),

                    error=(
                        str(
                            exc
                        )
                    ),
                )
            )

        # ========================================================
        # CURRENT RUNTIME CONTRACT
        # ========================================================

        if (
            len(
                tool_calls
            )
            != 1
        ):

            print(
                "[WORKER] Invalid tool-call count "
                f"agent='{agent.name}' "
                f"count={len(tool_calls)}"
            )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status="error",

                    raw_model_output=(
                        response
                    ),

                    proposed_tool_calls=(
                        tool_calls
                    ),

                    outcome_code=(
                        "invalid_tool_call_count"
                    ),

                    error=(
                        "Worker must return exactly "
                        "one tool call for this "
                        "runtime version."
                    ),
                )
            )

        return tool_calls

    def _hub_try_allowed(self, agent, selected_connection) -> bool:
        """One hub try exists only for a local specialist model other than the hub (never a remote connection)."""
        return bool(self.fallback_model_key) and self.fallback_model_key != agent.model and selected_connection is None

    def _mark_hub_call(self, task: AgentTask, agent, outcome_code: str) -> None:
        """The hub wrote this step's call: the provenance no longer describes the watched model, and the
        specialist's own failure is kept for its canary (``run`` puts it on the result)."""
        task.execution_provenance = None
        if isinstance(task.context, dict):
            task.context["_specialist_fallback"] = {"model_key": agent.model, "outcome_code": outcome_code}

    def _checked_call(
        self,
        *,
        task: AgentTask,
        agent,
        tool_calls: list[dict],
    ) -> tuple[str, dict] | AgentResult:
        """Binding, empty-value defaults and SemanticGuard for one proposed call: the checked call or its refusal.

        Trusted code only (no model, no I/O), so a second proposal for the same step (the hub's one try) is
        checked by exactly the rules that checked the first.
        """

        tool_call = (
            tool_calls[
                0
            ]
        )

        tool_name = (
            tool_call[
                "name"
            ]
        )

        arguments = (
            tool_call[
                "arguments"
            ]
        )

        print(
            "[WORKER] Proposed tool "
            f"agent='{agent.name}' "
            f"tool='{tool_name}' "
            f"arguments={arguments}"
        )
        from services import run_graph
        run_graph.record("specialist", agent=agent.name, tool=tool_name)

        # ========================================================
        # AUTHORITATIVE GROUNDED ARGUMENT BINDING
        #
        # Model output is a proposal, never authorization.
        #
        # The validated semantic contract owns single-valued grounded
        # targets. The worker may propose or accidentally drift, but it
        # cannot rewrite those authority-bearing values.
        #
        # This layer is capability-metadata-driven and contains no
        # Jira/Git/Shell/account/ticket special cases.
        # ========================================================

        if (
            task.semantic_intent
            is not None
        ):

            try:

                semantic_binding = (
                    bind_authoritative_grounded_arguments(
                        intent=(
                            task.semantic_intent
                        ),

                        tool_name=(
                            tool_name
                        ),

                        arguments=(
                            arguments
                        ),

                        # The step's own grounding: an optional read filter
                        # whose value the user never wrote may be dropped.
                        request_text=(
                            task.user_request
                        ),
                    )
                )

            except ValueError as exc:

                print(
                    "[SEMANTIC_BINDING] Failed closed "
                    f"agent='{agent.name}' "
                    f"tool='{tool_name}' "
                    f"error={exc}"
                )

                return (
                    AgentResult(
                        task_id=(
                            task.task_id
                        ),

                        agent_name=(
                            task.agent_name
                        ),

                        status="error",

                        proposed_tool=(
                            tool_name
                        ),

                        proposed_arguments=(
                            arguments
                        ),

                        outcome_code=(
                            "semantic_binding_error"
                        ),

                        error=(
                            "Semantic target binding failed closed."
                        ),
                    )
                )

            arguments = (
                semantic_binding
                .arguments
            )

            for event in (
                semantic_binding
                .events
            ):

                print(
                    "[SEMANTIC_BINDING] "
                    f"agent='{agent.name}' "
                    f"tool='{tool_name}' "
                    f"argument='{event.argument_name}' "
                    f"action='{event.action}' "
                    f"worker_value={event.worker_value!r} "
                    f"bound_value={event.bound_value!r} "
                    f"source='{event.source}'"
                )

        # ========================================================
        # EMPTY VALUES (owner decision, 4 Dec 2026)
        #
        # An optional value the worker wrote as null, "", [] or {}
        # takes the schema's declared default or is left out; a
        # declared default the worker left out is written out, so the
        # approved action and the executed call are identical. A
        # required value and a target (grounded) value are never
        # filled here: a missing one still becomes a clarification.
        # ========================================================

        defaults_tool = get_tool(tool_name)
        if defaults_tool is not None and isinstance(arguments, dict):
            try:
                contract = build_capability_contract(tool_name, defaults_tool)
                required_names = set(contract.required_arguments)
                grounded_names = set(contract.grounded_arguments)
            except ValueError:
                # Invalid metadata: change nothing here; SemanticGuard refuses the call below.
                required_names = set(defaults_tool.get("parameters") or {})
                grounded_names = set(defaults_tool.get("parameters") or {})
            arguments, emptied = apply_schema_defaults(
                defaults_tool, arguments, required=required_names, grounded=grounded_names)
            arguments, written = fill_omitted_defaults(defaults_tool, arguments, grounded=grounded_names)
            for event in emptied + written:
                print(
                    "[ARGUMENT_DEFAULTS] "
                    f"agent='{agent.name}' tool='{tool_name}' "
                    f"argument='{event['argument']}' action='{event['action']}'"
                    + (f" value={event['value']!r}" if "value" in event else "")
                )

        # ========================================================
        # SEMANTIC GUARD
        # ========================================================

        if (
            task.semantic_intent
            is not None
        ):

            try:

                semantic_decision = (
                    self.semantic_guard.evaluate(
                        agent=(
                            agent
                        ),

                        intent=(
                            task.semantic_intent
                        ),

                        tool_name=(
                            tool_name
                        ),

                        arguments=(
                            arguments
                        ),
                    )
                )

            except Exception as exc:

                print(
                    "[SEMANTIC_GUARD] Internal failure "
                    f"agent='{agent.name}' "
                    f"tool='{tool_name}' "
                    f"error={exc!r}"
                )

                return (
                    AgentResult(
                        task_id=(
                            task.task_id
                        ),

                        agent_name=(
                            task.agent_name
                        ),

                        status="error",

                        proposed_tool=(
                            tool_name
                        ),

                        proposed_arguments=(
                            arguments
                        ),

                        outcome_code=(
                            "semantic_guard_exception"
                        ),

                        error=(
                            "Semantic validation failed closed."
                        ),
                    )
                )

            # ----------------------------------------------------
            # LEARNING EVIDENCE
            #
            # Exact returned decision only.
            #
            # Capture failure does not affect execution.
            # ----------------------------------------------------

            capture_semantic_guard_decision(
                task,
                semantic_decision,
            )

            print(
                "[SEMANTIC_GUARD] "
                f"agent='{agent.name}' "
                f"tool='{tool_name}' "
                f"decision="
                f"{semantic_decision.decision_code} "
                f"allowed={semantic_decision.allowed}"
            )
            run_graph.record("semantic_guard", agent=agent.name, tool=tool_name,
                             decision=semantic_decision.decision_code,
                             status="allowed" if semantic_decision.allowed else "denied")

            if not (
                semantic_decision.allowed
            ):

                return (
                    AgentResult(
                        task_id=(
                            task.task_id
                        ),

                        agent_name=(
                            task.agent_name
                        ),

                        status="error",

                        proposed_tool=(
                            tool_name
                        ),

                        proposed_arguments=(
                            arguments
                        ),

                        outcome_code=(
                            semantic_decision
                            .decision_code
                        ),

                        error=(
                            semantic_decision.error
                            or (
                                "The proposed capability "
                                "failed semantic validation."
                            )
                        ),
                    )
                )

        # ========================================================
        # THE USER'S OWN WORDS (quoted free text)
        #
        # A quoted argument (a new ticket's description, search words) is
        # free text the model copies from the request. The gateway refuses
        # changed or invented words before any approval; the same check here
        # lets the step's one hub try correct it, as for an invented target
        # (22 Dec 2026: the description moved from grounded to quoted, and
        # the 16 Dec invention must still get that try).
        # ========================================================

        quoted_tool = get_tool(tool_name)
        quoted_names = quoted_tool.get("quoted_arguments", []) if isinstance(quoted_tool, dict) else []
        if (isinstance(quoted_names, list) and quoted_names and isinstance(arguments, dict)
                and isinstance(task.user_request, str)):
            quoted_ok, quoted_error = validate_quoted_arguments(
                user_input=task.user_request, arguments=arguments, quoted_arguments=quoted_names)
            if not quoted_ok:
                print(f"[WORKER] Quoted words not in the request agent='{agent.name}' tool='{tool_name}'")
                return AgentResult(
                    task_id=task.task_id, agent_name=task.agent_name, status="error",
                    proposed_tool=tool_name, proposed_arguments=arguments,
                    outcome_code="grounding_failed",
                    error=quoted_error or "Quoted words do not appear in the original request.",
                )

        return tool_name, arguments

    async def _run_task(
        self,
        task: AgentTask,
    ) -> AgentResult:

        # A task object should never accidentally carry provenance
        # from a previous execution attempt.
        task.execution_provenance = (
            None
        )

        # Private per-execution context must also begin clean.
        if isinstance(
            task.context,
            dict,
        ):

            task.context.pop(
                "_learning_runtime_decisions",
                None,
            )
            task.context.pop("_specialist_fallback", None)

        # ========================================================
        # AGENT RESOLUTION
        # ========================================================

        try:

            agent = (
                self.agent_registry
                .get(
                    task.agent_name
                )
            )

        except KeyError as exc:

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status="error",

                    outcome_code=(
                        "agent_definition_error"
                    ),

                    error=(
                        str(
                            exc
                        )
                    ),
                )
            )

        from services.extensions.context import selected_profile, specialist_inference_stage
        inference_stage = specialist_inference_stage(agent.name)
        selected_connection = selected_profile(stage=inference_stage)

        # ========================================================
        # CAPABILITY CATALOG
        # ========================================================

        current_turn_allowed_tools = (
            task
            .semantic_intent
            .allowed_tools

            if (
                task.semantic_intent
                is not None
            )

            else None
        )

        capability_catalog = (
            build_agent_capability_catalog(
                agent,

                include_arguments=True,

                allowed_tools=(
                    current_turn_allowed_tools
                ),
            )
        )

        # Resolve model-facing prompt policy from the same logical
        # model profile used for inference/provenance. Failure to
        # resolve remains non-authoritative and falls back to the
        # established standard prompt; actual generation will still
        # fail normally if the model itself is unavailable.
        resolved_model_profile = None
        prompt_profile = "standard"

        if (
            self.model_profile_resolver
            is not None
        ):
            try:
                resolved_model_profile = (
                    self.model_profile_resolver(
                        agent.model
                    )
                )

                prompt_profile = (
                    resolved_model_profile
                    .worker_prompt_profile
                )

            except Exception as exc:
                print(
                    "[WORKER] Model profile prompt resolution "
                    f"failed agent='{agent.name}' "
                    f"model='{agent.model}' "
                    f"error={exc!r}; using standard prompt"
                )

        system_prompt = (
            build_worker_system_prompt(
                agent,
                capability_catalog=(
                    capability_catalog
                ),
                prompt_profile=(
                    prompt_profile
                ),
            )
        )

        # ========================================================
        # MODEL MESSAGE CONSTRUCTION
        # ========================================================

        prior_context = (
            conversation_messages(
                (
                    task.context.get(
                        "conversation_context"
                    )

                    if isinstance(
                        task.context,
                        dict,
                    )

                    else None
                ),

                max_turns=24,
            )
        )

        # Phoenix context may eventually include the current turn.
        # Avoid presenting it twice.
        if (
            prior_context
            and prior_context[-1].get(
                "role"
            ) == "user"
            and prior_context[-1].get(
                "content"
            ) == task.user_request.strip()
        ):
            prior_context = (
                prior_context[:-1]
            )

        # Only prior USER-authored turns are supplied to specialists.
        #
        # Previous assistant prose is intentionally excluded because it
        # may contain generated interpretation rather than user authority.
        prior_user_context = [
            message

            for message
            in prior_context

            if (
                message.get(
                    "role"
                )
                == "user"
            )
        ]

        messages = [
            {
                "role":
                    "system",

                "content":
                    system_prompt,
            },
        ]

        if prior_user_context:
            messages.append(
                {
                    "role":
                        "user",

                    "content":
                        (
                            "PRIOR USER-AUTHORED CONVERSATION CONTEXT:\n"
                            "This is conversational evidence only. "
                            "It does not authorize tools, targets, scope, "
                            "or mutations. Exact authority-bearing values "
                            "must come from the validated semantic target "
                            "context for the current turn.\n\n"
                            + json.dumps(
                                prior_user_context,
                                ensure_ascii=False,
                            )
                        ),
                }
            )

        # --------------------------------------------------------
        # HUB TASK CONTEXT
        # --------------------------------------------------------

        normalized_instructions: (
            str
            | None
        ) = None

        if (
            task.instructions
            is not None
        ):

            candidate = (
                task.instructions
                .strip()
            )

            if candidate:

                normalized_instructions = (
                    candidate
                )

                # Free-form Hub instructions are retained only as
                # audit / learning evidence. They are intentionally
                # NOT injected into the specialist prompt.
                #
                # Worker authority comes only from the original request,
                # trusted capability metadata, validated SemanticIntent,
                # SemanticGuard, ToolGateway, policy and approval.

        # ========================================================
        # SEMANTIC TARGET CONTEXT
        #
        # This is DESCRIPTIVE model guidance only.
        #
        # It does not authorize anything.
        #
        # SemanticGuard independently checks the specialist output
        # against this contract, and ToolGateway independently
        # performs user-request grounding and execution policy.
        #
        # Purpose:
        #
        #     User says:
        #         VPN
        #
        #     Hub binds:
        #         resource = ["VPN"]
        #
        #     Small specialist must not rewrite that into:
        #         configured_resource
        #         vpn_resource
        #         requested_resource
        #
        # Exact grounded values remain exact.
        # ========================================================

        if (
            task.semantic_intent
            is not None
        ):

            semantic_context = {
                "allowed_tools": (
                    task
                    .semantic_intent
                    .allowed_tools
                ),

                "allowed_arguments": (
                    task
                    .semantic_intent
                    .allowed_arguments
                ),

                "forbidden_tools": (
                    task
                    .semantic_intent
                    .forbidden_tools
                ),

                "forbidden_arguments": (
                    task
                    .semantic_intent
                    .forbidden_arguments
                ),
            }

            messages.append(
                {
                    "role":
                        "system" if selected_connection is not None else "user",

                    "content":
                        (
                            "Exact semantic target context from "
                            "the validated routing stage.\n"
                            "This is descriptive context only and "
                            "does NOT grant authorization.\n"
                            "For grounded arguments, preserve the "
                            "listed values EXACTLY. Do not replace "
                            "them with placeholders, aliases, "
                            "configuration names, inferred names, "
                            "or rewritten values.\n"
                            "\n"
                            + json.dumps(
                                semantic_context,
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        ),
                }
            )

        # A persisted workflow contains several user-requested operations, but
        # this specialist is responsible for exactly one reviewed step. Only
        # the typed step built by Orchestrator from the validated contract is
        # accepted here; free-form router instructions and caller dictionaries
        # cannot supply this scope.
        from agent.requested_workflow import RequestedWorkflowStep
        reviewed_step = task.context.get("requested_workflow_step") if isinstance(task.context, dict) else None
        if isinstance(reviewed_step, RequestedWorkflowStep):
            step_context = {
                "step_id": reviewed_step.id,
                "capability": reviewed_step.capability,
                "grounded_arguments": reviewed_step.grounded_arguments,
            }
            messages.append({
                "role": "system" if selected_connection is not None else "user",
                "content": (
                    "EXACT USER-REVIEWED WORKFLOW STEP FOR THIS SPECIALIST:\n"
                    "The original user request may describe multiple workflow steps. Handle only the one step "
                    "below and return one call for its capability. These values define requested scope only; "
                    "SemanticGuard, ToolGateway policy, grounding and approval remain required.\n"
                    + json.dumps(step_context, ensure_ascii=False, sort_keys=True)
                ),
            })

        from agent.onboarding import VerifiedAccountEvidence, ticket_continuation_message
        evidence = task.context.get("verified_account") if isinstance(task.context, dict) else None
        intent = task.semantic_intent
        if (isinstance(evidence, VerifiedAccountEvidence)
                and intent is not None and intent.allowed_tools == ["ticket_create"]
                and intent.effect == "mutation" and not intent.clarification_required
                and intent.max_tool_calls == 1):
            # Only the typed, provider-verified continuation can supply this
            # evidence. Ordinary conversation/model dictionaries are excluded.
            # Keep it mandatory under external budgets independently of the
            # semantic contract. It supplies factual content, never authority.
            messages.append(ticket_continuation_message(evidence))

        # The actual current request is always the final turn for both local
        # and external inference. Budgeting may discard prior conversation,
        # but never this request, the exact target contract, or verified data.
        messages.append({"role": "user", "content": task.user_request})

        # ========================================================
        # EXECUTION PROVENANCE
        # ========================================================

        if (
            self.model_profile_resolver
            is not None
            and selected_connection is None
        ):

            try:

                model_profile = (
                    resolved_model_profile
                    if resolved_model_profile
                    is not None
                    else (
                        self.model_profile_resolver(
                            agent.model
                        )
                    )
                )

                provenance = (
                    await asyncio.to_thread(
                        build_specialist_execution_provenance,
                        agent=(
                            agent
                        ),

                        model_profile=(
                            model_profile
                        ),

                        capability_catalog=(
                            capability_catalog
                        ),

                        messages=(
                            messages
                        ),

                        user_request=(
                            task.user_request
                        ),

                        task_instructions=(
                            normalized_instructions
                        ),

                        max_new_tokens=(
                            self.max_new_tokens
                        ),
                    )
                )

                task.execution_provenance = (
                    provenance.model_dump(
                        mode="json",
                        by_alias=True,
                    )
                )

            except Exception as exc:

                print(
                    "[LEARNING] Specialist provenance "
                    "capture failed "
                    f"agent='{agent.name}' "
                    f"model='{agent.model}' "
                    f"error={exc!r}"
                )

                task.execution_provenance = (
                    None
                )

        # ========================================================
        # DETERMINED READ
        #
        # A read whose tool and every argument the validated contract
        # already fixes leaves the specialist model nothing to choose.
        # Binding, SemanticGuard and ToolGateway below check it exactly
        # as they check a model's proposal. Changes always ask the model.
        # ========================================================

        determined_call = (
            determined_read_call(
                intent=task.semantic_intent,
                agent=agent,
            )
            if self.determined_reads
            else None
        )

        hub_wrote_call = False

        if determined_call is not None:

            # No model wrote this call: nothing exists to learn from.
            task.execution_provenance = None
            tool_calls = [determined_call]

        else:

            proposal = await self._propose(
                task=task,
                agent=agent,
                messages=messages,
                inference_stage=inference_stage,
                selected_connection=selected_connection,
                capability_catalog=capability_catalog,
            )

            if (
                isinstance(proposal, AgentResult)
                and proposal.outcome_code in PROPOSAL_RETRY_CODES
                and self._hub_try_allowed(agent, selected_connection)
            ):
                # Greedy decoding repeats the same text on every retry, so the second try runs on the hub model.
                # Its call is checked below exactly like the specialist's; the specialist's failure stays on the
                # result for its canary, and the provenance (the watched model) no longer describes this call.
                print(
                    "[WORKER] Specialist output unparseable; one try on the hub model "
                    f"agent='{agent.name}' model='{agent.model}' outcome={proposal.outcome_code} "
                    f"fallback='{self.fallback_model_key}'"
                )
                hub_proposal = await self._propose(
                    task=task,
                    agent=replace(agent, model=self.fallback_model_key),
                    messages=messages,
                    inference_stage=inference_stage,
                    selected_connection=selected_connection,
                    capability_catalog=capability_catalog,
                )
                if isinstance(hub_proposal, AgentResult):
                    print(f"[WORKER] Hub try failed too agent='{agent.name}' outcome={hub_proposal.outcome_code}")
                    return proposal
                self._mark_hub_call(task, agent, proposal.outcome_code or "")
                hub_wrote_call = True
                proposal = hub_proposal

            if isinstance(proposal, AgentResult):
                return proposal

            tool_calls = proposal


        checked = self._checked_call(task=task, agent=agent, tool_calls=tool_calls)

        if (
            isinstance(checked, AgentResult)
            and determined_call is None
            and not hub_wrote_call
            and checked.outcome_code in CHECK_RETRY_CODES
            and self._hub_try_allowed(agent, selected_connection)
        ):
            # Valid JSON the checks refused for what the model made up (a value or target the user never gave,
            # live 16 Dec 2026). One try on the hub, checked by the same rules; when that is refused too, the
            # specialist's refusal stands with the learning record it produced.
            print(
                "[WORKER] Specialist call refused; one try on the hub model "
                f"agent='{agent.name}' model='{agent.model}' outcome={checked.outcome_code} "
                f"fallback='{self.fallback_model_key}'"
            )
            decisions = (
                deepcopy(task.context.get("_learning_runtime_decisions"))
                if isinstance(task.context, dict)
                else None
            )
            hub_proposal = await self._propose(
                task=task,
                agent=replace(agent, model=self.fallback_model_key),
                messages=messages,
                inference_stage=inference_stage,
                selected_connection=selected_connection,
                capability_catalog=capability_catalog,
            )
            hub_checked = (
                hub_proposal
                if isinstance(hub_proposal, AgentResult)
                else self._checked_call(task=task, agent=agent, tool_calls=hub_proposal)
            )
            if isinstance(hub_checked, AgentResult):
                print(f"[WORKER] Hub try failed too agent='{agent.name}' outcome={hub_checked.outcome_code}")
                if isinstance(task.context, dict):
                    if decisions is None:
                        task.context.pop("_learning_runtime_decisions", None)
                    else:
                        task.context["_learning_runtime_decisions"] = decisions
            else:
                self._mark_hub_call(task, agent, checked.outcome_code or "")
                checked = hub_checked

        if isinstance(checked, AgentResult):
            return checked

        tool_name, arguments = checked

        # ========================================================
        # TRUSTED TOOL GATEWAY
        # ========================================================

        try:

            gateway_result = (
                await
                self.tool_gateway
                .execute(
                    agent=(
                        agent
                    ),

                    user_input=(
                        task.user_request
                    ),

                    tool_name=(
                        tool_name
                    ),

                    arguments=(
                        arguments
                    ),
                )
            )

        except Exception as exc:

            print(
                "[WORKER] Tool gateway failed "
                f"agent='{agent.name}' "
                f"tool='{tool_name}' "
                f"error={exc!r}"
            )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status="error",

                    proposed_tool=(
                        tool_name
                    ),

                    proposed_arguments=(
                        arguments
                    ),

                    outcome_code=(
                        "tool_gateway_exception"
                    ),

                    error=(
                        "Tool gateway failed: "
                        f"{exc}"
                    ),
                )
            )

        # --------------------------------------------------------
        # LEARNING EVIDENCE
        #
        # Capture the exact gateway decision metadata returned by
        # ToolGateway.
        #
        # The provider result itself remains tool_result.
        # --------------------------------------------------------

        capture_gateway_decision(
            task,
            gateway_result,
        )

        decision_code = (
            gateway_result.get(
                "decision_code"
            )
        )

        print(
            "[WORKER] Gateway result "
            f"agent='{agent.name}' "
            f"tool='{tool_name}' "
            f"status="
            f"{gateway_result.get('status')} "
            f"decision="
            f"{decision_code} "
            f"ok="
            f"{gateway_result.get('ok')}"
        )
        from services import run_graph
        run_graph.record("gateway", agent=agent.name, tool=tool_name, decision=decision_code,
                         status=gateway_result.get("status"),
                         approval_required=gateway_result.get("status") == "approval_required")

        # ========================================================
        # APPROVAL REQUIRED
        # ========================================================

        if (
            gateway_result.get(
                "status"
            )
            == "approval_required"
        ):

            approval_id = (
                gateway_result.get(
                    "approval_id"
                )
            )

            approval_arguments = (
                gateway_result.get(
                    "approval_arguments"
                )
            )

            if not isinstance(
                approval_arguments,
                dict,
            ):

                approval_arguments = (
                    arguments
                )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status=(
                        "approval_required"
                    ),

                    proposed_tool=(
                        tool_name
                    ),

                    proposed_arguments=(
                        arguments
                    ),

                    approval_id=(
                        approval_id
                    ),

                    approval_arguments=(
                        approval_arguments
                    ),

                    outcome_code=(
                        decision_code
                        or "approval_required"
                    ),

                    answer=(
                        format_approval_required(
                            tool_name,
                            approval_arguments,
                            approval_id,
                        )
                    ),
                )
            )

        # ========================================================
        # DENIED / FAILED
        # ========================================================

        if not (
            gateway_result.get(
                "ok",
                False,
            )
        ):

            gateway_status = (
                gateway_result.get(
                    "status"
                )
            )

            if (
                gateway_status
                == "denied"
            ):

                result_status = (
                    "denied"
                )

                fallback_outcome_code = (
                    "tool_execution_denied"
                )

            else:

                result_status = (
                    "error"
                )

                fallback_outcome_code = (
                    "tool_execution_error"
                )

            error = (
                gateway_result.get(
                    "error",
                    "Tool execution failed.",
                )
            )

            print(
                "[WORKER] Tool execution "
                "denied/failed "
                f"agent='{agent.name}' "
                f"tool='{tool_name}' "
                f"decision={decision_code} "
                f"status={result_status} "
                f"error={error}"
            )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status=(
                        result_status
                    ),

                    proposed_tool=(
                        tool_name
                    ),

                    proposed_arguments=(
                        arguments
                    ),

                    outcome_code=(
                        decision_code
                        or fallback_outcome_code
                    ),

                    error=(
                        error
                    ),

                    error_code=(
                        gateway_result.get("error_code")
                    ),
                )
            )

        # ========================================================
        # TRUSTED STRUCTURED RESULT
        # ========================================================

        tool_result = (
            gateway_result.get(
                "result"
            )
        )

        if not isinstance(
            tool_result,
            dict,
        ):

            print(
                "[WORKER] Invalid structured result "
                f"agent='{agent.name}' "
                f"tool='{tool_name}'"
            )

            return (
                AgentResult(
                    task_id=(
                        task.task_id
                    ),

                    agent_name=(
                        task.agent_name
                    ),

                    status="error",

                    proposed_tool=(
                        tool_name
                    ),

                    proposed_arguments=(
                        arguments
                    ),

                    outcome_code=(
                        "invalid_structured_result"
                    ),

                    error=(
                        "Tool returned an invalid "
                        "structured result."
                    ),
                )
            )

        # ========================================================
        # PRESENTATION
        # ========================================================

        presentation = (
            build_tool_presentation(
                tool_name,
                tool_result,
            )
        )

        print(
            "[WORKER] Completed "
            f"agent='{agent.name}' "
            f"tool='{tool_name}'"
        )

        # ========================================================
        # SUCCESS
        # ========================================================

        return (
            AgentResult(
                task_id=(
                    task.task_id
                ),

                agent_name=(
                    task.agent_name
                ),

                status="success",

                proposed_tool=(
                    tool_name
                ),

                proposed_arguments=(
                    arguments
                ),

                outcome_code=(
                    decision_code
                    or "success"
                ),

                answer=(
                    format_tool_result(
                        tool_name,
                        tool_result,
                    )
                ),

                tool_result=(
                    tool_result
                ),

                presentation=(
                    presentation
                ),
            )
        )
