from __future__ import annotations

import asyncio
import inspect
import math
import uuid
from collections.abc import Callable
from typing import Any

from dataclasses import (
    replace,
)
from agent.requested_workflow import (
    RequestedWorkflowContract, admit_requested_workflow, validate_requested_plan,
)

from learning.evidence.runtime_decisions import (
    attach_hub_runtime_decisions,
    extract_task_runtime_decisions,
)

from services import run_graph

from subagents.core.orchestration.conversation_context import (
    normalize_conversation_context,
)

from subagents.core.orchestration.chat_references import verified_chat_values
from subagents.core.orchestration.clarification import (
    grounding_request,
)
from subagents.core.orchestration.intent_contract import trusted_grounded_argument_descriptions

from subagents.core.orchestration.router import (
    LLMRouter,
    RoutingContractError,
)

from subagents.core.orchestration.primary_assistant import (
    PrimaryAssistant,
)

from subagents.core.orchestration.runtime import (
    AgentRuntime,
)

from subagents.core.orchestration.target_resolution import (
    proxmox_inventory,
    resolvable,
    resolve_proxmox_target,
    resolves_target,
)
from subagents.core.orchestration.value_choices import is_offered, offered_values, open_value

from subagents.core.definitions.types import (
    AgentResult,
    AgentTask,
    HubResult,
    ResultCondition,
)

from tools.registry import get_tool


def _accepts_context_keyword(callback) -> bool:
    """
    Return whether a callable explicitly accepts ``context`` or a
    generic ``**kwargs`` mapping.

    This keeps the production context-aware router/primary assistant
    compatible with narrow test doubles and legacy implementations
    whose public methods still accept only the historical arguments.
    """

    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return False

    if "context" in signature.parameters:
        return True

    return any(
        parameter.kind
        is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


async def _call_with_optional_context(
    callback,
    *args,
    context: list[dict[str, Any]],
    workflow_contract: RequestedWorkflowContract | None = None,
):
    options = {"context": context} if _accepts_context_keyword(callback) else {}
    if workflow_contract is not None:
        signature = inspect.signature(callback)
        if ("workflow_contract" not in signature.parameters and not any(
                item.kind is inspect.Parameter.VAR_KEYWORD
                for item in signature.parameters.values())):
            raise RoutingContractError("The router cannot preserve the reviewed workflow contract.")
        options["workflow_contract"] = workflow_contract
    return await callback(*args, **options)


def _label(argument: str) -> str:
    return argument.replace("_", " ")


# How trusted code read the user's own words, per source: the line the step is grounded in, and what the user reads.
_READ_FROM = {
    "chat_result": ("[Janus read this from the chat's verified results]", "Janus read this as {values}, from this chat."),
    "provider_choice": ("[Janus matched this with the values the provider offers]", "Janus read your words as {values}."),
}


def _reading(intent, position: int) -> str:
    """The trusted lines (position 0) or the user's sentences (position 1) about a step's assumed values."""
    lines = []
    for source, texts in _READ_FROM.items():
        items = [item for item in (intent.assumptions if intent is not None else []) if item.get("source") == source]
        if items and position == 0:
            lines.extend(f"{texts[0]} the {_label(item['argument'])} meant is {item['value']}." for item in items)
        elif items:
            lines.append(texts[1].format(values=" and ".join(f"{_label(item['argument'])} {item['value']}" for item in items)))
    return "\n".join(lines)


# Specialist steps of one request that may run at the same time.
MAX_PARALLEL_SPECIALISTS = 2


def _independent_read(delegation) -> bool:
    """Whether a step can start before the steps listed ahead of it finish.

    Only an unconditional, non-dependent read whose validated intent needs no
    clarification qualifies. Its intent was checked against the trusted risk
    of every tool it may call, so running it early cannot change what it reads
    or what runs after it. Mutations, conditions and dependencies keep the
    request's order, and none of them overlaps another step.
    """
    intent = delegation.semantic_intent
    return (
        intent is not None
        and delegation.condition is None
        and delegation.after_success_of is None
        and intent.effect == "read"
        and not intent.clarification_required
    )


class _ReadAhead:
    """Starts independent reads early, at most ``limit`` at once.

    Results are still taken in the request's order, so routes, results and
    conditions read exactly as a serial run would. Reads are started only up
    to the next step that is not an independent read, so nothing overlaps it.
    """

    def __init__(self, run, limit: int) -> None:
        self._run = run
        self._slots = asyncio.Semaphore(limit)
        self._started: dict[int, asyncio.Task] = {}

    def start(self, index: int, task) -> None:
        async def bounded():
            async with self._slots:
                return task, await self._run(task)

        self._started[index] = asyncio.create_task(bounded())

    def started(self, index: int) -> bool:
        return index in self._started

    async def result(self, index: int):
        """The started step's task and its result (the task carries its evidence)."""
        return await self._started.pop(index)

    async def cancel(self) -> None:
        """Stops reads whose results are no longer needed (the request ended early)."""
        for task in self._started.values():
            task.cancel()
        if self._started:
            await asyncio.gather(*self._started.values(), return_exceptions=True)
        self._started.clear()


class Orchestrator:
    """
    Main -> Specialist -> Main orchestration.

    Conditional workflow path:

        trusted read
            ↓
        deterministic scalar condition
            ↓
        conditional specialist execution
            ↓
        SemanticGuard
            ↓
        ToolGateway
            ↓
        approval boundary

    Generative models do not evaluate trusted result conditions.

    Exact live SemanticGuard and ToolGateway decision evidence is
    collected from AgentTask runtime context and attached privately
    to the final HubResult.

    That evidence is observability only.

    It is NOT authorization.
    """

    def __init__(
        self,
        router: LLMRouter,
        runtime: AgentRuntime,
        primary_assistant: PrimaryAssistant,
        require_semantic_intent: bool = False,
        max_parallel_specialists: int = 1,
        runs_outbound: Callable[[str], bool] | None = None,
    ) -> None:

        if (
            type(max_parallel_specialists) is not int
            or not 1 <= max_parallel_specialists <= MAX_PARALLEL_SPECIALISTS
        ):
            raise ValueError(
                "max_parallel_specialists must be between 1 and "
                f"{MAX_PARALLEL_SPECIALISTS}."
            )

        self.router = (
            router
        )

        self.runtime = (
            runtime
        )

        self.primary_assistant = (
            primary_assistant
        )

        self.require_semantic_intent = (
            require_semantic_intent
        )

        self.max_parallel_specialists = max_parallel_specialists

        # Whether a specialist's model runs outside the local GPU. Unknown
        # means local: such steps take turns rather than swap models.
        self.runs_outbound = runs_outbound or (lambda agent_name: False)

    @staticmethod
    def _valid_condition_scalar(
        value,
    ) -> bool:

        if value is None:
            return True

        if isinstance(
            value,
            bool,
        ):

            return True

        if isinstance(
            value,
            str,
        ):

            return True

        if (
            isinstance(
                value,
                int,
            )
            and not isinstance(
                value,
                bool,
            )
        ):

            return True

        if isinstance(
            value,
            float,
        ):

            return (
                math.isfinite(
                    value
                )
            )

        return False

    async def _resolve_targets(
        self,
        grounding: str,
        delegations: list,
    ) -> tuple[list, dict]:
        """Look up the Proxmox targets the request named without their exact identity.

        Only a step that stopped for clarification, allows exactly one Proxmox capability, and is
        missing nothing but that capability's guest identity (node and VMID) or node is looked up, or a
        creation missing the node it goes on. One clear match from the account's own inventory completes
        the step with the real values (still checked by binding, SemanticGuard, the gateway, the policy
        freeze and approval); otherwise the step stays a clarification and carries the owner's question.
        A creation whose node was found still asks for its other missing values. Inventory is read at
        most once per request.
        """
        pending = []
        for index, delegation in enumerate(delegations):
            intent = delegation.semantic_intent
            if (intent is None or not intent.clarification_required or len(intent.allowed_tools) != 1
                    or not resolves_target(intent.allowed_tools[0])):
                continue
            tool = get_tool(intent.allowed_tools[0])
            if tool is None or not resolvable(tool, intent.missing_required_arguments):
                continue
            pending.append((index, delegation, tool))
        if not pending:
            return delegations, {}

        read: list = []

        def inventory_once():
            if not read:
                read.append(proxmox_inventory())
            return read[0]

        def resolve_all():
            return [
                (index, delegation, resolve_proxmox_target(
                    grounding, tool=tool, missing=delegation.semantic_intent.missing_required_arguments,
                    inventory=inventory_once, bound=delegation.semantic_intent.allowed_arguments,
                    forbidden=delegation.semantic_intent.forbidden_arguments))
                for index, delegation, tool in pending
            ]

        resolved = list(delegations)
        resolutions = {}
        for index, delegation, resolution in await asyncio.to_thread(resolve_all):
            if resolution is None:
                continue
            resolutions[index] = resolution
            if resolution.status != "resolved":
                continue
            intent = delegation.semantic_intent
            # The real values replace what the step was missing and any description the router put into
            # an identity argument ("lab" as vmid); a literal VMID or node the request named stays. A
            # creation whose node was found still asks for the values only the owner can give.
            remaining = [name for name in intent.missing_required_arguments
                         if name not in resolution.arguments and name not in {"node", "vmid"}]
            resolved[index] = replace(delegation, semantic_intent=replace(
                intent,
                allowed_arguments={**{name: values for name, values in intent.allowed_arguments.items()
                                      if name not in resolution.arguments}, **resolution.arguments},
                clarification_required=bool(remaining),
                missing_required_arguments=remaining,
            ))
        return resolved, resolutions

    async def _match_offered_values(self, grounding: str, delegations: list) -> tuple[list, dict[int, str]]:
        """Match everyday words with the values a provider offers for a step's own target.

        Only a step whose other required values are bound is matched, and only an argument whose capability
        declares where its values come from. A value the user already wrote as the provider spells it is left
        alone. The model picks one offered value or none; none becomes a question with the real choices.
        """
        choose = getattr(self.router, "choose_value", None)
        matched, questions = list(delegations), {}
        for index, delegation in enumerate(delegations if choose is not None else []):
            intent = delegation.semantic_intent
            if intent is None or len(intent.allowed_tools) != 1:
                continue
            name = intent.allowed_tools[0]
            tool = get_tool(name)
            found = open_value(name, tool, intent) if tool is not None else None
            if found is None:
                continue
            argument, reader, known = found
            if intent.clarification_required and intent.missing_required_arguments != [argument]:
                continue
            offered = await asyncio.to_thread(
                offered_values, reader, known, excluded=intent.forbidden_arguments.get(argument))
            written = intent.allowed_arguments.get(argument) or []
            if not offered or (written and is_offered(written[0], offered)):
                continue
            picked = await choose(
                grounding, argument=_label(argument), offered=offered,
                description=trusted_grounded_argument_descriptions(tool_name=name, tool=tool).get(argument, ""))
            others = {key: values for key, values in intent.allowed_arguments.items() if key != argument}
            if picked is None:
                questions[index] = (f"Which {_label(argument)} do you mean for {', '.join(known.values())}? "
                                    f"Offered now: {', '.join(offered)}.")
                intent = replace(intent, allowed_arguments=others, clarification_required=True,
                                 missing_required_arguments=[argument])
            else:
                intent = replace(
                    intent, allowed_arguments={**others, argument: [picked]}, clarification_required=False,
                    missing_required_arguments=[],
                    assumptions=[*intent.assumptions, {"argument": argument, "value": picked, "source": "provider_choice"}])
            matched[index] = replace(delegation, semantic_intent=intent)
        return matched, questions

    @staticmethod
    def _chat_questions(delegations: list, conversation_context: list) -> dict[int, str]:
        """One question for the value only the user can give, naming what this chat showed several of.

        A value the provider lists for that target (a ticket's statuses) is not asked for: it is matched with the
        user's words once the target is known.
        """
        shown = verified_chat_values(conversation_context)
        questions = {}
        for index, delegation in enumerate(delegations):
            intent = delegation.semantic_intent
            if intent is None or not intent.clarification_required or len(intent.allowed_tools) != 1:
                continue
            listed_later = (get_tool(intent.allowed_tools[0]) or {}).get("value_choices") or {}
            missing = [name for name in intent.missing_required_arguments if name not in listed_later]
            if len(missing) != 1:
                continue
            values = shown.get(missing[0], [])
            if 2 <= len(values) <= 8:
                questions[index] = f"Which {_label(missing[0])} do you mean? This chat showed: {', '.join(values)}."
            elif len(intent.missing_required_arguments) > 1:
                questions[index] = f"Please provide the required {_label(missing[0])} before I continue."
        return questions

    @staticmethod
    def _clarification_answer(
        semantic_intent,
    ) -> str:
        missing = [
            name.replace("_", " ").strip()
            for name in (
                getattr(
                    semantic_intent,
                    "missing_required_arguments",
                    [],
                )
                or []
            )
            if isinstance(name, str) and name.strip()
        ]

        if len(missing) == 1:
            return (
                "Please provide the required "
                f"{missing[0]} before I continue."
            )

        if missing:
            return (
                "Please provide the following required values before I continue: "
                + ", ".join(missing)
                + "."
            )

        return (
            "I need a little more information before I can safely "
            "continue with that request."
        )

    def _evaluate_condition(
        self,
        condition: ResultCondition,
        *,
        source_results: dict[
            str,
            AgentResult,
        ],
    ) -> tuple[
        bool | None,
        str | None,
        str | None,
    ]:

        source_result = (
            source_results.get(
                condition.source_agent
            )
        )

        if source_result is None:

            return (
                None,
                "conditional_source_missing",
                (
                    "The conditional workflow source result "
                    "is unavailable."
                ),
            )

        if (
            source_result.status
            != "success"
        ):

            return (
                None,
                "conditional_source_failed",
                (
                    "The conditional workflow source did not "
                    "complete successfully."
                ),
            )

        tool_result = (
            source_result.tool_result
        )

        if not isinstance(
            tool_result,
            dict,
        ):

            return (
                None,
                "conditional_source_result_invalid",
                (
                    "The conditional workflow source returned "
                    "no valid trusted structured result."
                ),
            )

        # Provider-level unsuccessful results must never satisfy a
        # workflow condition.
        if (
            tool_result.get(
                "ok"
            )
            is not True
        ):

            return (
                None,
                "conditional_source_result_unsuccessful",
                (
                    "The conditional workflow source did not "
                    "return a successful trusted result."
                ),
            )

        if (
            condition.result_field
            not in tool_result
        ):

            return (
                None,
                "conditional_result_field_missing",
                (
                    "The trusted workflow result does not "
                    "contain the required condition field."
                ),
            )

        actual_value = (
            tool_result[
                condition.result_field
            ]
        )

        expected_value = (
            condition.equals
        )

        if not (
            self._valid_condition_scalar(
                actual_value
            )
        ):

            return (
                None,
                "conditional_result_value_invalid",
                (
                    "The trusted workflow condition field "
                    "does not contain a supported scalar value."
                ),
            )

        # Python considers:
        #
        #     True == 1
        #
        # Workflow equality deliberately does not.
        if (
            type(
                actual_value
            )
            is not type(
                expected_value
            )
        ):

            return (
                None,
                "conditional_result_type_mismatch",
                (
                    "The trusted workflow condition field has "
                    "an unexpected value type."
                ),
            )

        return (
            actual_value
            == expected_value,
            None,
            None,
        )

    async def run(
        self,
        user_request: str,
        *,
        context: list[dict[str, Any]] | None = None,
        workflow_contract: RequestedWorkflowContract | None = None,
    ) -> HubResult:

        conversation_context = (
            normalize_conversation_context(
                context,
                max_turns=24,
            )
        )

        # A reply to Janus's own clarification is grounded in the requests it
        # completes (user text only); answers and the saved result keep the reply.
        grounding = grounding_request(user_request, conversation_context)

        # Trusted calculators (owner decision 4 Dec 2026): a request that is
        # entirely a calculation the code fully understands is answered exactly,
        # with its figures, before routing (live: 132 s of routing for "15% of
        # 64 GB", and 87 days for a 46-day span). Anything else returns None.
        if workflow_contract is None and grounding == user_request:
            from services.calculators import exact_calculation

            calculation = exact_calculation(user_request)
            run_graph.record("calculator", outcome="not_a_calculation" if calculation is None else calculation.kind)
            if calculation is not None:
                print(f"[CALCULATOR] kind={calculation.kind} answered before routing")
                return HubResult(status="success", user_request=user_request, routes=[], results=[],
                                 answer=calculation.answer)

        try:
            owners = None
            if workflow_contract is not None:
                try:
                    # Revalidate a fresh snapshot even if an internal caller
                    # supplied an existing model with mutable nested lists.
                    workflow_contract = RequestedWorkflowContract.model_validate(
                        workflow_contract.model_dump()
                        if isinstance(workflow_contract, RequestedWorkflowContract)
                        else workflow_contract
                    )
                    registry = getattr(self.runtime, "agent_registry", None)
                    if registry is None:
                        registry = getattr(self.router, "registry", None)
                    if registry is None:
                        raise ValueError("The current specialist registry is unavailable.")
                    owners = admit_requested_workflow(workflow_contract, registry)
                except ValueError as exc:
                    raise RoutingContractError(str(exc)) from exc

            route_with_repair = (
                getattr(
                    self.router,
                    "route_with_repair",
                    None,
                )
            )

            if callable(
                route_with_repair
            ):

                delegations = (
                    await _call_with_optional_context(
                        route_with_repair,
                        grounding,
                        context=conversation_context,
                        workflow_contract=workflow_contract,
                    )
                )

            else:

                delegations = (
                    await _call_with_optional_context(
                        self.router.route,
                        grounding,
                        context=conversation_context,
                        workflow_contract=workflow_contract,
                    )
                )

            if workflow_contract is not None:
                try:
                    validate_requested_plan(workflow_contract, delegations, owners)
                except ValueError as exc:
                    raise RoutingContractError(str(exc)) from exc

        except RoutingContractError as exc:

            print(
                "[HUB] Routing contract rejected "
                f"error={exc}"
            )

            message = (
                "The request could not be safely interpreted "
                "into a valid governed execution plan."
            )
            if workflow_contract is not None:
                message = (
                    "No action was executed because the plan could not be confirmed "
                    "against your reviewed workflow. Please review the selected steps, "
                    "targets and dependencies and clarify the request."
                )

            return (
                HubResult(
                    status="error",

                    user_request=(
                        user_request
                    ),

                    routes=[],

                    results=[],

                    answer=(
                        message
                    ),

                    error=(
                        message
                    ),
                )
            )

        if not delegations:

            with run_graph.step("synthesis", outcome="conversation"):
                answer = await _call_with_optional_context(
                    self.primary_assistant.respond,
                    user_request,
                    context=conversation_context,
                )

            return (
                HubResult(
                    status="success",

                    user_request=(
                        user_request
                    ),

                    routes=[],

                    results=[],

                    answer=(
                        answer
                    ),
                )
            )

        # The bounded onboarding workflow suspends before the second mutation.
        # Its exact validated delegation is persisted by the API alongside the
        # first approval, before Phoenix can expose approval controls.
        from agent.onboarding import account_ticket_plan, can_suspend_onboarding, encode_plan, unsupported_dependency
        onboarding = account_ticket_plan(delegations)
        if unsupported_dependency(delegations, onboarding):
            message = "The requested dependent execution plan is not supported safely. No action was executed."
            return HubResult(status="error", user_request=user_request, error=message, answer=message)
        if onboarding is not None:
            delegations = delegations[:1]

        # Human context: a Proxmox step that stopped only for the guest's or node's identity is looked
        # up in the account's own inventory (owner decision, 26 November 2026). One clear match becomes
        # the step's exact target, and only that step's grounding gains the trusted line naming it;
        # several or none become the owner's question. A reviewed workflow keeps its own targets.
        # Everyday words come next: "close it" gets the status the provider offers for that ticket.
        resolutions: dict = {}
        questions: dict[int, str] = {}
        with run_graph.step("target_resolution") as lookup:
            if workflow_contract is None:
                delegations, resolutions = await self._resolve_targets(grounding, delegations)
                delegations, questions = await self._match_offered_values(grounding, delegations)
            unresolved = ([item.status for item in resolutions.values() if item.status != "resolved"]
                          + ["ambiguous"] * bool(questions))
            read = resolutions or any(step.semantic_intent and step.semantic_intent.assumptions for step in delegations)
            lookup["outcome"] = (unresolved or (["resolved"] if read else ["not_needed"]))[0]
            questions = {**self._chat_questions(delegations, conversation_context), **questions}
        step_grounding = {}
        for index, delegation in enumerate(delegations):
            resolution = resolutions.get(index)
            lines = [_reading(delegation.semantic_intent, 0),
                     resolution.grounding_line if resolution is not None and resolution.status == "resolved" else None]
            if any(lines):
                step_grounding[index] = "\n".join([grounding, *filter(None, lines)])

        # Only unconditional executions may become trusted
        # conditional-workflow sources.
        source_results: dict[
            str,
            AgentResult,
        ] = {}

        # Private task-indexed live learning evidence.
        #
        # This is attached to the final HubResult only after
        # orchestration is complete.
        runtime_decisions_by_task_id: dict[
            str,
            dict,
        ] = {}

        # Independent reads may start before earlier steps finish (bounded);
        # their results are still taken in this loop's order.
        read_ahead = _ReadAhead(self.runtime.run, self.max_parallel_specialists)
        task_ids = [str(uuid.uuid4()) for _ in delegations]

        def specialist_task(index: int) -> AgentTask:
            delegation = delegations[index]
            task_context = {"conversation_context": conversation_context}
            if workflow_contract is not None:
                # A reviewed workflow has an exact, typed step for this worker.
                # Preserve the whole user request for context, while giving the
                # specialist its own step so it does not propose calls for the
                # other steps in the same request.
                task_context["requested_workflow_step"] = workflow_contract.steps[index]
            return AgentTask(
                task_id=task_ids[index],
                agent_name=delegation.agent_name,
                user_request=step_grounding.get(index, grounding),
                instructions=delegation.instructions,
                semantic_intent=delegation.semantic_intent,
                context=task_context,
            )

        def start_reads_from(index: int) -> None:
            # Only a run of consecutive independent reads starts early: the
            # first step that is not one is a barrier nothing may overlap.
            # At most one started step uses the local GPU, so two local
            # models are never loaded for one request at the same time.
            if self.max_parallel_specialists < 2:
                return
            local_started = any(
                not self.runs_outbound(delegations[ahead].agent_name)
                for ahead in range(len(delegations)) if read_ahead.started(ahead)
            )
            for ahead in range(index, len(delegations)):
                if not _independent_read(delegations[ahead]):
                    break
                if read_ahead.started(ahead):
                    continue
                local = not self.runs_outbound(delegations[ahead].agent_name)
                if local and local_started:
                    break
                read_ahead.start(ahead, specialist_task(ahead))
                local_started = local_started or local

        try:
            results, routes = await self._run_delegations(
                delegations,
                task_ids=task_ids,
                specialist_task=specialist_task,
                start_reads_from=start_reads_from,
                read_ahead=read_ahead,
                source_results=source_results,
                runtime_decisions_by_task_id=runtime_decisions_by_task_id,
                resolutions=resolutions,
                questions=questions,
            )
        finally:
            await read_ahead.cancel()

        with run_graph.step("synthesis") as synthesis:
            hub_result = await self._finish(
                user_request,
                results=results,
                routes=routes,
                runtime_decisions_by_task_id=runtime_decisions_by_task_id,
                onboarding=onboarding,
                conversation_context=conversation_context,
                grounding=grounding,
                notes=[*(_reading(step.semantic_intent, 1) for step in delegations
                         if step.semantic_intent is not None and step.semantic_intent.assumptions
                         and not step.semantic_intent.clarification_required),
                       *(resolution.note for resolution in resolutions.values()
                         if resolution.status == "resolved" and resolution.note)],
            )
            synthesis["status"] = hub_result.status
        return hub_result

    async def _run_delegations(
        self,
        delegations,
        *,
        task_ids: list[str],
        specialist_task,
        start_reads_from,
        read_ahead: _ReadAhead,
        source_results: dict[str, AgentResult],
        runtime_decisions_by_task_id: dict[str, dict],
        resolutions: dict | None = None,
        questions: dict[int, str] | None = None,
    ) -> tuple[list[AgentResult], list[str]]:
        """Runs (or collects) every step in the request's order."""

        resolutions = resolutions or {}
        results: list[AgentResult] = []
        routes: list[str] = []

        for index, delegation in enumerate(delegations):

            task_id = task_ids[index]

            # ====================================================
            # RESULT-AWARE PRECONDITION
            # ====================================================

            if (
                delegation.condition
                is not None
            ):

                (
                    matched,
                    condition_code,
                    condition_error,
                ) = (
                    self._evaluate_condition(
                        delegation.condition,

                        source_results=(
                            source_results
                        ),
                    )
                )

                if matched is False:

                    print(
                        "[HUB] Conditional delegation skipped "
                        f"agent='{delegation.agent_name}' "
                        f"source="
                        f"'{delegation.condition.source_agent}' "
                        f"field="
                        f"'{delegation.condition.result_field}'"
                    )

                    continue

                if matched is None:

                    results.append(
                        AgentResult(
                            task_id=(
                                task_id
                            ),

                            agent_name=(
                                delegation.agent_name
                            ),

                            status="error",

                            task_instructions=(
                                delegation.instructions
                            ),

                            semantic_intent=(
                                delegation.semantic_intent
                            ),

                            outcome_code=(
                                condition_code
                            ),

                            error=(
                                condition_error
                            ),
                        )
                    )

                    continue

            # Only actually executed specialist paths appear here.
            routes.append(
                delegation.agent_name
            )

            # ====================================================
            # SEMANTIC CONTRACT
            # ====================================================

            if (
                self.require_semantic_intent
                and delegation.semantic_intent
                is None
            ):

                result = (
                    AgentResult(
                        task_id=(
                            task_id
                        ),

                        agent_name=(
                            delegation.agent_name
                        ),

                        status="error",

                        task_instructions=(
                            delegation.instructions
                        ),

                        outcome_code=(
                            "semantic_intent_missing"
                        ),

                        error=(
                            "A validated semantic intent contract "
                            "is required before specialist "
                            "execution."
                        ),
                    )
                )

                results.append(
                    result
                )

                if (
                    delegation.condition
                    is None
                ):

                    source_results[
                        delegation.agent_name
                    ] = (
                        result
                    )

                continue

            if (
                delegation.semantic_intent
                is not None
                and delegation
                .semantic_intent
                .clarification_required
            ):

                # A target Janus looked up but could not pin to one guest or node: the owner's
                # choice, with the real candidates (or what exists) from inventory.
                looked_up = resolutions.get(index)
                question = looked_up.question if looked_up is not None else None
                # A creation's node question also asks for the values only the owner can give.
                others = [name for name in delegation.semantic_intent.missing_required_arguments
                          if name not in {"node", "vmid"}]
                if question and others:
                    question = " ".join([question, self._clarification_answer(replace(
                        delegation.semantic_intent, missing_required_arguments=others))])

                result = (
                    AgentResult(
                        task_id=(
                            task_id
                        ),

                        agent_name=(
                            delegation.agent_name
                        ),

                        status="clarification_required",

                        task_instructions=(
                            delegation.instructions
                        ),

                        semantic_intent=(
                            delegation.semantic_intent
                        ),

                        answer=(
                            question
                            or (questions or {}).get(index)
                            or self._clarification_answer(
                                delegation.semantic_intent
                            )
                        ),

                        outcome_code=(
                            f"target_{looked_up.status}"
                            if question
                            else "semantic_clarification_required"
                        ),

                        error=None,
                    )
                )

                results.append(
                    result
                )

                if (
                    delegation.condition
                    is None
                ):

                    source_results[
                        delegation.agent_name
                    ] = (
                        result
                    )

                continue

            # ====================================================
            # SPECIALIST EXECUTION
            # ====================================================

            # An independent read starts here together with the reads that
            # directly follow it (bounded); any other step runs alone.
            if _independent_read(delegation):
                start_reads_from(index)

            if read_ahead.started(index):
                task, runtime_result = await read_ahead.result(index)
            else:
                task = specialist_task(index)
                runtime_result = (
                    await self.runtime.run(
                        task
                    )
                )

            # ----------------------------------------------------
            # LIVE DECISION EVIDENCE
            #
            # Copy it BEFORE moving on to another task.
            #
            # This does not change runtime_result.
            # ----------------------------------------------------

            task_runtime_decisions = (
                extract_task_runtime_decisions(
                    task
                )
            )

            if task_runtime_decisions:

                runtime_decisions_by_task_id[
                    task_id
                ] = (
                    task_runtime_decisions
                )

            # ----------------------------------------------------
            # DURABLE SPECIALIST RESULT
            # ----------------------------------------------------

            result = (
                replace(
                    runtime_result,

                    task_instructions=(
                        task.instructions
                    ),

                    semantic_intent=(
                        task.semantic_intent
                    ),

                    execution_provenance=(
                        task.execution_provenance
                    ),
                )
            )

            results.append(
                result
            )

            if (
                delegation.condition
                is None
            ):

                source_results[
                    delegation.agent_name
                ] = (
                    result
                )

        return results, routes

    async def _finish(
        self,
        user_request: str,
        *,
        results: list[AgentResult],
        routes: list[str],
        runtime_decisions_by_task_id: dict[str, dict],
        onboarding,
        conversation_context,
        grounding: str,
        notes: list[str] | None = None,
    ) -> HubResult:
        from agent.onboarding import can_suspend_onboarding, encode_plan

        # ========================================================
        # OVERALL RESULT
        # ========================================================

        statuses = {
            result.status

            for result
            in results
        }

        if (
            "error"
            in statuses
        ):

            overall_status = (
                "partial_error"
            )

            answer = (
                self
                ._compose_deterministic_answer(
                    results
                )
            )

        elif (
            "clarification_required"
            in statuses
        ):

            # Clarification is a successful conversational outcome.
            # No governed mutation was attempted.
            overall_status = (
                "success"
            )

            answer = (
                self
                ._compose_deterministic_answer(
                    results
                )
            )

        elif (
            "approval_required"
            in statuses
        ):

            overall_status = (
                "approval_required"
            )

            answer = (
                self
                ._compose_deterministic_answer(
                    results
                )
            )

        elif (
            "denied"
            in statuses
        ):

            overall_status = (
                "denied"
            )

            answer = (
                self
                ._compose_deterministic_answer(
                    results
                )
            )

        else:

            overall_status = (
                "success"
            )

            try:

                answer = (
                    await
                    _call_with_optional_context(
                        self.primary_assistant.synthesize,
                        user_request,
                        results,
                        context=conversation_context,
                    )
                )

            except Exception as exc:

                print(
                    "[HUB] Main synthesis failed "
                    f"error={exc!r}"
                )

                answer = (
                    self
                    ._compose_deterministic_answer(
                        results
                    )
                )

            if not answer:

                answer = (
                    self
                    ._compose_deterministic_answer(
                        results
                    )
                )

        # What Janus found in live inventory comes first, so the owner sees the real target (name,
        # type, VMID, node) before any approval or answer about it.
        if notes:
            answer = "\n".join([*dict.fromkeys(notes), answer] if answer else dict.fromkeys(notes))

        hub_result = (
            HubResult(
                status=(
                    overall_status
                ),

                user_request=(
                    user_request
                ),

                routes=(
                    routes
                ),

                results=(
                    results
                ),

                answer=(
                    answer
                ),
            )
        )

        # ========================================================
        # PRIVATE LEARNING-EVIDENCE HANDOFF
        #
        # Dynamic attribute:
        #     ignored by dataclasses.asdict()
        #
        # Therefore it does not leak into Phoenix/public result
        # serialization or Main synthesis.
        # ========================================================

        hub_result = (
            attach_hub_runtime_decisions(
                hub_result=(
                    hub_result
                ),

                decisions_by_task_id=(
                    runtime_decisions_by_task_id
                ),
            )
        )

        if can_suspend_onboarding(onboarding, results):
            # Private pending plan is ignored by dataclasses.asdict(), synthesis
            # and training serialization. Only the API persists it with owner
            # and durable job identity, never a model-selected owner.
            setattr(hub_result, "_pending_onboarding", encode_plan(onboarding))
            # The saved ticket step is grounded in the same text as this one.
            setattr(hub_result, "_grounding_request", grounding)

        return (
            hub_result
        )

    def _compose_deterministic_answer(
        self,
        results: list[
            AgentResult
        ],
    ) -> str:

        parts: list[
            str
        ] = []

        for result in results:

            if (
                result.status
                in {
                    "success",
                    "approval_required",
                    "clarification_required",
                }
                and result.answer
            ):

                parts.append(
                    result.answer
                )

            elif result.error:

                parts.append(
                    result.error
                )

            else:

                parts.append(
                    "The requested operation "
                    "could not be completed."
                )

        return (
            "\n".join(
                parts
            )
        )
