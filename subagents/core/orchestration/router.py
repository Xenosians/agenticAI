from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import ContextVar
from typing import Any
from agent.requested_workflow import (
    RequestedWorkflowContract, admit_requested_workflow,
    requested_workflow_prompt, reviewed_workflow_plan, validate_requested_plan,
)

from services import run_graph
from services.extensions.budget import (
    ExternalInferenceBudgetError,
    estimate_messages_tokens,
    prepare_external_request,
)
from services.extensions.context import (
    OUTBOUND_BACKENDS, execution_selection, routing_withholds_passages, selected_profile,
)
from subagents.core.orchestration.candidate_selector import (
    Candidate,
    CandidateSelector,
    CandidateSet,
    DeterministicCandidateSelector,
    build_candidate_agent_specs,
    validate_candidate_set,
)
from subagents.llm.runtime.plan_constraint import routing_plan
from subagents.llm.runtime.stages import InferenceStage, resolve_stage_policy
from subagents.core.orchestration.router_prompt import (
    COMPACT_REPAIR_WITHOUT_WORKFLOW,
    build_compact_router_system_prompt,
    build_router_system_prompt,
)

from config import (
    get_settings,
)

from learning.evidence.hub_routing import (
    accept_current_hub_routing_attempt,
    capture_hub_routing_generation_async,
    reject_current_hub_routing_attempt,
    reset_hub_routing_trace,
    set_current_hub_routing_parsed_output,
)

from subagents.core.definitions.registry import (
    AgentRegistry,
)

from subagents.core.definitions.types import (
    SpecialistRequest,
)

from subagents.core.orchestration.chat_references import reference_message, verified_chat_values
from subagents.core.orchestration.conversation_context import (
    normalize_conversation_context,
    quoted_conversation_messages,
)

from subagents.core.orchestration.condition_contract import (
    parse_result_condition,
)

from subagents.core.orchestration.intent_contract import (
    build_router_semantic_agent_spec,
    parse_semantic_intent,
    trusted_grounded_arguments,
    trusted_required_arguments,
)

from subagents.core.orchestration.plan_format import (
    parse_routing_plan,
)
from subagents.core.orchestration.standard_names import (
    MAX_OUTPUT_TOKENS as NAME_OUTPUT_TOKENS,
    as_written,
    meaning_message,
    name_listing,
    name_messages,
    names_selection,
    parse_meaning,
    parse_names,
)
from subagents.core.orchestration.target_resolution import read_known_names
from subagents.core.orchestration.value_choices import (
    MAX_OUTPUT_TOKENS as CHOICE_OUTPUT_TOKENS,
    choice_messages,
    parse_choice,
)

from tools.registry import (
    get_tool,
)

from services.extensions.diagnostics import ExternalProviderError, HarnessFailure
from subagents.llm.runtime.inference import (
    UNREACHABLE,
    InferenceEngine,
)

from subagents.llm.runtime.scheduler import (
    InferencePriority,
)

logger = logging.getLogger(__name__)


def selected_request_budget(profile: dict | None) -> int:
    """Effective request budget of the selected connection (0 when none)."""
    if not profile:
        return 0
    from services.extensions.budget import default_external_request_budget, prepare_external_request

    default = default_external_request_budget(profile, backend=profile["backend"])
    return prepare_external_request(profile, [], 1, default_request_budget=default).request_token_budget


# For this task's last validated plan: (position, names) of intents that the
# contract turned into a clarification because the model left those required
# values out entirely, without asking. A value the model bound but the contract
# refused (not grounded in the request) is a question for the owner and is not
# listed. Task-local: concurrent jobs share one router.
_CONTRACT_CLARIFIED: ContextVar[tuple[tuple[int, tuple[str, ...]], ...]] = ContextVar(
    "hub_contract_clarified", default=())
# For this task's last validated plan: (position, capability) of intents where
# the model itself asked a clarification although the contract bound every
# required value of the one capability from the request (QA user, 5 Dec 2026:
# "Give jdoe VPN access" became a question the owner could not answer).
_UNNEEDED_QUESTIONS: ContextVar[tuple[tuple[int, str], ...]] = ContextVar(
    "hub_unneeded_questions", default=())
# The capabilities the connected model named for this task's request and the
# request in standard words, kept for its one repair. None when the word search
# read the request itself.
_READING: ContextVar[tuple[CandidateSet | None, str | None]] = ContextVar("hub_request_reading", default=(None, None))


def _routes_on_a_connection() -> bool:
    """Whether an outbound connection plans this request. A local model keeps the prompt it was trained and evaluated on."""
    profile = selected_profile(stage=InferenceStage.SEMANTIC_ROUTING)
    return profile is not None and profile.get("backend") in OUTBOUND_BACKENDS



def _copied_placeholder(value: Any) -> bool:
    """A value copied from the prompt's angle-bracket placeholders: a slip, never a value."""
    values = value if isinstance(value, list) else [value]
    return bool(values) and all(
        isinstance(item, str) and item.strip().startswith("<") and item.strip().endswith(">") for item in values
    )


def _capability_names(specialists: list[dict]) -> tuple[str, ...]:
    """Every capability name in the trusted specialist descriptors the router disclosed, in catalog order."""
    return tuple(
        capability["name"]
        for spec in specialists
        for capability in spec.get("capabilities", ())
        if isinstance(capability, dict) and isinstance(capability.get("name"), str)
    )


def _every_required_value_bound(intent: Any) -> bool:
    """Whether the intent's one capability has required values and the contract bound each from the request."""
    if intent is None or len(intent.allowed_tools) != 1 or intent.missing_required_arguments:
        return False
    name = intent.allowed_tools[0]
    tool = get_tool(name)
    if tool is None:
        return False
    required = set(trusted_required_arguments(tool_name=name, tool=tool))
    grounded = set(trusted_grounded_arguments(tool_name=name, tool=tool))
    return bool(required) and required <= grounded and required <= set(intent.allowed_arguments)


class RoutingContractError(
    RuntimeError
):
    """
    Raised when production Hub output cannot be trusted as a valid
    routing / semantic contract.
    """


class CandidateMissError(RoutingContractError):
    """The selected model found no matching capability in a retrieved subset.

    Retrieval may have omitted the right capability, so the single repair
    attempt re-routes against the full trusted catalog instead of the subset.
    """


class LLMRouter:
    """
    Hub routing and semantic-intent stage.

    Normal execution still permits one unconditional delegation per
    specialist.

    Result-aware workflow execution may additionally contain one
    validated conditional mutation for a specialist.

    Conditions do not grant authorization.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        inference: InferenceEngine,
        model_key: str,
        strict_contract: bool = False,
        max_new_tokens: (
            int | None
        ) = None,
        model_profile_resolver=None,
        candidate_selector: CandidateSelector | None = None,
        router_prompt_profile: str = "standard",
        plan_constraint: bool = True,
        known_names: Callable[[str], str | None] | None = None,
    ) -> None:

        self.registry = (
            registry
        )

        self._broad_specs: dict[bool, tuple[list[dict], str]] = {}
        self._name_listing: str | None = None
        # Trusted code's line about words of a request that name the account's own machines, or None.
        self.known_names = known_names

        # The local hub writes a compact plan under generation-time format rules (closers of the right kind; in the
        # repair, a read intent lists one disclosed capability; subagents/llm/runtime/plan_constraint.py). Off
        # restores the free plan.
        self.plan_constraint = plan_constraint

        self.inference = (
            inference
        )

        self.model_key = (
            model_key
        )

        self.strict_contract = (
            strict_contract
        )

        self.model_profile_resolver = (
            model_profile_resolver
        )
        self.candidate_selector = candidate_selector or DeterministicCandidateSelector()
        if not isinstance(router_prompt_profile, str) or router_prompt_profile.strip().lower() not in {
            "standard", "compact",
        }:
            raise ValueError("Router prompt profile must be standard or compact.")
        self.router_prompt_profile = router_prompt_profile.strip().lower()

        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens
            is not None
            else (
                get_settings()
                .hub_router_max_new_tokens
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
                "Router max_new_tokens must "
                "be a positive integer."
            )

    def _build_system_prompt(
        self,
        *,
        repair_mode: bool = False,
        include_workflow_protocol: bool = True,
        specialists: (
            list[dict]
            | None
        ) = None,
    ) -> str:

        if specialists is None:

            specialists = [
                build_router_semantic_agent_spec(
                    agent
                )

                for agent
                in (
                    self.registry
                    .list_agents()
                )
            ]

        return build_router_system_prompt(
            specialists, repair_mode=repair_mode,
            include_workflow_protocol=include_workflow_protocol,
        )

    def _compact_system(self, specialists: list[dict], include_workflow_protocol: bool) -> str:
        return build_compact_router_system_prompt(
            specialists, include_workflow_protocol=include_workflow_protocol,
        )

    @staticmethod
    def _compact_policy(*, broad: bool):
        # Share the established disclosure envelopes without changing the local
        # CONTROL_ROUTING stage's adapter or retrieval restrictions.
        return resolve_stage_policy(
            InferenceStage.SEMANTIC_ROUTING_BROAD if broad
            else InferenceStage.SEMANTIC_ROUTING
        )

    def _local_compact_request(self, messages: list[dict], *, broad: bool):
        policy = self._compact_policy(broad=broad)
        return prepare_external_request(
            # Explicit limits prevent external-provider environment settings
            # from changing this local control-stage envelope.
            {"request_token_budget": policy.request_token_ceiling,
             "max_output_tokens": policy.output_token_ceiling},
            messages, self.max_new_tokens,
            default_request_budget=policy.request_token_ceiling,
        )

    def _fits_stage(self, stage: InferenceStage, system: str, user_request: str) -> bool:
        """True when the mandatory prompt plus output fits the stage and provider budgets."""
        policy = resolve_stage_policy(stage)
        limit = policy.request_token_ceiling
        if stage is InferenceStage.SEMANTIC_ROUTING_BROAD:
            limit = min(limit, selected_request_budget(selected_profile(stage=stage)))
        mandatory = estimate_messages_tokens([
            {"role": "system", "content": system},
            {"role": "user", "content": user_request},
        ])
        return mandatory + min(self.max_new_tokens, policy.output_token_ceiling) <= limit

    def _broad_compact_catalog(self, include_workflow_protocol):
        """Rebuild descriptors from the full registry, never selector content."""
        if include_workflow_protocol not in self._broad_specs:
            everything = CandidateSet(
                candidates=tuple(
                    Candidate(agent.name, tuple(agent.tools))
                    for agent in self.registry.list_agents() if agent.tools
                ),
                confidence=1.0,
            )
            specialists = build_candidate_agent_specs(everything, self.registry)
            self._broad_specs[include_workflow_protocol] = (
                specialists, self._compact_system(specialists, include_workflow_protocol)
            )
        return self._broad_specs[include_workflow_protocol]

    def _broad_selected_input(self, user_request, include_workflow_protocol):
        """Full trusted compact catalog on an explicitly selected connection."""
        specialists, system = self._broad_compact_catalog(include_workflow_protocol)
        if not self._fits_stage(InferenceStage.SEMANTIC_ROUTING_BROAD, system, user_request):
            return None
        return specialists, system, InferenceStage.SEMANTIC_ROUTING_BROAD, None

    @staticmethod
    def _record_selection(selection: CandidateSet, *, fallback: bool) -> None:
        run_graph.record("selector", candidates=selection.candidate_count, capabilities=selection.capability_count,
                         confidence=selection.confidence, widening=selection.widening_count, fallback=fallback,
                         reason=selection.reason)

    def _local_compact_input(self, user_request, *, include_workflow_protocol, full_catalog):
        """Keep local routing bounded while retaining every trusted guard."""
        if not full_catalog:
            selection = validate_candidate_set(
                self.candidate_selector.select(user_request, self.registry), self.registry,
            )
            narrowed = None
            if selection.candidates and not selection.fallback_required:
                specialists = build_candidate_agent_specs(selection, self.registry)
                system = self._compact_system(specialists, include_workflow_protocol)
                try:
                    self._local_compact_request([
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_request},
                    ], broad=False)
                except ExternalInferenceBudgetError:
                    pass  # Widen the disclosure; never truncate mandatory input.
                else:
                    narrowed = specialists, system, InferenceStage.CONTROL_ROUTING, selection
            self._record_selection(selection, fallback=narrowed is None)
            if narrowed is not None:
                return narrowed
        specialists, system = self._broad_compact_catalog(include_workflow_protocol)
        return specialists, system, InferenceStage.CONTROL_ROUTING, None

    async def _names_from_model(self, user_request, context_messages, chat_values,
                                ) -> tuple[CandidateSet | None, str | None]:
        """The standard capabilities a request means, named by the selected connection.

        The word search knows only the catalog's own words. When it cannot read
        the whole request (another language, slang, a described result), the
        connection names the capabilities first and restates the request in
        standard words. None keeps the word search's result: it knew every word,
        or the answer was unusable. An empty set is a conversation. Both are
        hints for the planner; the plan is checked as before.
        """
        selection = validate_candidate_set(self.candidate_selector.select(user_request, self.registry), self.registry)
        if selection.candidates and not selection.fallback_required and not selection.unread_words:
            return None, None
        if self._name_listing is None:
            self._name_listing = name_listing(self.registry)
        known_line = None if self.known_names is None else await read_known_names(self.known_names, user_request)
        response = await self._short_answer(
            name_messages(user_request, context_messages, self._name_listing, known_line), NAME_OUTPUT_TOKENS)
        names = None if response is None else parse_names(response, self.registry)
        known = " ".join([user_request, *(value for values in chat_values.values() for value in values)])
        meaning = None if not names else parse_meaning(response, known)
        print(f"[ROUTER] Capability names from the model count={'unusable' if names is None else len(names)} "
              f"restated={meaning is not None}")
        if names is None:
            return None, None
        return (validate_candidate_set(names_selection(names, self.registry), self.registry),
                None if meaning is None else as_written(meaning, user_request))

    async def _short_answer(self, messages: list[dict], max_new_tokens: int) -> str | None:
        """One small reading step, or None when it gave no usable text. An unreachable connection still fails."""
        connected = selected_profile(stage=InferenceStage.CANDIDATE_NARROWING) is not None
        try:
            return await self.inference.generate(
                model_key=self.model_key, messages=messages, max_new_tokens=max_new_tokens,
                priority=InferencePriority.HUB_ROUTING,
                stage=InferenceStage.CANDIDATE_NARROWING if connected else InferenceStage.CONTROL_ROUTING,
            )
        except ExternalInferenceBudgetError:
            return None
        except (ExternalProviderError, HarnessFailure) as error:
            # Still selected means no local fallback took over: the request fails as at any other step.
            if error.category in UNREACHABLE and selected_profile(stage=InferenceStage.CANDIDATE_NARROWING) is not None:
                raise
            return None

    async def choose_value(self, user_request: str, *, argument: str, description: str, offered: list[str]) -> str | None:
        """The one offered value the request means, or None. Trusted code accepts only an entry of that list."""
        try:
            response = await self._short_answer(
                choice_messages(user_request, argument=argument, description=description, offered=offered),
                CHOICE_OUTPUT_TOKENS)
        except Exception as error:  # noqa: BLE001 - the question to the user stands; nothing is chosen
            print(f"[ROUTER] Value choice failed error_type={type(error).__name__}")
            return None
        return None if response is None else parse_choice(response, offered)

    def _routing_input(self, user_request, *, repair_mode, include_workflow_protocol, full_catalog=False,
                       named: CandidateSet | None = None):
        """Route on the selected connection; the local Hub is the last resort.

        A narrowed candidate packet is preferred. When retrieval cannot narrow
        the request, the full trusted catalog goes to the selected connection
        if its budget admits it; otherwise the local control Hub routes.
        Candidate identities never replace the full registry used by semantic
        validation, approval policy or tool execution.
        """
        candidates: CandidateSet | None = None
        # A compact repair keeps the system prompt of its first routing, byte for byte: the hub reuses that prompt's
        # cached prefix, and a prompt changed near its end left ~460 tokens uncached beside a 19k-token cache, which
        # spilled the 6 GB GPU into shared memory (live 16 Dec 2026: every broad repair ran at 1.6 tokens/s, 64 s;
        # kept, 24 s). route() puts the repair's conditional-workflow ban in the trusted feedback instead. The
        # standard prompt, which the hub's trained adapters are bound to, keeps its repair form below.
        compact_protocol = include_workflow_protocol or repair_mode
        if full_catalog and selected_profile(stage=InferenceStage.SEMANTIC_ROUTING):
            # A small provider budget cannot take the full catalog; the repair
            # then keeps the existing candidate path below.
            broad = self._broad_selected_input(user_request, compact_protocol)
            if broad is not None:
                return broad
        if selected_profile(stage=InferenceStage.SEMANTIC_ROUTING):
            selection = named if named is not None else validate_candidate_set(
                self.candidate_selector.select(user_request, self.registry), self.registry
            )
            fallback = selection.fallback_required or not selection.candidates
            if not fallback:
                specialists = build_candidate_agent_specs(selection, self.registry)
                system = self._compact_system(specialists, compact_protocol)
                fallback = not self._fits_stage(InferenceStage.SEMANTIC_ROUTING, system, user_request)
                if not fallback:
                    candidates = selection
            logger.info(
                "routing_candidates candidates=%d capabilities=%d confidence=%.4f widening=%d fallback=%s",
                selection.candidate_count, selection.capability_count, selection.confidence,
                selection.widening_count, fallback,
            )
            self._record_selection(selection, fallback=fallback)
            if candidates is not None:
                return specialists, system, InferenceStage.SEMANTIC_ROUTING, candidates
            broad = self._broad_selected_input(user_request, compact_protocol)
            if broad is not None:
                return broad

        if self.router_prompt_profile == "compact":
            return self._local_compact_input(
                user_request, include_workflow_protocol=compact_protocol,
                full_catalog=full_catalog,
            )

        specialists = [build_router_semantic_agent_spec(agent) for agent in self.registry.list_agents()]
        system = self._build_system_prompt(
            repair_mode=repair_mode, include_workflow_protocol=include_workflow_protocol,
            specialists=specialists,
        )
        return specialists, system, InferenceStage.CONTROL_ROUTING, None

    def _contract_error(
        self,
        message: str,
    ) -> None:

        reject_current_hub_routing_attempt(
            message
        )

        if self.strict_contract:

            raise (
                RoutingContractError(
                    message
                )
            )

    async def route_with_repair(
        self,
        user_request: str,
        *,
        context: list[dict[str, Any]] | None = None,
        workflow_contract: RequestedWorkflowContract | None = None,
    ) -> list[
        SpecialistRequest
    ]:
        """
        Run one normal routing generation.

        If strict trusted contract validation rejects that plan,
        permit exactly one fresh repair generation.

        The repair generation receives:
            - the original user request
            - the trusted validation error
            - the generic repair protocol

        It does not receive the verbose conditional-workflow
        protocol, avoiding reinforcement of an invalid synthetic
        workflow pattern.

        The repaired plan is validated from scratch through the
        exact same trusted contract.

        No rejected plan is executed.
        """

        try:
            options = {"workflow_contract": workflow_contract} if workflow_contract is not None else {}
            plan = await self.route(user_request, context=context, **options)
            if workflow_contract is not None:
                try:
                    validate_requested_plan(
                        workflow_contract, plan, admit_requested_workflow(workflow_contract, self.registry),
                    )
                except ValueError as exc:
                    raise RoutingContractError(str(exc)) from exc
            unbound = self._unasked_missing_values(plan)
            unneeded = self._unneeded_questions(plan)
            if unbound or unneeded:
                # The plan asked nothing, yet left a required value unbound, or
                # asked although every required value was bound: a generation
                # slip, not a question for the owner. Spend the one repair on
                # it; if the repair still does it, this first plan's
                # clarification stands.
                return await self._repair_unbound(
                    user_request, context=context, options=options, workflow_contract=workflow_contract,
                    unbound=unbound, unneeded=unneeded, fallback=plan,
                )
            return plan

        except RoutingContractError as exc:
            # A requested-workflow plan is built from the reviewed contract, not
            # from model output, so a rejected one is a contract problem: a
            # repair generation cannot fix it and must not run.
            if workflow_contract is not None:
                raise
            # A requested-workflow mismatch shares the existing one-repair
            # budget. It never starts a second format-repair loop.
            if not self.strict_contract:
                raise

            print(
                "[ROUTER] Trusted contract rejected "
                "normal plan; attempting one bounded "
                f"repair generation error={exc}"
            )

            print(
                "[ROUTER] Repair prompt "
                "conditional_protocol=False"
            )
            run_graph.record("repair", reason="trusted_contract_rejected")

            plan = await self.route(
                    user_request,

                    context=context,

                    repair_mode=True,

                    include_workflow_protocol=False,

                    repair_error=(
                        str(
                            exc
                        )
                    ),

                    full_catalog=isinstance(
                        exc,
                        CandidateMissError,
                    ),
                    **options,
                )
            if workflow_contract is not None:
                try:
                    validate_requested_plan(
                        workflow_contract, plan, admit_requested_workflow(workflow_contract, self.registry),
                    )
                except ValueError as final_exc:
                    raise RoutingContractError(str(final_exc)) from final_exc
            return plan


    def _owner_hint(self, allowed, agent_name: str, disclosed: dict | None) -> str:
        """Feedback naming the trusted owner of each listed capability the chosen agent lacks.

        Live 5 Dec 2026 (8 times): the hub sent an account-state read to the access specialist and the one repair
        repeated it, because the feedback named only the agent. Names come from the registry (and the disclosed
        packet), never from model text: a capability name that no registered agent owns is not repeated.
        """
        if not isinstance(allowed, list):
            return ""
        hints = []
        for name in allowed:
            if not isinstance(name, str) or len(name) > 120:
                continue
            owners = sorted(
                agent.name for agent in self.registry.list_agents()
                if name in agent.tools and agent.name != agent_name
                and (disclosed is None or name in disclosed.get(agent.name, ()))
            )
            if owners:
                hints.append(f"{name} belongs to {' or '.join(owners)}")
        return (" " + "; ".join(hints) + ": delegate each capability to the agent that owns it.") if hints else ""

    @staticmethod
    def _unasked_missing_values(plan: list[SpecialistRequest]) -> list[str]:
        """Trusted names of required values the last plan neither bound nor asked for."""
        unbound = []
        for position, names in _CONTRACT_CLARIFIED.get():
            intent = plan[position].semantic_intent if position < len(plan) else None
            if intent is not None and names and len(intent.allowed_tools) == 1:
                unbound.extend(f"required argument {name} of {intent.allowed_tools[0]}" for name in names)
        return unbound

    @staticmethod
    def _unneeded_questions(plan: list[SpecialistRequest]) -> list[str]:
        """Trusted capability names whose intent asked although every required value was bound."""
        names = []
        for position, name in _UNNEEDED_QUESTIONS.get():
            intent = plan[position].semantic_intent if position < len(plan) else None
            if intent is not None and intent.allowed_tools == [name]:
                names.append(name)
        return names

    async def _repair_unbound(self, user_request, *, context, options, workflow_contract, unbound, fallback,
                              unneeded=()):
        """Spend the one repair on required values the plan neither bound nor asked for, and on questions
        asked although every required value was bound.

        The repaired plan passes the same contract. Only a non-empty valid plan
        replaces the first one; otherwise the first plan's clarification stands.
        """
        parts = []
        if unbound:
            parts.append(
                "The plan asked no clarification, but these values were not copied from the final user "
                "message: " + ", ".join(unbound) + ". Bind each exactly as the user wrote it; if the user "
                "did not give it, set clarification_required=true."
            )
            print(f"[ROUTER] Required value neither bound nor asked; one bounded repair count={len(unbound)}")
        if unneeded:
            parts.append(
                "The plan set clarification_required=true for " + ", ".join(unneeded) + ", but nothing is "
                "missing: every required value was copied from the final user message. Set "
                "clarification_required=false unless the final user message is ambiguous about its target; "
                "every change still waits for the owner's approval."
            )
            print(f"[ROUTER] Clarification with every required value bound; one bounded repair count={len(unneeded)}")
        feedback = " ".join(parts)
        run_graph.record("repair", reason="required_value_unbound" if unbound else "question_not_needed")
        try:
            plan = await self.route(
                user_request, context=context, repair_mode=True, include_workflow_protocol=False,
                repair_error=feedback, **options,
            )
            if workflow_contract is not None:
                validate_requested_plan(
                    workflow_contract, plan, admit_requested_workflow(workflow_contract, self.registry),
                )
        except Exception as exc:  # CancelledError is not an Exception and still propagates.
            print(f"[ROUTER] Unbound-value repair not used; the clarification stands error_type={type(exc).__name__}")
            return fallback
        return plan or fallback

    async def route(
        self,
        user_request: str,
        *,
        context: list[dict[str, Any]] | None = None,
        repair_mode: bool = False,
        include_workflow_protocol: bool = True,
        repair_error: (
            str | None
        ) = None,
        full_catalog: bool = False,
        workflow_contract: RequestedWorkflowContract | None = None,
    ) -> list[
        SpecialistRequest
    ]:

        if workflow_contract is not None:
            # A saved workflow IS the owner's reviewed plan. Build it exactly from
            # the contract and trusted capability metadata instead of asking a
            # model to re-derive it: re-derivation only lost reviewed targets or
            # operations (live 6 Dec 2026: 11 of 14 reviewed runs refused). This
            # declares scope only; every step still passes the semantic intent
            # contract, SemanticGuard, ToolGateway policy and approval.
            try:
                plan, owners = reviewed_workflow_plan(workflow_contract, self.registry)
                validate_requested_plan(workflow_contract, plan, owners)
            except ValueError as exc:
                raise RoutingContractError(str(exc)) from exc
            _CONTRACT_CLARIFIED.set(())
            _UNNEEDED_QUESTIONS.set(())
            run_graph.record("router", outcome="reviewed_workflow")
            return plan

        if not repair_mode:

            reset_hub_routing_trace()

        _CONTRACT_CLARIFIED.set(())
        _UNNEEDED_QUESTIONS.set(())
        contract_clarified_positions: list[tuple[int, tuple[str, ...]]] = []
        unneeded_question_positions: list[tuple[int, str]] = []

        # Routing must answer in JSON: earlier turns are quoted evidence, so a
        # prior prose answer cannot set this generation's reply format.
        context_messages = (
            quoted_conversation_messages(
                context,
                max_turns=24,
                withhold_passages=routing_withholds_passages(),
            )
        )

        # What this chat's saved results verified, for "it" and "that one".
        chat_values = verified_chat_values(normalize_conversation_context(context, max_turns=24))

        named, meaning = _READING.get() if repair_mode else (None, None)
        if not repair_mode:
            _READING.set((None, None))
            if _routes_on_a_connection():
                named, meaning = await self._names_from_model(user_request, context_messages, chat_values)
                _READING.set((named, meaning))
                if named is not None and not named.candidates:
                    # The model read the request against every capability and
                    # none is wanted: a conversation, as with an empty plan.
                    return []

        if workflow_contract is not None:
            owners = admit_requested_workflow(workflow_contract, self.registry)
            # Explicitly selected operations determine disclosure, not an
            # executable route. The model must still generate and validate its
            # complete plan through the same semantic contract and guards.
            candidates = validate_candidate_set(CandidateSet(
                tuple(Candidate(agent, (step.capability,))
                      for step in workflow_contract.steps
                      for agent in owners[step.capability]), confidence=1.0,
                reason="user-reviewed workflow disclosure",
            ), self.registry)
            specialists = build_candidate_agent_specs(candidates, self.registry)
            external = selected_profile(stage=InferenceStage.SEMANTIC_ROUTING) is not None
            origin_stage = InferenceStage.SEMANTIC_ROUTING if external else InferenceStage.CONTROL_ROUTING
            if external or self.router_prompt_profile == "compact":
                system_content = self._compact_system(specialists, include_workflow_protocol)
            else:
                system_content = self._build_system_prompt(
                    repair_mode=repair_mode, include_workflow_protocol=include_workflow_protocol,
                    specialists=specialists,
                )
            system_content += requested_workflow_prompt(workflow_contract)
        else:
            specialists, system_content, origin_stage, candidates = self._routing_input(
                user_request, repair_mode=repair_mode,
                include_workflow_protocol=include_workflow_protocol,
                full_catalog=full_catalog, named=named,
            )
            # A compact prompt kept its conditional-workflow section for the cached prefix (_routing_input); the
            # repair's ban on it travels in the trusted feedback. The standard repair prompt omits it itself.
            if (repair_mode and not include_workflow_protocol
                    and (origin_stage is not InferenceStage.CONTROL_ROUTING
                         or self.router_prompt_profile == "compact")):
                repair_error = ((repair_error or "").strip() + "\n" + COMPACT_REPAIR_WITHOUT_WORKFLOW).strip()

        messages = [
            {
                "role": "system",
                "content": system_content,
            },
            *context_messages,
            {
                "role": "user",
                "content": user_request,
            },
        ]
        references = reference_message(chat_values) if _routes_on_a_connection() else None
        if references is not None:
            messages.insert(1, references)
        if meaning is not None:
            messages.insert(len(messages) - 1, meaning_message(meaning))

        if (
            repair_mode
            and isinstance(
                repair_error,
                str,
            )
            and repair_error.strip()
        ):

            # Both the feedback and original request remain mandatory under
            # history trimming. The final user message is always the request.
            messages.insert(
                1,
                {
                    "role":
                        "system",

                    "content":
                        (
                            "TRUSTED VALIDATION FEEDBACK:\n"
                            + repair_error.strip()
                            + "\n\n"
                            "Recompute the routing plan from the "
                            "original request. Do not repeat the "
                            "rejected contract structure. Do not "
                            "invent replacement condition fields."
                        ),
                }
            )

        local_compact = (
            self.router_prompt_profile == "compact"
            and origin_stage is InferenceStage.CONTROL_ROUTING
        )
        output_tokens = self.max_new_tokens
        if local_compact:
            # Budget rejection is not a RoutingContractError: another model
            # generation cannot fix oversized mandatory input. Keep its count
            # metadata, and do not spend the bounded format repair on it.
            budget = self._local_compact_request(messages, broad=candidates is None)
            messages = budget.messages
            output_tokens = budget.max_output_tokens
            logger.info(
                "local_compact_routing broad=%s input_estimate=%d request_budget=%d output_cap=%d dropped_messages=%d",
                candidates is None, budget.estimated_input_tokens, budget.request_token_budget,
                output_tokens, budget.dropped_messages,
            )

        # Whether the owner's connection was selected for routing, read before the
        # generation: a local fallback during it must not change what was chosen.
        connection_selected = selected_profile(stage=InferenceStage.SEMANTIC_ROUTING) is not None

        # The local hub writes the compact plan under generation-time format rules (subagents/llm/runtime/
        # plan_constraint.py): every closer matches its container, and in the repair a read intent's list ends after
        # its first capability disclosed here (live 16 Dec 2026: 15 first plans were invalid JSON, 17 listed two or
        # more capabilities). Only the format: the plan is validated exactly as before.
        rules = (routing_plan(_capability_names(specialists), one_read=repair_mode)
                 if self.plan_constraint and local_compact else nullcontext())

        with rules:
            response = await self.inference.generate(
                model_key=self.model_key,
                messages=messages,
                max_new_tokens=output_tokens,
                priority=InferencePriority.HUB_ROUTING,
                stage=InferenceStage.REPAIR if repair_mode else origin_stage,
                repair_of=origin_stage if repair_mode else None,
            )

        logger.info(
            "routing_generation stage=%s repair=%s input_estimate=%d response_chars=%d",
            origin_stage.value, repair_mode, estimate_messages_tokens(messages), len(response),
        )

        await capture_hub_routing_generation_async(
            model_key=(
                self.model_key
            ),
            model_profile_resolver=(
                # Compact local prompts have no admitted training materializer;
                # private model/dataset jobs are excluded too. Do not hash shared
                # multi-GB checkpoints or claim standard-prompt model lineage
                # for these ineligible traces. Actual messages are still hashed.
                self.model_profile_resolver
                if (not local_compact and candidates is None
                    and not connection_selected
                    and not (execution_selection.get() or {}).get("dataset_id"))
                else None
            ),
            specialists=(
                specialists
            ),
            messages=(
                messages
            ),
            context_messages=(
                context_messages
            ),
            user_request=(
                user_request
            ),
            repair_mode=(
                repair_mode
            ),
            include_workflow_protocol=(
                include_workflow_protocol
            ),
            repair_error=(
                repair_error
            ),
            max_new_tokens=(
                output_tokens
            ),
            response=(
                response
            ),
        )

        try:

            # Only repairs with one possible result (closer order, omitted
            # constants); each is named in the trace and the log.
            parsed, format_repairs = parse_routing_plan(response, get_tool)

        except json.JSONDecodeError as exc:

            print(
                "[ROUTER] Invalid JSON "
                f"error={exc}"
            )

            self._contract_error(
                "Hub router returned invalid JSON at "
                f"line {exc.lineno}, column {exc.colno}: {exc.msg}."
            )

            return []

        if format_repairs:
            print(f"[ROUTER] Repaired plan format repairs={','.join(format_repairs)}")

        if isinstance(
            parsed,
            dict,
        ):

            set_current_hub_routing_parsed_output(
                parsed, format_repairs=format_repairs,
            )

        if not isinstance(
            parsed,
            dict,
        ):

            self._contract_error(
                "Hub router output must be a JSON object."
            )

            return []

        delegations = (
            parsed.get(
                "delegations"
            )
        )

        if not isinstance(
            delegations,
            list,
        ):

            self._contract_error(
                "Hub router output is missing a valid "
                "delegations list."
            )

            return []

        if not delegations:

            # Broad routing discloses the whole catalog, so an empty plan there
            # means "no capability needed" (conversation) exactly as with the
            # local Hub. Only a retrieved candidate packet treats an empty plan
            # as an unroutable task.
            if candidates is not None:
                # A retrieved ITSM task that the selected model cannot route
                # must not become a successful conversational completion.
                # The existing caller permits one bounded repair; a repeated
                # miss remains an explicit failure with no tool execution.
                message = (
                    "No supported action was selected from the retrieved capabilities. "
                    "Clarify the requested operation or target."
                )
                reject_current_hub_routing_attempt(message)
                raise CandidateMissError(message)

            accept_current_hub_routing_attempt(
                validated_delegation_count=0,
            )

            return []

        validated: list[
            SpecialistRequest
        ] = []

        unconditional_agents: set[
            str
        ] = set()

        conditional_agents: set[
            str
        ] = set()

        for delegation in delegations:

            if not isinstance(
                delegation,
                dict,
            ):

                self._contract_error(
                    "Hub router produced a malformed delegation."
                )

                continue

            agent_name = (
                delegation.get(
                    "agent"
                )
            )

            instructions = (
                delegation.get(
                    "instructions"
                )
            )

            if not isinstance(
                agent_name,
                str,
            ):

                self._contract_error(
                    "Hub router delegation is missing a valid "
                    "agent name."
                )

                continue

            if not isinstance(
                instructions,
                str,
            ):

                self._contract_error(
                    "Hub router delegation is missing valid "
                    "instructions."
                )

                continue

            agent_name = (
                agent_name.strip()
            )

            instructions = (
                instructions.strip()
            )

            if not agent_name:

                self._contract_error(
                    "Hub router delegation contains an empty "
                    "agent name."
                )

                continue

            if not instructions:

                self._contract_error(
                    "Hub router delegation contains empty "
                    "instructions."
                )

                continue

            if not (
                self.registry.exists(
                    agent_name
                )
            ):

                # An invented name (QA user, 5-6 Dec 2026: "network-tailnet-specialist") is repaired faster when the
                # feedback names the trusted owner of each capability it listed, as for a wrong existing agent.
                raw_intent = delegation.get("intent")
                self._contract_error(
                    "Hub router referenced an unknown "
                    f"specialist: {agent_name}"
                    + self._owner_hint(
                        raw_intent.get("allowed_tools") if isinstance(raw_intent, dict) else None,
                        agent_name,
                        None if candidates is None else {
                            item.agent_name: set(item.capability_names) for item in candidates.candidates},
                    )
                )

                continue

            agent = (
                self.registry.get(
                    agent_name
                )
            )

            if candidates is not None:
                disclosed = {item.agent_name: set(item.capability_names) for item in candidates.candidates}
                raw_intent = delegation.get("intent")
                allowed = raw_intent.get("allowed_tools") if isinstance(raw_intent, dict) else None
                if (agent_name not in disclosed or not isinstance(allowed, list)
                        or any(not isinstance(name, str) or name not in disclosed[agent_name] for name in allowed)):
                    self._contract_error("Hub router selected an undisclosed candidate capability."
                                         + self._owner_hint(allowed, agent_name, disclosed))
                    continue

            try:

                semantic_intent = (
                    parse_semantic_intent(
                        delegation.get(
                            "intent"
                        ),

                        agent=(
                            agent
                        ),

                        user_request=(
                            user_request
                        ),
                        chat_values=chat_values,
                    )
                )

            except ValueError as exc:

                print(
                    "[ROUTER] Rejected semantic intent "
                    f"agent={agent_name!r} "
                    f"error={exc}"
                )

                raw_allowed = (delegation.get("intent") or {}).get("allowed_tools") if isinstance(
                    delegation.get("intent"), dict) else None
                self._contract_error(
                    "Hub router produced an invalid semantic "
                    f"intent for specialist '{agent_name}': "
                    f"{exc}"
                    + self._owner_hint(raw_allowed, agent_name, None)
                )

                continue

            if semantic_intent is None:

                self._contract_error(
                    "Hub router omitted the semantic intent "
                    f"contract for specialist '{agent_name}'."
                )

            raw_intent = delegation.get("intent")
            # Required values the model neither bound nor asked for: the
            # contract, not the model, turned this into a question.
            left_out: tuple[str, ...] = ()
            if (semantic_intent is not None and semantic_intent.clarification_required
                    and isinstance(raw_intent, dict) and raw_intent.get("clarification_required") is not True):
                raw_arguments = raw_intent.get("allowed_arguments")
                raw_arguments = raw_arguments if isinstance(raw_arguments, dict) else {}
                # A copied placeholder ("<trusted resource identifier>", QA user
                # 5 Dec 2026) is a value left out, not a value the user gave.
                left_out = tuple(
                    name for name in semantic_intent.missing_required_arguments
                    if raw_arguments.get(name) in (None, [], {}, "") or _copied_placeholder(raw_arguments.get(name))
                )
            asked_with_nothing_missing = (
                semantic_intent is not None and semantic_intent.clarification_required
                and isinstance(raw_intent, dict) and raw_intent.get("clarification_required") is True
                and _every_required_value_bound(semantic_intent)
            )

            try:

                condition = (
                    parse_result_condition(
                        delegation.get(
                            "when"
                        ),

                        prior_delegations=(
                            validated
                        ),

                        target_intent=(
                            semantic_intent
                        ),
                    )
                )

            except ValueError as exc:

                print(
                    "[ROUTER] Rejected workflow condition "
                    f"agent={agent_name!r} "
                    f"error={exc}"
                )

                self._contract_error(
                    "Hub router produced an invalid workflow "
                    f"condition for specialist '{agent_name}': "
                    f"{exc}"
                )

                continue

            if condition is None:

                if (
                    agent_name
                    in unconditional_agents
                    or agent_name
                    in conditional_agents
                ):

                    self._contract_error(
                        "Hub router produced multiple "
                        "delegations for the same specialist "
                        "without a valid conditional workflow: "
                        f"{agent_name}"
                    )

                    continue

                unconditional_agents.add(
                    agent_name
                )

            else:

                if (
                    agent_name
                    in conditional_agents
                ):

                    self._contract_error(
                        "Hub router produced multiple "
                        "conditional delegations for the same "
                        f"specialist: {agent_name}"
                    )

                    continue

                conditional_agents.add(
                    agent_name
                )

            from agent.onboarding import parse_onboarding_dependency
            try:
                after_success_of = parse_onboarding_dependency(
                    delegation.get("after_success_of"), prior_delegations=validated,
                    target_intent=semantic_intent, condition=condition,
                )
            except ValueError as exc:
                self._contract_error(f"Invalid mutation continuation: {exc}")
                continue

            if left_out:
                contract_clarified_positions.append((len(validated), left_out))
            if asked_with_nothing_missing:
                unneeded_question_positions.append((len(validated), semantic_intent.allowed_tools[0]))

            validated.append(
                SpecialistRequest(
                    agent_name=(
                        agent_name
                    ),

                    instructions=(
                        instructions
                    ),

                    semantic_intent=(
                        semantic_intent
                    ),

                    condition=(
                        condition
                    ),
                    after_success_of=after_success_of,
                )
            )

        if (
            self.strict_contract
            and delegations
            and not validated
        ):

            self._contract_error(
                "Hub router produced no executable valid "
                "delegation from a non-empty routing result."
            )

        if workflow_contract is not None:
            try:
                validate_requested_plan(workflow_contract, validated, owners)
            except ValueError as exc:
                reject_current_hub_routing_attempt(str(exc))
                raise RoutingContractError(str(exc)) from exc

        accept_current_hub_routing_attempt(
            validated_delegation_count=(
                len(
                    validated
                )
            ),
        )

        _CONTRACT_CLARIFIED.set(tuple(contract_clarified_positions))
        _UNNEEDED_QUESTIONS.set(tuple(unneeded_question_positions))

        return validated
