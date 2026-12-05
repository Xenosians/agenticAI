from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from subagents.core.definitions.types import AgentDefinition, SemanticIntent
from subagents.core.orchestration.intent_contract import (
    trusted_grounded_arguments, trusted_required_arguments, trusted_tool_effect,
)
from subagents.core.tooling.capabilities import normalize_argument_values
from tools.registry import get_tool


ToolLookup = Callable[[str], dict | None]


@dataclass(frozen=True)
class SemanticBindingEvent:
    """Audit evidence for deterministic runtime rebinding."""

    argument_name: str
    action: str
    worker_value: Any
    bound_value: Any
    source: str = "trusted_semantic_contract"


@dataclass(frozen=True)
class SemanticBindingResult:
    """Arguments after deterministic binding plus audit events."""

    arguments: dict[str, Any]
    events: tuple[SemanticBindingEvent, ...]


def _parameter_expects_collection(
    *,
    tool: dict,
    argument_name: str,
) -> bool:
    """Resolve collection shape only from trusted capability metadata."""

    parameters = tool.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError(
            "Trusted capability contains invalid parameters metadata."
        )

    parameter = parameters.get(argument_name, {})
    if not isinstance(parameter, dict):
        return False

    value_type = parameter.get("type")
    if not isinstance(value_type, str):
        return False

    normalized = value_type.strip().lower().replace(" ", "")

    return (
        normalized in {"list", "array", "seq"}
        or normalized.startswith("list[")
        or normalized.startswith("array[")
        or normalized.startswith("seq[")
    )


def _parameter_expects_integer(
    *,
    tool: dict,
    argument_name: str,
) -> bool:
    """Whether trusted capability metadata declares an integer argument."""

    parameter = (tool.get("parameters") or {}).get(argument_name)
    if not isinstance(parameter, dict) or not isinstance(parameter.get("type"), str):
        return False
    return parameter["type"].strip().lower() in {"int", "integer"}


def _bound_runtime_value(
    *,
    trusted_value: str,
    expects_collection: bool,
    expects_integer: bool = False,
) -> Any:
    # Contract values are the exact request text. An integer argument (a
    # Proxmox VMID) binds as the integer that text names, but only canonical
    # decimal text converts ("0990" or "+990" stay text and the tool refuses
    # them), so the bound value always prints back as the grounded text.
    if expects_integer and trusted_value.isascii() and trusted_value.isdigit() \
            and str(int(trusted_value)) == trusted_value:
        value: Any = int(trusted_value)
    else:
        value = trusted_value
    if expects_collection:
        return [value]
    return value


def determined_read_call(
    *,
    intent: SemanticIntent | None,
    agent: AgentDefinition,
    tool_lookup: ToolLookup = get_tool,
) -> dict[str, Any] | None:
    """The one call a validated contract leaves nothing to choose about, or None.

    A read with exactly one allowed tool that the agent owns, whose every
    argument is grounded and bound by the contract (one value for a single
    argument, the exact set for a list), has nothing left for a specialist
    model to decide. Anything else, and every change, keeps the model step.
    This grants nothing: binding, SemanticGuard and ToolGateway still check
    the call exactly as they check a model's proposal.
    """
    if (intent is None or intent.clarification_required or intent.max_tool_calls != 1
            or intent.effect != "read" or len(set(intent.allowed_tools)) != 1):
        return None
    tool_name = intent.allowed_tools[0]
    tool = tool_lookup(tool_name)
    owned = {name.strip() for name in agent.tools if isinstance(name, str)}
    if (tool is None or tool_name not in owned or tool_name in intent.forbidden_tools
            or tool.get("requires_approval") is not False):
        return None
    parameters = tool.get("parameters") or {}
    try:
        if (trusted_tool_effect(tool) != "read" or not isinstance(parameters, dict)
                or set(parameters) - set(trusted_grounded_arguments(tool_name=tool_name, tool=tool))):
            return None
    except ValueError:
        return None
    bound = {name for name, values in intent.allowed_arguments.items() if values}
    if bound - set(parameters):
        return None
    arguments: dict[str, Any] = {}
    for name in parameters:
        values = intent.allowed_arguments.get(name) or []
        forbidden = intent.forbidden_arguments.get(name) or []
        if (not values or len(set(values)) != len(values) or any(value in forbidden for value in values)
                or not all(isinstance(value, str) and value and value == value.strip() for value in values)):
            return None
        if _parameter_expects_collection(tool=tool, argument_name=name):
            arguments[name] = list(values)
        elif len(values) == 1:
            arguments[name] = _bound_runtime_value(
                trusted_value=values[0], expects_collection=False,
                expects_integer=_parameter_expects_integer(tool=tool, argument_name=name))
        else:
            return None
    return {"name": tool_name, "arguments": arguments}


def _optional_argument(tool_name: str, tool: dict, argument_name: str) -> bool:
    try:
        return argument_name not in trusted_required_arguments(tool_name=tool_name, tool=tool)
    except ValueError:
        return False  # incomplete metadata: SemanticGuard decides, as before


def _absent_from(text: str, value: Any) -> bool:
    """True when no part of a proposed string value occurs in the request text (case-insensitive)."""
    values = value if isinstance(value, list) else [value]
    if not values or not all(isinstance(item, str) and item.strip() for item in values):
        return False
    folded = text.casefold()
    return all(item.strip().casefold() not in folded for item in values)


def bind_authoritative_grounded_arguments(
    *,
    intent: SemanticIntent,
    tool_name: str,
    arguments: dict[
        str,
        Any,
    ],
    tool_lookup: ToolLookup = get_tool,
    request_text: str | None = None,
) -> SemanticBindingResult:
    """
    Apply deterministic authority-preserving binding to one worker
    proposal.

    Model output is a proposal, never authorization.

    Generic rules:

    1. Only trusted capability grounded_arguments participate.

    2. No trusted semantic value:
       - invent nothing;
       - leave worker value visible;
       - SemanticGuard may reject it as unbound.

    3. Exactly one trusted semantic value:
       - if worker proposes an explicitly forbidden value, preserve it
         so SemanticGuard can reject the exclusion;
       - otherwise insert/restore the trusted semantic value.

    4. Multiple trusted semantic values:
       - do not guess;
       - leave proposal unchanged for SemanticGuard.

    5. Non-grounded / derived arguments are never rewritten here.

    This narrows model freedom. It never widens user authority.
    """

    if not isinstance(
        arguments,
        dict,
    ):

        raise ValueError(
            "Specialist arguments must be an object "
            "before semantic binding."
        )

    tool = (
        tool_lookup(
            tool_name
        )
    )

    if tool is None:

        raise ValueError(
            f"Unknown trusted capability: {tool_name}"
        )

    grounded_arguments = (
        trusted_grounded_arguments(
            tool_name=(
                tool_name
            ),

            tool=(
                tool
            ),
        )
    )

    # Trusted spelling rules (Jira keys are upper case) apply to the
    # worker proposal first, so "sup-11" and "SUP-11" bind alike.
    rebound = (
        normalize_argument_values(
            tool,
            arguments,
        )
    )

    events: list[
        SemanticBindingEvent
    ] = []

    for argument_name in (
        grounded_arguments
    ):

        allowed_values = (
            intent
            .allowed_arguments
            .get(
                argument_name
            )
        )

        # --------------------------------------------------------
        # NO BINDING
        #
        # Runtime must not manufacture a semantic target.
        # --------------------------------------------------------

        if not allowed_values:

            # The capability's declared default is what the executable
            # applies when the argument is omitted, so proposing it names
            # no target. Dropping it grants nothing beyond omission.
            parameter = (tool.get("parameters") or {}).get(argument_name)
            if (
                argument_name in rebound
                and isinstance(parameter, dict)
                and "default" in parameter
                and rebound[argument_name] == parameter["default"]
            ):
                events.append(
                    SemanticBindingEvent(
                        argument_name=argument_name,
                        action="defaulted",
                        worker_value=rebound.pop(argument_name),
                        bound_value=None,
                        source="capability_default",
                    )
                )

            # An OPTIONAL grounded filter of a READ that the plan never bound and
            # whose value the user never wrote (live 5 Dec 2026: jira_project_list
            # query='jira_project_list', the capability's own name). The worker
            # invented it; dropping it gives back the read the user asked for and
            # names no target. A value found in the request (the user may have
            # meant it), a required argument, or any argument of a change is
            # still left for SemanticGuard, exactly as before.
            elif (
                request_text is not None
                and argument_name in rebound
                and trusted_tool_effect(tool) == "read"
                and _optional_argument(tool_name, tool, argument_name)
                and _absent_from(request_text, rebound[argument_name])
            ):
                events.append(
                    SemanticBindingEvent(
                        argument_name=argument_name,
                        action="dropped_unbound_filter",
                        worker_value=rebound.pop(argument_name),
                        bound_value=None,
                    )
                )

            continue

        # --------------------------------------------------------
        # AMBIGUOUS / MULTI-VALUE BINDING
        #
        # Generic code cannot safely infer whether this means:
        #
        #   - choose one target
        #   - preserve a collection
        #   - operate over multiple targets
        #
        # Leave it to the existing semantic contract / guard.
        # --------------------------------------------------------

        if (
            len(
                allowed_values
            )
            != 1
        ):

            continue

        trusted_value = (
            allowed_values[
                0
            ]
        )

        if (
            not isinstance(
                trusted_value,
                str,
            )
            or not trusted_value
            or trusted_value
            != trusted_value.strip()
        ):

            raise ValueError(
                "Semantic contract contains an invalid "
                "grounded value."
            )

        expects_collection = (
            _parameter_expects_collection(
                tool=(
                    tool
                ),

                argument_name=(
                    argument_name
                ),
            )
        )

        bound_value = (
            _bound_runtime_value(
                trusted_value=(
                    trusted_value
                ),

                expects_collection=(
                    expects_collection
                ),

                expects_integer=(
                    _parameter_expects_integer(
                        tool=tool,
                        argument_name=argument_name,
                    )
                ),
            )
        )

        worker_present = (
            argument_name
            in arguments
        )

        worker_value = (
            arguments.get(
                argument_name
            )
        )

        forbidden_values = (
            intent
            .forbidden_arguments
            .get(
                argument_name,
                [],
            )
        )

        # --------------------------------------------------------
        # EXPLICIT EXCLUSIONS HAVE PRECEDENCE OVER AUTO-REPAIR
        #
        # If the specialist actually proposes a forbidden target,
        # keep that exact proposal intact.
        #
        # SemanticGuard must see it and reject it.
        # --------------------------------------------------------

        worker_proposes_forbidden = False

        if isinstance(
            worker_value,
            str,
        ):

            worker_proposes_forbidden = (
                worker_value
                in forbidden_values
            )

        elif type(worker_value) is int:

            worker_proposes_forbidden = (
                str(worker_value)
                in forbidden_values
            )

        elif isinstance(
            worker_value,
            list,
        ):

            worker_proposes_forbidden = any(
                (
                    isinstance(
                        item,
                        str,
                    )
                    and item
                    in forbidden_values
                )

                for item
                in worker_value
            )

        if worker_proposes_forbidden:

            continue

        # --------------------------------------------------------
        # ALREADY CORRECT
        # --------------------------------------------------------

        if (
            worker_value
            == bound_value
        ):

            continue

        # --------------------------------------------------------
        # ORDINARY MODEL DRIFT
        #
        # There is exactly one trusted semantic target and the
        # worker did not explicitly violate an exclusion.
        #
        # Runtime owns the authority-bearing value.
        # --------------------------------------------------------

        rebound[
            argument_name
        ] = (
            bound_value
        )

        events.append(
            SemanticBindingEvent(
                argument_name=(
                    argument_name
                ),

                action=(
                    "rebound"
                    if worker_present
                    else "inserted"
                ),

                worker_value=(
                    worker_value
                ),

                bound_value=(
                    bound_value
                ),
            )
        )

    # ------------------------------------------------------------
    # STRAY DUPLICATES (owner, 5 Dec 2026: "... but aren't that strict")
    #
    # A key the capability does not declare, whose value is exactly a
    # value this binding holds for a grounded argument, only repeats the
    # trusted target under a wrong name (live: group_members
    # {'argument_name': 'vpn'} beside the bound group='vpn'). Dropping it
    # changes nothing that runs; refusing it failed the whole request.
    # Any other undeclared key is left for the gateway to refuse.
    # ------------------------------------------------------------

    declared = set((tool.get("parameters") or {}))
    bound_values = [
        rebound[name] for name in grounded_arguments
        if name in rebound and name in declared
    ]
    for name in [key for key in rebound if key not in declared]:
        stray = rebound[name]
        if any(stray == value for value in bound_values):
            events.append(
                SemanticBindingEvent(
                    argument_name=name,
                    action="dropped_duplicate",
                    worker_value=rebound.pop(name),
                    bound_value=None,
                )
            )

    return (
        SemanticBindingResult(
            arguments=(
                rebound
            ),

            events=(
                tuple(
                    events
                )
            ),
        )
    )
