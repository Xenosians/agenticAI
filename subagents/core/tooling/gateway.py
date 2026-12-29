import re

from typing import (
    Any,
    Callable,
)

from services.extensions.diagnostics import public_failure

from tools.registry import (
    get_tool,
)

from subagents.core.definitions.types import (
    AgentDefinition,
)

from subagents.core.tooling.capabilities import (
    mistyped_argument,
    normalize_argument_values,
    trusted_argument_aliases,
)


VALID_RISKS = {
    "read",
    "low",
    "medium",
    "high",
}


def gateway_result(
    *,
    ok: bool,
    status: str,
    decision_code: str,
    **extra: Any,
) -> dict[
    str,
    Any,
]:

    return {
        "ok":
            ok,

        "status":
            status,

        "decision_code":
            decision_code,

        **extra,
    }


def identifier_appears_in_request(
    identifier: str,
    user_input: str,
) -> bool:

    if not identifier.strip():

        return False

    identifier_chars = (
        r"A-Za-z0-9._/\\-"
    )

    pattern = (
        rf"(?<![{identifier_chars}])"
        rf"{re.escape(identifier)}"
        rf"(?="
        rf"$"
        rf"|[\s,;:!?()\[\]{{}}\"'`]"
        rf"|\.(?=\s|$)"
        rf")"
    )

    return (
        re.search(
            pattern,
            user_input,
            re.IGNORECASE,
        )
        is not None
    )


def _grounded_values(
    *,
    field_name: str,
    value: Any,
) -> tuple[
    list[str] | None,
    str | None,
]:
    """
    Normalize one grounded runtime argument.

    Supported forms:

        "jdoe"

        [
            "src/app.py",
            "tests/test_app.py",
        ]

    Lists are exact collections of grounded identifiers.

    Empty lists, non-string members, empty members, and duplicate
    members fail closed.
    """

    if isinstance(
        value,
        str,
    ):

        if not value.strip():

            return (
                None,
                f"{field_name} must not be empty.",
            )

        return (
            [
                value,
            ],
            None,
        )

    # An integer identifier (a Proxmox VMID) is grounded by its exact decimal
    # text. bool is an int subclass and never an identifier.
    if type(value) is int:

        return (
            [
                str(value),
            ],
            None,
        )

    if isinstance(
        value,
        list,
    ):

        if not value:

            return (
                None,
                f"{field_name} must not be empty.",
            )

        normalized: list[str] = []

        seen: set[str] = set()

        for item in value:

            if not isinstance(
                item,
                str,
            ):

                return (
                    None,
                    (
                        f"{field_name} must contain "
                        "only strings."
                    ),
                )

            if not item.strip():

                return (
                    None,
                    (
                        f"{field_name} must not contain "
                        "empty values."
                    ),
                )

            if item in seen:

                return (
                    None,
                    (
                        f"{field_name} must not contain "
                        "duplicate values."
                    ),
                )

            seen.add(
                item
            )

            normalized.append(
                item
            )

        return (
            normalized,
            None,
        )

    return (
        None,
        (
            f"{field_name} must be a string, an integer "
            "or a list of strings."
        ),
    )


def validate_grounded_arguments(
    user_input: str,
    arguments: dict[
        str,
        Any,
    ],
    grounded_arguments: list[
        str
    ],
    *,
    aliases: (
        dict[
            str,
            dict[
                str,
                str,
            ],
        ]
        | None
    ) = None,
) -> tuple[
    bool,
    str | None,
]:
    """
    Verify model-produced semantic identifiers against the
    ORIGINAL USER REQUEST.

    Grounded values may be:

        exact scalar string

        exact list of strings

    For list-valued arguments EVERY member must independently
    appear in the original user request.

    This prevents:

        user asks:
            stage a.py and b.py

        specialist proposes:
            ["a.py", "b.py", "secret.py"]

    A trusted bounded value is also grounded when the request names
    it by one of its trusted aliases, for example the repository
    "ai" requested as "agenticaiPersonal". Aliases come only from
    trusted capability metadata and name exactly one value.

    Missing grounded fields remain allowed here because requiredness
    belongs to capability policy/schema.
    """

    trusted_aliases = (
        aliases
        or {}
    )

    for field_name in (
        grounded_arguments
    ):

        if (
            field_name
            not in arguments
        ):

            continue

        value = (
            arguments[
                field_name
            ]
        )

        (
            values,
            error,
        ) = (
            _grounded_values(
                field_name=(
                    field_name
                ),

                value=(
                    value
                ),
            )
        )

        if values is None:

            return (
                False,
                error,
            )

        field_aliases = (
            trusted_aliases.get(
                field_name,
                {},
            )
        )

        for identifier in values:

            if identifier_appears_in_request(
                identifier,
                user_input,
            ):

                continue

            if any(
                bound_value == identifier
                and identifier_appears_in_request(
                    alias,
                    user_input,
                )
                for (
                    alias,
                    bound_value,
                ) in field_aliases.items()
            ):

                continue

            return (
                False,
                (
                    "The model produced "
                    f"{field_name} value "
                    f"'{identifier}', but that "
                    "identifier does not appear "
                    "exactly in the original request."
                ),
            )

    return (
        True,
        None,
    )


def wording_appears_in_request(
    wording: str,
    user_input: str,
) -> bool:
    """
    True when the request contains these whole words in this order.

    Free text is compared as words, not as an identifier: case and the
    spacing or punctuation between words may differ ("High" in
    "high-priority"), but no word may change, appear or disappear, and a
    word never matches only part of a longer one ("print" is not "printer").
    """

    words = re.findall(r"\w+", wording.casefold())
    if not words:
        return False

    pattern = r"\W+".join(re.escape(word) for word in words)
    return re.search(rf"(?<!\w){pattern}(?!\w)", user_input.casefold()) is not None


def validate_quoted_arguments(
    user_input: str,
    arguments: dict[str, Any],
    quoted_arguments: list[str],
) -> tuple[bool, str | None]:
    """
    Verify free-text filters the model copied from the ORIGINAL USER REQUEST.

    Search words and a stated status or priority are not router-bound
    targets, so the model writes them itself. They must still be the user's
    own words: a changed word (port 8433 for port 8443) or an invented
    filter would run a different search than the one requested.

    Words are compared ignoring case and the spacing between them, as the
    provider's text search does. Omitting a quoted argument stays allowed;
    quoting is checked, not forced.
    """

    for field_name in quoted_arguments:
        if field_name not in arguments:
            continue

        value = arguments[field_name]
        if not isinstance(value, str) or not value.strip():
            return False, f"{field_name} must be non-empty text."

        if not wording_appears_in_request(value, user_input):
            return False, (
                f"The model produced {field_name} value '{value}', but those "
                "words do not appear in the original request."
            )

    return True, None


def resolve_policy_execution_arguments(
    *,
    tool_name: str,
    tool: dict[
        str,
        Any,
    ],
    original_arguments: dict[
        str,
        Any,
    ],
    policy_result: dict[
        str,
        Any,
    ],
) -> tuple[
    dict[
        str,
        Any,
    ] | None,
    str | None,
]:
    """
    Resolve optional trusted policy-derived execution arguments.

    Purpose:

        Model / user arguments
            remain exact and immutable.

        Trusted policy
            may bind additional execution-state facts needed to
            make an approval exact and replay-safe.

    Example classes of trusted bound state:

        expected version
        expected branch
        expected commit
        expected upstream

    Policy may NEVER:
        - remove a model argument;
        - change a model argument;
        - add undeclared hidden arguments.

    Additional trusted arguments must be explicitly declared by the
    capability through:

        trusted_policy_arguments = [...]

    These arguments are not part of the model-facing parameter
    schema unless separately declared there.
    """

    resolved = (
        policy_result.get(
            "execution_arguments"
        )
    )

    if resolved is None:

        return (
            dict(
                original_arguments
            ),
            None,
        )

    if not isinstance(
        resolved,
        dict,
    ):

        return (
            None,
            (
                f"Capability '{tool_name}' policy returned "
                "invalid execution_arguments."
            ),
        )

    trusted_policy_arguments = (
        tool.get(
            "trusted_policy_arguments",
            [],
        )
    )

    if not isinstance(
        trusted_policy_arguments,
        list,
    ):

        return (
            None,
            (
                f"Capability '{tool_name}' has invalid "
                "trusted_policy_arguments metadata."
            ),
        )

    trusted_names: set[str] = set()

    for item in trusted_policy_arguments:

        if (
            not isinstance(
                item,
                str,
            )
            or not item.strip()
        ):

            return (
                None,
                (
                    f"Capability '{tool_name}' has invalid "
                    "trusted policy argument metadata."
                ),
            )

        name = (
            item.strip()
        )

        if name in trusted_names:

            return (
                None,
                (
                    f"Capability '{tool_name}' contains duplicate "
                    f"trusted policy argument '{name}'."
                ),
            )

        trusted_names.add(
            name
        )

    # --------------------------------------------------------
    # All keys must themselves be valid structured names.
    # --------------------------------------------------------

    for key in resolved:

        if (
            not isinstance(
                key,
                str,
            )
            or not key.strip()
        ):

            return (
                None,
                (
                    f"Capability '{tool_name}' policy returned "
                    "an invalid execution argument name."
                ),
            )

    # --------------------------------------------------------
    # Model/user-controlled arguments are immutable.
    # --------------------------------------------------------

    for (
        argument_name,
        original_value,
    ) in original_arguments.items():

        if (
            argument_name
            not in resolved
        ):

            return (
                None,
                (
                    f"Capability '{tool_name}' policy execution "
                    f"arguments removed original argument "
                    f"'{argument_name}'."
                ),
            )

        if (
            resolved[
                argument_name
            ]
            != original_value
        ):

            return (
                None,
                (
                    f"Capability '{tool_name}' policy execution "
                    f"arguments changed original argument "
                    f"'{argument_name}'."
                ),
            )

    # --------------------------------------------------------
    # Only explicitly trusted hidden arguments may be added.
    # --------------------------------------------------------

    added_names = (
        set(
            resolved.keys()
        )
        - set(
            original_arguments.keys()
        )
    )

    unexpected_added = (
        added_names
        - trusted_names
    )

    if unexpected_added:

        return (
            None,
            (
                f"Capability '{tool_name}' policy added "
                "undeclared trusted execution arguments: "
                + ", ".join(
                    sorted(
                        unexpected_added
                    )
                )
            ),
        )

    return (
        dict(
            resolved
        ),
        None,
    )


class ToolGateway:

    def __init__(
        self,
        *,
        approval_creator: Callable,
        mcp,
        tool_lookup: Callable = (
            get_tool
        ),
        change_guard: Callable | None = None,
        changes_last_hour: Callable[[str | None], int] | None = None,
        standing_approval: Callable | None = None,
    ) -> None:

        self.tool_lookup = (
            tool_lookup
        )

        # An owner's standing authorization for a narrow class of changes (``api/ticket_queue.standing_approval``):
        # given the tool, its frozen arguments and the just-created approval, it either executes that exact
        # approval through the approval manager and returns the manager's result, or returns None to ask the owner.
        self.standing_approval = (
            standing_approval
        )

        self.approval_creator = (
            approval_creator
        )

        self.mcp = (
            mcp
        )

        # The Lua change guard (services/change_admission.admit_change) judges every change before it becomes
        # an approval, and ``changes_last_hour`` gives the account's recent change count for its hourly limit.
        self.change_guard = (
            change_guard
        )

        self.changes_last_hour = (
            changes_last_hour
        )

    async def _change_guard_refusal(
        self,
        tool_name: str,
        execution_arguments: dict[str, Any],
    ) -> dict[str, Any] | None:
        """The proposal's refusal as a gateway result, or None when the guard allows the change."""
        if self.change_guard is None:
            return None
        import asyncio

        from services.extensions.context import current_owner

        owner = current_owner()
        try:
            changes = self.changes_last_hour(owner) if self.changes_last_hour is not None else 0
            verdict = await asyncio.to_thread(self.change_guard, tool_name, dict(execution_arguments), owner=owner,
                                              phase="propose", changes_last_hour=changes)
        except Exception:  # noqa: BLE001 - a guard that cannot judge refuses
            verdict = {"allowed": False, "code": "guard_unavailable",
                       "message": "The change guard could not judge this change, so it is refused.",
                       "policy_sha256": None}
        if isinstance(verdict, dict) and verdict.get("allowed") is True:
            return None
        verdict = verdict if isinstance(verdict, dict) else {}
        return gateway_result(
            ok=False,
            status="denied",
            decision_code="change_guard_denied",
            tool=tool_name,
            error=str(verdict.get("message") or "The change guard refused this change."),
            change_guard={"code": str(verdict.get("code") or "guard_unavailable"),
                          "policy_sha256": verdict.get("policy_sha256")},
        )

    async def _standing_execution(
        self,
        tool_name: str,
        execution_arguments: dict[str, Any],
        approval: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Run a just-created approval under the owner's standing authorization, or None to ask the owner.

        The authority decides from trusted state only and executes the exact durable approval through the
        approval manager: the same execution claim, change guard, machine check and frozen arguments an owner's
        click uses. Only a confirmed success is reported as done; any other outcome is reported as refused and
        never retried, because the approval may already have been claimed.
        """
        if self.standing_approval is None:
            return None
        try:
            outcome = await self.standing_approval(tool_name, dict(execution_arguments), dict(approval))
        except Exception as exc:  # noqa: BLE001 - an authority that cannot judge never reports success
            print(f"[GATEWAY] Standing approval failed tool='{tool_name}' error={type(exc).__name__}")
            outcome = {"ok": False, "error": "Janus could not confirm this automatic step, so it is not retried."}
        if outcome is None:
            return None
        result = outcome.get("result") if isinstance(outcome, dict) else None
        if isinstance(outcome, dict) and outcome.get("ok") is True and isinstance(result, dict):
            return gateway_result(ok=True, status="success", decision_code="standing_approval", tool=tool_name,
                                  approval_id=approval.get("id"), result=result)
        error = outcome.get("error") if isinstance(outcome, dict) else None
        return gateway_result(
            ok=False,
            status="denied",
            decision_code="standing_approval_unconfirmed",
            tool=tool_name,
            approval_id=approval.get("id"),
            error=str(error or "The automatic step did not confirm its outcome; it is left for the owner."),
        )

    async def execute(
        self,
        agent: AgentDefinition,
        user_input: str,
        tool_name: str,
        arguments: dict[
            str,
            Any,
        ],
    ) -> dict[
        str,
        Any,
    ]:

        # ========================================================
        # AGENT CAPABILITY PERMISSION
        # ========================================================

        if (
            tool_name
            not in agent.tools
        ):

            return gateway_result(
                ok=False,
                status="denied",
                decision_code=(
                    "agent_tool_not_allowed"
                ),
                error=(
                    f"Agent '{agent.name}' "
                    "is not allowed to use "
                    f"tool '{tool_name}'."
                ),
            )

        # ========================================================
        # OWNER SWITCH
        # The request's owner turned this tool off for their account.
        # Refuse before grounding, policy, approval or provider.
        # ========================================================

        from services.extensions.context import disabled_tools

        if tool_name in disabled_tools.get():
            return gateway_result(
                ok=False,
                status="denied",
                decision_code="tool_disabled_by_owner",
                error=(
                    f"The tool '{tool_name}' is turned off in your MCP Tool Store. "
                    "Turn it on there to use it."
                ),
            )

        # ========================================================
        # MACHINE SETUP
        # A provider that exists only as this machine's own setup
        # serves the machine owner and the listed accounts (owner,
        # 15 Dec 2026). Refuse before grounding, policy or approval.
        # ========================================================

        from services.machine_profile import machine_profile_refusal

        machine_refusal = machine_profile_refusal(tool_name)
        if machine_refusal is not None:
            return gateway_result(
                ok=False,
                status="denied",
                decision_code="machine_profile_not_allowed",
                tool=tool_name,
                error=machine_refusal["error"],
                error_code=machine_refusal["error_code"],
            )

        # ========================================================
        # TOOL EXISTENCE
        # ========================================================

        tool = (
            self.tool_lookup(
                tool_name
            )
        )

        if tool is None:

            return gateway_result(
                ok=False,
                status="error",
                decision_code=(
                    "unknown_tool"
                ),
                error=(
                    "Unknown tool requested: "
                    f"{tool_name}"
                ),
            )

        # ========================================================
        # MODEL ARGUMENT SHAPE
        # MCP/Pydantic providers may ignore extra arguments. Reject them here
        # before policy, approval creation, or provider execution can mask an
        # invalid model proposal. Trusted policy-only arguments are added later.
        # ========================================================
        parameters = tool.get("parameters", {})
        if not isinstance(parameters, dict) or not isinstance(arguments, dict):
            return gateway_result(ok=False, status="denied",
                decision_code="invalid_argument_shape", error="Tool arguments and parameter schema must be objects.")
        unknown_arguments = set(arguments) - set(parameters)
        if unknown_arguments:
            return gateway_result(ok=False, status="denied",
                decision_code="unknown_arguments", error="Proposal contains arguments outside the trusted capability schema.")

        # Trusted spelling rules (Jira keys are upper case) apply before
        # grounding, policy, approval and the provider see the values.
        arguments = normalize_argument_values(tool, arguments)

        # ========================================================
        # USER-REQUEST GROUNDING
        # ========================================================

        grounded_arguments = (
            tool.get(
                "grounded_arguments",
                [],
            )
        )

        if not isinstance(
            grounded_arguments,
            list,
        ):

            return gateway_result(
                ok=False,
                status="error",
                decision_code=(
                    "grounding_policy_invalid"
                ),
                error=(
                    "Tool grounding policy "
                    "is invalid."
                ),
            )

        if not all(
            isinstance(
                field_name,
                str,
            )

            for field_name
            in grounded_arguments
        ):

            return gateway_result(
                ok=False,
                status="error",
                decision_code=(
                    "grounding_field_invalid"
                ),
                error=(
                    "Tool grounding fields "
                    "are invalid."
                ),
            )

        (
            valid,
            validation_error,
        ) = (
            validate_grounded_arguments(
                user_input=(
                    user_input
                ),

                arguments=(
                    arguments
                ),

                grounded_arguments=(
                    grounded_arguments
                ),

                aliases=(
                    trusted_argument_aliases(
                        tool_name,
                        tool,
                    )
                ),
            )
        )

        if not valid:

            return gateway_result(
                ok=False,
                status="denied",
                decision_code=(
                    "grounding_failed"
                ),
                error=(
                    validation_error
                ),
            )

        # ========================================================
        # REQUEST WORDING
        # Free-text filters are the user's own words, not bound targets.
        # ========================================================

        quoted_arguments = tool.get("quoted_arguments", [])
        if not isinstance(quoted_arguments, list) or not all(
            isinstance(field_name, str) for field_name in quoted_arguments
        ):
            return gateway_result(ok=False, status="error",
                decision_code="grounding_policy_invalid", error="Tool quoting policy is invalid.")

        valid, validation_error = validate_quoted_arguments(
            user_input=user_input,
            arguments=arguments,
            quoted_arguments=quoted_arguments,
        )
        if not valid:
            return gateway_result(ok=False, status="denied",
                decision_code="grounding_failed", error=validation_error)

        # ========================================================
        # EFFECTIVE TRUSTED POLICY
        # ========================================================

        effective_risk = (
            tool.get(
                "risk"
            )
        )

        requires_approval = (
            tool.get(
                "requires_approval"
            )
        )

        policy_resolver = (
            tool.get(
                "policy_resolver"
            )
        )

        execution_arguments = (
            dict(
                arguments
            )
        )

        if (
            policy_resolver
            is not None
        ):

            try:

                policy_result = (
                    policy_resolver(
                        **arguments
                    )
                )

            except TypeError as exc:

                return gateway_result(
                    ok=False,
                    status="denied",
                    decision_code=(
                        "policy_arguments_invalid"
                    ),
                    error=(
                        "Invalid arguments for "
                        f"'{tool_name}' policy: "
                        f"{exc}"
                    ),
                )

            except Exception as exc:

                print(f"[GATEWAY] Policy evaluation failed tool='{tool_name}' error={exc!r}")

                return gateway_result(
                    ok=False,
                    status="error",
                    decision_code=(
                        "policy_evaluation_error"
                    ),
                    error=public_failure("Tool policy evaluation failed", exc),
                )

            if not isinstance(
                policy_result,
                dict,
            ):

                return gateway_result(
                    ok=False,
                    status="error",
                    decision_code=(
                        "policy_result_invalid"
                    ),
                    error=(
                        "Tool policy returned an "
                        "invalid structured result."
                    ),
                )

            if not policy_result.get(
                "ok",
                False,
            ):

                return gateway_result(
                    ok=False,
                    status=(
                        policy_result.get(
                            "status",
                            "denied",
                        )
                    ),
                    decision_code=(
                        "policy_denied"
                    ),
                    tool=(
                        tool_name
                    ),
                    error=(
                        policy_result.get(
                            "error",
                            (
                                "Tool policy denied "
                                "the operation."
                            ),
                        )
                    ),
                )

            (
                execution_arguments,
                execution_arguments_error,
            ) = (
                resolve_policy_execution_arguments(
                    tool_name=(
                        tool_name
                    ),

                    tool=(
                        tool
                    ),

                    original_arguments=(
                        arguments
                    ),

                    policy_result=(
                        policy_result
                    ),
                )
            )

            if execution_arguments is None:

                return gateway_result(
                    ok=False,

                    status="error",

                    decision_code=(
                        "policy_execution_arguments_invalid"
                    ),

                    error=(
                        execution_arguments_error
                        or (
                            "Trusted policy returned invalid "
                            "execution arguments."
                        )
                    ),
                )

            effective_risk = (
                policy_result.get(
                    "risk"
                )
            )

            requires_approval = (
                policy_result.get(
                    "requires_approval"
                )
            )

        if (
            effective_risk
            not in VALID_RISKS
        ):

            return gateway_result(
                ok=False,
                status="error",
                decision_code=(
                    "risk_invalid"
                ),
                error=(
                    "Tool policy returned an "
                    "invalid risk classification."
                ),
            )

        if not isinstance(
            requires_approval,
            bool,
        ):

            return gateway_result(
                ok=False,
                status="error",
                decision_code=(
                    "approval_decision_invalid"
                ),
                error=(
                    "Tool policy returned an "
                    "invalid approval decision."
                ),
            )

        # ========================================================
        # APPROVAL REQUIRED
        # ========================================================

        if requires_approval:
            mistyped = mistyped_argument(tool, arguments)
            if mistyped is not None:
                return gateway_result(ok=False, status="denied", decision_code="invalid_argument_type",
                                      error=f"No approval was created: {mistyped}.")

            refusal = await self._change_guard_refusal(
                tool_name,
                execution_arguments,
            )

            if refusal is not None:
                return refusal

            approval = (
                self.approval_creator(
                    tool_name,
                    execution_arguments,
                    risk=(
                        effective_risk
                    ),
                )
            )

            standing = await self._standing_execution(tool_name, execution_arguments, approval)
            if standing is not None:
                return standing

            return gateway_result(
                ok=True,
                status=(
                    "approval_required"
                ),
                decision_code=(
                    "approval_required"
                ),
                tool=(
                    tool_name
                ),
                risk=(
                    effective_risk
                ),
                approval_id=(
                    approval[
                        "id"
                    ]
                ),

                approval_arguments=(
                    execution_arguments
                ),
            )

        # ========================================================
        # AUTO-APPROVED EXECUTION
        # ========================================================

        from services.job_progress import report_progress
        # Name the agent whose tool runs (display only), also when an
        # approved action runs outside his inference role.
        report_progress("executing", agent.name)

        result = (
            await self.mcp.call_tool(
                tool_name,
                execution_arguments,
            )
        )

        if not result.get(
            "ok",
            False,
        ):

            result_status = (
                result.get(
                    "status"
                )
            )

            if (
                result_status
                == "denied"
            ):

                failure_status = (
                    "denied"
                )

                decision_code = (
                    "tool_execution_denied"
                )

            else:

                failure_status = (
                    "error"
                )

                decision_code = (
                    "tool_execution_error"
                )

            # A read changes nothing, so an unconfirmed read has no effect to
            # reconcile: say so plainly. A change keeps the provider's
            # "reconcile before retrying" answer, because its effect may exist.
            error = result.get(
                "error",
                "MCP tool execution failed.",
            )
            if (
                result_status == "outcome_unknown"
                and tool.get("effect") == "read"
            ):
                error = (
                    "The read did not complete, so there is no answer. "
                    "It changed nothing; ask again to retry."
                )

            return gateway_result(
                ok=False,
                status=(
                    failure_status
                ),
                decision_code=(
                    decision_code
                ),
                tool=(
                    tool_name
                ),
                error=(
                    error
                ),
                error_code=(
                    result.get("error_code")
                    if isinstance(result.get("error_code"), str)
                    else None
                ),
            )

        # A trusted host step may add data that only the host can read for this
        # request (for example the owner's own reference passages). It runs
        # after the provider succeeded and never changes the provider's fields.
        enricher = tool.get("result_enricher")
        if enricher is not None and isinstance(result, dict):
            try:
                enriched = enricher(result, dict(execution_arguments))
            except Exception as exc:
                print(f"[GATEWAY] Result enrichment failed tool='{tool_name}' error={exc!r}")
            else:
                if isinstance(enriched, dict) and all(enriched.get(key) == value for key, value in result.items()
                                                      if key != "count"):
                    result = enriched

        return gateway_result(
            ok=True,
            status="success",
            decision_code="success",
            tool=(
                tool_name
            ),
            result=(
                result
            ),
        )
