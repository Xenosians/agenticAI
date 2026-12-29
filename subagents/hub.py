from config import (
    Settings,
)

from services.extensions.context import (
    specialist_runs_outbound,
)
from services.integration_readiness import (
    integration_readiness,
)

from subagents.core.definitions.loader import (
    load_agent_directory,
)

from subagents.core.definitions.registry import (
    AgentRegistry,
)

from subagents.core.orchestration.router import (
    LLMRouter,
)

from subagents.core.orchestration.orchestrator import (
    Orchestrator,
)

from subagents.core.orchestration.primary_assistant import (
    PrimaryAssistant,
)

from subagents.core.orchestration.runtime import (
    AgentRuntime,
)

from subagents.core.orchestration.target_resolution import known_machine_names
from subagents.core.orchestration.semantic_guard import (
    SemanticGuard,
)

from subagents.core.tooling.gateway import (
    ToolGateway,
)

from subagents.llm.runtime.inference import (
    InferenceEngine,
)

from subagents.llm.runtime.model_manager import (
    ModelManager,
)


def serving_promotions(settings: Settings):
    """Janus's serving overrides for specialists (learning/continual/automation/promotion.py)."""
    from learning.continual.automation.promotion import serving_promotions as overrides

    return overrides(settings)


def registered_agents(agents: list) -> list:
    """The specialists this deployment registers.

    Some exist only on the owner's own machine (owner, 6 Dec 2026: the local CLI agent is "my machine only not the
    actual janus platform"). Without the owner's switch the hub never registers them, so their tools never enter
    routing; their MCP tools refuse with not_configured as well.
    """
    from services.cli_agent import enabled as cli_agent_enabled

    owner_machine_only = {"cli-specialist": cli_agent_enabled}
    return [agent for agent in agents if agent.name not in owner_machine_only or owner_machine_only[agent.name]()]


def build_hub(
    *,
    settings: Settings,
    model_manager: ModelManager,
    inference: InferenceEngine,
    tool_gateway: ToolGateway,
    hub_fallback: bool = False,
) -> Orchestrator:
    """
    Build the Hub reasoning and specialist orchestration graph.

    Runtime ownership belongs to the composition root.

    ``hub_fallback`` (the live service only) gives a specialist one second try on the hub model when its output is
    unusable (not exactly one tool call, or a call the checks refused for a value it made up). Evaluation leaves
    it off: a candidate is scored on its own output, never rescued by the hub.

    Security boundaries:

        Hub model
            interprets user intent

        strict routing contract
            rejects malformed semantic execution plans

        SemanticGuard
            deterministically checks specialist behavior against
            structured intent + trusted capability metadata

        ToolGateway
            remains authoritative for authorization, grounding,
            approval, policy, and execution
    """

    # ============================================================
    # HUB MODEL
    # ============================================================

    # An installation may have no model of its own (empty MODEL_PROFILES): every model step then runs on the user's
    # connection. With any profile configured, a wrong or missing key is a mistake and is refused as before.
    local_models = bool(settings.model_profiles)

    if local_models and not model_manager.exists(
        settings.hub_model_key
    ):

        raise RuntimeError(
            "HUB_MODEL_KEY references "
            "an unknown or disabled "
            "model profile: "
            f"{settings.hub_model_key}"
        )

    # ============================================================
    # AGENT DEFINITIONS
    # ============================================================

    agents_dir = (
        settings.require_path(
            settings.agents_dir,
            "AGENTS_DIR",
        )
    )

    configured_agents = (
        load_agent_directory(
            agents_dir
        )
    )

    # Specialists Janus promoted itself (owner decision, 1 Dec 2026) serve with their promoted model key,
    # read from Janus's runtime serving overrides; an override naming no configured profile is ignored.
    configured_agents = serving_promotions(settings).serving_agents(
        configured_agents, known_keys=settings.model_profiles)

    enabled_agents = []

    for agent in (
        registered_agents(configured_agents)
    ):

        if not local_models:
            enabled_agents.append(agent)
            continue

        profile = (
            settings.model_profile(
                agent.model
            )
        )

        if profile is None:

            raise RuntimeError(
                f"Agent '{agent.name}' "
                "references model profile "
                f"'{agent.model}', but that "
                "profile is not configured."
            )

        if not profile.enabled:

            print(
                "[HUB] Specialist disabled "
                f"agent='{agent.name}' "
                f"model='{agent.model}'"
            )

            continue

        if not model_manager.exists(
            agent.model
        ):

            raise RuntimeError(
                f"Agent '{agent.name}' "
                "references unavailable "
                f"model '{agent.model}'."
            )

        enabled_agents.append(
            agent
        )

    # ============================================================
    # CAPABILITY SIGNATURES
    #
    # Which arguments a capability requires comes from its executable
    # signature, never from a model. The MCP server runs in its own
    # process, so the hub captures the same signatures here; without them
    # a request missing a required value would not be asked for it.
    # No provider is configured or called.
    # ============================================================

    from mcp_server import register_capability_signatures

    register_capability_signatures()

    # ============================================================
    # AGENT REGISTRY
    # ============================================================

    agent_registry = (
        AgentRegistry()
    )

    agent_registry.register_many(
        enabled_agents
    )

    # ============================================================
    # SEMANTIC GUARD
    # ============================================================

    semantic_guard = (
        SemanticGuard()
    )

    # ============================================================
    # SPECIALIST RUNTIME
    # ============================================================

    runtime = (
        AgentRuntime(
            agent_registry=(
                agent_registry
            ),

            inference=(
                inference
            ),

            tool_gateway=(
                tool_gateway
            ),

            model_profile_resolver=(
                model_manager.model_profile if local_models else None
            ),

            semantic_guard=(
                semantic_guard
            ),

            max_new_tokens=(
                settings
                .specialist_max_new_tokens
            ),
            # A read the validated contract fixes runs without a specialist
            # model step; every change still asks the model and an approval.
            determined_reads=True,
            fallback_model_key=(settings.hub_model_key if hub_fallback and local_models else None),
            specialist_constraint=settings.hub_specialist_constraint,
        )
    )

    # ============================================================
    # HUB ROUTER
    #
    # Production routing is strict:
    #
    # malformed semantic output cannot silently become ordinary
    # PrimaryAssistant conversation.
    # ============================================================

    router = (
        LLMRouter(
            router_prompt_profile=(
                model_manager.model_profile(settings.hub_model_key)
                .router_prompt_profile
                # Without a local model: the prompt every connection already gets.
                if local_models else "compact"
            ),

            registry=(
                agent_registry
            ),

            inference=(
                inference
            ),

            model_key=(
                settings
                .hub_model_key
            ),

            strict_contract=True,

            max_new_tokens=(
                settings
                .hub_router_max_new_tokens
            ),

            plan_constraint=settings.hub_plan_constraint,

            # Everyday words: "idupin wiki dong" is a machine when this account has one of that name.
            known_names=known_machine_names,

            model_profile_resolver=(
                model_manager.model_profile if local_models else None
            ),
        )
    )

    # ============================================================
    # PRIMARY ASSISTANT
    # ============================================================

    primary_assistant = (
        PrimaryAssistant(
            inference=(
                inference
            ),

            model_key=(
                settings
                .hub_model_key
            ),

            response_max_new_tokens=(
                settings
                .primary_response_max_new_tokens
            ),

            synthesis_max_new_tokens=(
                settings
                .primary_synthesis_max_new_tokens
            ),

            # The same setup rows /v1/integrations shows (configuration only).
            capabilities=lambda: integration_readiness(settings),
        )
    )

    return (
        Orchestrator(
            router=(
                router
            ),

            runtime=(
                runtime
            ),

            primary_assistant=(
                primary_assistant
            ),

            require_semantic_intent=True,

            max_parallel_specialists=settings.max_parallel_specialists,

            runs_outbound=specialist_runs_outbound,
        )
    )
