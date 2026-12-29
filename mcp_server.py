from typing import (
    Any,
)

from pydantic import (
    BaseModel,
)

from mcp.server import (
    MCPServer,
)

from tools.runtime_schema import (
    ContractAwareMCPServer,
)

from config import (
    Settings,
)

from services.atlassian import (
    build_atlassian_admin_service,
)

from services.assets import (
    AssetMutationService,
    AssetService,
    build_asset_mutation_service,
    build_asset_service,
)

from services.directory import (
    AccessMutationService,
    AccountCreationService,
    AccountLifecycleService,
    DirectoryService,
    build_access_mutation_service,
    build_account_creation_service,
    build_account_lifecycle_service,
    build_directory_service,
)

from services.credentials import (
    build_credential_store,
)
from services.directory.password_reset import build_password_reset_service

from services.jira import (
    build_jira_project_mutation_service,
    build_jira_project_read_service,
)


from services.knowledge import (
    KnowledgeService,
    build_knowledge_service,
)

from services.process_runner import (
    run_process,
)

from services.integration_readiness import integration_readiness
from tools.unconfigured_providers import UnconfiguredProvider, unconfigured_providers
from services.openwrt import build_openwrt_service
from services.provider_links import owner_proxmox_service, owner_tailnet_service, service_for_request
from services.dns_integrity import build_dns_integrity_service
from services.mailbox import MaddyMailboxService
from tools.networking.mcp import register_networking_tools
from tools.proxmox.mcp import register_proxmox_tools
from tools.directory.mcp import register_directory_tools
from tools.operations.mcp import register_operations_tools
from tools.servicedesk.mcp import register_service_desk_tools
from tools.mailbox.mcp import register_mailbox_tools

from services.ticketing import (
    TicketMutationService,
    TicketService,
    build_ticket_mutation_service,
    build_request_scoped_ticket_service,
    build_ticket_service,
)

from tools.access.mcp import (
    register_access_mutation_tools,
)

from tools.atlassian.mcp import (
    register_atlassian_tools,
)

from tools.account.mcp import (
    register_account_lifecycle_tools,
)

from tools.assets.mcp import (
    register_asset_tools,
)

from tools.developer.mcp import (
    register_developer_tools,
)

from tools.cli.mcp import register_cli_tools

from tools.git.mcp import (
    register_git_tools,
)

from tools.jira.mcp import (
    register_jira_project_tools,
)


from tools.knowledge.mcp import (
    register_knowledge_tools,
)

from tools.ticketing.mcp import (
    register_ticketing_tools,
)

from tools.capability_contract import (
    validate_capability_registry,
)

from tools.registry import (
    TOOLS as CAPABILITY_CATALOG,
)

from tools.workspace import (
    workspace_mkdir
    as run_workspace_mkdir,

    workspace_read_text
    as run_workspace_read_text,
)

from tools.workspace.discovery import (
    workspace_file_info
    as run_workspace_file_info,

    workspace_list
    as run_workspace_list,

    workspace_search
    as run_workspace_search,
)


class AccountStatusResult(
    BaseModel
):
    ok: bool
    user_id: str | None = None
    enabled: bool | None = None
    locked: bool | None = None
    error: str | None = None


class AccessCheckResult(
    BaseModel
):
    ok: bool
    user_id: str | None = None
    resource: str | None = None
    has_access: bool | None = None
    error: str | None = None


class MutationResult(
    BaseModel
):
    ok: bool
    status: str
    changed: bool | None = None
    mutation_performed: bool | None = None
    verification_ok: bool | None = None
    retry_safe: bool | None = None
    user_id: str | None = None
    password_reset_count: int | None = None
    message: str | None = None
    error: str | None = None


class ProcessExecResult(
    BaseModel
):
    ok: bool
    status: str
    executable: str | None = None
    args: list[str] | None = None
    cwd: str | None = None
    exit_code: int | None = None
    stdout: str | None = None
    stderr: str | None = None
    timed_out: bool | None = None
    duration_ms: int | None = None
    error: str | None = None


class WorkspaceReadTextResult(
    BaseModel
):
    ok: bool
    status: str

    repository: (
        str
        | None
    ) = None
    path: str | None = None
    content: str | None = None
    truncated: bool | None = None
    error: str | None = None


class WorkspaceListResult(
    BaseModel
):
    ok: bool
    status: str

    repository: (
        str
        | None
    ) = None
    path: str | None = None

    entries: (
        list[
            dict[
                str,
                Any,
            ]
        ]
        | None
    ) = None

    truncated: bool | None = None
    error: str | None = None


class WorkspaceSearchResult(
    BaseModel
):
    ok: bool
    status: str

    repository: (
        str
        | None
    ) = None
    query: str | None = None
    path: str | None = None

    matches: (
        list[
            dict[
                str,
                Any,
            ]
        ]
        | None
    ) = None

    files_scanned: int | None = None
    truncated: bool | None = None
    error: str | None = None


class WorkspaceFileInfoResult(
    BaseModel
):
    ok: bool
    status: str

    repository: (
        str
        | None
    ) = None
    path: str | None = None
    name: str | None = None
    type: str | None = None
    size_bytes: int | None = None
    suffix: str | None = None
    readable_text: bool | None = None
    error: str | None = None


def create_mcp_server(
    *,
    settings: Settings | None = None,

    directory: (
        DirectoryService | None
    ) = None,

    account_lifecycle: (
        AccountLifecycleService | None
    ) = None,

    account_creation: (
        AccountCreationService | None
    ) = None,

    mailbox: MaddyMailboxService | None = None,

    access_mutations: (
        AccessMutationService | None
    ) = None,

    assets: (
        AssetService | None
    ) = None,

    asset_mutations: (
        AssetMutationService | None
    ) = None,

    knowledge: (
        KnowledgeService | None
    ) = None,

    ticketing: (
        TicketService | None
    ) = None,

    ticket_mutations: (
        TicketMutationService | None
    ) = None,
) -> MCPServer:

    runtime_settings = (
        settings
        if settings is not None
        else Settings()
    )

    # A provider nobody has chosen yet never becomes a simulated one: its tools stay registered and answer that it
    # is not set up.
    unchosen = unconfigured_providers(runtime_settings, given={
        "directory": directory, "ticketing": ticketing, "assets": assets, "knowledge": knowledge,
    })

    def provider(family, given, build):
        if given is not None:
            return given
        return unchosen[family] if family in unchosen else build(runtime_settings)

    def built_on(source, build, *more):
        """A service that works on a provider; one that is not set up stands in for the service too."""
        return source if isinstance(source, UnconfiguredProvider) else build(source, *more)

    directory_service = provider("directory", directory, build_directory_service)

    account_lifecycle_service = (
        account_lifecycle
        if account_lifecycle
        is not None
        else built_on(
            directory_service,
            build_account_lifecycle_service,
        )
    )

    credential_store = (
        build_credential_store(
            runtime_settings
        )
    )

    account_creation_service = (
        account_creation
        if account_creation is not None
        else built_on(
            directory_service,
            build_account_creation_service,
            credential_store,
            runtime_settings,
        )
    )

    access_mutation_service = (
        access_mutations
        if access_mutations
        is not None
        else built_on(
            directory_service,
            build_access_mutation_service,
        )
    )

    asset_service = provider("assets", assets, build_asset_service)

    asset_mutation_service = (
        asset_mutations
        if asset_mutations
        is not None
        else built_on(
            asset_service,
            build_asset_mutation_service,
        )
    )

    knowledge_service = provider("knowledge", knowledge, build_knowledge_service)

    jira_project_service = (
        build_jira_project_read_service(
            runtime_settings
        )
    )

    jira_project_mutation_service = (
        build_jira_project_mutation_service(
            runtime_settings
        )
    )

    ticket_service = provider("ticketing", ticketing, build_request_scoped_ticket_service)

    ticket_mutation_service = (
        ticket_mutations
        if ticket_mutations
        is not None
        else built_on(
            ticket_service,
            build_ticket_mutation_service,
        )
    )

    server = (
        ContractAwareMCPServer(
            "ITSM Tools"
        )
    )
    server.unconfigured_tools = {
        capability: missing for missing in unchosen.values() for capability in missing.capabilities
    }

    # ============================================================
    # DIRECTORY / IDENTITY
    # ============================================================

    @server.tool()
    def account_status(
        user_id: str,
    ) -> AccountStatusResult:

        return (
            AccountStatusResult(
                **directory_service
                .account_status(
                    user_id
                )
            )
        )

    register_account_lifecycle_tools(
        server,
        account_lifecycle_service,
        account_creation_service,
        built_on(
            directory_service,
            build_password_reset_service,
            credential_store,
            runtime_settings,
        ),
    )
    register_mailbox_tools(server, mailbox or MaddyMailboxService(runtime_settings))

    @server.tool()
    def check_access(
        user_id: str,
        resource: str,
    ) -> AccessCheckResult:

        return (
            AccessCheckResult(
                **directory_service
                .check_access(
                    user_id,
                    resource,
                )
            )
        )

    register_access_mutation_tools(
        server,
        access_mutation_service,
    )

    @server.tool()
    def unlock_user(
        user_id: str,
    ) -> MutationResult:

        return (
            MutationResult(
                **directory_service
                .unlock_user(
                    user_id
                )
            )
        )

    # ============================================================
    # ATLASSIAN ADMIN — READ ONLY
    # ============================================================

    register_atlassian_tools(
        server,
        build_atlassian_admin_service(
            runtime_settings
        ),
    )

    # ============================================================
    # ASSET / DEVICE INVENTORY
    # ============================================================

    register_asset_tools(
        server,
        asset_service,
        asset_mutation_service,
    )

    # ============================================================
    # KNOWLEDGE / RUNBOOK
    # ============================================================

    register_knowledge_tools(
        server,
        knowledge_service,
    )

    # ============================================================
    # GENERIC PROCESS
    # ============================================================

    @server.tool()
    def process_exec(
        executable: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        timeout_seconds: int = 10,
    ) -> ProcessExecResult:

        return (
            ProcessExecResult(
                **run_process(
                    executable=(
                        executable
                    ),

                    args=(
                        args
                    ),

                    cwd=(
                        cwd
                    ),

                    timeout_seconds=(
                        timeout_seconds
                    ),
                )
            )
        )

    # ============================================================
    # WORKSPACE
    # ============================================================

    @server.tool()
    def workspace_mkdir(
        directory_name: str,
        cwd: str | None = None,
        timeout_seconds: int = 10,
    ) -> ProcessExecResult:

        return (
            ProcessExecResult(
                **run_workspace_mkdir(
                    directory_name=(
                        directory_name
                    ),

                    cwd=(
                        cwd
                    ),

                    timeout_seconds=(
                        timeout_seconds
                    ),
                )
            )
        )

    @server.tool()
    def workspace_read_text(
        relative_path: str,
        repository: (
            str
            | None
        ) = None,
    ) -> WorkspaceReadTextResult:

        return (
            WorkspaceReadTextResult(
                **run_workspace_read_text(
                    relative_path=(
                        relative_path
                    ),

                    repository=(
                        repository
                    ),
                )
            )
        )

    @server.tool()
    def workspace_list(
        relative_path: str = ".",
        repository: (
            str
            | None
        ) = None,
    ) -> WorkspaceListResult:

        return (
            WorkspaceListResult(
                **run_workspace_list(
                    relative_path=(
                        relative_path
                    ),

                    repository=(
                        repository
                    ),
                )
            )
        )

    @server.tool()
    def workspace_search(
        query: str,
        relative_path: str = ".",
        repository: (
            str
            | None
        ) = None,
    ) -> WorkspaceSearchResult:

        return (
            WorkspaceSearchResult(
                **run_workspace_search(
                    query=(
                        query
                    ),

                    relative_path=(
                        relative_path
                    ),

                    repository=(
                        repository
                    ),
                )
            )
        )

    @server.tool()
    def workspace_file_info(
        relative_path: str,
        repository: (
            str
            | None
        ) = None,
    ) -> WorkspaceFileInfoResult:

        return (
            WorkspaceFileInfoResult(
                **run_workspace_file_info(
                    relative_path=(
                        relative_path
                    ),

                    repository=(
                        repository
                    ),
                )
            )
        )

    # ============================================================
    # GIT — READ ONLY
    # ============================================================

    register_git_tools(
        server
    )

    # ============================================================
    # JIRA PROJECT ADMINISTRATION — READ ONLY
    # ============================================================

    register_jira_project_tools(
        server,
        jira_project_service,
        jira_project_mutation_service,
    )

    # ============================================================
    # TICKETING
    # ============================================================

    register_ticketing_tools(
        server,
        ticket_service,
        ticket_mutation_service,
    )

    # Read-only resources (a ticket, an IT asset, a built-in skill) and the
    # two ticket prompts (owner decision, 4 December 2026).
    from tools.mcp_resources import register_resources_and_prompts

    register_resources_and_prompts(server, ticket_service, asset_service)

    # ============================================================
    # NETWORKING (OpenWrt, read only)
    # ============================================================

    # Setting names a provider still needs, so its reads can say what is missing.
    missing_settings = {row["id"]: row["missing"] for row in integration_readiness(runtime_settings)}

    # Proxmox and Tailscale belong to the account a call serves (owner
    # decision, 17 November): each call builds that account's client (its own
    # link, else this machine's default) and closes it afterwards.
    proxmox_for_request = service_for_request(lambda: owner_proxmox_service(runtime_settings))
    tailnet_for_request = service_for_request(lambda: owner_tailnet_service(runtime_settings))
    register_networking_tools(server, build_openwrt_service(runtime_settings),
                              dns_check=build_dns_integrity_service(runtime_settings),
                              missing_settings=missing_settings,
                              tailnet_for_request=tailnet_for_request,
                              proxmox_for_request=proxmox_for_request)

    # ============================================================
    # PROXMOX VE (reads + approval-gated guest power actions)
    # ============================================================

    register_proxmox_tools(server, for_request=proxmox_for_request)

    # ============================================================
    # DIRECTORY READS
    # ============================================================

    register_directory_tools(server, directory_service)

    # ============================================================
    # OPERATIONS (containers, service health, notifications)
    # ============================================================

    register_operations_tools(server, runtime_settings)

    # ============================================================
    # SERVICE DESK (Jira Service Management)
    # ============================================================

    register_service_desk_tools(server, runtime_settings)

    # ============================================================
    # GOVERNED DEVELOPER CAPABILITIES
    # ============================================================

    register_developer_tools(
        server
    )

    # ============================================================
    # LOCAL CLI AGENT (owner machine only; refuses unless enabled)
    # ============================================================

    register_cli_tools(server)

    # Fail closed if the model-facing catalog disagrees with the
    # actual executable function signatures.
    validate_capability_registry(
        CAPABILITY_CATALOG,
        require_runtime_schema=True,
    )

    return (
        server
    )


class _SignatureSettings(Settings):
    """Explicit metadata fixtures; ignore deployment/environment providers."""

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                   dotenv_settings, file_secret_settings):
        return (init_settings,)


def register_capability_signatures() -> None:
    """Capture actual callable schemas without loading a deployment.

    Explicit in-memory providers supply registration dependencies only. The
    server is discarded: no transport, tool call, provider result or acceptance
    evidence is produced. In an ordinary start, a provider nobody has chosen answers
    "not configured"; a simulated one is only ever a deliberate choice.
    """
    create_mcp_server(settings=_SignatureSettings(
        _env_file=None, directory_backend="mock", ticketing_backend="mock",
        asset_backend="mock", knowledge_backend="mock",
    ))


def main() -> None:
    from config.settings import export_process_env_from_dotenv
    export_process_env_from_dotenv()
    create_mcp_server().run()


if __name__ == "__main__":
    main()
