"""MCP registration of the owner's local CLI agent (services/cli_agent.py); every call refuses unless enabled."""
from typing import Any

from mcp.server import MCPServer
from pydantic import BaseModel

from services import cli_agent


class CliLookupResult(BaseModel):
    ok: bool
    status: str
    need: str | None = None
    installed: list[dict[str, Any]] | None = None
    installable: list[dict[str, Any]] | None = None
    complete: bool | None = None
    unmatched: list[str] | None = None
    error_code: str | None = None
    error: str | None = None


class CliUsageResult(BaseModel):
    ok: bool
    status: str
    program: str | None = None
    flag: str | None = None
    text: str | None = None
    truncated: bool | None = None
    error_code: str | None = None
    error: str | None = None


class CliRunResult(BaseModel):
    ok: bool
    status: str
    program: str | None = None
    args: list[str] | None = None
    exit_code: int | None = None
    stdout: str | None = None
    stderr: str | None = None
    json_output: Any = None
    truncated: bool | None = None
    binary_output: bool | None = None
    stdout_bytes: int | None = None
    sandbox: str | None = None
    duration_ms: int | None = None
    error_code: str | None = None
    error: str | None = None


def register_cli_tools(server: MCPServer) -> None:
    """Register cli_lookup, cli_usage and cli_run. A JSON null for an optional argument behaves like an omitted one."""

    @server.tool()
    def cli_lookup(need: str) -> CliLookupResult:
        return CliLookupResult(**cli_agent.find(need))

    @server.tool()
    def cli_usage(program: str) -> CliUsageResult:
        return CliUsageResult(**cli_agent.help_text(program))

    @server.tool()
    def cli_run(program: str, args: list[str] | None = None, stdin: str | None = None,
                timeout_seconds: int | None = None) -> CliRunResult:
        result = cli_agent.run(program, args or [], stdin=stdin,
                               timeout_seconds=cli_agent.DEFAULT_TIMEOUT_SECONDS if timeout_seconds is None
                               else timeout_seconds)
        result = dict(result)
        result["json_output"] = result.pop("json", None)
        return CliRunResult(**result)
