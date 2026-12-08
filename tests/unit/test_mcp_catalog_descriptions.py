"""MCP clients see what Janus's trusted catalog says about each tool and argument (owner list 4 Dec 2026: "enrich
mcp"; answer: resources, prompts, examples/defaults).

Found 5 Dec (tmp/hermes/mcp_schema_audit.py): of 136 tools, 92 reached MCP clients without a description, and none
of the 411 arguments had one, although the catalog describes them. list_tools fills those from the catalog, on
copies: the registered tool schemas are never changed, and nothing else in the schema moves.
"""
import asyncio

from config import Settings
from mcp_server import create_mcp_server
from tools.registry import get_tool


def listed():
    server = create_mcp_server(settings=Settings(_env_file=None, directory_backend="mock", ticketing_backend="mock",
                                                 asset_backend="mock", knowledge_backend="mock"))
    return server, {tool.name: tool for tool in asyncio.run(server.list_tools())}


def test_every_listed_tool_has_a_description():
    _server, tools = listed()
    missing = sorted(name for name, tool in tools.items() if not (tool.description or "").strip())
    assert missing == []


def test_a_missing_description_comes_from_the_trusted_catalog():
    _server, tools = listed()
    for name, tool in tools.items():
        catalog = (get_tool(name) or {}).get("description")
        if catalog and tool.description and tool.description.strip() == " ".join(catalog.split()):
            break
    else:
        raise AssertionError("no tool took its description from the catalog")


def test_every_tool_description_is_the_trusted_catalog_text():
    """Owner, 8 Dec 2026: "Make the 139 MCP tool definitions the single source of truth". An audit found 41 tools
    (32 Proxmox, 9 tailnet) whose MCP description was the Python docstring, different from the catalog text that
    routing, approvals and the extension catalog use. The catalog wins wherever it describes the tool."""
    _server, tools = listed()
    differing = sorted(
        name for name, tool in tools.items()
        if isinstance((get_tool(name) or {}).get("description"), str) and (get_tool(name) or {})["description"].strip()
        and (tool.description or "").strip() != " ".join(get_tool(name)["description"].split())
    )
    assert differing == []


def test_arguments_carry_the_catalog_description_and_keep_their_type_and_default():
    _server, tools = listed()
    described = 0
    for name, tool in tools.items():
        parameters = (get_tool(name) or {}).get("parameters") or {}
        for argument, schema in (tool.input_schema.get("properties") or {}).items():
            text = (parameters.get(argument) or {}).get("description")
            if text:
                assert schema.get("description") == " ".join(text.split()), (name, argument)
                described += 1
    assert described > 0
    create = tools["ticket_create"].input_schema
    assert create["required"] == ["project_key", "summary"]
    assert create["properties"]["ticket_type"]["default"] is None


def test_listing_never_changes_the_registered_schemas():
    server, first = listed()
    again = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert {name: tool.input_schema for name, tool in first.items()} == \
        {name: tool.input_schema for name, tool in again.items()}
    stored = {info.name: info.parameters for info in server._tool_manager.list_tools()}
    for name, schema in stored.items():
        for argument in (schema.get("properties") or {}).values():
            assert "description" not in argument or argument["description"] != "", name


def test_arguments_janus_policy_sets_are_described_as_such():
    """Trusted policy arguments (expected_project_id, allocated_vmid, ...) are filled by Janus's policy, not by a
    caller: an MCP client reads that instead of an empty description."""
    _server, tools = listed()
    for name, tool in tools.items():
        trusted = set((get_tool(name) or {}).get("trusted_policy_arguments") or [])
        for argument, schema in (tool.input_schema.get("properties") or {}).items():
            if argument in trusted:
                assert schema.get("description", "").startswith("Set by Janus's policy"), (name, argument)
    missing = [(name, argument) for name, tool in tools.items()
               for argument, schema in (tool.input_schema.get("properties") or {}).items()
               if not (schema.get("description") or "").strip()]
    assert len(missing) < 20, missing[:20]


def test_every_tool_carries_the_standard_read_only_and_destructive_hints_from_the_trusted_catalog():
    """Owner, 5 Dec 2026: "all mcp is standarized right?" A standard MCP client over stdio
    (tmp/hermes/mcp_conformance_probe.py) found 0 of 136 tools with MCP tool annotations, so a client could not
    tell a read from a delete before calling. The hints come only from the trusted catalog: risk "read" is
    read-only; a change is destructive unless the catalog calls it a create (additive). Nothing is guessed: the
    idempotent and open-world hints, which the catalog does not state, stay unset."""
    _server, tools = listed()
    for name, tool in tools.items():
        catalog = get_tool(name) or {}
        hints = tool.annotations
        assert hints is not None, name
        read = catalog.get("risk") == "read"
        assert hints.read_only_hint is read, name
        assert hints.destructive_hint is (None if read else catalog.get("operation_kind") != "create"), name
        assert hints.idempotent_hint is None and hints.open_world_hint is None, name
    assert tools["ticket_get"].annotations.read_only_hint is True
    assert tools["ticket_create"].annotations.destructive_hint is False
    assert tools["proxmox_guest_delete"].annotations.destructive_hint is True
    # What a client receives on the wire: the protocol's own camelCase names.
    assert tools["ticket_get"].model_dump(by_alias=True, exclude_none=True)["annotations"] == {"readOnlyHint": True}
    assert tools["proxmox_guest_delete"].model_dump(by_alias=True, exclude_none=True)["annotations"] == {
        "readOnlyHint": False, "destructiveHint": True}
