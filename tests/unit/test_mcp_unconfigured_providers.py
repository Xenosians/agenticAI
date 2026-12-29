"""A provider nobody has chosen yet: the tool server starts, and its tools answer that it is not set up
(provider-agnostic handoff, 11 and 14.1; found 29 Dec 2026: without DIRECTORY_BACKEND the AI service did not start).

They never run on a simulated provider: that still needs an explicit choice (config/test_provider_opt_in.py).
"""
import asyncio

import pytest

from agent.mcp_client import Client
from mcp_server import _SignatureSettings, create_mcp_server
from services.directory import MockDirectoryService
from tools.registry import TOOLS


@pytest.fixture(autouse=True)
def own_signatures(monkeypatch):
    from tools import runtime_schema

    monkeypatch.setattr(runtime_schema, "_SCHEMAS", {})


def _server(**given):
    return create_mcp_server(settings=_SignatureSettings(_env_file=None), **given)


def _with_client(server, ask):
    async def run():
        async with Client(server) as client:
            return await ask(client)

    return asyncio.run(run())


def _call(server, tool, arguments):
    return _with_client(server, lambda client: client.call_tool(tool, arguments)).structured_content


@pytest.mark.parametrize("tool,arguments,setting", [
    ("account_status", {"user_id": "alice"}, "DIRECTORY_BACKEND"),
    ("unlock_user", {"user_id": "alice"}, "DIRECTORY_BACKEND"),
    ("user_groups", {"user_id": "alice"}, "DIRECTORY_BACKEND"),
    ("ticket_get", {"ticket_key": "SUP-1"}, "TICKETING_BACKEND"),
    ("asset_get", {"asset_id": "LAP-001"}, "ASSET_BACKEND"),
    ("knowledge_search", {"query": "vpn"}, "KNOWLEDGE_BACKEND"),
])
def test_a_tool_of_an_unchosen_provider_says_what_is_missing(tool, arguments, setting):
    answer = _call(_server(), tool, arguments)
    assert answer["ok"] is False
    assert "is not set up on this Janus host" in answer["error"] and setting in answer["error"]


def test_every_tool_is_still_listed():
    listed = _with_client(_server(), lambda client: client.list_tools())
    assert set(TOOLS) <= {tool.name for tool in listed.tools}


def test_a_provider_given_to_the_server_is_used():
    answer = _call(_server(directory=MockDirectoryService()), "account_status", {"user_id": "alice"})
    assert "is not set up" not in (answer.get("error") or "")
