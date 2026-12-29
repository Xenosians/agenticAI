"""Text arguments reach a tool as the caller wrote them (live 6 Dec 2026).

The MCP SDK JSON-decodes a string argument whenever the parameter's annotation is not exactly ``str``. A
``str | None`` parameter given text that happens to be JSON (a CLI run's stdin '{"name": "alpha"}', a comment
'[1, 2]') reached validation as a dict or list and was refused: the live jq run failed with "The MCP tool outcome
could not be confirmed". Text stays text; a list or object parameter still accepts a JSON-encoded string.
"""
from __future__ import annotations

import asyncio

import pytest

from tools import runtime_schema
from tools.runtime_schema import ContractAwareMCPServer


@pytest.fixture(autouse=True)
def own_schemas(monkeypatch):
    # The server below registers its `echo` for the whole process: a later test then found a tool nobody declared.
    monkeypatch.setattr(runtime_schema, "_SCHEMAS", {})


def _server():
    server = ContractAwareMCPServer("text-fixture")

    @server.tool()
    def echo(text: str | None = None, items: list[str] | None = None, plain: str = "") -> dict[str, object]:
        return {"text": text, "items": items, "plain": plain}

    return server


def _call(arguments: dict) -> dict:
    async def run():
        return await _server().call_tool("echo", arguments)

    result = asyncio.run(run())
    structured = result[1] if isinstance(result, tuple) else getattr(result, "structured_content", None)
    return structured.get("result", structured) if isinstance(structured, dict) else structured


def test_json_looking_text_given_to_an_optional_text_parameter_stays_text(monkeypatch):
    monkeypatch.setenv("ITSM_LUA_ADAPTER_FILE", "")
    assert _call({"text": '{"name": "alpha"}'})["text"] == '{"name": "alpha"}'
    assert _call({"text": "[1, 2]"})["text"] == "[1, 2]"
    assert _call({"plain": '{"a": 1}'})["plain"] == '{"a": 1}'


def test_a_list_parameter_still_accepts_a_json_encoded_list(monkeypatch):
    monkeypatch.setenv("ITSM_LUA_ADAPTER_FILE", "")
    assert _call({"items": '["a", "b"]'})["items"] == ["a", "b"]
    assert _call({"items": ["c"]})["items"] == ["c"]
