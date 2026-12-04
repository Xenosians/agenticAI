"""Empty values (owner decision, 4 Dec 2026, ~12:52 WIB, verbatim choice: "Optional value: a default from the
tool's own schema, filled in by code (always valid JSON). Required value: Janus asks and offers 'fill it in for me'.
... What to act on (which user, VM or node) is never made up: it comes from you or a live lookup").

A small worker model writes an optional value it was not given as null, "", [] or {}. Trusted code decides: an
empty optional takes the schema's default or is left out; a required or target value is never invented."""
import asyncio

from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentDefinition, AgentTask, SemanticIntent
from subagents.core.orchestration.runtime import AgentRuntime
from subagents.core.tooling.argument_defaults import apply_schema_defaults, fill_omitted_defaults, is_empty_value
from tools.registry import TOOLS

LOAD = TOOLS["proxmox_node_load"]


def test_what_counts_as_empty():
    for value in (None, "", "   ", "null", "None", "n/a", [], {}, ()):
        assert is_empty_value(value), value
    for value in ("day", 0, False, ["a"], {"k": 1}, "nothing"):
        assert not is_empty_value(value), value


def test_an_empty_optional_takes_the_schema_default():
    for empty in (None, "", "null", []):
        arguments, events = apply_schema_defaults(LOAD, {"node": "<node>", "timeframe": empty},
                                                  required={"node"}, grounded={"node"})
        assert arguments == {"node": "<node>", "timeframe": "day"}
        assert events == [{"argument": "timeframe", "action": "defaulted", "value": "day"}]


def test_an_empty_optional_without_a_declared_default_is_left_out():
    tool = TOOLS["process_exec"]
    arguments, events = apply_schema_defaults(tool, {"executable": "pwd", "args": [], "cwd": None},
                                              required={"executable"}, grounded={"executable"})
    assert arguments == {"executable": "pwd"}
    assert [event["action"] for event in events] == ["omitted", "omitted"]


def test_a_required_value_is_never_filled_or_removed():
    tool = {"parameters": {"node": {"type": "str", "default": "x"}, "timeframe": {"type": "str", "default": "day"}}}
    arguments, events = apply_schema_defaults(tool, {"node": "", "timeframe": ""}, required={"node"})
    assert arguments == {"node": "", "timeframe": "day"}          # the required one stays for the clarification
    assert [event["argument"] for event in events] == ["timeframe"]


def test_an_empty_target_is_never_defaulted_only_left_out():
    tool = {"parameters": {"repository": {"type": "str", "default": "ai"}, "relative_path": {"type": "str"}}}
    arguments, events = apply_schema_defaults(tool, {"repository": "", "relative_path": "."},
                                              grounded={"repository"})
    assert arguments == {"relative_path": "."}
    assert events == [{"argument": "repository", "action": "omitted"}]


def test_given_values_and_unknown_arguments_are_untouched():
    arguments, events = apply_schema_defaults(LOAD, {"node": "<node>", "timeframe": "week", "extra": None},
                                              required={"node"}, grounded={"node"})
    assert arguments == {"node": "<node>", "timeframe": "week", "extra": None}   # the gateway still refuses "extra"
    assert events == []


def test_an_omitted_default_is_written_out_but_never_a_target():
    arguments, events = fill_omitted_defaults(LOAD, {"node": "<node>"}, grounded={"node"})
    assert arguments == {"node": "<node>", "timeframe": "day"}
    assert events == [{"argument": "timeframe", "action": "defaulted", "value": "day"}]
    tool = {"parameters": {"repository": {"type": "str", "default": "ai"}}}
    assert fill_omitted_defaults(tool, {}, grounded={"repository"}) == ({}, [])


# ---- the real worker path: proposal -> binding -> defaults -> SemanticGuard -> gateway -------------------------

class FakeInference:
    def __init__(self, response):
        self.response = response

    async def generate(self, *, model_key, messages, max_new_tokens, priority, stage, repair_of=None):
        return self.response


class FakeGateway:
    def __init__(self):
        self.calls = []

    async def execute(self, agent, user_input, tool_name, arguments):
        self.calls.append({"tool_name": tool_name, "arguments": dict(arguments)})
        # What the gateway hands back for a failed provider read (the formatter needs no load data for it).
        return {"ok": True, "status": "success", "decision_code": "success",
                "result": {"ok": False, "status": "error", "provider": "proxmox",
                           "error": "Proxmox VE is not set up in this test."}}


def _run(response, *, allowed_arguments):
    registry = AgentRegistry()
    registry.register(AgentDefinition(name="proxmox-specialist", description="Reads Proxmox.",
                                      model="proxmox-test-model", tools=["proxmox_node_load"],
                                      system_prompt="You read Proxmox."))
    gateway = FakeGateway()
    runtime = AgentRuntime(agent_registry=registry, inference=FakeInference(response), tool_gateway=gateway)
    intent = SemanticIntent(summary="How loaded was the node", effect="read", allowed_tools=["proxmox_node_load"],
                            forbidden_tools=[], allowed_arguments=allowed_arguments, forbidden_arguments={},
                            max_tool_calls=1, clarification_required=False)
    result = asyncio.run(runtime.run(AgentTask(
        task_id="task-empty", agent_name="proxmox-specialist", user_request="How loaded was node <node>?",
        instructions="Read the node load.", semantic_intent=intent)))
    return result, gateway


def test_a_worker_that_writes_null_for_the_window_still_reads_with_the_default_day():
    result, gateway = _run('[{"name": "proxmox_node_load", "arguments": {"node": "<node>", "timeframe": null}}]',
                           allowed_arguments={"node": ["<node>"]})
    assert gateway.calls == [{"tool_name": "proxmox_node_load", "arguments": {"node": "<node>", "timeframe": "day"}}]
    assert result.status == "success"


def test_a_worker_that_leaves_the_window_out_gets_it_written_out():
    result, gateway = _run('[{"name": "proxmox_node_load", "arguments": {"node": "<node>"}}]',
                           allowed_arguments={"node": ["<node>"]})
    assert gateway.calls[0]["arguments"] == {"node": "<node>", "timeframe": "day"}


def test_an_empty_target_is_not_invented_and_never_reaches_the_gateway():
    result, gateway = _run('[{"name": "proxmox_node_load", "arguments": {"node": "", "timeframe": "day"}}]',
                           allowed_arguments={"node": ["<node>"]})
    # The bound node comes from the router's trusted intent, or the call stops; it is never made up.
    assert all(call["arguments"].get("node") == "<node>" for call in gateway.calls)
