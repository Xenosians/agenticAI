import asyncio
import pytest
from subagents.core.definitions.types import AgentDefinition
from subagents.core.tooling.gateway import ToolGateway


@pytest.mark.parametrize("arguments", [
    {"device_id":"0x12345678", "firmware_version":"v1.99"},
    {"expected_revision":"invented"},
    [],
])
def test_invalid_no_argument_proposal_never_reaches_policy_or_provider(arguments):
    class MCP:
        async def call_tool(self, *args):
            pytest.fail("Invalid model proposal reached provider")
    def approval(*args, **kwargs):
        pytest.fail("Invalid model proposal created approval")
    gateway = ToolGateway(approval_creator=approval, mcp=MCP())
    agent = AgentDefinition(name="networking-specialist", description="Read networking", model="test", tools=["network_system_info"])
    result = asyncio.run(gateway.execute(agent, "Read router firmware.", "network_system_info", arguments))
    assert result["ok"] is False
    assert result["decision_code"] in {"unknown_arguments", "invalid_argument_shape"}


# Contract audit, 29 Dec 2026 (D6): the tool library turns "45" into 45 and "yes" into true, and it did so after the
# owner had approved. What an approval shows must be what runs.
CHANGE = {
    "description": "Change something.", "risk": "low", "requires_approval": True, "grounded_arguments": [],
    "parameters": {"seconds": {"type": "int"}, "on_boot": {"type": "bool"}, "labels": {"type": "list[str]"},
                   "text": {"type": "str"}},
}
READ = {**CHANGE, "requires_approval": False}
AGENT = AgentDefinition(name="shape-specialist", description="Shapes", model="test", tools=["shape_tool"])


def propose(tool, arguments, *, approval_creator=None, mcp=None):
    gateway = ToolGateway(tool_lookup=lambda name: tool, approval_creator=approval_creator, mcp=mcp)
    return asyncio.run(gateway.execute(AGENT, "Change it.", "shape_tool", arguments))


@pytest.mark.parametrize("name, value, needed", [
    ("seconds", "45", "a whole number"), ("seconds", 45.0, "a whole number"), ("seconds", True, "a whole number"),
    ("on_boot", "yes", "true or false"), ("on_boot", 1, "true or false"),
    ("labels", "janus", "a list of texts"), ("labels", '["janus"]', "a list of texts"), ("labels", ["janus", 1], "a list of texts"),
    ("text", 5, "text"),
])
def test_a_value_that_would_be_converted_later_creates_no_approval(name, value, needed):
    result = propose(CHANGE, {name: value},
                     approval_creator=lambda *args, **options: pytest.fail("An approval was created"))
    assert (result["ok"], result["status"], result["decision_code"]) == (False, "denied", "invalid_argument_type")
    assert result["error"] == f"No approval was created: {name} must be {needed}."


def test_an_approval_holds_exactly_the_proposed_values():
    created = []

    def approval(tool_name, arguments, *, risk):
        created.append(arguments)
        return {"id": "approval-1"}

    proposed = {"seconds": 45, "on_boot": False, "labels": ["janus"], "text": "45"}
    assert propose(CHANGE, proposed, approval_creator=approval)["status"] == "approval_required"
    assert propose(CHANGE, {"seconds": None}, approval_creator=approval)["status"] == "approval_required"  # not given
    assert created == [proposed, {"seconds": None}]


def test_a_read_still_takes_a_number_written_as_text():
    calls = []

    class MCP:
        async def call_tool(self, name, arguments, *args, **options):
            calls.append(arguments)
            return {"ok": True}

    propose(READ, {"seconds": "45"}, mcp=MCP())
    assert calls == [{"seconds": "45"}]


def test_every_declared_type_has_a_check():
    from subagents.core.tooling.capabilities import ARGUMENT_TYPES
    from tools.registry import TOOLS

    declared = {spec["type"] for tool in TOOLS.values() for spec in tool.get("parameters", {}).values()}
    assert declared <= set(ARGUMENT_TYPES)
