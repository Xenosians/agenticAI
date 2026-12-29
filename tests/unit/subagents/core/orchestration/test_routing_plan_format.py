"""Routing plans with a slightly wrong format: repaired only where nothing can change, and shown in the trace.

The recorded plans come from the local Hub (tmp/hermes/local-routing-eval-failures.json, compact prompt):
the right capability in each, rejected only because of the closing brackets or an omitted constant field.
"""
import asyncio
import json
from pathlib import Path

import pytest

from learning.evidence.hub_routing import consume_hub_routing_trace
from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.orchestration.candidate_selector import Candidate, CandidateSet
from subagents.core.orchestration.plan_format import parse_routing_plan
from subagents.core.orchestration.router import LLMRouter, RoutingContractError

# Recorded: every container closed, but "}]}}" where "}}]}" was needed; intent constants omitted.
WIFI_MISNESTED = (
    '{"delegations":[{"agent":"networking-specialist","instructions":"list current wireless clients '
    'connected to the specified interface","intent":{"summary":"retrieve wireless station list",'
    '"effect":"read","allowed_tools":["network_wireless_clients"],"forbidden_arguments":{},'
    '"allowed_arguments":{}}]}}'
)
# Recorded: one closing brace short. It may be a cut-off plan, so it is never completed.
WIFI_ONE_SHORT = (
    '{"delegations":[{"agent":"networking-specialist","instructions":"list current wireless clients '
    'connected to the router\'s wireless interface","intent":{"summary":"retrieve wireless clients",'
    '"effect":"read","allowed_tools":["network_wireless_clients"],"forbidden_arguments":{},'
    '"allowed_arguments":{}}]}'
)
# Recorded: valid JSON, both intents without max_tool_calls and clarification_required.
TWO_READS_WITHOUT_CONSTANTS = (
    '{"delegations":[{"agent":"networking-specialist","instructions":"read OpenWrt router uptime",'
    '"intent":{"summary":"list OpenWrt router uptime","effect":"read","allowed_tools":'
    '["network_router_health"],"forbidden_arguments":{},"allowed_arguments":{}}},{"agent":'
    '"jira-specialist","instructions":"list Jira projects","intent":{"summary":"list Jira projects",'
    '"effect":"read","allowed_tools":["jira_project_list"],"forbidden_arguments":{},'
    '"allowed_arguments":{}}}]}'
)


# Recorded by the QA user (6 Dec 2026, 02:26Z), complete: the delegations list closed before its last object ("}]}]"
# where "}}]}" was needed). Every container was opened before that point, so one closing order is valid.
QA_LIST_CLOSED_EARLY = (
    '{"delegations":[{"agent":"networking-specialist","instructions":"Read uptime and load metrics of the OpenWrt '
    'router","intent":{"summary":"Check OpenWrt router uptime and load","effect":"read","allowed_tools":'
    '["network_router_health"],"forbidden_arguments":{},"allowed_arguments":{}}]}]'
)
# Recorded (6 Dec 2026, 03:08Z): a one-value list written inside a string without escaping its quotes.
QA_UNESCAPED_LIST_IN_A_STRING = (
    '{"delegations":[{"agent":"identity-specialist","instructions":"list members of the vpn group","intent":'
    '{"summary":"Retrieve vpn group members","effect":"read","allowed_tools":["group_members"],'
    '"forbidden_arguments":{},"allowed_arguments":{"group":"["vpn"]"},"forbidden_arguments":{},'
    '"max_tool_calls":1,"clarification_required":false}}]}'
)


def test_a_list_closed_before_its_last_object_is_put_in_the_only_valid_order():
    plan, repairs = parse_routing_plan(QA_LIST_CLOSED_EARLY)
    assert repairs[0] == "closing_order"
    [delegation] = plan["delegations"]
    assert delegation["intent"]["allowed_tools"] == ["network_router_health"]


def test_a_one_value_list_written_unescaped_inside_a_string_is_that_value():
    plan, repairs = parse_routing_plan(QA_UNESCAPED_LIST_IN_A_STRING)
    assert "unescaped_list" in repairs
    assert plan["delegations"][0]["intent"]["allowed_arguments"] == {"group": ["vpn"]}


@pytest.mark.parametrize("response", [
    # Two values, or a value that itself holds a quote or bracket, are never guessed.
    '{"delegations":[{"agent":"a","intent":{"allowed_arguments":{"group":"["vpn","ops"]"}}}]}',
    '{"delegations":[{"agent":"a","intent":{"allowed_arguments":{"group":"["v"pn"]"}}}]}',
    # Outside an argument value the pattern means nothing.
    '{"delegations":[{"agent":"a","instructions":"x"["vpn"]"y"}]}',
])
def test_any_other_unescaped_quote_stays_malformed(response):
    with pytest.raises(json.JSONDecodeError):
        parse_routing_plan(response)


def _one_step(agent, tools, effect):
    return json.dumps({"delegations": [{"agent": agent, "instructions": "x", "intent": {
        "summary": "x", "effect": effect, "allowed_tools": tools, "forbidden_tools": [], "allowed_arguments": {},
        "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False}}]})


def test_a_capability_whose_policy_decides_each_call_takes_its_only_valid_effect():
    """Live 6 Dec 2026: "Use jq to get the name field from ..." reached cli_run alone, but the hub wrote effect
    "read" (the job reads like a read); the contract refused and the repair returned broken JSON. cli_run's trusted
    effect is "mutation" and its per-call policy decides approval (a trusted read runs without one), so "mutation"
    is the only valid intent effect and the repair grants nothing."""
    from tools.registry import get_tool

    plan, repairs = parse_routing_plan(_one_step("cli-specialist", ["cli_run"], "read"), get_tool)
    assert plan["delegations"][0]["intent"]["effect"] == "mutation"
    assert "per_call_effect" in repairs


@pytest.mark.parametrize("tools", [["ticket_create"], ["unlock_user"], ["cli_run", "cli_lookup"]])
def test_any_other_effect_mismatch_is_left_to_the_contract(tools):
    from tools.registry import get_tool

    plan, repairs = parse_routing_plan(_one_step("x", tools, "read"), get_tool)
    assert plan["delegations"][0]["intent"]["effect"] == "read"
    assert "per_call_effect" not in repairs


def test_a_valid_complete_plan_is_parsed_without_any_repair():
    plan = '{"delegations":[]}'
    assert parse_routing_plan(plan) == ({"delegations": []}, ())


def test_closers_in_the_wrong_order_are_put_in_the_only_valid_order():
    plan, repairs = parse_routing_plan(WIFI_MISNESTED)
    assert repairs == ("closing_order", "max_tool_calls", "clarification_required")
    [delegation] = plan["delegations"]
    assert delegation["agent"] == "networking-specialist"
    assert delegation["intent"]["allowed_tools"] == ["network_wireless_clients"]
    assert delegation["intent"]["max_tool_calls"] == 1
    assert delegation["intent"]["clarification_required"] is False


def test_extra_closers_after_a_complete_plan_are_dropped():
    assert parse_routing_plan('{"delegations":[]}}') == ({"delegations": []}, ("closing_order",))


@pytest.mark.parametrize("response", [
    'The user means SUP-23.\n\n{"delegations":[]}',
    '```json\n{"delegations":[]}\n```',
    '{"delegations":[]}\n\nNothing is needed here.',
])
def test_words_around_one_complete_plan_are_left_out(response):
    assert parse_routing_plan(response) == ({"delegations": []}, ("surrounding_text",))


@pytest.mark.parametrize("response", [
    'Either {"delegations":[]} or {"delegations":[]}',  # two plans: none is chosen
    'The plan {x}: {"delegations":[]}',
    'No plan: {"answer":"hello"}',
    WIFI_ONE_SHORT,  # fewer closers than open containers: possibly cut off
    '{"delegations":[{"agent":"proxmox-specialist","instructions":"Check whether',  # cut inside a string
    '{"delegations":[{"agent":"a","intent":{"x":1}]},{"agent":"b"}]}',  # wrong closer mid-plan
    '{"delegations":[{"agent":"a" "x":1}]}',  # missing comma: not a closing slip
    '}]}',
])
def test_any_other_malformed_plan_is_left_to_the_trusted_repair(response):
    with pytest.raises(json.JSONDecodeError):
        parse_routing_plan(response)


def test_omitted_intent_constants_are_added_and_present_values_never_replaced():
    plan, repairs = parse_routing_plan(TWO_READS_WITHOUT_CONSTANTS)
    assert repairs == ("max_tool_calls", "clarification_required")
    assert [d["intent"]["max_tool_calls"] for d in plan["delegations"]] == [1, 1]

    explicit = json.dumps({"delegations": [{"agent": "a", "instructions": "b", "intent": {
        "summary": "c", "effect": "read", "allowed_tools": ["x"], "max_tool_calls": 2,
        "clarification_required": True}}]})
    plan, repairs = parse_routing_plan(explicit)
    assert repairs == ()
    assert plan["delegations"][0]["intent"]["max_tool_calls"] == 2
    assert plan["delegations"][0]["intent"]["clarification_required"] is True


def test_a_lone_argument_value_becomes_its_one_element_list_and_nothing_else_is_coerced():
    # Recorded repair output (17 Nov, node-maintenance): "node":"fixture-node" without the list.
    plan = json.dumps({"delegations": [{"agent": "a", "instructions": "b", "intent": {
        "summary": "c", "effect": "read", "allowed_tools": ["x"], "max_tool_calls": 1,
        "clarification_required": False, "allowed_arguments": {"node": "fixture-node", "kept": ["v"]},
        "forbidden_arguments": {"user_id": "mallory"}}}]})
    parsed, repairs = parse_routing_plan(plan)
    intent = parsed["delegations"][0]["intent"]
    assert repairs == ("argument_list",)
    assert intent["allowed_arguments"] == {"node": ["fixture-node"], "kept": ["v"]}
    assert intent["forbidden_arguments"] == {"user_id": ["mallory"]}

    for value in (None, "", "  ", {"a": 1}, True, False, 2.5):
        odd = json.dumps({"delegations": [{"agent": "a", "instructions": "b", "intent": {
            "summary": "c", "effect": "read", "allowed_tools": ["x"], "max_tool_calls": 1,
            "clarification_required": False, "allowed_arguments": {"node": value}}}]})
        parsed, repairs = parse_routing_plan(odd)
        assert repairs == ()
        assert parsed["delegations"][0]["intent"]["allowed_arguments"] == {"node": value}


def test_a_lone_whole_number_becomes_its_one_decimal_string():
    """Live 16 Dec 2026 (two logs): 9 of 83 routing repairs were "allowed_arguments.cores must be a list"; the QA
    user's stored plans show the hub writing cores, memory_mib and disk_gib as bare numbers. A whole number has
    exactly one decimal form, which grounding still checks against the request, so it is wrapped like a lone string
    instead of costing a ~55 s repair generation. Booleans and fractions stay for the contract to refuse."""
    plan = json.dumps({"delegations": [{"agent": "a", "instructions": "b", "intent": {
        "summary": "c", "effect": "mutation", "allowed_tools": ["x"], "max_tool_calls": 1,
        "clarification_required": False, "allowed_arguments": {"cores": 4, "memory_mib": 2048, "vmid": ["812"]},
        "forbidden_arguments": {"cores": 64}}}]})
    parsed, repairs = parse_routing_plan(plan)
    intent = parsed["delegations"][0]["intent"]
    assert intent["allowed_arguments"] == {"cores": ["4"], "memory_mib": ["2048"], "vmid": ["812"]}
    assert intent["forbidden_arguments"] == {"cores": ["64"]}
    assert repairs == ("argument_list",)


# Recorded live by the QA user (5 Dec 2026, 20:59Z, four Proxmox cases in a row): the right capability, but each
# argument written as a list INSIDE a string; wrapped as ["[hv-west]"], grounding refused it as not in the request.
QA_LIST_IN_A_STRING = (
    '{"delegations":[{"agent":"proxmox-specialist","instructions":"Start VM with ID 812 on node hv-west",'
    '"intent":{"summary":"Start a Proxmox VM","effect":"mutation","allowed_tools":["proxmox_guest_start"],'
    '"forbidden_tools":[],"allowed_arguments":{"node":"[\\"hv-west\\"]","vmid":"[\\"812\\"]"},'
    '"forbidden_arguments":{},"max_tool_calls":1,"clarification_required":false}}]}')
QA_BARE_LIST_IN_A_STRING = (
    '{"delegations":[{"agent":"proxmox-specialist","instructions":"read non-secret config for VMID 812",'
    '"intent":{"summary":"read Proxmox guest configuration","effect":"read","allowed_tools":["proxmox_guest_config"],'
    '"forbidden_tools":[],"allowed_arguments":{"node":"[hv-west]","vmid":"[812]"},"forbidden_arguments":{},'
    '"max_tool_calls":1,"clarification_required":false}}]}')


@pytest.mark.parametrize("response", [QA_LIST_IN_A_STRING, QA_BARE_LIST_IN_A_STRING])
def test_a_list_written_inside_a_string_becomes_that_list(response):
    parsed, repairs = parse_routing_plan(response)
    assert parsed["delegations"][0]["intent"]["allowed_arguments"] == {"node": ["hv-west"], "vmid": ["812"]}
    assert "argument_list" in repairs


@pytest.mark.parametrize("value", ["[a, b]", "[]", "[ ]", "[\"x\", 7]", "[[x]]", "[x", "x]", "[\"a\", \"b\"]"])
def test_only_a_single_plain_value_in_brackets_is_unwrapped(value):
    """A string that holds several values, nesting or broken brackets stays a single string: still checked against
    the request, so a wrong value is refused there rather than guessed here."""
    plan = json.dumps({"delegations": [{"agent": "a", "instructions": "b", "intent": {
        "summary": "c", "effect": "read", "allowed_tools": ["x"], "max_tool_calls": 1,
        "clarification_required": False, "allowed_arguments": {"node": value}}}]})
    parsed, _repairs = parse_routing_plan(plan)
    assert parsed["delegations"][0]["intent"]["allowed_arguments"] == {"node": [value]}


def test_an_empty_object_binding_is_absence_like_null_and_an_empty_list(registry):
    # Recorded (17 Nov, account-then-ticket): the follow-up ticket bound "summary":{}.
    from subagents.core.orchestration.intent_contract import parse_semantic_intent
    intent = {"summary": "Create ticket in project SUP", "effect": "mutation", "allowed_tools": ["ticket_create"],
              "forbidden_tools": [], "forbidden_arguments": {}, "max_tool_calls": 1,
              "clarification_required": False}
    bound = {}
    for empty in (None, [], {}):
        parsed = parse_semantic_intent({**intent, "allowed_arguments": {"project_key": ["SUP"], "summary": empty}},
                                       agent=registry.get("jira-specialist"),
                                       user_request="Create a Jira ticket in project SUP for that created account.")
        bound[repr(empty)] = parsed.allowed_arguments
    assert bound["None"] == bound["[]"] == bound["{}"] == {"project_key": ["SUP"]}

    with pytest.raises(ValueError, match="must be a list"):
        parse_semantic_intent({**intent, "allowed_arguments": {"project_key": {"key": "SUP"}}},
                              agent=registry.get("jira-specialist"), user_request="project SUP")


def test_clarification_is_not_assumed_away_when_no_capability_is_named():
    asking = json.dumps({"delegations": [{"agent": "a", "instructions": "b", "intent": {
        "summary": "c", "effect": "unknown", "allowed_tools": [], "max_tool_calls": 1}}]})
    plan, repairs = parse_routing_plan(asking)
    assert repairs == ()
    assert "clarification_required" not in plan["delegations"][0]["intent"]


class RecordingInference:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


class FixedSelector:
    def __init__(self, selection):
        self.selection = selection

    def select(self, request, registry):
        return self.selection


@pytest.fixture
def registry(monkeypatch):
    from mcp_server import register_capability_signatures
    from tools import runtime_schema
    monkeypatch.setattr(runtime_schema, "_SCHEMAS", {})
    register_capability_signatures()
    result = AgentRegistry()
    result.register_many(load_agent_directory(Path(__file__).resolve().parents[5] / "subagents/agents"))
    return result


def local_router(registry, selection, *responses):
    inference = RecordingInference(*responses)
    router = LLMRouter(registry, inference, "hub-main", strict_contract=True, max_new_tokens=512,
                       router_prompt_profile="compact", candidate_selector=FixedSelector(selection))
    return router, inference


def test_recorded_misnested_plan_routes_on_the_first_generation_and_the_trace_says_why(registry):
    selection = CandidateSet((Candidate("networking-specialist", ("network_wireless_clients",)),), confidence=1)
    router, inference = local_router(registry, selection, WIFI_MISNESTED)

    async def scenario():
        routes = await router.route_with_repair("who is connected to our wifi right now?")
        return routes, consume_hub_routing_trace()

    routes, trace = asyncio.run(scenario())
    assert len(inference.calls) == 1
    assert [route.semantic_intent.allowed_tools for route in routes] == [["network_wireless_clients"]]
    [attempt] = trace
    assert attempt.validation_status == "accepted"
    assert attempt.format_repairs == ["closing_order", "max_tool_calls", "clarification_required"]
    assert attempt.raw_response == WIFI_MISNESTED  # the model's own output stays on record


def test_recorded_two_read_plan_without_constants_routes_both_reads(registry):
    selection = CandidateSet((Candidate("networking-specialist", ("network_router_health",)),
                              Candidate("jira-specialist", ("jira_project_list",))), confidence=1)
    router, inference = local_router(registry, selection, TWO_READS_WITHOUT_CONSTANTS)
    routes = asyncio.run(router.route_with_repair(
        "Show the OpenWrt router uptime and list the Jira projects I can see."))
    assert len(inference.calls) == 1
    assert sorted(tool for route in routes for tool in route.semantic_intent.allowed_tools) == [
        "jira_project_list", "network_router_health"]


def test_a_possibly_cut_off_plan_still_takes_the_one_trusted_repair(registry):
    selection = CandidateSet((Candidate("networking-specialist", ("network_wireless_clients",)),), confidence=1)
    router, inference = local_router(registry, selection, WIFI_ONE_SHORT, WIFI_ONE_SHORT)
    with pytest.raises(RoutingContractError, match="invalid JSON"):
        asyncio.run(router.route_with_repair("who is connected to our wifi right now?"))
    assert len(inference.calls) == 2


def test_an_intent_with_several_capabilities_is_rejected_and_the_repair_is_told_which(registry):
    request = "Does Proxmox node fixture-node need a reboot, and is any Proxmox service down?"
    selection = CandidateSet((Candidate("proxmox-specialist", ("proxmox_nodes", "proxmox_node_maintenance")),),
                             confidence=1)
    both = json.dumps({"delegations": [{"agent": "proxmox-specialist", "instructions": "Check node fixture-node",
                                        "intent": {"summary": "maintenance state", "effect": "read",
                                                   "allowed_tools": ["proxmox_nodes", "proxmox_node_maintenance"],
                                                   "forbidden_tools": [], "allowed_arguments": {},
                                                   "forbidden_arguments": {}, "max_tool_calls": 1,
                                                   "clarification_required": False}}]})
    router, inference = local_router(registry, selection, both, both)
    with pytest.raises(RoutingContractError, match="exactly one allowed tool"):
        asyncio.run(router.route_with_repair(request))
    assert len(inference.calls) == 2
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "it listed 2: proxmox_nodes, proxmox_node_maintenance" in feedback
    assert "Keep only the one capability that directly performs the requested operation" in feedback


def test_a_multi_read_intent_with_a_bound_value_is_told_which_listed_reads_take_it(registry):
    """Live 6 Dec 2026, the demo question "Is the Proxmox node fixture-node healthy?": the hub listed three node reads
    with node bound (two take node), was told only to keep one, and the repair kept proxmox_nodes, which takes no
    argument, with node still bound: refused again. The refusal now names, from trusted parameters only, which of
    the listed capabilities take the bound arguments."""
    request = "Is the Proxmox node fixture-node healthy?"
    reads = ["proxmox_nodes", "proxmox_node_disks", "proxmox_node_maintenance"]
    selection = CandidateSet((Candidate("proxmox-specialist", tuple(reads)),), confidence=1)

    def plan(tools):
        return json.dumps({"delegations": [{"agent": "proxmox-specialist", "instructions": "Check node health",
                                            "intent": {"summary": "node health", "effect": "read",
                                                       "allowed_tools": tools, "forbidden_tools": [],
                                                       "allowed_arguments": {"node": ["fixture-node"]},
                                                       "forbidden_arguments": {}, "max_tool_calls": 1,
                                                       "clarification_required": False}}]})

    router, inference = local_router(registry, selection, plan(reads), plan(["proxmox_node_maintenance"]))
    routes = asyncio.run(router.route_with_repair(request))
    assert [route.semantic_intent.allowed_tools for route in routes] == [["proxmox_node_maintenance"]]
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "it listed 3: proxmox_nodes, proxmox_node_disks, proxmox_node_maintenance" in feedback
    assert "The bound arguments (node) are taken only by: proxmox_node_disks, proxmox_node_maintenance" in feedback
    assert "fixture-node" not in feedback.split("VALIDATION FEEDBACK")[1].split("original request")[0]


def test_a_capability_sent_to_the_wrong_specialist_gets_feedback_naming_its_owner(registry):
    """Live 5 Dec 2026 (8 times): the hub sent account_status to access-specialist; the repair was told only that
    the agent lacks it and repeated the mistake. The feedback names the trusted owner (registry text only)."""
    request = "Is alice enabled or locked?"
    selection = CandidateSet((Candidate("access-specialist", ("check_access", "access_explain")),
                              Candidate("account-specialist", ("account_status",))), confidence=1)
    wrong = json.dumps({"delegations": [{"agent": "access-specialist", "instructions": "Check alice's status",
                                         "intent": {"summary": "account state", "effect": "read",
                                                    "allowed_tools": ["account_status"], "forbidden_tools": [],
                                                    "allowed_arguments": {"user_id": ["alice"]},
                                                    "forbidden_arguments": {}, "max_tool_calls": 1,
                                                    "clarification_required": False}}]})
    right = json.dumps({"delegations": [{"agent": "account-specialist", "instructions": "Check alice's status",
                                         "intent": {"summary": "account state", "effect": "read",
                                                    "allowed_tools": ["account_status"], "forbidden_tools": [],
                                                    "allowed_arguments": {"user_id": ["alice"]},
                                                    "forbidden_arguments": {}, "max_tool_calls": 1,
                                                    "clarification_required": False}}]})
    router, inference = local_router(registry, selection, wrong, right)
    routes = asyncio.run(router.route_with_repair(request))
    assert [route.agent_name for route in routes] == ["account-specialist"]
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "account_status belongs to account-specialist" in feedback


def test_an_invented_specialist_name_gets_feedback_naming_the_capabilitys_owner(registry):
    """Recorded by the QA user (5-6 Dec 2026, twice): the hub sent network_tailnet_device_set to
    "network-tailnet-specialist", which does not exist; the repair was told only that the name is unknown and
    repeated it. The feedback names the capability's trusted owner, exactly as for a wrong existing agent."""
    request = "On the tailnet, let gateway-2 serve its advertised 172.20.0.0/16 subnet."
    selection = CandidateSet((Candidate("networking-specialist", ("network_tailnet_devices",)),), confidence=1)

    def plan(agent):
        return json.dumps({"delegations": [{"agent": agent, "instructions": "List tailnet devices",
                                            "intent": {"summary": "tailnet devices", "effect": "read",
                                                       "allowed_tools": ["network_tailnet_devices"],
                                                       "forbidden_tools": [], "allowed_arguments": {},
                                                       "forbidden_arguments": {}, "max_tool_calls": 1,
                                                       "clarification_required": False}}]})

    router, inference = local_router(registry, selection, plan("network-tailnet-specialist"),
                                     plan("networking-specialist"))
    routes = asyncio.run(router.route_with_repair(request))
    assert [route.agent_name for route in routes] == ["networking-specialist"]
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "network-tailnet-specialist" in feedback
    assert "network_tailnet_devices belongs to networking-specialist" in feedback


# Recorded (17 Nov, compact): the right single capability, but the node the user named was not bound.
MAINTENANCE_UNBOUND = (
    '{"delegations":[{"agent":"proxmox-specialist","instructions":"Check if Proxmox node fixture-node needs a '
    'reboot due to a newer kernel and whether any Proxmox services are down (not running)","intent":{"summary":'
    '"Check maintenance status of Proxmox node fixture-node","effect":"read","allowed_tools":'
    '["proxmox_node_maintenance"],"forbidden_arguments":{},"forbidden_tools":[]}}]}'
)
MAINTENANCE_BOUND = json.dumps({"delegations": [{
    "agent": "proxmox-specialist", "instructions": "Check node fixture-node's maintenance state",
    "intent": {"summary": "maintenance state", "effect": "read", "allowed_tools": ["proxmox_node_maintenance"],
               "forbidden_tools": [], "allowed_arguments": {"node": ["fixture-node"]}, "forbidden_arguments": {},
               "max_tool_calls": 1, "clarification_required": False}}]})
MAINTENANCE_REQUEST = "Does Proxmox node fixture-node need a reboot, and is any Proxmox service down?"


def maintenance_router(registry, *responses):
    selection = CandidateSet((Candidate("proxmox-specialist", ("proxmox_node_maintenance", "proxmox_nodes")),),
                             confidence=1)
    return local_router(registry, selection, *responses)


def test_a_plan_that_asks_nothing_but_leaves_a_required_value_unbound_gets_the_one_repair(registry):
    router, inference = maintenance_router(registry, MAINTENANCE_UNBOUND, MAINTENANCE_BOUND)
    routes = asyncio.run(router.route_with_repair(MAINTENANCE_REQUEST))
    assert len(inference.calls) == 2
    [route] = routes
    assert not route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_arguments == {"node": ["fixture-node"]}
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "required argument node of proxmox_node_maintenance" in feedback
    assert "Check if Proxmox node" not in feedback  # model text never enters trusted feedback


def test_if_the_repair_still_leaves_it_unbound_the_owner_is_asked_instead_of_failing(registry):
    router, inference = maintenance_router(registry, MAINTENANCE_UNBOUND, MAINTENANCE_UNBOUND)
    [route] = asyncio.run(router.route_with_repair(MAINTENANCE_REQUEST))
    assert len(inference.calls) == 2
    assert route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_tools == ["proxmox_node_maintenance"]


def test_a_plan_that_itself_asks_for_the_missing_value_is_not_repaired(registry):
    asking = json.loads(MAINTENANCE_UNBOUND)
    asking["delegations"][0]["intent"].update(clarification_required=True, max_tool_calls=1)
    router, inference = maintenance_router(registry, json.dumps(asking))
    [route] = asyncio.run(router.route_with_repair("Does my Proxmox node need a reboot?"))
    assert len(inference.calls) == 1
    assert route.semantic_intent.clarification_required


def test_an_empty_repair_never_turns_the_question_into_a_conversational_answer(registry):
    # Broad routing accepts an empty plan as "no capability needed"; here it must not replace the question.
    router, inference = maintenance_router(registry, MAINTENANCE_UNBOUND, '{"delegations":[]}')
    [route] = asyncio.run(router.route_with_repair(MAINTENANCE_REQUEST))
    assert len(inference.calls) == 2
    assert route.semantic_intent.clarification_required


def test_concurrent_jobs_do_not_share_which_questions_the_contract_imposed(registry):
    # One router serves every job. Job A's contract-imposed question must not leak into job B.
    async def scenario():
        router_a, calls_a = maintenance_router(registry, MAINTENANCE_UNBOUND, MAINTENANCE_BOUND)
        asked = json.loads(MAINTENANCE_UNBOUND)
        asked["delegations"][0]["intent"].update(clarification_required=True, max_tool_calls=1)
        router_b = router_a
        router_b.inference = calls_a  # same router and inference: responses interleave in call order
        calls_a.responses = iter([MAINTENANCE_UNBOUND, json.dumps(asked), MAINTENANCE_BOUND])
        first = asyncio.create_task(router_a.route_with_repair(MAINTENANCE_REQUEST))
        second = asyncio.create_task(router_b.route_with_repair("Does my Proxmox node need a reboot?"))
        return await asyncio.gather(first, second), calls_a

    (plan_a, plan_b), inference = asyncio.run(scenario())
    assert not plan_a[0].semantic_intent.clarification_required  # A was repaired
    assert plan_b[0].semantic_intent.clarification_required       # B asked itself; never repaired
    assert len(inference.calls) == 3


def test_a_value_the_model_bound_but_the_contract_refused_is_asked_not_repaired(registry):
    # Not a slip: the model bound a node the request never named; the trust layer drops it and asks.
    ungrounded = json.loads(MAINTENANCE_BOUND)
    ungrounded["delegations"][0]["intent"]["allowed_arguments"] = {"node": ["pve1"]}
    router, inference = maintenance_router(registry, json.dumps(ungrounded), MAINTENANCE_BOUND)
    [route] = asyncio.run(router.route_with_repair(MAINTENANCE_REQUEST))
    assert len(inference.calls) == 1
    assert route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_arguments == {}


# Recorded live 5 Dec 2026 (generated-mark check, 3 of 3 runs; plan-only eval case ticket-create-unnamed-summary):
# "Create a Jira ticket in project SUP: the second-floor printer has been offline since this morning." The first
# plan was invalid JSON; the one repair kept the mutation but also listed the two project reads beside it, and the
# job failed "could not be safely interpreted". The most basic ITSM request did not work.
TICKET_REQUEST = "Create a Jira ticket in project SUP: the second-floor printer has been offline since this morning."
TICKET_FIRST_INVALID = (
    '{"delegations":[{"agent":"jira-specialist","instructions":"Create a ticket in project SUP:SUP with summary '
    "'Second-floor printer offline since this morning','after_success_of\":\"jira-specialist\",\"intent\":{}}]}"
)
TICKET_REPAIR_WITH_READS = json.dumps({"delegations": [{
    "agent": "jira-specialist",
    "instructions": "Create a ticket in project SUP with the exact summary 'the second-floor printer has been "
                    "offline since this morning'",
    "intent": {"summary": "ticket_create in project SUP with exact summary", "effect": "mutation",
               "allowed_tools": ["jira_project_get", "jira_project_list", "ticket_create"], "forbidden_tools": [],
               "allowed_arguments": {"project_key": ["SUP"],
                                     "summary": ["the second-floor printer has been offline since this morning"]},
               "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False}}]})


def ticket_router(registry, *responses):
    selection = CandidateSet((Candidate("jira-specialist", (
        "jira_project_create", "jira_project_get", "jira_project_list", "ticket_create", "ticket_worklog_add",
        "jira_project_update")),), confidence=1)
    return local_router(registry, selection, *responses)


def test_reads_listed_beside_the_one_approved_change_are_dropped_and_the_change_is_proposed(registry):
    """Owner, 5 Dec 2026: "aren't that strict". A mutation intent names one approval-gated change plus reads of
    its own scope: the effect is "mutation", so the reads cannot be what was asked; keeping only the change is the
    one possible narrowing, and the owner still approves the exact proposal."""
    router, inference = ticket_router(registry, TICKET_FIRST_INVALID, TICKET_REPAIR_WITH_READS)

    async def scenario():
        routes = await router.route_with_repair(TICKET_REQUEST)
        return routes, consume_hub_routing_trace()

    routes, trace = asyncio.run(scenario())
    assert len(inference.calls) == 2  # the one repair generation, never a third
    [route] = routes
    assert route.semantic_intent.allowed_tools == ["ticket_create"]
    assert route.semantic_intent.effect == "mutation"
    assert trace[-1].format_repairs == ["companion_reads"]


@pytest.mark.parametrize("allowed, effect", [
    (["ticket_create", "jira_project_create"], "mutation"),  # two changes: which one is the owner's call
    (["jira_project_get", "jira_project_list"], "read"),  # several reads: unchanged (one-capability rule)
    (["jira_project_get", "ticket_create"], "read"),  # the effect says read: the change is not what was asked
])
def test_only_reads_beside_exactly_one_change_of_a_mutation_intent_are_dropped(registry, allowed, effect):
    plan = json.loads(TICKET_REPAIR_WITH_READS)
    plan["delegations"][0]["intent"].update(allowed_tools=allowed, effect=effect)
    router, inference = ticket_router(registry, json.dumps(plan), json.dumps(plan))
    with pytest.raises(RoutingContractError):
        asyncio.run(router.route_with_repair(TICKET_REQUEST))
    assert len(inference.calls) == 2


# Recorded 5 Dec 2026 (plan-only eval, cross-feature case cross-wifi-and-groups): the first plan was right except
# that the access step listed two reads, of which only one takes the value it bound. The one-call contract refused
# the whole plan, and the repair merged both parts into the networking step (wrong specialist, nothing ran).
CROSS_REQUEST = "Who is on our wifi right now, and which groups is jdoe in?"
CROSS_FIRST = json.dumps({"delegations": [
    {"agent": "networking-specialist", "instructions": "List current wireless clients on the router's wireless "
     "interfaces", "intent": {"summary": "Retrieve wireless clients and user group memberships", "effect": "read",
     "allowed_tools": ["network_wireless_clients"], "forbidden_tools": [], "allowed_arguments": {},
     "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False}},
    {"agent": "access-specialist", "instructions": "Check user group memberships for jdoe", "intent": {
     "summary": "Verify group memberships for jdoe", "effect": "read", "allowed_tools": ["user_groups",
     "group_members"], "forbidden_tools": [], "allowed_arguments": {"user_id": ["jdoe"]}, "forbidden_arguments": {},
     "max_tool_calls": 1, "clarification_required": False}}]})


def cross_router(registry, *responses):
    selection = CandidateSet((
        Candidate("access-specialist", ("user_groups", "group_members")),
        Candidate("networking-specialist", ("network_wireless_clients",)),
    ), confidence=1)
    return local_router(registry, selection, *responses)


def test_a_read_step_keeps_the_one_listed_read_that_takes_every_value_it_bound(registry):
    """Owner, 5 Dec 2026: "all features can interract with each other no matter the user request is". The plan's
    two steps (networking, access) were right; the access step listed user_groups (takes user_id) and
    group_members (takes group) and bound only user_id. Exactly one listed read accepts every bound argument, so
    keeping it is the one possible narrowing: argument names and values are unchanged and still checked."""
    router, inference = cross_router(registry, CROSS_FIRST)

    async def scenario():
        routes = await router.route_with_repair(CROSS_REQUEST)
        return routes, consume_hub_routing_trace()

    routes, trace = asyncio.run(scenario())
    assert len(inference.calls) == 1  # no repair generation needed
    assert [route.agent_name for route in routes] == ["networking-specialist", "access-specialist"]
    assert [route.semantic_intent.allowed_tools for route in routes] == [["network_wireless_clients"], ["user_groups"]]
    assert routes[1].semantic_intent.allowed_arguments == {"user_id": ["jdoe"]}
    assert trace[-1].format_repairs == ["argument_fit"]


@pytest.mark.parametrize("allowed, arguments, effect", [
    (["user_groups", "group_members"], {}, "read"),  # nothing bound: no evidence which read was meant
    (["user_groups", "account_status"], {"user_id": ["jdoe"]}, "read"),  # both take user_id: still ambiguous
    (["user_groups", "group_members"], {"user_id": ["jdoe"]}, "mutation"),  # the effect is not a read
])
def test_argument_fit_narrows_only_when_exactly_one_read_takes_every_bound_argument(registry, allowed, arguments,
                                                                                     effect):
    plan = json.loads(CROSS_FIRST)
    plan["delegations"][1]["intent"].update(allowed_tools=allowed, allowed_arguments=arguments, effect=effect)
    parsed, repairs = parse_routing_plan(json.dumps(plan), registry_tool)
    assert "argument_fit" not in repairs
    assert parsed["delegations"][1]["intent"]["allowed_tools"] == allowed


def registry_tool(name):
    from tools.registry import get_tool
    return get_tool(name)


# Recorded 5 Dec 2026 by the QA user (its first live pass) and reproduced by the plan-only eval: reviewed held-out
# requests routed to the right capability, but 3 of 4 became questions. None was ambiguous.
def access_router(registry, *responses):
    selection = CandidateSet((Candidate("access-specialist", ("check_access", "grant_access", "revoke_access")),),
                             confidence=1)
    return local_router(registry, selection, *responses)


def access_plan(tool, effect, arguments, *, asks=False):
    return json.dumps({"delegations": [{"agent": "access-specialist", "instructions": "Check or change access",
                                        "intent": {"summary": "access", "effect": effect, "allowed_tools": [tool],
                                                   "forbidden_tools": [], "allowed_arguments": arguments,
                                                   "forbidden_arguments": {}, "max_tool_calls": 1,
                                                   "clarification_required": asks}}]})


def test_a_value_the_model_wrote_in_another_case_binds_the_users_own_spelling(registry):
    # The model bound "vpn"; the user wrote "VPN". The bound value is the user's literal text, never the model's.
    router, inference = access_router(registry, access_plan("check_access", "read",
                                                            {"user_id": ["jdoe"], "resource": ["vpn"]}))
    [route] = asyncio.run(router.route_with_repair("Does jdoe currently have VPN?"))
    assert len(inference.calls) == 1
    assert not route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_arguments == {"user_id": ["jdoe"], "resource": ["VPN"]}


def test_a_value_the_model_upper_cased_stays_refused(registry):
    # "internal meeting" -> INTERNAL is the model inventing an identifier (test_semantic_argument_roles.py).
    router, _ = access_router(registry, access_plan("check_access", "read", {"user_id": ["jdoe"], "resource": ["VPN"]}))
    [route] = asyncio.run(router.route_with_repair("Does jdoe currently have vpn?"))
    assert route.semantic_intent.clarification_required
    assert "resource" not in route.semantic_intent.allowed_arguments


def test_two_spellings_of_the_value_in_the_request_keep_the_strict_rule(registry):
    router, _ = access_router(registry, access_plan("check_access", "read", {"user_id": ["jdoe"], "resource": ["Vpn"]}))
    [route] = asyncio.run(router.route_with_repair("Does jdoe have VPN, or only the vpn profile?"))
    assert route.semantic_intent.clarification_required
    assert "resource" not in route.semantic_intent.allowed_arguments


def test_a_copied_placeholder_is_a_slip_and_gets_the_one_repair(registry):
    placeholder = access_plan("check_access", "read", {"user_id": ["alice"], "resource": ["<trusted resource identifier>"]})
    bound = access_plan("check_access", "read", {"user_id": ["alice"], "resource": ["admin"]})
    router, inference = access_router(registry, placeholder, bound)
    [route] = asyncio.run(router.route_with_repair("Don't change anything, just check whether alice has admin"))
    assert len(inference.calls) == 2
    assert not route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_arguments == {"user_id": ["alice"], "resource": ["admin"]}
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "required argument resource of check_access" in feedback
    assert "<trusted resource identifier>" not in feedback  # model text never enters trusted feedback


def test_a_question_with_nothing_left_to_ask_gets_the_one_repair(registry):
    asks = access_plan("grant_access", "mutation", {"user_id": ["jdoe"], "resource": ["vpn"]}, asks=True)
    proposes = access_plan("grant_access", "mutation", {"user_id": ["jdoe"], "resource": ["VPN"]})
    router, inference = access_router(registry, asks, proposes)
    [route] = asyncio.run(router.route_with_repair("Give jdoe VPN access"))
    assert len(inference.calls) == 2
    assert not route.semantic_intent.clarification_required  # a proposal: the owner still approves it
    assert route.semantic_intent.allowed_arguments == {"user_id": ["jdoe"], "resource": ["VPN"]}
    feedback = next(message["content"] for message in inference.calls[1]["messages"]
                    if message["role"] == "system" and "VALIDATION FEEDBACK" in message["content"])
    assert "grant_access" in feedback and "nothing is missing" in feedback


def test_if_the_repair_still_asks_the_question_stands(registry):
    asks = access_plan("grant_access", "mutation", {"user_id": ["jdoe"], "resource": ["VPN"]}, asks=True)
    router, inference = access_router(registry, asks, asks)
    [route] = asyncio.run(router.route_with_repair("Give jdoe VPN access, but wait for my go-ahead"))
    assert len(inference.calls) == 2
    assert route.semantic_intent.clarification_required


def test_a_question_about_a_value_the_user_never_gave_is_still_asked_at_once(registry):
    asks = access_plan("grant_access", "mutation", {"user_id": ["jdoe"]}, asks=True)
    router, inference = access_router(registry, asks)
    [route] = asyncio.run(router.route_with_repair("Give jdoe access"))
    assert len(inference.calls) == 1
    assert route.semantic_intent.clarification_required
    assert route.semantic_intent.missing_required_arguments == ["resource"]


def account_router(registry, *responses):
    selection = CandidateSet((Candidate("account-specialist", ("reset_password", "account_status")),), confidence=1)
    return local_router(registry, selection, *responses)


def reset_plan(value):
    return json.dumps({"delegations": [{"agent": "account-specialist", "instructions": "reset the password",
                                        "intent": {"summary": "reset", "effect": "mutation",
                                                   "allowed_tools": ["reset_password"], "forbidden_tools": [],
                                                   "allowed_arguments": {"user_id": [value]},
                                                   "forbidden_arguments": {}, "max_tool_calls": 1,
                                                   "clarification_required": False}}]})


def test_a_name_the_model_capitalised_binds_the_users_own_spelling(registry):
    # Recorded 5 Dec 2026 by the QA user: "Reset alice's password" bound user_id "Alice" and became a question.
    router, inference = account_router(registry, reset_plan("Alice"))
    [route] = asyncio.run(router.route_with_repair("Reset alice's password"))
    assert len(inference.calls) == 1
    assert not route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_arguments == {"user_id": ["alice"]}


def test_an_all_capitals_value_made_from_the_users_word_stays_refused(registry):
    router, _ = account_router(registry, reset_plan("ALICE"))
    [route] = asyncio.run(router.route_with_repair("Reset alice's password"))
    assert route.semantic_intent.clarification_required
    assert route.semantic_intent.allowed_arguments == {}
