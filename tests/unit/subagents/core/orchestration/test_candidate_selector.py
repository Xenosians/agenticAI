"""Candidate retrieval reduces disclosure, never the trusted authority registry."""
from dataclasses import replace
from pathlib import Path

import pytest

from services.extensions.budget import estimate_text_tokens
from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import AgentDefinition
from subagents.core.orchestration import candidate_selector as module
from subagents.core.orchestration.candidate_selector import (
    Candidate,
    CandidateSet,
    CandidateValidationError,
    DeterministicCandidateSelector,
    build_candidate_agent_specs,
    validate_candidate_set,
)
from subagents.core.orchestration.router_catalog import render_router_catalog
from tools.capability_contract import required_arguments_for
from tools.registry import get_tool


AGENTS = Path(__file__).resolve().parents[5] / "subagents/agents"


@pytest.fixture
def production_registry(monkeypatch):
    # What the hub registers in a deployment without the owner's machine-only switches.
    from subagents.hub import registered_agents

    monkeypatch.delenv("CLI_AGENT_ENABLED", raising=False)
    registry = AgentRegistry()
    registry.register_many(registered_agents(load_agent_directory(AGENTS)))
    return registry


@pytest.fixture
def owner_registry(monkeypatch):
    # The owner's machine with the local CLI agent turned on.
    from subagents.hub import registered_agents

    monkeypatch.setenv("CLI_AGENT_ENABLED", "1")
    registry = AgentRegistry()
    registry.register_many(registered_agents(load_agent_directory(AGENTS)))
    return registry


@pytest.mark.parametrize("user_request,expected", [
    ("Show Jira projects", "jira_project_list"),
    ("Check account status for alice", "account_status"),
    ("Get Jira ticket OPS-12", "ticket_get"),
    ("Create Jira ticket in OPS", "ticket_create"),
    ("Check OpenWrt firmware", "network_system_info"),
    ("List Proxmox VE nodes", "proxmox_nodes"),
    ("List jira projects and account status", "account_status"),
    ("Show git status for /tmp/demo", "workspace_git_status"),
    ("Show git log for /tmp/demo", "workspace_git_log"),
    ("Show me the contents of calculator.py in the mvp repository.", "workspace_read_text"),
    ("Execute a native process", "process_exec"),
    # The browser acceptance prompt: without "repository" in the push capability's
    # description this fell back to the whole catalog (about 19k tokens), where the
    # outbound model sometimes answered in prose instead of proposing the push.
    ("Push the committed changes in the mvp repository to its configured upstream.", "workspace_git_push"),
])
def test_tiny_production_requests_have_small_trusted_packets(production_registry, user_request, expected):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required
    assert expected in {name for candidate in selection.candidates for name in candidate.capability_names}
    assert selection.capability_count <= 12
    specs = build_candidate_agent_specs(selection, production_registry)
    assert estimate_text_tokens(render_router_catalog(specs)) <= 2500
    for spec in specs:
        for descriptor in spec["capabilities"]:
            assert descriptor["name"] in production_registry.get(spec["name"]).tools
            tool = get_tool(descriptor["name"])
            assert descriptor["risk"] == tool["risk"]
            for field in ("grounded_arguments", "derived_arguments", "condition_fields"):
                assert descriptor["intent_metadata"][field] == tool.get(field, [])
            assert descriptor["intent_metadata"]["required_arguments"] == required_arguments_for(descriptor["name"], tool)
            assert descriptor["intent_metadata"]["requires_approval"] == tool["requires_approval"]


@pytest.mark.parametrize("user_request,expected", [
    # Live 5 Dec 2026 (SUP-27): the comment's own words ("read", "planned", "test") were counted as requested
    # operations, so this fell back to the whole catalog (~45 s) and the model answered in prose. Quoted text is
    # the value to write, not the request.
    ('Add a comment to SUP-27: "Janus end-to-end test: read, planned and commented through approvals."',
     "ticket_add_comment"),
    ("Add a comment to SUP-24: \u201cPlease restart the VPN and then run the tests again.\u201d", "ticket_add_comment"),
    ('Create a Jira ticket in project SUP with summary "Delete the old backups and list the Proxmox nodes".',
     "ticket_create"),
])
def test_quoted_values_are_content_not_requested_operations(production_registry, user_request, expected):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required, selection.reason
    assert expected in {name for candidate in selection.candidates for name in candidate.capability_names}


def test_quoted_text_counts_when_the_words_around_it_name_nothing(production_registry):
    # Only quoted text, or a quoted command after a vague verb: the request is read exactly as before.
    for request in ('"List Proxmox VE nodes"', 'Please do "List Proxmox VE nodes"'):
        selection = DeterministicCandidateSelector().select(request, production_registry)
        before = DeterministicCandidateSelector()._select(request, production_registry)
        assert selection == before
        assert "proxmox_nodes" in {name for candidate in selection.candidates for name in candidate.capability_names}


@pytest.mark.parametrize("user_request", [
    'Show git status for "/tmp/demo"',
    'Run "git status" in /tmp/demo',
    'Check account status for "alice"',
    'Get Jira ticket "OPS-12"',
])
def test_a_request_that_matched_before_keeps_the_same_selection(production_registry, user_request):
    selector = DeterministicCandidateSelector()
    assert selector.select(user_request, production_registry) == selector._select(user_request, production_registry)


def test_an_unclosed_quote_is_not_treated_as_a_value(production_registry):
    # Without a closing mark nothing is quoted: the whole text stays evidence, as before.
    with_quote = DeterministicCandidateSelector().select('List Proxmox VE nodes "now', production_registry)
    assert not with_quote.fallback_required
    assert "proxmox_nodes" in {name for candidate in with_quote.candidates for name in candidate.capability_names}


def test_shared_capabilities_keep_all_owners(production_registry):
    selection = DeterministicCandidateSelector().select("Get Jira ticket OPS-12", production_registry)
    expected = {agent.name for agent in production_registry.list_agents() if "ticket_get" in agent.tools}
    actual = {candidate.agent_name for candidate in selection.candidates if "ticket_get" in candidate.capability_names}
    assert actual == expected


@pytest.mark.parametrize("user_request,expected", [
    ("Which devices are on our Tailscale network, and are they online?", "network_tailnet_devices"),
    ("List our Jira projects and their keys", "jira_project_list"),
    ("Who can reach what under our Tailscale ACL policy?", "network_tailnet_policy"),
    ("Which tailnet devices have Tailscale auto-update off?", "network_tailnet_posture"),
    ("Which Proxmox VMs are not on the tailnet?", "network_tailnet_coverage"),
])
def test_pronouns_and_auxiliaries_are_not_request_evidence(production_registry, user_request, expected):
    # "our" or "they" name no operation or resource: a clear request that uses
    # them keeps its small packet instead of falling back to the whole catalog.
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required, selection.reason
    assert expected in {name for candidate in selection.candidates for name in candidate.capability_names}


@pytest.mark.parametrize("user_request", [
    "Which of our Proxmox guests host databases?",
    "Do our database servers have a backup job?",
    "Is any database VM down or running out of disk?",
])
def test_database_host_questions_reach_the_database_inventory(production_registry, user_request):
    # The inventory is the only tool that knows which guests host databases;
    # a question that never says "Proxmox" must still find it.
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required, selection.reason
    assert "proxmox_database_inventory" in {name for candidate in selection.candidates
                                            for name in candidate.capability_names}


@pytest.mark.parametrize("user_request,expected", [
    ("When was each Proxmox guest last backed up?", "proxmox_backups"),
    ("Which VMs are overdue for a backup?", "proxmox_backups"),
    ("Is any disk failing on Proxmox node pve1?", "proxmox_node_disks"),
    ("Show the SMART health of the disks in node pve1", "proxmox_node_disks"),
    ("List the snapshots of VMID 101 on node pve1", "proxmox_guest_snapshots"),
    ("Does container 990 on fixture-node have any snapshots?", "proxmox_guest_snapshots"),
    ("Show the network bridges on Proxmox node pve1", "proxmox_node_network"),
    ("Which NIC is the uplink of vmbr0 on node fixture-node?", "proxmox_node_network"),
    ("Is high availability healthy on our Proxmox cluster?", "proxmox_ha_status"),
    ("Which HA resources are in error?", "proxmox_ha_status"),
    ("Show the SMART details of /dev/sda on node pve1", "proxmox_disk_smart"),
    ("How many reallocated sectors does disk sdb on node pve1 have?", "proxmox_disk_smart"),
    ("Does Proxmox node pve1 need a reboot for its new kernel?", "proxmox_node_maintenance"),
    ("When does the certificate on node fixture-node expire?", "proxmox_node_maintenance"),
    ("How busy was Proxmox node pve1 over the last day?", "proxmox_node_load"),
    ("Was Proxmox node fixture-node low on memory this week?", "proxmox_node_load"),
])
def test_proxmox_node_and_guest_questions_reach_their_reads(production_registry, user_request, expected):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required, selection.reason
    assert expected in {name for candidate in selection.candidates for name in candidate.capability_names}


def test_an_acronym_plural_matches_its_singular():
    # "VMs", "SSDs" or "CPUs" name the same things as "VM", "SSD" and "CPU"
    # (short words escape the general plural rule); an all-capital word such
    # as "DNS" is not a plural.
    assert module._terms("Which VMs and SSDs") == {"vm", "ssd"}
    assert module._terms("DNS and dns") == {"dns"}
    assert module._terms("CPUs, IPs") == {"cpu", "ip"}


@pytest.mark.parametrize("user_request", [
    "Is alice disabled?",
    "Is bob unlocked?",
    "Is charlie enabled?",
    "Is dana locked?",
    "Is employee47 locked or disabled?",
    "Check whether blair is disabled",
])
def test_account_security_state_language_discloses_the_read_capability(
        production_registry, user_request):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    # These are retrieval hints, not a plan: ambiguity may still require broad
    # routing. A mutation whose description mentions a disabled/locked account
    # must not crowd the actual status read out of the candidate packet.
    assert "account_status" in disclosed
    tool = get_tool("account_status")
    assert tool["effect"] == "read"
    assert tool["requires_approval"] is False
    assert tool["grounded_arguments"] == ["user_id"]


def test_account_state_alternatives_keep_unresolved_clause_fallback(production_registry):
    selection = DeterministicCandidateSelector().select(
        "Is employee47 locked or disabled?", production_registry,
    )
    # Disclosure of the right tool does not erase the selector's unresolved
    # clause evidence or turn the candidate into an executable route.
    assert selection.fallback_required
    assert selection.reason == "uncovered_request"


def test_registry_order_does_not_change_ranking(production_registry):
    reverse_registry = AgentRegistry()
    reverse_registry.register_many(list(reversed(production_registry.list_agents())))
    selector = DeterministicCandidateSelector()
    request = "Create Jira ticket in OPS"
    expected = selector.select(request, production_registry)
    assert selector.select(request, reverse_registry) == expected
    assert selector.select(request, production_registry) == expected


@pytest.mark.parametrize("user_request,expected", [
    ("Create Jira ticket in OPS", {"ticket_create"}),
    ("Get Jira ticket OPS-12", {"ticket_get"}),
    ("List jira projects and account status", {"jira_project_list", "account_status"}),
])
def test_unrelated_catalog_growth_preserves_small_supported_requests(production_registry, monkeypatch, user_request, expected):
    original_get_tool = module.get_tool
    extra_tools = {
        "canopy_register": {"description": "Create one local orchard canopy record.", "operation_kind": "create",
                            "effect": "mutation", "requires_approval": True},
        "canopy_status": {"description": "Read the presence of a local orchard canopy record.", "operation_kind": "read",
                          "effect": "read", "requires_approval": False},
    }
    for tool in extra_tools.values():
        tool.update({"resource_type": "orchard.canopy", "risk": "read", "parameters": {}, "required_arguments": []})
    production_registry.register(AgentDefinition("canopy-helper", "Handles local orchard canopy records.", "local", list(extra_tools)))
    monkeypatch.setattr(module, "get_tool", lambda name: extra_tools.get(name) or original_get_tool(name))
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required
    assert expected <= {name for candidate in selection.candidates for name in candidate.capability_names}
    assert estimate_text_tokens(render_router_catalog(build_candidate_agent_specs(selection, production_registry))) <= 2500


@pytest.mark.parametrize("user_request", ["", "hello", "quux frobnication", "' OR * NEAR( )", "👋"])
def test_no_lexical_evidence_requests_local_fallback(production_registry, user_request):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert selection.fallback_required
    assert selection.candidates == ()


def test_low_confidence_widens_and_falls_back(production_registry):
    selection = DeterministicCandidateSelector(top_k=1, widen_k=3).select("project", production_registry)
    assert selection.fallback_required
    assert selection.confidence < 0.6
    assert selection.widening_count == 1
    assert selection.capability_count == 3


def test_query_limit_does_not_silently_drop_later_requested_operations(production_registry):
    selection = DeterministicCandidateSelector(max_query_terms=2).select("jira project account status", production_registry)
    assert selection.fallback_required
    assert selection.reason == "query_limit"
    assert not selection.candidates


@pytest.mark.parametrize("user_request,expected", [
    ("List Jira projects and account status", {"jira_project_list", "account_status"}),
    ("Show git status and execute native process", {"workspace_git_status", "process_exec"}),
])
def test_independent_operations_are_disclosed_or_require_local_fallback(production_registry, user_request, expected):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    # Retrieval may prefer one task so strongly that the other falls outside the
    # compact packet. It must then request broad local routing, never silently
    # present the incomplete subset as the whole request.
    assert expected <= disclosed or selection.fallback_required


def test_request_coverage_widens_before_falling_back(production_registry):
    selection = DeterministicCandidateSelector().select("List jira projects and account status", production_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required
    assert {"jira_project_list", "account_status"} <= disclosed
    assert selection.capability_count <= 12
    assert estimate_text_tokens(render_router_catalog(build_candidate_agent_specs(selection, production_registry))) <= 2500


@pytest.mark.parametrize("user_request", [
    "Inspect the current developer workspace project and report its project type and the governed developer operations available.",
    "Inspect the workspace project and report its project type and available governed developer operations.",
])
def test_description_backed_output_clauses_do_not_force_local_fallback(production_registry, user_request):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert not selection.fallback_required
    assert "workspace_project_info" in {
        name for candidate in selection.candidates for name in candidate.capability_names
    }
    assert estimate_text_tokens(render_router_catalog(build_candidate_agent_specs(selection, production_registry))) <= 2500


@pytest.mark.parametrize("literal", ["ls", "unregistered_executable"])
def test_unknown_exact_code_literal_cannot_be_replaced_by_generic_prose(production_registry, literal):
    selection = DeterministicCandidateSelector().select(f"Run the exact bounded command `{literal}`", production_registry)
    assert selection.fallback_required


def test_catalog_known_code_literal_remains_retrievable(production_registry):
    selection = DeterministicCandidateSelector().select("Show `git` status", production_registry)
    assert not selection.fallback_required
    assert "workspace_git_status" in {
        name for candidate in selection.candidates for name in candidate.capability_names
    }


@pytest.mark.parametrize("user_request", [
    "List Jira projects and frobnicate quux",
    "List Jira projects and frobnicate",
    "List Jira projects; frobnicate",
    "List Jira projects then frobnicate",
    "Show Git branches and run a shell command",
])
def test_strong_first_task_does_not_hide_unresolved_later_task(production_registry, user_request):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    assert selection.fallback_required
    assert selection.reason == "uncovered_request"


def test_oversized_disclosure_falls_back_without_dropping_candidates(production_registry):
    request = "Create Jira ticket in OPS"
    normal = DeterministicCandidateSelector().select(request, production_registry)
    bounded = DeterministicCandidateSelector(max_packet_tokens=100).select(request, production_registry)
    assert not normal.fallback_required
    assert bounded.fallback_required
    assert bounded.reason == "packet_limit"
    assert bounded.candidates == normal.candidates
    assert bounded.widening_count == normal.widening_count


@pytest.mark.parametrize("candidate", [
    Candidate("invented-specialist", ("ticket_get",)),
    Candidate("jira-specialist", ("invented-tool",)),
    Candidate("jira-specialist", ("account_status",)),
    Candidate("jira-specialist", ("ticket_get", "ticket_get")),
    Candidate("jira-specialist", ()),
    Candidate(" jira-specialist", ("ticket_get",)),
])
def test_unknown_or_unowned_selector_output_is_rejected_before_disclosure(production_registry, candidate):
    selection = CandidateSet((candidate,), confidence=1.0)
    with pytest.raises(CandidateValidationError):
        build_candidate_agent_specs(selection, production_registry)


def test_mixed_valid_and_invalid_output_rejects_whole_selection(production_registry):
    selection = CandidateSet((
        Candidate("jira-specialist", ("ticket_get",)),
        Candidate("account-specialist", ("ticket_get",)),
    ), confidence=1.0)
    with pytest.raises(CandidateValidationError, match="unowned"):
        validate_candidate_set(selection, production_registry)


@pytest.mark.parametrize("overrides", [
    {"confidence": float("nan")}, {"confidence": float("inf")}, {"confidence": 1.1},
    {"confidence": True}, {"widening_count": -1}, {"widening_count": True},
    {"fallback_required": "false"}, {"candidates": []},
])
def test_untrusted_candidate_accounting_is_validated(production_registry, overrides):
    with pytest.raises(CandidateValidationError):
        validate_candidate_set(replace(CandidateSet(), **overrides), production_registry)


def test_disclosure_rechecks_registry_after_selection(production_registry):
    selection = CandidateSet((Candidate("jira-specialist", ("ticket_get",)),))
    production_registry.get("jira-specialist").tools.remove("ticket_get")
    with pytest.raises(CandidateValidationError):
        build_candidate_agent_specs(selection, production_registry)


def test_compact_packet_never_resolves_or_discloses_bounded_values(production_registry, monkeypatch):
    tool = get_tool("ticket_get")
    def forbidden_resolver():
        raise AssertionError("Candidate disclosure must not resolve runtime argument values")
    monkeypatch.setitem(tool, "argument_values_resolver", forbidden_resolver)
    monkeypatch.setitem(tool, "examples", ["PRIVATE_EXAMPLE" * 1000])
    monkeypatch.setitem(tool, "bounded_argument_values", {"ticket_id": ["PRIVATE_VALUE"]})
    selection = CandidateSet((Candidate("jira-specialist", ("ticket_get",)),))
    specs = build_candidate_agent_specs(selection, production_registry)
    packet = render_router_catalog(specs)
    assert "PRIVATE_EXAMPLE" not in packet
    assert "PRIVATE_VALUE" not in packet
    assert "bounded_argument_values" not in packet
    assert "argument_schema" not in packet
    assert "argument_values_resolver" not in packet
    metadata = specs[0]["capabilities"][0]["intent_metadata"]
    assert metadata["condition_fields"] == tool.get("condition_fields", [])
    assert metadata["grounded_argument_descriptions"]


def test_arbitrary_catalog_names_are_retrieved_without_domain_routes(monkeypatch):
    registry = AgentRegistry()
    registry.register(AgentDefinition("orchard-helper", "Looks after orchard harvests.", "local", ["inspect_pomelo"]))
    tool = {"description": "Inspect pomelo ripeness", "resource_type": "orchard.pomelo",
            "operation_kind": "read", "risk": "read", "effect": "read", "permission": "orchard.read", "requires_approval": False,
            "parameters": {}, "required_arguments": []}
    monkeypatch.setattr(module, "get_tool", lambda name: tool if name == "inspect_pomelo" else None)
    selection = DeterministicCandidateSelector().select("inspect pomelo", registry)
    assert not selection.fallback_required
    assert selection.candidates == (Candidate("orchard-helper", ("inspect_pomelo",)),)


def test_arbitrary_description_outputs_support_conjunctions_without_identity_tokens(monkeypatch):
    registry = AgentRegistry()
    registry.register(AgentDefinition("orchard-helper", "Looks after orchard harvests.", "local", ["inspect_pomelo"]))
    tool = {"description": "Inspect pomelo ripeness and report harvest quality and available orchard operations.",
            "resource_type": "orchard.pomelo", "operation_kind": "read", "risk": "read", "effect": "read",
            "permission": "orchard.read", "requires_approval": False, "parameters": {}, "required_arguments": []}
    monkeypatch.setattr(module, "get_tool", lambda name: tool if name == "inspect_pomelo" else None)
    selection = DeterministicCandidateSelector().select(
        "Inspect pomelo and report its harvest quality and available orchard operations", registry)
    assert not selection.fallback_required
    assert selection.candidates == (Candidate("orchard-helper", ("inspect_pomelo",)),)


def test_weaker_tail_ties_do_not_make_stronger_candidates_ambiguous(monkeypatch):
    registry = AgentRegistry()
    names = ["inspect_pomelo", *(f"observe_pomelo_{index}" for index in range(4))]
    registry.register(AgentDefinition("orchard-helper", "Looks after orchard harvests.", "local", names))
    tool = {"description": "Inspect pomelo ripeness", "resource_type": "orchard.pomelo", "operation_kind": "read",
            "risk": "read", "effect": "read", "permission": "orchard.read", "requires_approval": False,
            "parameters": {}, "required_arguments": []}
    monkeypatch.setattr(module, "get_tool", lambda name: tool if name in names else None)
    selection = DeterministicCandidateSelector(top_k=2, widen_k=3).select("inspect pomelo", registry)
    assert not selection.fallback_required
    assert "inspect_pomelo" in selection.candidates[0].capability_names
    assert selection.capability_count == 2
    assert selection.widening_count == 0


def test_unresolved_identical_capabilities_force_fallback(monkeypatch):
    registry = AgentRegistry()
    names = [f"opaque{index}" for index in range(4)]
    registry.register(AgentDefinition("helper", "Inspect pomelo ripeness.", "local", names))
    other_names = [f"other{index}" for index in range(5)]
    registry.register(AgentDefinition("other", "Unrelated tasks.", "local", other_names))
    tool = {"description": "Inspect pomelo ripeness", "resource_type": "orchard.pomelo", "operation_kind": "read"}
    monkeypatch.setattr(module, "get_tool", lambda name: tool if name in names else {"description": "Unrelated task"} if name in other_names else None)
    selection = DeterministicCandidateSelector(top_k=1, widen_k=2).select("inspect pomelo", registry)
    assert selection.fallback_required
    assert selection.widening_count == 1
    assert selection.reason == "ambiguous_boundary"
    assert selection.capability_count == 2


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"widen_k": 0}, {"top_k": True}, {"top_k": 4, "widen_k": 2},
                                    {"max_packet_tokens": 0}, {"max_packet_tokens": True}])
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        DeterministicCandidateSelector(**kwargs)


# Owner, 5 Dec 2026: "all features can interract with each other no matter the user request is". Plan-only eval
# (cross-feature baseline 2/8): a request whose parts belong to different specialists fell back to the whole
# catalog, where the local Hub dropped a part or picked the wrong specialist ("Is node X healthy, and which Jira
# projects can I see?" became one router-health read). Each part matched on its own.
@pytest.mark.parametrize("user_request,expected", [
    ("Is the Proxmox node fixture-node healthy, and which Jira projects can I see?",
     {"proxmox_node_maintenance", "jira_project_list"}),
    ("List the Jira projects I can see and check account status for alice", {"jira_project_list", "account_status"}),
])
def test_parts_owned_by_different_specialists_each_bring_their_own_packet(production_registry, user_request,
                                                                          expected):
    selection = DeterministicCandidateSelector().select(user_request, production_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    assert expected <= disclosed
    assert selection.reason == "clause_union"
    assert len(selection.candidates) >= 2
    assert estimate_text_tokens(render_router_catalog(build_candidate_agent_specs(selection, production_registry))) <= 2500


@pytest.mark.parametrize("user_request", [
    "List Jira projects and frobnicate quux",  # a part that matches nothing still falls back
    "Who is on our wifi right now, and which groups is jdoe in?",  # a vague part still falls back
    "Show Git branches and run a shell command",  # both parts belong to one specialist: unchanged
])
def test_the_clause_union_needs_every_part_matched_and_more_than_one_specialist(production_registry, user_request):
    selector = DeterministicCandidateSelector()
    selection = selector.select(user_request, production_registry)
    assert selection.reason != "clause_union"
    assert selection == selector._select(user_request, production_registry) or selection.reason != "clause_union"


@pytest.mark.parametrize("user_request,expected", [
    ("Which installed program can query JSON?", "cli_lookup"),
    ("Show the usage text of jq", "cli_usage"),
])
def test_on_the_owners_machine_cli_requests_reach_the_cli_specialist(owner_registry, user_request, expected):
    selection = DeterministicCandidateSelector().select(user_request, owner_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    assert expected in disclosed


def test_explicit_workspace_execution_uses_the_workspace_process_contract(owner_registry):
    selection = DeterministicCandidateSelector().select("Run pwd in the workspace.", owner_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    assert selection.reason == "workspace_execution_context"
    assert disclosed == {"process_exec"}
    assert not disclosed & {"cli_run", "cli_lookup", "cli_usage"}


def test_explicit_workspace_execution_routes_when_owner_only_cli_is_disabled(production_registry):
    selection = DeterministicCandidateSelector().select("Run pwd in the workspace.", production_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    assert disclosed == {"process_exec"}


def test_explicit_workspace_semantic_operation_keeps_its_specific_capability(owner_registry):
    selection = DeterministicCandidateSelector().select("Run the tests in the workspace.", owner_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    assert "workspace_run_tests" in disclosed
    assert "process_exec" not in disclosed
    assert not disclosed & {"cli_run", "cli_lookup", "cli_usage"}


@pytest.mark.parametrize("user_request", [
    # Live 6 Dec 2026 (routing eval and chat): the request names a program and nothing in the catalog named one, so
    # the selector fell back (jq: the hub returned no step) or disclosed workspace/Jira reads instead of cli_run.
    'Use jq to get the name field from {"name": "alpha"}',
    "Use base64 to encode the text janus",
    "Use gzip to compress the text hello janus",
    "Compute 12*12 with bc",
])
def test_a_request_naming_an_installed_program_discloses_cli_run(owner_registry, user_request):
    selection = DeterministicCandidateSelector().select(user_request, owner_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    # Only the run: live 6 Dec 2026, with find, help and run disclosed the hub listed find and run in one step.
    assert disclosed == {"cli_run"}


def test_a_request_about_a_named_program_keeps_its_help_and_find(owner_registry):
    selection = DeterministicCandidateSelector().select("How do I use jq?", owner_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not selection.fallback_required, selection.reason
    assert {"cli_usage", "cli_run"} <= disclosed


def test_without_the_owners_switch_a_program_name_discloses_no_cli_capability(production_registry):
    selection = DeterministicCandidateSelector().select("Use base64 to encode the text janus", production_registry)
    disclosed = {name for candidate in selection.candidates for name in candidate.capability_names}
    assert not disclosed & {"cli_run", "cli_lookup", "cli_usage"}


@pytest.mark.parametrize("text,program,named", [
    ("Use jq to get the name field", "jq", True),
    ("Compute 12*12 with bc", "bc", True),
    ("pipe it through `jq` please", "jq", True),
    ("jq -r .name on this", "jq", True),
    ("Show tickets sorted by date", "date", False),
    ("Which file changed last?", "file", False),
    ("Use jquery to build the page", "jq", False),
])
def test_a_program_counts_only_where_a_request_names_a_program(text, program, named):
    from subagents.core.orchestration.candidate_selector import _names_program

    assert _names_program(text, program) is named
