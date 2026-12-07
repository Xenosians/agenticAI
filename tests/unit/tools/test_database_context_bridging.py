"""Context bridging for database guests (owner, 1 December 2026: "reduce the training load but help understand
human context better").

The owner's live session on 26 Nov failed 7 times asking for one PostgreSQL database. Two of the causes are
fixed in trusted code here, with no training at all:

(a) the hostname is a derived value the owner never named: when it is left out, Janus picks a deterministic
    one from the engine and version (``db-postgresql-17``), shown in the approval like every other value;
(b) the engine words people type ("postgre", "postgres", "posgresql", "pg", "mysql", "maria") name exactly
    one engine through the existing trusted alias path, so they ground to it and the approval shows the
    exact engine.
"""
import pytest

from services.database_guests import DATABASE_ENGINE_ALIASES, DATABASE_ENGINES, default_hostname
from subagents.core.tooling.capabilities import trusted_argument_aliases
from subagents.core.tooling.gateway import validate_grounded_arguments
from tools.registry import TOOLS


@pytest.fixture(autouse=True)
def machine_profile(monkeypatch):
    """This deployment's guest placement, as its pinned machine profile declares it (FR-106)."""
    from services.lua_adapters import profile
    from tests.unit.tools.test_database_create_tool import PLACEMENT

    monkeypatch.setattr(profile, "guest_policy", lambda: PLACEMENT)


@pytest.mark.parametrize("engine, version, expected", [
    ("postgresql", "17-alpine", "db-postgresql-17"),
    ("postgresql", "16", "db-postgresql-16"),
    ("mariadb", "11.8", "db-mariadb-11"),
    ("mariadb", "11.4.2-noble", "db-mariadb-11"),
])
def test_a_missing_hostname_gets_a_deterministic_default_from_engine_and_version(engine, version, expected):
    assert default_hostname(engine, version) == expected


def test_the_default_hostname_is_a_valid_one():
    from services.database_guests import HOSTNAME

    for engine in DATABASE_ENGINES:
        assert HOSTNAME.fullmatch(default_hostname(engine, "17-alpine"))


def test_the_database_tool_no_longer_requires_a_hostname():
    tool = TOOLS["proxmox_database_create"]

    assert "hostname" not in tool["required_arguments"]
    assert "hostname" in tool["parameters"]


def test_the_policy_fills_the_default_hostname_into_the_frozen_plan(monkeypatch):
    from subagents.core.tooling.gateway import resolve_policy_execution_arguments
    from tests.unit.tools.test_database_create_tool import BridgedCluster
    from tools.proxmox import catalog as proxmox_catalog

    cluster = BridgedCluster()
    monkeypatch.setattr(proxmox_catalog, "_policy_service", lambda: cluster.service())
    tool = TOOLS["proxmox_database_create"]
    asked = {"node": "fixture-node", "engine": "postgresql", "version": "17-alpine"}

    result = tool["policy_resolver"](**asked)
    resolved, error = resolve_policy_execution_arguments(tool_name="proxmox_database_create", tool=tool,
                                                         original_arguments=dict(asked), policy_result=result)

    assert error is None, error
    assert resolved is not None
    # The default lives only in the frozen plan: no model-facing argument is added or changed.
    assert resolved["plan"]["hostname"] == "db-postgresql-17"
    assert "hostname" not in resolved


def test_the_approved_plan_with_the_default_hostname_runs_and_a_swapped_one_is_refused(monkeypatch, tmp_path):
    from services.extensions.context import request_owner
    from services.extensions.database_credentials import DatabaseCredentials
    from services.extensions.store import ExtensionStore
    from subagents.core.tooling.gateway import resolve_policy_execution_arguments
    from tests.unit.tools.test_database_create_tool import BridgedCluster, Server
    from tools.proxmox import catalog as proxmox_catalog
    from tools.proxmox.mcp import register_proxmox_tools

    cluster = BridgedCluster()
    monkeypatch.setattr(proxmox_catalog, "_policy_service", lambda: cluster.service())
    store = DatabaseCredentials(ExtensionStore(tmp_path))
    monkeypatch.setattr("services.extensions.database_credentials.database_credentials", lambda: store)
    monkeypatch.setattr("tools.proxmox.mcp.reachable", lambda address, port, timeout=3.0: True)
    tool = TOOLS["proxmox_database_create"]
    asked = {"node": "fixture-node", "engine": "postgresql", "version": "17-alpine"}
    resolved, _ = resolve_policy_execution_arguments(tool_name="proxmox_database_create", tool=tool,
                                                     original_arguments=dict(asked),
                                                     policy_result=tool["policy_resolver"](**asked))
    assert resolved is not None
    server = Server()
    register_proxmox_tools(server, cluster.service())
    token = request_owner.set("owner-a")
    try:
        swapped = server.tools["proxmox_database_create"](**{**resolved, "hostname": "db-other"})
        assert (swapped.ok, swapped.status) == (False, "denied") and cluster.posts == []
        receipt = server.tools["proxmox_database_create"](**resolved)
    finally:
        request_owner.reset(token)
    assert (receipt.ok, receipt.status) == (True, "executed"), receipt


def test_a_named_hostname_is_kept_exactly(monkeypatch):
    from tests.unit.tools.test_database_create_tool import BridgedCluster
    from tools.proxmox import catalog as proxmox_catalog

    cluster = BridgedCluster()
    monkeypatch.setattr(proxmox_catalog, "_policy_service", lambda: cluster.service())
    result = TOOLS["proxmox_database_create"]["policy_resolver"](
        node="fixture-node", engine="postgresql", version="17-alpine", hostname="db-orders")

    assert result["execution_arguments"]["plan"]["hostname"] == "db-orders"


@pytest.mark.parametrize("typed, engine", [
    ("postgre", "postgresql"), ("postgres", "postgresql"), ("posgresql", "postgresql"),
    ("postgressql", "postgresql"), ("pg", "postgresql"), ("psql", "postgresql"),
    ("mysql", "mariadb"), ("maria", "mariadb"), ("maria db", "mariadb"),
])
def test_everyday_engine_words_name_exactly_one_engine(typed, engine):
    assert DATABASE_ENGINE_ALIASES[engine].count(typed) == 1
    aliases = trusted_argument_aliases("proxmox_database_create", TOOLS["proxmox_database_create"])
    assert aliases["engine"][typed] == engine


@pytest.mark.parametrize("request_text", [
    "create postgre database for me on fixture-node, 17-alpine",
    "fixture-node with posgresql the version is 17-alpine",
    "make a pg database on fixture-node version 17-alpine",
])
def test_a_request_naming_the_engine_by_an_everyday_word_grounds_the_engine(request_text):
    tool = TOOLS["proxmox_database_create"]
    valid, error = validate_grounded_arguments(
        request_text, {"node": "fixture-node", "engine": "postgresql", "version": "17-alpine"},
        tool["grounded_arguments"], aliases=trusted_argument_aliases("proxmox_database_create", tool))

    assert valid, error


def test_an_engine_the_request_never_names_is_still_refused():
    tool = TOOLS["proxmox_database_create"]
    valid, _ = validate_grounded_arguments(
        "create a database on fixture-node version 17-alpine", {"node": "fixture-node", "engine": "mariadb",
                                                               "version": "17-alpine"},
        tool["grounded_arguments"], aliases=trusted_argument_aliases("proxmox_database_create", tool))

    assert not valid


def test_no_alias_names_two_engines_or_shadows_an_engine():
    seen = {}
    for engine, aliases in DATABASE_ENGINE_ALIASES.items():
        assert engine in DATABASE_ENGINES
        for alias in aliases:
            assert alias not in DATABASE_ENGINES and alias not in seen, alias
            seen[alias] = engine


def test_a_proposal_that_writes_an_alias_as_the_value_is_normalized_to_the_exact_engine():
    from subagents.core.tooling.capabilities import normalize_argument_values

    tool = TOOLS["proxmox_database_create"]
    assert normalize_argument_values(tool, {"engine": "Postgres", "version": "17-alpine"}) == {
        "engine": "postgresql", "version": "17-alpine"}
    assert normalize_argument_values(tool, {"engine": "mysql"})["engine"] == "mariadb"
    # An unknown word is left as it is, so the plan still refuses it by name.
    assert normalize_argument_values(tool, {"engine": "mongodb"})["engine"] == "mongodb"


@pytest.mark.parametrize("router_value, request_text", [
    ("posgresql", "fixture-node with posgresql the version is 17-alpine"),
    ("postgresql", "fixture-node with posgresql the version is 17-alpine"),
    ("postgre", "create postgre database on fixture-node 17-alpine"),
])
def test_the_routing_contract_binds_the_exact_engine_from_an_everyday_word(router_value, request_text):
    from pathlib import Path

    from subagents.core.definitions.loader import load_agent_definition
    from subagents.core.orchestration.intent_contract import parse_semantic_intent

    agent = load_agent_definition(Path(__file__).resolve().parents[3] / "subagents/agents/proxmox-specialist.md")
    intent = parse_semantic_intent({
        "summary": "Create a PostgreSQL database.", "effect": "mutation",
        "allowed_tools": ["proxmox_database_create"], "forbidden_tools": [],
        "allowed_arguments": {"node": ["fixture-node"], "engine": [router_value], "version": ["17-alpine"]},
        "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False},
        agent=agent, user_request=request_text)

    assert intent is not None and intent.allowed_arguments["engine"] == ["postgresql"]
    assert intent.clarification_required is False


def test_the_routing_contract_never_binds_an_engine_the_request_does_not_name():
    from pathlib import Path

    from subagents.core.definitions.loader import load_agent_definition
    from subagents.core.orchestration.intent_contract import parse_semantic_intent

    agent = load_agent_definition(Path(__file__).resolve().parents[3] / "subagents/agents/proxmox-specialist.md")
    intent = parse_semantic_intent({
        "summary": "Create a database.", "effect": "mutation",
        "allowed_tools": ["proxmox_database_create"], "forbidden_tools": [],
        "allowed_arguments": {"node": ["fixture-node"], "engine": ["mariadb"], "version": ["17-alpine"]},
        "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False},
        agent=agent,
        user_request="create postgre database on fixture-node 17-alpine")

    assert intent is None or "mariadb" not in intent.allowed_arguments.get("engine", [])


def test_a_follow_up_keeps_the_engine_named_in_the_request_it_completes():
    # The owner's 26 Nov turns: "create postgre database for me" -> Janus asked for node and version ->
    # "fixture-node, 17-alpine" -> Janus asked for the engine again. The reply joins the request it
    # completes (saved clarification record); the everyday engine word in it now grounds the engine.
    from pathlib import Path

    from subagents.core.definitions.loader import load_agent_definition
    from subagents.core.orchestration.clarification import grounding_request
    from subagents.core.orchestration.intent_contract import parse_semantic_intent

    asked = {"role": "assistant", "content": "Please provide the following required values before I continue: "
                                             "node, version.",
             "result_evidence": {"job_id": "job-1", "job_status": "completed", "results_truncated": False,
                                 "results": [{"agent_name": "proxmox-specialist",
                                              "status": "clarification_required",
                                              "outcome_code": "semantic_clarification_required"}]}}
    grounding = grounding_request("fixture-node, 17-alpine",
                                  [{"role": "user", "content": "create postgre database for me"}, asked])
    agent = load_agent_definition(Path(__file__).resolve().parents[3] / "subagents/agents/proxmox-specialist.md")
    intent = parse_semantic_intent({
        "summary": "Create a PostgreSQL database.", "effect": "mutation",
        "allowed_tools": ["proxmox_database_create"], "forbidden_tools": [],
        "allowed_arguments": {"node": ["fixture-node"], "engine": ["postgresql"], "version": ["17-alpine"]},
        "forbidden_arguments": {}, "max_tool_calls": 1, "clarification_required": False},
        agent=agent, user_request=grounding)

    assert intent is not None
    assert intent.allowed_arguments == {"node": ["fixture-node"], "engine": ["postgresql"], "version": ["17-alpine"]}
    tool = TOOLS["proxmox_database_create"]
    valid, error = validate_grounded_arguments(
        grounding, {"node": "fixture-node", "engine": "postgresql", "version": "17-alpine"},
        tool["grounded_arguments"], aliases=trusted_argument_aliases("proxmox_database_create", tool))
    assert valid, error
