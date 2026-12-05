"""The QA user (owner direction 5 Dec 2026: "the AI simulate user request like QA/QX/QC ... then after that if it
found error, it can think why the error exist"). Janus writes requests itself, routes them plan-only through its own
router while it is idle, scores each against the capabilities it expects, and explains every failure from trusted
evidence only (the routing trace's refusal and repairs), never from model text. Nothing executes."""
import asyncio
import json
from pathlib import Path

import pytest

from services import qa_user
from services.qa_user import QaCase, catalog_cases, classify_failure, cross_feature_cases, score_routes
from subagents.core.definitions.loader import load_agent_directory
from subagents.core.definitions.registry import AgentRegistry
from subagents.core.definitions.types import SemanticIntent, SpecialistRequest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def registry():
    from mcp_server import register_capability_signatures
    register_capability_signatures()
    result = AgentRegistry()
    result.register_many(load_agent_directory(ROOT / "subagents/agents"))
    return result


def route(agent, tool, *, effect="read", clarification=False):
    intent = SemanticIntent(summary="s", effect=effect, allowed_tools=[] if clarification else [tool],
                            clarification_required=clarification)
    return SpecialistRequest(agent_name=agent, instructions="i", semantic_intent=intent)


# ---- cases come from the reviewed material Janus already trusts --------------------------------------------------

def test_catalog_cases_are_the_reviewed_held_out_requests_with_their_expected_capability(registry):
    cases = catalog_cases(ROOT / "learning/config/specialists", registry)
    assert len(cases) >= 50
    assert all(isinstance(case, QaCase) and case.source == "catalog" for case in cases)
    owned = {tool for agent in registry.list_agents() for tool in agent.tools}
    assert all(len(case.expected) == 1 and case.expected[0] in owned for case in cases)
    # Boundary (refusal) cases are not routing cases: no capability is expected of them.
    assert all(case.kind in {"read", "mutation"} for case in cases)
    assert len({case.request for case in cases}) == len(cases)


def test_cross_feature_cases_join_two_reads_of_different_specialists(registry):
    singles = [c for c in catalog_cases(ROOT / "learning/config/specialists", registry) if c.kind == "read"]
    pairs = cross_feature_cases(singles, registry, limit=12, seed="qa-test")
    assert 1 <= len(pairs) <= 12
    for case in pairs:
        assert case.kind == "independent" and case.source == "composed" and len(case.expected) == 2
        owners = [{agent.name for agent in registry.list_agents() if tool in agent.tools} for tool in case.expected]
        assert not owners[0] & owners[1]  # different specialists
        assert " and " in case.request
    assert pairs == cross_feature_cases(singles, registry, limit=12, seed="qa-test")  # deterministic


# ---- scoring: the same rules as the plan-only evaluation -----------------------------------------------------------

@pytest.mark.parametrize("kind, expected, routes, passed", [
    ("read", ["user_groups"], [route("access-specialist", "user_groups")], True),
    ("read", ["user_groups"], [route("access-specialist", "group_members")], False),
    ("read", ["user_groups"], [route("access-specialist", "user_groups", clarification=True)], False),
    ("independent", ["user_groups", "jira_project_list"],
     [route("jira-specialist", "jira_project_list"), route("access-specialist", "user_groups")], True),
    ("independent", ["user_groups", "jira_project_list"], [route("access-specialist", "user_groups")], False),
])
def test_score_routes_matches_the_plan_only_evaluation(kind, expected, routes, passed):
    assert score_routes(QaCase(request="r", expected=expected, kind=kind, source="catalog"), routes)["passed"] is passed


# ---- every failure is explained from trusted evidence only --------------------------------------------------------

@pytest.mark.parametrize("error, proposed, expected, label", [
    ("Hub router produced an invalid semantic intent for specialist 'x': A non-clarification intent must contain "
     "exactly one allowed tool for the current exactly-one-call specialist runtime; it listed 2: a, b",
     None, ["a"], "several_capabilities"),
    ("Hub router returned invalid JSON at line 1, column 176: Expecting ',' delimiter.", None, ["a"], "invalid_json"),
    ("Semantic intent references untrusted or irrelevant grounded argument 'node'.", None, ["a"],
     "untrusted_argument"),
    ("Hub router produced an invalid workflow condition for specialist 'j': Conditional workflow v1 does not permit "
     "dynamic-policy mutation capabilities.", None, ["a", "b"], "condition_refused"),
    (None, [], ["a"], "no_delegation"),
    (None, ["b"], ["a"], "wrong_capability"),
    (None, ["a"], ["a", "b"], "dropped_part"),
    (None, ["a", "c"], ["a"], "extra_capability"),
])
def test_a_failure_is_classified_from_the_trusted_refusal_never_from_model_text(error, proposed, expected, label):
    assert classify_failure(error=error, proposed=proposed, expected=expected) == label


# ---- one pass: idle only, plan only, findings and one ledger row --------------------------------------------------

class Router:
    def __init__(self, plans):
        self.plans, self.requests = list(plans), []

    async def route_with_repair(self, request):
        self.requests.append(request)
        plan = self.plans.pop(0)
        if isinstance(plan, Exception):
            raise plan
        return plan


class Ledger:
    def __init__(self):
        self.rows = []

    def record(self, action, *, subject, reason, undo=None, details=None):
        self.rows.append({"action": action, "subject": subject, "reason": reason, "details": details})

    def paused(self):
        return None


def test_one_pass_routes_plan_only_records_findings_and_one_ledger_row(tmp_path):
    from subagents.core.orchestration.router import RoutingContractError

    cases = [QaCase(request="Which groups is jdoe in?", expected=["user_groups"], kind="read", source="catalog"),
             QaCase(request="List the Jira projects.", expected=["jira_project_list"], kind="read", source="catalog")]
    router = Router([[route("access-specialist", "user_groups")],
                     RoutingContractError("Hub router returned invalid JSON at line 1, column 9: Expecting value.")])
    ledger = Ledger()
    runner = qa_user.QaUser(tmp_path / "qa", router=router, ledger=ledger, cases=lambda: cases, per_pass=5)
    result = asyncio.run(runner.run_pass(idle=lambda: True))
    assert result == {"outcome": "done", "cases": 2, "passed": 1, "failed": 1, "classes": {"invalid_json": 1}}
    assert router.requests == [case.request for case in cases]
    findings = [json.loads(line) for line in (tmp_path / "qa" / "findings.jsonl").read_text().splitlines()]
    assert [(row["request"], row["passed"], row.get("class")) for row in findings] == [
        ("Which groups is jdoe in?", True, None), ("List the Jira projects.", False, "invalid_json")]
    [row] = ledger.rows
    assert row["action"] == "qa_pass" and "1 of 2 passed" in row["reason"]


def test_a_pass_stops_as_soon_as_a_user_job_arrives_and_resumes_from_the_next_case(tmp_path):
    cases = [QaCase(request=f"r{i}", expected=["user_groups"], kind="read", source="catalog") for i in range(3)]
    router = Router([[route("access-specialist", "user_groups")]] * 3)
    busy = iter([True, False])  # idle for the first case, then a user job arrives
    runner = qa_user.QaUser(tmp_path / "qa", router=router, ledger=Ledger(), cases=lambda: cases, per_pass=2)
    result = asyncio.run(runner.run_pass(idle=lambda: next(busy, False)))
    assert result["outcome"] == "yielded" and router.requests == ["r0"]
    # A new runner (an AI restart) continues after r0: the turn is kept in state.json.
    again = qa_user.QaUser(tmp_path / "qa", router=router, ledger=Ledger(), cases=lambda: cases, per_pass=2)
    asyncio.run(again.run_pass(idle=lambda: True))
    assert router.requests == ["r0", "r1", "r2"]


def test_a_paused_ledger_runs_nothing(tmp_path):
    ledger = Ledger()
    ledger.paused = lambda: {"by": "owner"}
    router = Router([])
    runner = qa_user.QaUser(tmp_path / "qa", router=router, ledger=ledger,
                            cases=lambda: [QaCase(request="r", expected=["a"], kind="read", source="catalog")])
    assert asyncio.run(runner.run_pass(idle=lambda: True))["outcome"] == "paused"
    assert router.requests == [] and ledger.rows == []


def test_a_clarification_records_which_values_were_missing_and_which_were_bound(tmp_path):
    """Live first pass, 5 Dec 2026: 3 of 4 cases chose the right capability but asked a clarification. The finding
    says which required values the contract found missing and which the plan bound, so the cause is visible."""
    asked = SpecialistRequest(agent_name="access-specialist", instructions="i", semantic_intent=SemanticIntent(
        summary="s", effect="read", allowed_tools=["check_access"], allowed_arguments={"user_id": ["jdoe"]},
        clarification_required=True, missing_required_arguments=["resource"]))
    runner = qa_user.QaUser(tmp_path / "qa", router=Router([[asked]]), ledger=Ledger(), cases=lambda: [
        QaCase(request="Does jdoe currently have VPN?", expected=["check_access"], kind="read", source="catalog")])
    asyncio.run(runner.run_pass(idle=lambda: True))
    [row] = runner.findings()
    assert row["class"] == "clarification" and row["missing"] == ["resource"] and row["bound"] == ["user_id"]
    assert "plans" in row
