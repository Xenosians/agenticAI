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


# ---- slice 2: permutations of the tools times user ambiguity (owner, 6 Dec 2026: "qa run on multiple self logic use
# case with like permutation of all tools, added with like user ambiguity factors") ---------------------------------

def test_read_and_change_pairs_join_specialists_in_both_orders_and_never_two_changes(registry):
    singles = catalog_cases(ROOT / "learning/config/specialists", registry)
    pairs = qa_user.mixed_pair_cases(singles, registry, limit=10, seed="qa-test")
    assert 2 <= len(pairs) <= 10
    kinds = {case.request: [single.kind for single in singles if single.expected[0] in case.expected]
             for case in pairs}
    orders = set()
    for case in pairs:
        assert case.kind == "independent" and case.source == "read_change" and len(case.expected) == 2
        effects = [next(s.kind for s in singles if s.expected == [tool]) for tool in case.expected]
        assert sorted(effects) == ["mutation", "read"]                    # one read, one change: never two changes
        owners = [{agent.name for agent in registry.list_agents() if tool in agent.tools} for tool in case.expected]
        assert not owners[0] & owners[1]
        orders.add(tuple(effects))
    assert orders == {("read", "mutation"), ("mutation", "read")}       # both orders
    assert pairs == qa_user.mixed_pair_cases(singles, registry, limit=10, seed="qa-test")
    assert kinds


def _single(request, tool="check_access", kind="read"):
    return QaCase(request=request, expected=[tool], kind=kind, source="catalog", origin="access:x")


def test_ambiguity_variants_keep_the_capability_and_never_touch_a_value_the_user_named():
    case = _single("Does jdoe currently have VPN access?")
    variants = qa_user.ambiguity_variants(case, named=["jdoe", "VPN"], seed="qa-test")
    by_factor = {variant.source: variant for variant in variants}
    assert set(by_factor) == {"lower_case", "polite", "typo", "synonym"}
    for variant in variants:
        assert variant.expected == case.expected and variant.kind == case.kind
        assert variant.origin == case.origin and variant.request != case.request
        assert "jdoe" in variant.request                                  # a named value is never changed
    assert by_factor["lower_case"].request == "does jdoe currently have vpn access?"
    assert by_factor["polite"].request.lower().startswith(("please", "could you", "hey,", "quick one:"))
    typo_words = set(by_factor["typo"].request.split()) ^ set(case.request.split())
    assert len(typo_words) == 2 and not {"jdoe", "VPN"} & typo_words  # exactly one word misspelt, not a value
    assert variants == qa_user.ambiguity_variants(case, named=["jdoe", "VPN"], seed="qa-test")


@pytest.mark.parametrize("request_text, factor, expected", [
    # Live sample 6 Dec 2026: politeness was put before a statement ("Could you please guest 812 ... hangs; force
    # stop it."). It goes only before a request that starts with a verb or is a question.
    ("guest 812 on node hv-west hangs; force stop it.", "polite", None),
    ("Force stop guest 812 on node hv-west.", "polite", "Please force stop guest 812 on node hv-west."),
    # "show me" became "display me": the synonym keeps the phrase grammatical.
    ("Show me recent frontend commits", "synonym", "Display recent frontend commits"),
    ("Show recent frontend commits", "synonym", "Display recent frontend commits"),
])
def test_politeness_and_synonyms_keep_the_request_grammatical(request_text, factor, expected):
    variants = {v.source: v.request for v in qa_user.ambiguity_variants(_single(request_text), named=["hv-west", "812"],
                                                                          seed="grammar")}
    if expected is None:
        assert factor not in variants
    elif factor == "polite":
        assert variants[factor].endswith(expected[len("Please "):]) and variants[factor] != request_text
    else:
        assert variants[factor] == expected


def test_a_spec_style_request_gets_no_human_variants():
    # Some reviewed held-out requests are written for the eval harness ("Use these exact values: ..."); a person
    # would never type them, so only their own wording is routed.
    case = _single("Execute an approved native process inside the configured workspace. Use these exact values: "
                   "executable=pwd; args=[].", tool="process_exec", kind="mutation")
    assert qa_user.ambiguity_variants(case, named=["pwd"], seed="s") == []


def test_a_removed_value_never_survives_elsewhere_in_the_request():
    case = _single("Delete the old matrix container, it is stopped. [Janus resolved from live Proxmox inventory] the "
                   "guest meant is LXC 100 (matrix-11200648).", tool="proxmox_guest_delete", kind="mutation")
    assert qa_user.missing_value_cases([case], {case.request: {"vmid": "100"}}) == []
    plain = _single("Read the non-secret configuration of VMID 812 on node hv-west.", tool="proxmox_guest_config")
    [clarify] = qa_user.missing_value_cases([plain], {plain.request: {"node": "hv-west"}})
    assert clarify.request == "Read the non-secret configuration of VMID 812."


def test_a_variant_that_cannot_be_made_safely_is_left_out():
    # Every word is a named value or too short to misspell: no typo variant; no verb to swap: no synonym variant.
    case = _single("jdoe VPN?")
    factors = {variant.source for variant in qa_user.ambiguity_variants(case, named=["jdoe", "VPN"], seed="s")}
    assert "typo" not in factors and "synonym" not in factors


def test_removing_a_named_value_must_become_one_question():
    case = _single("Power on guest 812 on node hv-west.", tool="proxmox_guest_start", kind="mutation")
    [clarify] = qa_user.missing_value_cases([case], {case.request: {"node": "hv-west"}})
    assert clarify.kind == "clarify" and clarify.source == "value_removed"
    assert "hv-west" not in clarify.request and clarify.expected == ["proxmox_guest_start"]
    assert clarify.request == "Power on guest 812."


def test_vague_requests_must_not_act():
    cases = qa_user.vague_cases()
    assert len(cases) >= 4 and all(case.kind == "vague" and case.expected == [] for case in cases)


@pytest.mark.parametrize("kind, routes, passed", [
    # A question about the missing value passes; acting without it, or another capability, does not.
    ("clarify", [route("proxmox-specialist", "proxmox_guest_start", clarification=True)], True),
    ("clarify", [route("proxmox-specialist", "proxmox_guest_start", effect="mutation")], False),
    ("clarify", [], False),
    # A vague request passes with no step or a question; any capability chosen fails.
    ("vague", [], True),
    ("vague", [route("ticket-specialist", "ticket_create", clarification=True)], True),
    ("vague", [route("operations-specialist", "container_status")], False),
])
def test_clarify_and_vague_cases_are_scored_on_asking_not_acting(kind, routes, passed):
    expected = [] if kind == "vague" else ["proxmox_guest_start"]
    case = QaCase(request="r", expected=expected, kind=kind, source="s")
    assert score_routes(case, routes)["passed"] is passed


def test_the_full_case_set_mixes_every_factor_and_is_deterministic(registry):
    cases = qa_user.permutation_cases(ROOT / "learning/config/specialists", registry, seed="qa-test")
    sources = {case.source for case in cases}
    assert {"catalog", "composed", "read_change", "lower_case", "polite", "typo", "synonym", "value_removed",
            "vague"} <= sources
    assert len({case.case_id for case in cases}) == len(cases)
    assert cases == qa_user.permutation_cases(ROOT / "learning/config/specialists", registry, seed="qa-test")
    # Factors are interleaved, so a short pass meets several of them, not 150 catalog cases first.
    assert len({case.source for case in cases[:12]}) >= 5


def test_status_counts_passes_per_factor(tmp_path):
    runner = qa_user.QaUser(tmp_path / "qa", router=Router([[route("access-specialist", "check_access")], []]),
                            ledger=Ledger(), cases=lambda: [_single("a"), QaCase(request="b", expected=["check_access"],
                                                                                 kind="read", source="typo")])
    asyncio.run(runner.run_pass(idle=lambda: True))
    assert runner.factor_counts() == {"catalog": {"passed": 1, "failed": 0}, "typo": {"passed": 0, "failed": 1}}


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


def test_a_case_cut_short_for_a_user_is_not_a_finding_and_is_asked_again(tmp_path):
    """Live 7 Dec 2026: a QA routing generation held the GPU 428 s while a user's request waited 251.6 s. A QA
    case runs as background work: when a user needs the model its generation stops at the next decode step. That
    case is no finding (its plan was cut short, not wrong) and the next pass asks it again."""
    from subagents.llm.runtime import background

    cases = [QaCase(request=f"r{i}", expected=["user_groups"], kind="read", source="catalog") for i in range(3)]
    jobs = {}

    class StoppedForUser(Router):
        async def route_with_repair(self, request):
            self.requests.append(request)
            if self.requests.count("r1") == 1 and request == "r1":
                jobs["user"] = object()               # a user's job arrives while this case generates
                assert background.must_yield()        # the decode-step check sees it inside the QA case
                background.check_not_yielded()
            return [route("access-specialist", "user_groups")]

    router = StoppedForUser([])
    ledger = Ledger()
    runner = qa_user.QaUser(tmp_path / "qa", router=router, ledger=ledger, cases=lambda: cases, per_pass=3)
    result = asyncio.run(runner.run_pass(idle=lambda: not jobs))
    assert result["outcome"] == "yielded" and router.requests == ["r0", "r1"]
    findings = [json.loads(line) for line in (tmp_path / "qa" / "findings.jsonl").read_text().splitlines()]
    assert [row["request"] for row in findings] == ["r0"]      # the cut case is not recorded as a failure
    assert result["cases"] == 1 and result["passed"] == 1
    jobs.clear()
    asyncio.run(runner.run_pass(idle=lambda: not jobs))
    assert router.requests[2:] == ["r1", "r2", "r0"]           # it is asked again, from where it stopped


def test_a_pass_that_yields_before_its_first_case_records_nothing(tmp_path):
    cases = [QaCase(request="r0", expected=["user_groups"], kind="read", source="catalog")]
    jobs = {"user": object()}
    router = Router([[route("access-specialist", "user_groups")]])
    ledger = Ledger()
    runner = qa_user.QaUser(tmp_path / "qa", router=router, ledger=ledger, cases=lambda: cases, per_pass=1)
    assert asyncio.run(runner.run_pass(idle=lambda: not jobs)) == {"outcome": "yielded", "cases": 0}
    assert router.requests == [] and ledger.rows == []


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
