"""The everyday-request cases stay true to the capability catalog, so a measurement never fails because of its own file."""
from pathlib import Path

import pytest

from scripts.understanding_eval import CASES, OUTCOMES, judge, load_cases, turns
from subagents.core.definitions.loader import load_agent_directory
from subagents.core.orchestration.intent_contract import trusted_grounded_arguments
from tools.registry import get_tool

ROOT = Path(__file__).resolve().parents[3]
SETS = sorted(path.stem for path in CASES.glob("*.json"))


@pytest.fixture(scope="module")
def capabilities():
    from mcp_server import register_capability_signatures

    register_capability_signatures()
    return {name for agent in load_agent_directory(ROOT / "subagents/agents") for name in agent.tools}


def test_the_sets_are_known_and_no_request_is_in_two_of_them():
    assert SETS == ["everyday", "everyday_final", "everyday_heldout", "tickets", "tickets_final"]
    cases = [case for name in SETS for case in load_cases(name)["cases"]]
    assert len({case["id"] for case in cases}) == len(cases)
    asked = [((case.get("request") or case["ticket"]["key"]).casefold(), case.get("context")) for case in cases]
    assert len(set(asked)) == len(asked)


@pytest.mark.parametrize("name", SETS)
def test_every_case_names_real_capabilities_and_values_they_take(name, capabilities):
    data = load_cases(name)
    for case in data["cases"]:
        assert case["outcome"] in OUTCOMES, case["id"]
        assert case.get("context") is None or case["context"] in data["contexts"], case["id"]
        choices = case.get("tools_any", [case["tools"]] if "tools" in case else [])
        assert bool(choices) == (case["outcome"] == "run"), case["id"]
        for tools in choices:
            assert set(tools) <= capabilities, case["id"]
            takes = {argument for tool in tools for argument in trusted_grounded_arguments(tool_name=tool, tool=get_tool(tool))}
            assert set(case.get("values", {})) <= takes, case["id"]


def test_the_judge_wants_the_exact_capability_and_value_and_no_question():
    case = {"outcome": "run", "tools": ["ticket_transition"], "values": {"status": ["Done"]}}
    good = {"ran": ["ticket_transition"], "values": {"status": ["done"]}, "asked": False, "talked": False}
    assert judge(case, **good)
    assert not judge(case, **{**good, "asked": True})
    assert not judge(case, **{**good, "values": {}})
    assert not judge(case, **{**good, "ran": ["ticket_get"]})
    assert judge({"outcome": "ask"}, ran=[], values={}, asked=True, talked=False)
    assert not judge({"outcome": "talk"}, ran=[], values={}, asked=True, talked=True)


def test_a_ticket_question_is_a_comment_on_that_ticket_and_an_impossible_one_does_nothing():
    ask = {"outcome": "ask", "ticket": {"key": "OPS-70"}}
    comment = {"ran": ["ticket_add_comment"], "asked": False, "talked": False}
    assert judge(ask, **comment, values={"ticket_key": ["OPS-70"]})
    assert not judge(ask, **comment, values={"ticket_key": ["OPS-71"]})
    assert not judge(ask, ran=["reset_password"], values={}, asked=False, talked=False)
    assert judge({"outcome": "none"}, ran=[], values={}, asked=False, talked=False)
    assert not judge({"outcome": "none"}, ran=["ticket_add_comment"], values={}, asked=False, talked=False)


def test_a_reported_problem_is_not_finished_by_a_look():
    case = {"outcome": "open", "ticket": {"key": "OPS-77"}}
    look = {"ran": ["network_router_health"], "values": {}, "asked": False, "talked": False}
    assert judge(case, **look, changes=True) and not judge(case, **look, changes=False)
    assert judge(case, **{**look, "ran": ["ticket_add_comment"]}, changes=False) and judge(case, **{**look, "ran": []}, changes=None)
    # A case may also say whether its ticket needs a change.
    question = {"outcome": "run", "tools": ["network_router_health"], "changes": False}
    assert judge(question, **look, changes=False) and not judge(question, **look, changes=True)


def test_earlier_turns_carry_their_saved_results():
    [question, answer] = turns(load_cases("everyday_final"), "ticket")
    assert "result_evidence" not in question
    assert answer["result_evidence"]["results"][0]["tool_result"]["ticket"]["key"] == "HD-7"
    assert turns(load_cases("everyday_final"), None) == []
