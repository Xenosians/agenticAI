"""The router opens the routing-plan rules around its local compact plan generation (16 Dec 2026).

The hub backend constrains a generation only inside ``plan_constraint.routing_plan(...)``. The router opens it for the
local compact plan generation with the capabilities it disclosed (the candidate packet, or every capability of the
catalog it sent). Closers always match their container. The list of a read intent ends after its first disclosed
capability only in the repair (``one_read``): the plan-only evaluation of 16 Dec (off 27/40, on 29/40) showed the same
cut in the first generation turning a passing case wrong, where the repair (told which capabilities it listed) chose
better. A switch (``hub_plan_constraint``, default on) turns all of it off. The standard prompt, a selected connection
and a reviewed workflow are never constrained. The plan is validated exactly as before.
"""
import asyncio

from subagents.core.orchestration.candidate_selector import CandidateSet
from subagents.core.orchestration.router import LLMRouter
from subagents.llm.runtime import plan_constraint

from tests.unit.subagents.core.orchestration.test_compact_repair_prefix import FixedSelection
from tests.unit.subagents.core.orchestration.test_compact_routing import (  # noqa: F401 - pytest fixture
    account_plan,
    account_selection,
    registry,
)


class RulesSeen:
    """Inference that records the plan rules in force at each generation."""

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.rules = []

    async def generate(self, **kwargs):
        self.rules.append(plan_constraint.current_plan())
        return next(self.responses)


def compact_router(registry, inference, selection, **options):
    return LLMRouter(registry, inference, "hub-main", strict_contract=True, max_new_tokens=512,
                     router_prompt_profile="compact", candidate_selector=FixedSelection(selection), **options)


def test_a_packet_routing_matches_closers_but_keeps_the_models_list(registry):
    inference = RulesSeen(account_plan())
    router = compact_router(registry, inference, account_selection())
    assert asyncio.run(router.route("Check account status for alice"))
    [rules] = inference.rules
    assert rules.names == frozenset({"account_status"}) and rules.one_read is False
    assert plan_constraint.current_plan() is None


def test_a_broad_routing_discloses_every_capability_of_the_catalog(registry):
    inference = RulesSeen(account_plan())
    router = compact_router(registry, inference, CandidateSet(fallback_required=True))
    assert asyncio.run(router.route("Check account status for alice"))
    [rules] = inference.rules
    every = {tool for agent in registry.list_agents() for tool in agent.tools}
    assert rules.names == every and rules.one_read is False


def test_only_the_repair_cuts_a_read_list_after_its_first_disclosed_name(registry):
    inference = RulesSeen("invalid JSON", account_plan())
    router = compact_router(registry, inference, account_selection())
    assert asyncio.run(router.route_with_repair("Check account status for alice"))
    first, repair = inference.rules
    assert first.one_read is False and repair.one_read is True
    assert repair.names == frozenset({"account_status"})


def test_the_switch_off_leaves_the_plan_free(registry):
    inference = RulesSeen("invalid JSON", account_plan())
    router = compact_router(registry, inference, account_selection(), plan_constraint=False)
    assert asyncio.run(router.route_with_repair("Check account status for alice"))
    assert inference.rules == [None, None]


def test_the_standard_prompt_is_not_constrained(registry):
    """The standard profile is bound to the hub's trained adapters; its plan stays free."""
    inference = RulesSeen(account_plan())
    router = LLMRouter(registry, inference, "hub-main", strict_contract=True, max_new_tokens=512,
                       candidate_selector=FixedSelection(account_selection()))
    asyncio.run(router.route("Check account status for alice"))
    assert inference.rules == [None]
