"""A compact routing repair keeps the first try's system prompt, byte for byte (live, 16 Dec 2026).

On the 6 GB GPU the hub's broad routing prompt (~19.6k tokens) is generated from a cached prefix. The repair used to
rebuild the system prompt without the conditional-workflow section, which changed it near its end: the repair then
shared ~19,100 tokens with the cached prefix instead of ~19,640, and the ~460 uncached tokens next to a 19k-token cache
pushed the reservation past the GPU (6,964 MiB on a 6,140 MiB card, spilled into shared memory). Live, all 50 broad
repairs of the day decoded at 1.6 tokens/s (64 s median) against 10.5 for the first try. Probe 3
(`tmp/hermes/hub-repair-speed3-1216.log`, the live path): the same repair keeping the first try's system prompt took
24.1 s with 4,994 MiB reserved, against 74.7-78.8 s.

So the compact repair keeps the system prompt it was first routed with, and the one instruction the old repair carried
in its system prompt ("Conditional workflow generation is disabled for this repair") moves into the trusted feedback.
The standard prompt, which the hub's trained adapters are bound to, is unchanged.
"""
import asyncio

from subagents.core.orchestration.candidate_selector import CandidateSelector, CandidateSet
from subagents.core.orchestration.router import LLMRouter

from tests.unit.subagents.core.orchestration.test_compact_routing import (  # noqa: F401 - pytest fixture
    RecordingInference,
    account_plan,
    account_selection,
    registry,
)

DISABLED = "Conditional workflow generation is disabled for this repair"


class FixedSelection:
    """A candidate selector that answers the same selection for every request (CandidateSelector protocol)."""

    def __init__(self, selection: CandidateSet):
        self.selection = selection

    def select(self, user_request, registry) -> CandidateSet:
        return self.selection


def compact_router(registry, *responses, selection):
    inference = RecordingInference(*responses)
    selector: CandidateSelector = FixedSelection(selection)
    router = LLMRouter(registry, inference, "hub-main", strict_contract=True, max_new_tokens=512,
                       router_prompt_profile="compact", candidate_selector=selector)
    return router, inference


def feedback(call):
    return [item["content"] for item in call["messages"] if "TRUSTED VALIDATION FEEDBACK" in item["content"]]


def test_a_broad_compact_repair_keeps_the_first_routings_system_prompt_byte_for_byte(registry):
    # The request is not narrowed (no candidates), so both generations use the whole compact catalog.
    router, inference = compact_router(registry, "invalid JSON", account_plan(),
                                       selection=CandidateSet(fallback_required=True))
    routes = asyncio.run(router.route_with_repair("Check account status for alice"))
    assert [route.agent_name for route in routes] == ["account-specialist"]
    first, repair = inference.calls
    assert repair["repair_of"] is not None
    assert repair["messages"][0]["content"] == first["messages"][0]["content"]
    # The repair still forbids conditional workflows, now in the trusted feedback, not in the cached system prompt.
    assert [DISABLED in text for text in feedback(repair)] == [True]
    assert DISABLED not in repair["messages"][0]["content"]


def test_a_narrowed_compact_repair_keeps_the_first_routings_system_prompt_too(registry):
    router, inference = compact_router(registry, "invalid JSON", account_plan(), selection=account_selection())
    assert asyncio.run(router.route_with_repair("Check account status for alice"))
    first, repair = inference.calls
    assert repair["messages"][0]["content"] == first["messages"][0]["content"]
    assert [DISABLED in text for text in feedback(repair)] == [True]


def test_a_candidate_miss_repair_widens_to_the_same_broad_prompt_a_first_broad_routing_uses(registry):
    """The widened repair's system prompt is the cached broad prompt (not a variant), so it reuses the prefix."""
    router, inference = compact_router(registry, '{"delegations":[]}', account_plan(), selection=account_selection())
    assert asyncio.run(router.route_with_repair("Check account status for alice"))
    _first, repair = inference.calls
    broad_router, broad_inference = compact_router(registry, account_plan(),
                                                   selection=CandidateSet(fallback_required=True))
    assert asyncio.run(broad_router.route("Check account status for alice"))
    assert repair["messages"][0]["content"] == broad_inference.calls[0]["messages"][0]["content"]
    assert [DISABLED in text for text in feedback(repair)] == [True]
