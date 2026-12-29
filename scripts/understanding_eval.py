"""Opt-in, plan-only measurement of everyday requests on one saved model connection.

    ITSM_ACCEPTANCE_OWNER=<account id> python scripts/understanding_eval.py --output report.json [--set everyday] [--limit-tokens 7000]

People ask in Indonesian, slang, mixed language, wrong words and references such as "it". The case files in
``learning/config/understanding`` hold such requests with the capability and values they mean. The real router and orchestrator
run on the account's selected connection; the specialist runtime only records what it was asked to do, so no tool, approval,
ticket or mail happens. Machines and ticket statuses are the invented ones of the case file, and no local model is loaded.

The set ``tickets`` holds tickets as people write them. Each is drafted as auto-work does (``services/work_plan.py``), and the
drafted request is then planned like any other.

The cases are measurement data. Never train on them, and never tune on ``everyday_final``.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = ROOT / "learning/config/understanding"
OUTCOMES = {"run", "ask", "talk", "ask_or_talk", "none", "open"}


def load_cases(name: str) -> dict:
    return json.loads((CASES / f"{name}.json").read_text(encoding="utf-8"))


def turns(data: dict, name: str | None) -> list[dict]:
    """A case's earlier turns, with their saved results as Phoenix sends them."""
    return [{"role": turn["role"], "content": turn["content"],
             **({"result_evidence": {"job_id": "case", "job_status": "completed", "results": turn["results"]}}
                if turn.get("results") else {})} for turn in data["contexts"].get(name or "", [])]


def judge(case: dict, *, ran: list[str], values: dict[str, list[str]], asked: bool, talked: bool,
          changes: bool | None = None) -> bool:
    """Whether the outcome is the one the case means; values are compared in any capitals, as the providers do."""
    if case["outcome"] == "talk":
        return talked and not ran and not asked
    if case["outcome"] == "open":
        # Auto-work may look at the systems for a reported problem, but must not call the ticket finished after it.
        return changes is not False or ran in ([], ["ticket_add_comment"])
    if case["outcome"] == "none":
        return not ran and not asked and not talked
    if case["outcome"] == "ask" and "ticket" in case:
        # Auto-work asks the requester in a comment on that ticket.
        return ran == ["ticket_add_comment"] and values.get("ticket_key") == [case["ticket"]["key"]]
    if case["outcome"] == "ask":
        return asked and not ran
    if case["outcome"] == "ask_or_talk":
        return not ran
    return not asked and case.get("changes", changes) == changes and ran in case.get("tools_any", [case.get("tools")]) and all(
        [item.casefold() for item in values.get(name, [])] == [item.casefold() for item in expected]
        for name, expected in case.get("values", {}).items())


class CaseTickets:
    """The one invented ticket of a case, read the way auto-work reads a ticket."""

    def __init__(self, ticket: dict):
        self.ticket = ticket

    def get_ticket(self, key):
        from services.ticketing.types import TicketLookupResult, TicketRecord

        return TicketLookupResult(ok=True, status="success", ticket=TicketRecord(
            provider="case", key=key, summary=self.ticket["summary"], description=self.ticket.get("description"),
            status="To Do", project_key=key.split("-")[0]))

    def get_ticket_comments(self, key, *, limit=20, newest=False):
        from services.ticketing.types import TicketComment, TicketCommentsResult

        comments = [TicketComment(id=str(number), author="someone", body=body)
                    for number, body in enumerate(self.ticket.get("comments", []), 1)]
        return TicketCommentsResult(ok=True, status="success", ticket_key=key, comments=comments, count=len(comments))


async def measure(name: str, owner: str, *, limit_tokens: int | None, only: list[str] | None) -> dict:
    from config import get_settings
    from mcp_server import register_capability_signatures
    from services.extensions import context as execution
    from services.work_plan import MAX_NEW_TOKENS, build_work_plan
    from subagents.core.definitions.loader import load_agent_directory
    from subagents.core.definitions.registry import AgentRegistry
    from subagents.core.definitions.types import AgentResult
    from subagents.core.orchestration import orchestrator as orchestration
    from subagents.core.orchestration.router import LLMRouter
    from subagents.core.orchestration.standard_names import capability_needs
    from subagents.core.orchestration.target_resolution import GuestRecord, ProxmoxInventory, known_names_line
    from subagents.hub import registered_agents
    from subagents.llm.runtime.inference import InferenceCoordinator
    from subagents.llm.runtime.scheduler import GpuScheduler, InferencePriority
    from subagents.llm.runtime.stages import InferenceStage
    from tools.registry import get_tool

    class NoLocalModels:
        exists = is_loaded = staticmethod(lambda key: False)

    class Recorder:
        def __init__(self):
            self.tasks = []

        async def run(self, task):
            self.tasks.append(task)
            return AgentResult(task_id=task.task_id, agent_name=task.agent_name, status="success", answer="recorded",
                               proposed_tool=task.semantic_intent.allowed_tools[0], tool_result={"ok": True})

    class Talker:
        talked = False

        async def respond(self, *args, **kwargs):
            self.talked = True
            return "conversation"

        async def synthesize(self, *args, **kwargs):
            return "recorded"

    data, metrics, rows = load_cases(name), [], []
    register_capability_signatures()
    registry = AgentRegistry()
    registry.register_many(registered_agents(load_agent_directory(ROOT / "subagents/agents")))
    settings = get_settings()
    inference = InferenceCoordinator(NoLocalModels(), GpuScheduler(), metric_sink=metrics.append, local_models=False)
    inventory = ProxmoxInventory(nodes=tuple(data["inventory"]["nodes"]),
                                 guests=tuple(GuestRecord(**guest) for guest in data["inventory"]["guests"]))
    orchestration.proxmox_inventory = lambda: inventory
    get_tool("ticket_transition")["value_choices"] = {"status": lambda arguments: list(data["ticket_statuses"]["available"])}
    needs = capability_needs(registry)

    def use_connection():
        profile = execution.execution_profile.get()
        if not profile:
            raise ValueError("The account has no selected model connection")
        if limit_tokens:
            execution.execution_profile.set({**profile, "request_token_budget": limit_tokens})

    async def draft(messages):
        with execution.owner_execution(owner, messages[-1]["content"]):
            use_connection()
            return await inference.generate(
                stage=InferenceStage.PRIMARY_RESPONSE, model_key=settings.hub_model_key, messages=messages,
                max_new_tokens=MAX_NEW_TOKENS, priority=InferencePriority.PRIMARY_RESPONSE)

    async def machine_names(text):
        return known_names_line(text, inventory)

    for case in data["cases"]:
        if only and case["id"] not in only:
            continue
        recorder, talker, offset, started = Recorder(), Talker(), len(metrics), time.monotonic()
        request, reason, changes = case.get("request"), None, None
        if "ticket" in case:
            plan = await build_work_plan(CaseTickets(case["ticket"]), case["ticket"]["key"], draft, needs, machine_names)
            request, reason, changes = plan["request"], plan.get("reason"), plan["changes"]
        router = LLMRouter(registry, inference, settings.hub_model_key, strict_contract=True, router_prompt_profile="compact",
                           max_new_tokens=settings.hub_router_max_new_tokens,
                           known_names=lambda request: known_names_line(request, inventory))
        hub = orchestration.Orchestrator(router=router, runtime=recorder, primary_assistant=talker, require_semantic_intent=True)
        statuses, error = [], None
        with execution.owner_execution(owner, request or case["id"]):
            use_connection()
            try:
                if request:
                    result = await hub.run(request, context=turns(data, case.get("context")))
                    statuses = [item.status for item in result.results]
            except Exception as problem:  # noqa: BLE001 - a failed plan is a failed case; provider text is not kept
                error = type(problem).__name__
        ran = [task.semantic_intent.allowed_tools[0] for task in recorder.tasks]
        values = {argument: [str(item) for item in items] for task in recorder.tasks
                  for argument, items in task.semantic_intent.allowed_arguments.items()}
        used, asked = metrics[offset:], "clarification_required" in statuses
        rows.append({"id": case["id"], "category": case["category"], "ran": ran, "values": values, "asked": asked, "error": error,
                     "passed": judge(case, ran=ran, values=values, asked=asked, talked=talker.talked, changes=changes),
                     "seconds": round(time.monotonic() - started, 1), "calls": len(used),
                     **({"drafted": request, "reason": reason, "changes": changes} if "ticket" in case else {}),
                     "input_tokens": sum(item.input_tokens or item.estimated_input_tokens or 0 for item in used)})
        print(f"{'ok  ' if rows[-1]['passed'] else 'FAIL'} {case['id']:<24} {rows[-1]['seconds']:>6} s ran={ran} asked={asked}", flush=True)
    return {"set": name, "limit_tokens": limit_tokens, "rows": rows}


def summary(report: dict) -> str:
    rows, groups = report["rows"], defaultdict(Counter)
    for row in rows:
        groups[row["category"]][row["passed"]] += 1
    parts = ", ".join(f"{name} {counts[True]}/{sum(counts.values())}" for name, counts in groups.items())
    return (f"{report['set']}: {sum(row['passed'] for row in rows)} of {len(rows)} | input tokens "
            f"{sum(row['input_tokens'] for row in rows)} | {parts}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", action="append", choices=sorted(path.stem for path in CASES.glob("*.json")))
    parser.add_argument("--limit-tokens", type=int, help="Pretend the connection takes at most this many tokens per request.")
    parser.add_argument("--cases", nargs="+")
    options = parser.parse_args()
    owner = os.environ.get("ITSM_ACCEPTANCE_OWNER", "").strip()
    if not owner:
        parser.error("Set ITSM_ACCEPTANCE_OWNER to the account whose selected connection is measured")
    reports = []
    for name in options.set or ["everyday"]:
        reports.append(asyncio.run(measure(name, owner, limit_tokens=options.limit_tokens, only=options.cases)))
        print(summary(reports[-1]), flush=True)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps({"schema": "understanding-eval.v1", "results": reports}, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    return 0 if all(row["passed"] for report in reports for row in report["rows"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
