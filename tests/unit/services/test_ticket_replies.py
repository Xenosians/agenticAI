"""A requester's answer brings the ticket back to Janus.

Live, December 2026: SUP-45, 48, 52, 54 and 56 each got a question from auto-work and then nothing, because a ticket is taken
once. Now a comment written after Janus's question, by anyone, is an answer: the ticket is drafted again with it. Janus's own
comments never count, and a ticket is asked at most three times.
"""
import asyncio
import json

import httpx
import pytest

from services.ticket_intake import TicketIntake
from services.ticket_queue import MAX_QUESTIONS, TicketQueue
from services.ticketing.jira import JiraTicketService
from services.ticketing.types import TicketComment, TicketCommentsResult, TicketRecord, TicketSearchResult
from services.work_plan import work_plan_messages

QUESTION = 'Add a comment to SUP-45: "Which name should the VM get?"'


class Clock:
    value = "2026-12-20T16:00:00Z"

    def __call__(self):
        return self.value


class Tickets:
    def __init__(self, comments=(), *, updated="2026-12-20T23:30:00.000+0700", readable=True):
        self.comments, self.updated, self.readable, self.reads = list(comments), updated, readable, []

    def _search_jql(self, jql, *, limit):
        ticket = TicketRecord(provider="jira", key="SUP-45", summary="Create a VM", status="Open", project_key="SUP",
                              updated_at=self.updated)
        return TicketSearchResult(ok=True, status="success", provider="jira", tickets=[ticket], count=1)

    def get_ticket_comments(self, key, *, limit=20, newest=False):
        self.reads.append((key, newest))
        if not self.readable:
            return TicketCommentsResult(ok=False, status="error", ticket_key=key, error="Jira comments request failed.")
        return TicketCommentsResult(ok=True, status="success", provider="jira", ticket_key=key, comments=self.comments,
                                    count=len(self.comments))


def comment(identity, created, body="The name is build-box."):
    return TicketComment(id=identity, author="Dana", body=body, created_at=created)


ASKED = comment("9001", "2026-12-20T22:59:40.120+0700", "Which name should the VM get?")
ANSWER = comment("9002", "2026-12-20T23:20:00.000+0700")


def asked_queue(tmp_path, *, comment_id="9001", times=1):
    queue = TicketQueue(tmp_path / "ticket-queue.json", owner="owner-one", now=Clock())
    queue.configure("owner-one", enabled=True)
    for _ in range(times):
        queue.enqueue("owner-one", "SUP-45", request=QUESTION, source="label")
        claim = queue.claim()
        queue.bind(claim["claim_token"], job_id="0123abcd")
        queue.record_standing_comment(claim["submission_id"], approval_id="a1", ok=True, comment_id=comment_id)
        queue.outcome(submission_id=claim["submission_id"], status="completed", evidence=["Commented."], changed=True)
    assert queue.latest_for_ticket("owner-one", "SUP-45")["completion_note"] == "information_request"
    return queue


def intake(queue, tickets, request="Create the VM build-box."):
    calls = []

    async def draft(owner, key):
        calls.append(key)
        return {"ticket": {"summary": "Create a VM"}, "plan": "Create it.", "request": request, "changes": True}

    work = TicketIntake(queue, tickets=lambda: tickets, draft=draft)
    work.drafted = calls
    return work


def test_an_answer_puts_the_ticket_back_in_the_queue_with_a_new_draft(tmp_path):
    queue = asked_queue(tmp_path)
    taken = asyncio.run(intake(queue, Tickets([ASKED, ANSWER])).run_once())
    assert taken["queued"] == ["SUP-45"]
    entry = queue.latest_for_ticket("owner-one", "SUP-45")
    assert entry["state"] == "queued" and entry["request"] == "Create the VM build-box." and entry["planned_change"] is True


def test_without_a_later_comment_the_ticket_waits_and_is_read_again_only_after_it_changed(tmp_path):
    queue, tickets = asked_queue(tmp_path), Tickets([comment("8000", "2026-12-20T20:00:00.000+0700"), ASKED])
    work = intake(queue, tickets)
    assert asyncio.run(work.run_once())["skipped"] == {"SUP-45": "waiting_for_answer"}
    asyncio.run(work.run_once())
    assert tickets.reads == [("SUP-45", True)] and work.drafted == []

    tickets.updated, tickets.comments = "2026-12-20T23:40:00.000+0700", [ASKED, ANSWER]
    assert asyncio.run(work.run_once())["queued"] == ["SUP-45"]


def test_janus_never_answers_itself(tmp_path):
    queue = asked_queue(tmp_path)
    assert queue.waiting_for_answer()["SUP-45"]["own"] == {"9001"}
    late = comment("9001", "2026-12-20T23:59:00.000+0700")
    assert asyncio.run(intake(queue, Tickets([late])).run_once())["queued"] == []


def test_a_question_from_before_comment_ids_were_kept_is_judged_by_its_time(tmp_path):
    queue = asked_queue(tmp_path, comment_id=None)
    assert asyncio.run(intake(queue, Tickets([ASKED])).run_once())["queued"] == []
    assert asyncio.run(intake(queue, Tickets([ASKED, ANSWER])).run_once())["queued"] == ["SUP-45"]


def test_unreadable_comments_change_nothing_and_are_tried_again(tmp_path):
    queue, tickets = asked_queue(tmp_path), Tickets([ASKED, ANSWER], readable=False)
    work = intake(queue, tickets)
    assert asyncio.run(work.run_once())["queued"] == []
    tickets.readable = True
    assert asyncio.run(work.run_once())["queued"] == ["SUP-45"]


def test_a_ticket_is_asked_at_most_three_times(tmp_path):
    assert MAX_QUESTIONS == 3
    queue = asked_queue(tmp_path, times=3)
    assert asyncio.run(intake(queue, Tickets([ASKED, ANSWER])).run_once())["skipped"] == {"SUP-45": "already_taken"}


@pytest.mark.parametrize("end", ["cancelled", "still_open"])
def test_only_a_finished_question_waits_for_an_answer(tmp_path, end):
    queue = TicketQueue(tmp_path / "ticket-queue.json", owner="owner-one", now=Clock())
    queue.configure("owner-one", enabled=True)
    entry = queue.enqueue("owner-one", "SUP-45", request=QUESTION, source="label")
    if end == "cancelled":
        queue.cancel("owner-one", entry["id"])
    assert queue.waiting_for_answer() == {}


def test_the_draft_sees_the_newest_comments_in_time_order():
    ticket = TicketRecord(provider="jira", key="SUP-45", summary="Create a VM", status="Open", project_key="SUP")
    comments = [comment(str(number), None, f"comment {number} " + "x" * 380) for number in range(1, 11)]
    system, user = work_plan_messages(ticket, comments)
    shown = [row["body"].split()[1] for row in json.loads(user["content"].split("\n", 1)[1])["comments"]]
    assert shown == ["5", "6", "7", "8", "9", "10"]
    assert "do not ask again" in system["content"] and "plain English" in system["content"]


def test_jira_is_asked_for_the_newest_comments_and_they_stay_in_time_order():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        rows = [{"id": str(number), "body": {"type": "doc", "content": [{"type": "paragraph", "content": [
            {"type": "text", "text": f"comment {number}"}]}]}} for number in (12, 11)]
        return httpx.Response(200, json={"comments": rows, "total": 12})

    service = JiraTicketService(base_url="https://jira.example", email="a@example.com", api_token="x",
                                transport=httpx.MockTransport(handler))
    try:
        result = service.get_ticket_comments("SUP-45", limit=2, newest=True)
        service.get_ticket_comments("SUP-45", limit=2)
    finally:
        service.close()
    assert [row.id for row in result.comments] == ["11", "12"] and result.truncated
    assert seen[0]["orderBy"] == "-created" and "orderBy" not in seen[1]
