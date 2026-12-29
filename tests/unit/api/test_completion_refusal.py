"""A completion Phoenix refuses for good is sent once (contract audit, 29 Dec 2026, D1).

Before, it was sent again every few seconds without an end, and every try renewed the job's lease first: the job stayed
"processing" and kept its place in the queue. Now the outbox keeps it for diagnosis, the chat is told at once that the
result could not be saved, and the lease is left alone.
"""
import asyncio
import sqlite3
import time
from types import SimpleNamespace

import httpx
import pytest

from agent.completion_outbox import CompletionOutbox
from api import app as api

JOB, NEXT_JOB = "a" * 32, "b" * 32
COMPLETED = {"contract_version": 2, "attempt": 1, "status": "completed", "selected_agent": None, "proposed_tool": None,
             "result": {"answer": "The router is up."}}
INVALID = (422, {"error": "invalid_completion_payload"})


def saved(tmp_path, *jobs):
    outbox = CompletionOutbox(tmp_path / "outbox.db")
    outbox.initialize()
    for job in jobs:
        outbox.put(job, 1, COMPLETED)
    return outbox


def accept(url, payload):
    return 200, {"job_id": url.split("/jobs/")[1].split("/")[0], "status": payload["status"],
                 "acknowledgement": "applied", "contract_version": 2}


class Phoenix:
    """Answers each completion with the next planned answer; the last one repeats."""

    def __init__(self, *answers):
        self.answers, self.completions, self.renewals = list(answers), [], []

    async def post(self, url, *, headers, json):
        job = url.split("/jobs/")[1].split("/")[0]
        if url.endswith("/heartbeat"):
            self.renewals.append(job)
            return httpx.Response(200, json={"job_id": job, "attempt": json["attempt"], "status": "processing"})
        self.completions.append((job, json))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        status, body = answer(url, json) if callable(answer) else answer
        return httpx.Response(status, json=body)


def deliver(outbox, phoenix, *, until=lambda: False, seconds=0.25):
    """Run the real delivery worker, trying again every 5 ms, until the condition holds or the time is over."""
    async def scenario():
        runtime = SimpleNamespace(
            settings=SimpleNamespace(require_phoenix_base_url=lambda: "http://phoenix.test",
                                     require_internal_job_token=lambda: "test-token",
                                     outbox_batch_size=100, outbox_retry_seconds=0.005),
            phoenix_client=phoenix, completion_outbox=outbox, outbox_wakeup=asyncio.Event())
        worker = asyncio.create_task(api.outbox_delivery_worker(runtime))
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not until():
            await asyncio.sleep(0.005)
            assert not worker.done(), worker.exception()
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("answer", [
    INVALID, (422, {"error": "invalid_completion_status"}), (413, {"errors": {"detail": "Request Entity Too Large"}}),
    (404, {"error": "job_not_found"})])
def test_a_final_refusal_is_sent_once_and_the_lease_is_left_alone(tmp_path, answer):
    outbox, phoenix = saved(tmp_path, JOB), Phoenix(answer)
    deliver(outbox, phoenix)
    assert [payload for _, payload in phoenix.completions].count(COMPLETED) == 1
    assert phoenix.renewals == [JOB]
    # Kept for diagnosis, with its reason, and still not sent after a restart.
    restarted = CompletionOutbox(tmp_path / "outbox.db")
    restarted.initialize()
    assert restarted.list_pending() == [] and restarted.count() == 0
    [entry] = restarted.list_refused()
    assert entry.payload == COMPLETED and f"HTTP {answer[0]}" in entry.last_error


def test_the_chat_is_told_at_once_that_the_result_could_not_be_saved(tmp_path):
    outbox, phoenix = saved(tmp_path, JOB), Phoenix(INVALID, accept)
    deliver(outbox, phoenix)
    assert len(phoenix.completions) == 2
    job, closing = phoenix.completions[1]
    assert job == JOB
    # Janus may have changed something before the refusal, so the job never reads as failed or as done.
    assert {**closing, "error": ""} == {"contract_version": 2, "attempt": 1, "status": "outcome_unknown",
                                        "selected_agent": None, "proposed_tool": None, "error": ""}
    assert "could not be saved" in closing["error"] and "router" not in closing["error"]


def test_a_job_that_does_not_exist_gets_no_closing_message(tmp_path):
    outbox, phoenix = saved(tmp_path, JOB), Phoenix((404, {"error": "job_not_found"}))
    deliver(outbox, phoenix)
    assert phoenix.completions == [(JOB, COMPLETED)]


@pytest.mark.parametrize("answer", [
    (401, {"error": "unauthorized"}), (409, {"error": "invalid_completion_state"}), (500, {"error": "completion_failed"}),
    (503, {}), (404, {"errors": {"detail": "Not Found"}}), httpx.ConnectError("refused")])
def test_an_answer_that_can_change_is_tried_again_until_it_is_accepted(tmp_path, answer):
    outbox, phoenix = saved(tmp_path, JOB), Phoenix(answer, answer, accept)
    deliver(outbox, phoenix, until=lambda: outbox.count() == 0, seconds=5)
    assert phoenix.completions == [(JOB, COMPLETED)] * 3
    assert outbox.count() == 0 and outbox.list_refused() == []


def test_a_refused_completion_does_not_hold_back_the_next_job(tmp_path):
    outbox = saved(tmp_path, JOB, NEXT_JOB)
    phoenix = Phoenix(lambda url, payload: INVALID if JOB in url else accept(url, payload))
    deliver(outbox, phoenix)
    assert (NEXT_JOB, COMPLETED) in phoenix.completions
    assert outbox.count() == 0 and [entry.job_id for entry in outbox.list_refused()] == [JOB]


def test_the_log_names_the_job_and_the_status_but_not_its_answer(tmp_path, capsys):
    deliver(saved(tmp_path, JOB), Phoenix(INVALID))
    [line] = [line for line in capsys.readouterr().out.splitlines() if "refused for good" in line]
    assert JOB in line and "status=422" in line and "router" not in line


def test_an_outbox_from_before_keeps_its_waiting_completions(tmp_path):
    path = tmp_path / "outbox.db"
    with sqlite3.connect(path) as old:
        old.execute("CREATE TABLE completion_outbox (job_id TEXT NOT NULL, attempt INTEGER NOT NULL, payload TEXT NOT NULL, "
                    "delivery_attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, "
                    "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (job_id, attempt))")
        old.execute("INSERT INTO completion_outbox (job_id, attempt, payload) VALUES (?, 1, ?)", (JOB, '{"status":"completed"}'))
    old.close()
    outbox = CompletionOutbox(path)
    outbox.initialize()
    outbox.initialize()
    assert [entry.job_id for entry in outbox.list_pending()] == [JOB]
    outbox.mark_refused(JOB, 1, "HTTP 422")
    assert outbox.list_pending() == [] and outbox.list_refused()[0].last_error == "HTTP 422"


def test_a_reading_that_is_not_a_number_does_not_block_its_own_completion(tmp_path):
    # JSON has no NaN: the HTTP client refused such a payload on every try, for ever.
    outbox = saved(tmp_path)
    reading = {**COMPLETED, "result": {"answer": "No load yet.", "load": [float("nan"), 0.5, float("-inf")]}}
    outbox.put(JOB, 1, reading)
    outbox.put(JOB, 1, reading)  # saving the same completion again changes nothing
    [entry] = outbox.list_pending()
    assert entry.payload["result"] == {"answer": "No load yet.", "load": [None, 0.5, None]}
    httpx.Request("POST", "http://phoenix.test", json=entry.payload)
