"""Owner background work on the local model yields to users (live 7 Dec 2026).

Measured in the live AI log: right after a restart the QA user's plan-only routing pass started a 19,626-token hub
generation that ran 428 s at 0.21 tok/s; the user's request that arrived a minute later waited 251.6 s in the GPU
queue, because a running generation is never preempted. These tests pin the cure: a background generation stops at
its next decode step once a user needs the model, a background step never starts while one does, and either is
reported as a yield, never as a cut answer or a failure. User work is never given a stop.
"""
import asyncio
import threading
import time

import pytest
import torch

from subagents.llm.runtime import background
from subagents.llm.runtime.scheduler import GpuScheduler


def _ids():
    return torch.zeros((1, 4), dtype=torch.long)


def _criterion(kwargs):
    [criterion] = list(kwargs["stopping_criteria"])
    return criterion


def test_user_work_is_never_given_a_stop():
    kwargs = {"max_new_tokens": 8}
    assert background.with_stop_criteria(kwargs) is kwargs
    assert background.must_yield() is False
    background.check_not_yielded()


def test_inside_a_scope_the_work_yields_once_a_user_job_starts_and_stays_yielded():
    jobs = {}
    with background.scope(lambda: not jobs):
        assert background.must_yield() is False
        background.check_not_yielded()
        jobs["job"] = object()
        assert background.must_yield() is True
        jobs.clear()                         # the user's job ended, but this work was already cut short
        assert background.must_yield() is True
        with pytest.raises(background.BackgroundYielded):
            background.check_not_yielded()
    assert background.must_yield() is False  # a later scope starts fresh
    with background.scope(lambda: True):
        background.check_not_yielded()


def test_a_user_arriving_after_a_generation_finished_does_not_void_it():
    """Only a cut generation is refused: a finished one stays a result, and the work stops at its next step."""
    jobs = {}
    with background.scope(lambda: not jobs):
        criterion = _criterion(background.with_stop_criteria({}))
        assert not bool(criterion(_ids(), None).any())   # it ran to its end without being stopped
        jobs["job"] = object()
        background.check_not_yielded()


def test_the_decode_step_criterion_stops_once_a_user_job_starts():
    jobs = {}
    with background.scope(lambda: not jobs):
        criterion = _criterion(background.with_stop_criteria({}))
        assert not bool(criterion(_ids(), None).any())
        jobs["job"] = object()
        assert bool(criterion(_ids(), None).all())
        with pytest.raises(background.BackgroundYielded):
            background.check_not_yielded()


def test_the_stop_joins_the_criteria_a_caller_already_gave():
    from transformers import StoppingCriteria

    class Mine(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.zeros((input_ids.shape[0],), dtype=torch.bool)

    with background.scope(lambda: True):
        kwargs = background.with_stop_criteria({"stopping_criteria": [Mine()], "max_new_tokens": 3})
    assert [type(item).__name__ for item in kwargs["stopping_criteria"]] == ["Mine", "_YieldToUsers"]
    assert kwargs["max_new_tokens"] == 3


def test_an_unreadable_condition_yields():
    def broken():
        raise RuntimeError("no")

    with background.scope(broken):
        assert background.must_yield() is True


def test_background_work_does_not_start_at_the_gpu_while_a_user_needs_it():
    jobs = {"job": object()}

    async def scenario():
        scheduler = GpuScheduler()
        ran = []
        with background.scope(lambda: not jobs):
            with pytest.raises(background.BackgroundYielded):
                await scheduler.run_observed(priority=0, work=lambda: ran.append(True))
        # The slot was given back: user work runs at once.
        value = (await scheduler.run_observed(priority=0, work=lambda: "answer")).value
        return ran, scheduler, value

    ran, scheduler, value = asyncio.run(scenario())
    assert ran == [] and value == "answer"
    assert scheduler.active is False and scheduler.queue_depth == 0


def test_a_running_background_generation_stops_when_a_user_job_arrives():
    """The model loop asks the criterion between tokens: a user job ends the background generation within a step,
    and the GPU slot is free for the user."""
    jobs = {}
    steps = []
    stopped = threading.Event()

    def generate():
        criterion = _criterion(background.with_stop_criteria({}))
        for step in range(400):
            steps.append(step)
            if bool(criterion(_ids(), None).all()):
                stopped.set()
                break
            time.sleep(0.005)
        background.check_not_yielded()
        return "a cut answer"

    async def scenario():
        scheduler = GpuScheduler()
        with background.scope(lambda: not jobs):
            task = asyncio.create_task(scheduler.run_observed(priority=0, work=generate))
            while not steps:
                await asyncio.sleep(0.005)
            jobs["job"] = object()
            with pytest.raises(background.BackgroundYielded):
                await task
        return scheduler

    scheduler = asyncio.run(scenario())
    assert stopped.is_set() and len(steps) < 400
    assert scheduler.active is False


def test_user_work_runs_at_the_gpu_with_no_scope():
    async def scenario():
        scheduler = GpuScheduler()
        return (await scheduler.run_observed(priority=0, work=lambda: "answer")).value

    assert asyncio.run(scenario()) == "answer"
