"""The label-intake worker (api/ticket_queue.ticket_intake_worker): one pass per interval, nothing while the
machine-wide automation pause holds, and a failed pass never stops it."""
import asyncio
from types import SimpleNamespace

import pytest

import api.ticket_queue as module


class Stop(Exception):
    pass


def runtime(paused=False):
    ledger = SimpleNamespace(paused=lambda: "PAUSED" if paused else None)
    return SimpleNamespace(continual_automation_service=SimpleNamespace(ledger=ledger))


def run(worker_runtime, passes, monkeypatch, intake):
    monkeypatch.setattr(module, "build_ticket_intake", lambda _runtime: intake)
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= passes:
            raise Stop()

    with pytest.raises(Stop):
        asyncio.run(module.ticket_intake_worker(worker_runtime, interval=60, sleep=sleep))
    return sleeps


class Intake:
    def __init__(self, results):
        self.results = list(results)
        self.passes = 0

    async def run_once(self):
        self.passes += 1
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_each_pass_runs_once_per_interval(monkeypatch):
    intake = Intake([{"seen": 1, "queued": ["SUP-41"], "skipped": {}}, None, None])
    sleeps = run(runtime(), 3, monkeypatch, intake)
    assert sleeps == [60, 60, 60] and intake.passes == 3


def test_nothing_is_read_while_the_automation_pause_holds(monkeypatch):
    intake = Intake([])
    run(runtime(paused=True), 2, monkeypatch, intake)
    assert intake.passes == 0


def test_a_failed_pass_never_stops_the_worker(monkeypatch, capsys):
    intake = Intake([RuntimeError("jira down"), {"seen": 0, "queued": [], "skipped": {}}])
    run(runtime(), 2, monkeypatch, intake)
    assert intake.passes == 2
    out = capsys.readouterr().out
    assert "[TICKET_INTAKE] pass failed error=RuntimeError" in out
    assert "jira down" not in out
