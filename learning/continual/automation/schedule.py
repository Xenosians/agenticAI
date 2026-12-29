"""When each kind of the owner's idle work last ran, kept on disk so its rhythm survives an AI restart.

Gap audit, 15 December 2026: the controller kept every next-run time in process memory, so each restart made CI,
self-learning, QA, the crawl pass and the documentation refresh due at once and they ran back to back as soon as
the machine was idle. This file keeps the last run of each kind in UTC; after a restart a kind is due one interval
after that run (a kind that never ran is due at once, as before). It changes when work runs, never what it does.

One small JSON object, written atomically. A damaged file or entry counts as "never ran"; a time in the future (a
clock that jumped back) waits at most one interval, so the file can delay work but never block it.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import threading
import uuid

SCHEDULE_FILE = "schedule.json"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _utc() -> datetime:
    return datetime.now(timezone.utc)


class WorkSchedule:
    def __init__(self, path: Path, *, clock: Callable[[], datetime] = _utc):
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def last_run(self, kind: str) -> datetime | None:
        value = self._read().get(kind)
        if not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value, TIME_FORMAT).replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    def seconds_until_due(self, kind: str, every_seconds: float) -> float:
        """How long until the kind is due: 0 when it never ran or its interval has passed, at most one interval."""
        last = self.last_run(kind)
        if last is None:
            return 0.0
        since = (self.clock() - last).total_seconds()
        return float(min(every_seconds, max(0.0, every_seconds - since)))

    def ran(self, kind: str, *, ago: float = 0.0) -> None:
        """Record that the kind ran now (call it when its interval starts, as the in-memory timer does), or ``ago``
        seconds ago: a pass that found no room is due again sooner than a whole interval."""
        with self._lock:
            data = self._read()
            data[str(kind)] = (self.clock() - timedelta(seconds=ago)).strftime(TIME_FORMAT)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
