"""The automation ledger: what Janus did on its own, why, and how the owner undoes it.

Owner direction, 3 December 2026: every automation acts on its own, "fully autonomous but knew boundaries ...
perform all of it safely". Each automatic action (a specialist promoted or rolled back, a training job sent to
a worker, sites queued for reading, a lab VM started or stopped) is appended here with its reason and, when it
can be undone, the exact undo. The owner pauses every automatic action at once with the pause file (the API,
or by hand: any file named ``PAUSED`` in this directory pauses, even an empty or damaged one).

Append-only JSON lines; a damaged line is skipped. Details keep plain values only and never a secret.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any
import uuid

LEDGER_FILE = "ledger.jsonl"
PAUSE_FILE = "PAUSED"
READ_BYTES = 2 * 1024 * 1024        # recent() reads at most this much of the end of the file
MAX_REASON = 300
MAX_TEXT = 200
SECRET_WORDS = ("secret", "password", "passwd", "token", "credential", "cookie", "authorization", "private",
                "api_key", "apikey")


class AutomationPaused(RuntimeError):
    """The owner paused automatic actions; nothing may act on its own until they resume."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(value: Any, limit: int = MAX_TEXT) -> str:
    return str(value)[:limit]


def _plain(details: dict | None) -> dict:
    """Plain values only (text, numbers, booleans), short, and never a field named like a secret."""
    kept = {}
    for key, value in (details or {}).items():
        name = str(key)
        if any(word in name.lower() for word in SECRET_WORDS):
            continue
        if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
            kept[name[:64]] = value
        elif isinstance(value, str):
            kept[name[:64]] = value[:MAX_TEXT]
    return kept


class AutomationLedger:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self.directory / LEDGER_FILE

    def record(self, action: str, *, subject: str, reason: str, undo: dict | None = None,
               details: dict | None = None) -> dict:
        row = {"id": uuid.uuid4().hex[:12], "at": _now(), "action": _text(action, 64),
               "subject": _text(subject), "reason": _text(reason, MAX_REASON),
               "undo": dict(undo) if isinstance(undo, dict) else None, "details": _plain(details)}
        line = json.dumps(row, sort_keys=True) + "\n"
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()
        print(f"[AUTOMATION] {row['action']} subject={row['subject']} id={row['id']}")
        return row

    def _rows(self) -> list[dict]:
        try:
            with self.path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - READ_BYTES))
                data = handle.read()
        except OSError:
            return []
        lines = data.decode("utf-8", errors="replace").splitlines()
        if size > READ_BYTES and lines:
            lines = lines[1:]                     # the first line may be cut
        rows = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("id"), str):
                rows.append(row)
        return rows

    def recent(self, limit: int = 50, *, action: str = "") -> list[dict]:
        """The newest rows first; with ``action``, only the rows whose action starts with it."""
        rows = [row for row in self._rows() if str(row.get("action", "")).startswith(action)]
        return list(reversed(rows))[:max(0, limit)]

    def find(self, action_id: str) -> dict | None:
        return next((row for row in self._rows() if row.get("id") == action_id), None)

    def undone(self, action_id: str) -> bool:
        return any(row.get("action") == "owner_undid" and (row.get("details") or {}).get("undone") == action_id
                   for row in self._rows())

    # ---- the owner's pause ---------------------------------------------------------------------------------

    def paused(self) -> dict | None:
        """The pause, or None. A pause file that cannot be read still pauses."""
        path = self.directory / PAUSE_FILE
        if not path.exists():
            return None
        try:
            pause = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pause = None
        if not isinstance(pause, dict):
            return {"by": None, "reason": "pause file present", "at": None}
        return {"by": pause.get("by"), "reason": _text(pause.get("reason") or "", MAX_REASON),
                "at": pause.get("at")}

    def require_running(self, action: str) -> None:
        pause = self.paused()
        if pause is not None:
            raise AutomationPaused(f"{action}: automatic actions are paused ({pause['reason']})")

    def pause(self, *, by: str, reason: str) -> dict:
        self.directory.mkdir(parents=True, exist_ok=True)
        pause = {"by": _text(by), "reason": _text(reason, MAX_REASON), "at": _now()}
        temporary = self.directory / f"{PAUSE_FILE}.{uuid.uuid4().hex}.tmp"
        temporary.write_text(json.dumps(pause), encoding="utf-8")
        temporary.replace(self.directory / PAUSE_FILE)
        self.record("automation_paused", subject="all automatic actions", reason=reason, details={"by": by})
        return pause

    def resume(self, *, by: str) -> None:
        try:
            (self.directory / PAUSE_FILE).unlink()
        except FileNotFoundError:
            return
        self.record("automation_resumed", subject="all automatic actions", reason="resumed by the owner",
                    details={"by": by})
