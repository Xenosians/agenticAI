"""Owner-controlled auto-work queue for Jira tickets.

Owner direction, 15 December 2026: tickets run through a durable queue with bounded retries, and the owner
switches the queue and automatic completion on or off from chat or the browser. This module owns the durable
queue state only; it never calls a provider itself. Phoenix creates the durable AI job from a claim, and the
API layer supplies the ticket-completion callback. That keeps three boundaries intact:

* a queue entry is not a job: Phoenix/SurrealDB remains the durable owner of job state;
* a claim is a lease with a deterministic submission identity, so a lost dispatch reply is recovered by the
  same idempotent job instead of a duplicate;
* automatic completion is a standing owner authorization only while the owner's ``auto_complete`` switch is
  on. Every completion attempt is audited here and in the automation ledger; a comment that only asks the
  requester for information never closes the ticket.

State is one JSON file, written atomically, beside the automation ledger. A damaged file is never silently
treated as an empty queue: it is moved aside (``ticket-queue.json.corrupt-<stamp>``) and the queue starts
disabled, so a damaged file cannot run work.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import secrets
import threading
import uuid
from typing import Any, Callable

SCHEMA = "janus-ticket-queue.v1"
QUEUE_FILE = "ticket-queue.json"
TICKET_KEY = re.compile(r"[A-Z][A-Z0-9_]{0,9}-[1-9][0-9]{0,8}")
DONE_STATUS = re.compile(r"[A-Za-z][A-Za-z0-9 _-]{0,59}")
MAX_ATTEMPTS = (1, 5)
MAX_REQUEST = 600
MAX_PLAN = 240
MAX_SUMMARY = 300
MAX_ERROR = 300
MAX_EVIDENCE = 12
MAX_EVIDENCE_LINE = 400
MAX_ENTRIES = 500
MAX_AUDIT = 500
ACTIVE_STATES = {"queued", "claimed", "dispatched", "awaiting_approval", "retry_wait", "needs_owner",
                 "completing"}
TERMINAL_STATES = {"completed", "cancelled", "failed"}
# A plan that tells the requester what is missing must never close the ticket.
INFORMATION_PREFIX = "add a comment to "
# How often one ticket's requester is asked before the ticket is left to the owner.
MAX_QUESTIONS = 3
CLOSED_STATUSES = {"done", "closed", "resolved", "cancelled", "canceled", "declined", "won't do"}
# Who put an entry in the queue: the owner (chat, browser) or the ticket's own label (services/ticket_intake.py).
SOURCES = frozenset({"owner", "label"})
# Chats one entry's attempts can use, and Phoenix's decisions on clearing one (see TicketQueue.chat_cleared).
MAX_CHATS_PER_ENTRY = 10
CHAT_CLEAR_OUTCOMES = frozenset({"cleared", "gone", "refused"})


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(value: Any) -> datetime | None:
    try:
        return datetime.strptime(str(value), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _checked_key(value: Any) -> str:
    key = str(value or "").strip().upper()
    if not TICKET_KEY.fullmatch(key):
        raise TicketQueueError("ticket_key_invalid", "A ticket key looks like SUP-31.", status=422)
    return key


def _checked_id(value: Any) -> str:
    value = str(value or "").strip()
    if not re.fullmatch(r"[a-f0-9]{12}", value):
        raise TicketQueueError("entry_invalid", "That queue entry is not valid.", status=422)
    return value


def _checked_status(value: Any) -> str:
    status = _text(value, 60)
    if not DONE_STATUS.fullmatch(status):
        raise TicketQueueError("done_status_invalid", "A done status is a short status name, like Done.",
                               status=422)
    return status


def _closed(status: str | None) -> bool:
    return " ".join(str(status or "").split()).casefold() in CLOSED_STATUSES


def _uuid_from(*parts: Any) -> str:
    """A stable UUIDv4-shaped identity for one queue attempt (not a random secret)."""
    seed = "|".join(str(part) for part in parts).encode()
    raw = bytearray(uuid.uuid5(uuid.NAMESPACE_URL, "janus-ticket-queue:" + seed.decode()).bytes)
    raw[6] = (raw[6] & 0x0F) | 0x40
    raw[8] = (raw[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(raw)))


def _chat_id(*parts: Any) -> str:
    seed = "|".join(str(part) for part in parts).encode()
    return uuid.uuid5(uuid.NAMESPACE_URL, "janus-ticket-queue-chat:" + seed.decode()).hex


def _attempt_identity(entry: dict, attempt: int) -> tuple[str, str]:
    """The submission id and chat id of one attempt of an entry's current run.

    An owner retry starts a new run whose attempts count from 1 again. Phoenix creates jobs idempotently by
    submission id, so a run that reused an earlier run's id was answered with that earlier, finished job and waited
    for an outcome that never came (live 17 Dec 2026, SUP-37). An entry never retried keeps its original identity.
    """
    run = int(entry.get("owner_retries") or 0)
    parts = (entry["id"], attempt) if run == 0 else (entry["id"], f"run{run}", attempt)
    return _uuid_from(*parts), _chat_id(*parts)


class TicketQueueError(ValueError):
    """A queue refusal with a stable code for the API and the browser."""

    def __init__(self, code: str, message: str, *, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


class TicketQueue:
    def __init__(
        self,
        path: Path,
        *,
        owner: str | None = None,
        completer: Callable[[dict], dict] | None = None,
        commenter: Callable[[dict, str], dict] | None = None,
        ledger=None,
        max_attempts: int = 3,
        retry_delay_seconds: int = 30,
        claim_seconds: int = 600,
        stale_dispatch_seconds: int = 24 * 60 * 60,
        now: Callable[[], str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.owner = owner
        self._completer = completer
        self._commenter = commenter
        self._ledger = ledger
        self._now = now or _now
        self._lock = threading.RLock()
        self._defaults(max_attempts, retry_delay_seconds, claim_seconds, stale_dispatch_seconds)
        self._state = self._load()

    # ---------------------------------------------------------------- persistence

    def _defaults(self, max_attempts: int, retry_delay_seconds: int, claim_seconds: int,
                  stale_dispatch_seconds: int) -> None:
        self._max_attempts = max(MAX_ATTEMPTS[0], min(MAX_ATTEMPTS[1], int(max_attempts)))
        self._retry_delay = max(5, min(3600, int(retry_delay_seconds)))
        self._claim_seconds = max(60, min(3600, int(claim_seconds)))
        self._stale_dispatch_seconds = max(300, int(stale_dispatch_seconds))

    def _clock(self) -> datetime:
        return _parse(self._now()) or datetime.now(timezone.utc)

    def _fresh(self) -> dict:
        return {
            "schema": SCHEMA,
            "enabled": False,
            "auto_complete": False,
            "paused": False,
            "max_attempts": self._max_attempts,
            "retry_delay_seconds": self._retry_delay,
            "done_status": "Done",
            "entries": [],
            "audit": [],
        }

    def _load(self) -> dict:
        if not self.path.exists():
            return self._fresh()
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            try:
                self.path.replace(self.path.with_name(f"{self.path.name}.corrupt-{stamp}"))
            except OSError:
                pass
            return self._fresh()
        if not isinstance(value, dict) or value.get("schema") != SCHEMA:
            return self._fresh()
        state = self._fresh()
        for key in ("enabled", "auto_complete", "paused"):
            if isinstance(value.get(key), bool):
                state[key] = value[key]
        for key in ("max_attempts", "retry_delay_seconds"):
            if isinstance(value.get(key), int) and not isinstance(value.get(key), bool):
                state[key] = value[key]
        if isinstance(value.get("done_status"), str):
            state["done_status"] = _text(value["done_status"], 60) or "Done"
        if isinstance(value.get("entries"), list):
            state["entries"] = [row for row in value["entries"] if self._valid_entry(row)]
            for row in state["entries"]:
                if not isinstance(row.get("owner_retries"), int):
                    # Written before 17 Dec 2026, when a retry had no count of its own: the history holds it.
                    row["owner_retries"] = sum(1 for item in row.get("history") or []
                                               if isinstance(item, dict) and item.get("action") == "owner_retried")
        if isinstance(value.get("audit"), list):
            state["audit"] = [row for row in value["audit"] if isinstance(row, dict)][-MAX_AUDIT:]
        return state

    def _valid_entry(self, row: Any) -> bool:
        return (
            isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and bool(re.fullmatch(r"[a-f0-9]{12}", row["id"]))
            and isinstance(row.get("ticket_key"), str)
            and bool(TICKET_KEY.fullmatch(row["ticket_key"]))
            and isinstance(row.get("request"), str)
            and isinstance(row.get("state"), str)
            and row["state"] in ACTIVE_STATES | TERMINAL_STATES
        )

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    # ---------------------------------------------------------------- audit

    def _audit(self, action: str, *, entry: dict | None = None, by: str | None = None,
               details: dict | None = None) -> None:
        row = {
            "id": uuid.uuid4().hex[:12],
            "at": self._now(),
            "action": _text(action, 64),
            "entry_id": entry.get("id") if isinstance(entry, dict) else None,
            "ticket_key": entry.get("ticket_key") if isinstance(entry, dict) else None,
            "by": _text(by, 200) or None,
            "details": {
                str(key)[:64]: (value if isinstance(value, (bool, int, float)) or value is None
                                else _text(value, MAX_ERROR))
                for key, value in (details or {}).items()
                if not any(word in str(key).lower() for word in
                           ("secret", "token", "password", "credential", "authorization", "session"))
            },
        }
        self._state.setdefault("audit", []).append(row)
        self._state["audit"] = self._state["audit"][-MAX_AUDIT:]

    def _ledger_record(self, action: str, entry: dict, reason: str, details: dict | None = None) -> None:
        if self._ledger is None:
            return
        try:
            self._ledger.record(action, subject=entry["ticket_key"], reason=reason, details=details)
        except Exception as exc:  # the queue's own audit still holds the decision
            print(f"[TICKET_QUEUE] ledger record failed action={action} error={type(exc).__name__}")

    # ---------------------------------------------------------------- owner check

    def _require_owner(self, owner: str | None) -> None:
        configured = self.owner
        if not configured or not owner or not secrets.compare_digest(configured.encode(), owner.encode()):
            raise TicketQueueError("ticket_queue_owner_only", "Only the machine owner steers ticket automation.",
                                   status=403)

    # ---------------------------------------------------------------- reads

    def status(self, owner: str | None = None, *, reconcile: bool = True) -> dict:
        if owner is not None:
            self._require_owner(owner)
        with self._lock:
            if reconcile and self._reconcile():
                self._save()
            return self._public(self._state)

    def _public(self, state: dict) -> dict:
        entries = [self._public_entry(row) for row in state["entries"]]
        counts: dict[str, int] = {}
        for row in state["entries"]:
            counts[row["state"]] = counts.get(row["state"], 0) + 1
        return {
            "schema": SCHEMA,
            "owner_configured": bool(self.owner),
            "enabled": bool(state["enabled"]),
            "auto_complete": bool(state["auto_complete"]),
            "paused": bool(state["paused"]),
            "running": bool(self.owner and state["enabled"] and not state["paused"]),
            "max_attempts": int(state["max_attempts"]),
            "retry_delay_seconds": int(state["retry_delay_seconds"]),
            "done_status": state["done_status"],
            "counts": counts,
            "entries": entries,
        }

    def _public_entry(self, row: dict) -> dict:
        return {
            key: value for key, value in row.items()
            if key not in {"claim_token", "claim_expires_at", "submission_id", "history", "own_comments"}
        } | {
            "attempts": int(row.get("attempts") or 0),
            "max_attempts": int(row.get("max_attempts") or self._state["max_attempts"]),
            "history": list(row.get("history") or [])[-8:],
        }

    @property
    def done_status(self) -> str:
        """The status a finished ticket moves to when auto-complete is on (read under the owner's settings)."""
        with self._lock:
            return self._state["done_status"]

    def latest_for_ticket(self, owner: str | None, ticket_key: str) -> dict | None:
        self._require_owner(owner)
        key = _checked_key(ticket_key)
        with self._lock:
            rows = [row for row in self._state["entries"] if row["ticket_key"] == key]
            return self._public_entry(rows[-1]) if rows else None

    def taken_keys(self) -> frozenset[str]:
        """Every ticket key the queue holds or has held, in any state (the label intake takes a ticket once)."""
        with self._lock:
            return frozenset(row["ticket_key"] for row in self._state["entries"])

    def waiting_for_answer(self) -> dict[str, dict]:
        """The tickets whose newest entry ended with a question to the requester, and how to know Janus's own words.

        ``own`` holds the comments the queue posted on the ticket, ``text`` the question's words and ``since`` when
        that entry ended (for a question from before comment ids were kept). A ticket asked ``MAX_QUESTIONS`` times
        waits for the owner instead.
        """
        with self._lock:
            tickets: dict[str, list[dict]] = {}
            for row in self._state["entries"]:
                tickets.setdefault(row["ticket_key"], []).append(row)
            return {
                key: {"own": {item for row in rows for item in (*(row.get("own_comments") or []),
                                                               row.get("result_comment_id")) if item},
                      "text": rows[-1]["request"].partition(":")[2], "since": rows[-1]["updated_at"]}
                for key, rows in tickets.items()
                if rows[-1]["state"] == "completed" and rows[-1].get("completion_note") == "information_request"
                and sum(bool(row.get("information_request")) for row in rows) < MAX_QUESTIONS
            }

    def ticket_of(self, submission_id: str | None, job_id: str | None) -> str | None:
        """The ticket a job works on, or None for a job of no entry."""
        with self._lock:
            entry = self._find_by_job(submission_id=submission_id, job_id=job_id)
            return entry["ticket_key"] if entry else None

    def standing_comment(self, owner: str | None, submission_id: str | None, ticket_key: Any) -> dict | None:
        """The running entry whose own job may comment on ``ticket_key`` without asking, or None.

        Owner decision, 15 Dec 2026, 22:3x WIB: "Reads and ticket comments run on their own; any change waits for
        my approval". The authorization is as narrow as that sentence: the queue is running, the request is the
        entry's current attempt (its submission id) and belongs to the queue's owner, the entry is dispatched, and
        the comment targets that entry's own ticket. Everything else still waits for the owner's approval.
        """
        if not owner or not submission_id or not isinstance(ticket_key, str) or not self.owner:
            return None
        if not secrets.compare_digest(owner.encode(), self.owner.encode()):
            return None
        with self._lock:
            if not (self._state["enabled"] and not self._state["paused"]):
                return None
            entry = self._find_by_job(submission_id=submission_id)
            if entry is None or entry["state"] != "dispatched" or entry["ticket_key"] != ticket_key.strip().upper():
                return None
            return self._public_entry(entry)

    def record_standing_comment(self, submission_id: str | None, *, approval_id: str | None, ok: bool,
                                comment_id: Any = None) -> None:
        """Audit one comment the queue's standing authorization ran (both outcomes are kept)."""
        with self._lock:
            entry = self._find_by_job(submission_id=submission_id)
            if entry is None:
                return
            if _text(comment_id, 64):
                entry.setdefault("own_comments", []).append(_text(comment_id, 64))
            action = "standing_comment_executed" if ok else "standing_comment_unconfirmed"
            details = {"approval_id": _text(approval_id, 64) or None}
            self._append_history(entry, action, details=details)
            self._audit(action, entry=entry, details=details)
            self._ledger_record(action, entry, "the owner lets queued work comment on its own ticket",
                                details={"entry_id": entry["id"], **details})
            self._save()

    def running(self) -> bool:
        """Whether the queue may take and run work now: owned, enabled and not paused."""
        with self._lock:
            return bool(self.owner and self._state["enabled"] and not self._state["paused"])

    def entry(self, entry_id: str) -> dict | None:
        with self._lock:
            row = next((item for item in self._state["entries"] if item["id"] == entry_id), None)
            return self._public_entry(row) if row else None

    # ---------------------------------------------------------------- owner settings

    def configure(self, owner: str | None, *, by: str | None = None, enabled: bool | None = None,
                  auto_complete: bool | None = None, paused: bool | None = None,
                  max_attempts: int | None = None, retry_delay_seconds: int | None = None,
                  done_status: str | None = None) -> dict:
        self._require_owner(owner)
        with self._lock:
            changed = {}
            if enabled is not None:
                self._state["enabled"] = bool(enabled)
                changed["enabled"] = bool(enabled)
            if auto_complete is not None:
                self._state["auto_complete"] = bool(auto_complete)
                changed["auto_complete"] = bool(auto_complete)
            if paused is not None:
                self._state["paused"] = bool(paused)
                changed["paused"] = bool(paused)
            if max_attempts is not None:
                if not MAX_ATTEMPTS[0] <= int(max_attempts) <= MAX_ATTEMPTS[1]:
                    raise TicketQueueError("max_attempts_invalid", "Attempts are between 1 and 5.", status=422)
                self._state["max_attempts"] = int(max_attempts)
                changed["max_attempts"] = int(max_attempts)
            if retry_delay_seconds is not None:
                if not 5 <= int(retry_delay_seconds) <= 3600:
                    raise TicketQueueError("retry_delay_invalid", "A retry delay is between 5 and 3600 seconds.",
                                           status=422)
                self._state["retry_delay_seconds"] = int(retry_delay_seconds)
                changed["retry_delay_seconds"] = int(retry_delay_seconds)
            if done_status is not None:
                self._state["done_status"] = _checked_status(done_status)
                changed["done_status"] = self._state["done_status"]
            if changed:
                self._audit("owner_configured", by=by, details=changed)
                self._save()
            return self._public(self._state)

    # ---------------------------------------------------------------- owner queue actions

    def enqueue(self, owner: str | None, ticket_key: str, *, request: str, plan: str = "",
                summary: str = "", max_attempts: int | None = None, by: str | None = None,
                source: str = "owner", planned_change: bool | None = None) -> dict:
        """Queue one ticket with its exact request.

        ``planned_change`` is whether resolving the ticket changes something, as its draft said (None: unknown, an
        owner-written request). A ticket that needs a change is never closed after a job that only read, even when
        the request that ran was itself a read (live 16 Dec 2026, SUP-34).
        """
        self._require_owner(owner)
        key = _checked_key(ticket_key)
        request = _text(request, MAX_REQUEST)
        if not request:
            raise TicketQueueError("request_required", "The queue needs the exact request to run.", status=422)
        if source not in SOURCES:
            raise TicketQueueError("source_invalid", "A queue entry comes from the owner or the ticket label.",
                                   status=422)
        limit = self._state["max_attempts"] if max_attempts is None else int(max_attempts)
        if not MAX_ATTEMPTS[0] <= limit <= MAX_ATTEMPTS[1]:
            raise TicketQueueError("max_attempts_invalid", "Attempts are between 1 and 5.", status=422)
        with self._lock:
            existing = next((row for row in self._state["entries"]
                             if row["ticket_key"] == key and row["state"] in ACTIVE_STATES
                             and row["state"] != "completing"), None)
            if existing is not None:
                raise TicketQueueError("ticket_already_queued",
                                       f"{key} is already in the auto-work queue.", status=409)
            entry = {
                "id": uuid.uuid4().hex[:12],
                "ticket_key": key,
                "source": source,
                "summary": _text(summary, MAX_SUMMARY),
                "plan": _text(plan, MAX_PLAN),
                "request": request,
                "information_request": request.casefold().startswith(INFORMATION_PREFIX),
                "planned_change": planned_change if isinstance(planned_change, bool) else None,
                "state": "queued",
                "attempts": 0,
                "owner_retries": 0,
                "max_attempts": limit,
                "created_at": self._now(),
                "updated_at": self._now(),
                "next_attempt_at": None,
                "claim_token": None,
                "claim_expires_at": None,
                "job_id": None,
                "chat_id": None,
                "submission_id": None,
                "last_error": None,
                "outcome": None,
                "auto_completed": False,
                "completed_by": None,
                "ticket_status_before": None,
                "ticket_status_after": None,
                "history": [],
            }
            self._append_history(entry, "owner_queued" if source == "owner" else "label_queued", by=by)
            self._state["entries"].append(entry)
            self._trim_entries()
            self._audit("owner_queued" if source == "owner" else "label_queued", entry=entry, by=by,
                        details={"attempts": entry["attempts"], "max_attempts": limit})
            self._save()
            return self._public_entry(entry)

    def retry(self, owner: str | None, entry_id: str, *, by: str | None = None) -> dict:
        self._require_owner(owner)
        entry_id = _checked_id(entry_id)
        with self._lock:
            entry = self._find(entry_id)
            if entry["state"] not in {"failed", "cancelled", "needs_owner", "retry_wait", "completed"}:
                raise TicketQueueError("entry_not_retryable", "That entry is still running.", status=409)
            if entry["state"] == "completed" and entry.get("auto_completed"):
                raise TicketQueueError("entry_not_retryable", "That ticket is already complete.", status=409)
            entry.update({
                "state": "queued", "attempts": 0, "last_error": None, "outcome": None,
                "next_attempt_at": None, "claim_token": None, "claim_expires_at": None,
                "job_id": None, "chat_id": None, "submission_id": None,
                "auto_completed": False, "completed_by": None, "updated_at": self._now(),
                # A retry is a new run: its own job identity (_attempt_identity), and the entry describes that run
                # only, so its result comment carries its own evidence under its own job id. Comments the earlier
                # run posted stay on the ticket.
                "owner_retries": int(entry.get("owner_retries") or 0) + 1,
                "evidence": [], "result_commented": False, "result_comment_id": None,
                "result_comment_attempt": None, "completion_note": None,
            })
            self._append_history(entry, "owner_retried", by=by)
            self._audit("owner_retried", entry=entry, by=by)
            self._save()
            return self._public_entry(entry)

    def cancel(self, owner: str | None, entry_id: str, *, by: str | None = None) -> dict:
        self._require_owner(owner)
        entry_id = _checked_id(entry_id)
        with self._lock:
            entry = self._find(entry_id)
            if entry["state"] in {"claimed", "dispatched", "completing"}:
                raise TicketQueueError("entry_running", "Cancel the running job in its chat first.", status=409)
            if entry["state"] == "completed" and entry.get("auto_completed"):
                raise TicketQueueError("entry_completed", "That ticket is already complete.", status=409)
            entry.update({"state": "cancelled", "next_attempt_at": None, "updated_at": self._now()})
            self._append_history(entry, "owner_cancelled", by=by)
            self._audit("owner_cancelled", entry=entry, by=by)
            self._save()
            return self._public_entry(entry)

    def complete(self, owner: str | None, entry_id: str, *, by: str | None = None) -> dict:
        """The owner explicitly closes a ticket after its queued work finished (or needs their decision)."""
        self._require_owner(owner)
        entry_id = _checked_id(entry_id)
        with self._lock:
            entry = self._find(entry_id)
            if entry["state"] not in {"completed", "needs_owner"}:
                raise TicketQueueError("entry_not_completed", "Only finished work can complete its ticket.",
                                       status=409)
            if entry.get("auto_completed"):
                raise TicketQueueError("entry_completed", "That ticket is already complete.", status=409)
            outcome = self._finish_ticket(entry, automatic=False, by=by)
            if not outcome.get("ok"):
                raise TicketQueueError(outcome.get("error") or "ticket_completion_failed",
                                       "The ticket could not be completed.", status=502)
            self._save()
            return self._public_entry(entry)

    # ---------------------------------------------------------------- dispatch claims

    def claim(self) -> dict | None:
        """The next due entry for Phoenix, as a leased claim; None while unowned, off, paused or empty."""
        with self._lock:
            reconciled = self._reconcile()
            state = self._state
            if not self.owner or not state["enabled"] or state["paused"]:
                if reconciled:
                    self._save()
                return None
            now = self._clock()
            due = None
            for entry in state["entries"]:
                if entry["state"] == "queued":
                    due_at = _parse(entry.get("next_attempt_at")) or now
                    if due_at <= now:
                        due = entry
                        break
                elif entry["state"] == "retry_wait":
                    due_at = _parse(entry.get("next_attempt_at")) or now
                    if due_at <= now:
                        due = entry
                        break
                elif entry["state"] in {"failed", "cancelled", "completed", "needs_owner", "awaiting_approval"}:
                    continue
            if due is None:
                if reconciled:
                    self._save()
                return None
            max_attempts = int(due.get("max_attempts") or state["max_attempts"])
            if int(due.get("attempts") or 0) >= max_attempts:
                due["state"] = "failed"
                due["last_error"] = "max_attempts_reached"
                due["updated_at"] = self._now()
                self._append_history(due, "max_attempts_reached")
                self._audit("max_attempts_reached", entry=due)
                self._save()
                return self.claim()
            attempt = int(due.get("attempts") or 0) + 1
            due["attempts"] = attempt
            due["state"] = "claimed"
            due["claim_token"] = uuid.uuid4().hex
            due["claim_expires_at"] = (now + timedelta(seconds=self._claim_seconds)).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
            due["submission_id"], due["chat_id"] = _attempt_identity(due, attempt)
            due["updated_at"] = self._now()
            self._append_history(due, "claimed", details={"attempt": attempt})
            self._audit("entry_claimed", entry=due, details={"attempt": attempt})
            self._save()
            return {
                "entry_id": due["id"],
                "ticket_key": due["ticket_key"],
                "owner": self.owner,
                "message": due["request"],
                "submission_id": due["submission_id"],
                "chat_id": due["chat_id"],
                "claim_token": due["claim_token"],
                "attempt": attempt,
                "max_attempts": max_attempts,
            }

    def bind(self, claim_token: str, *, job_id: str, chat_id: str | None = None) -> dict:
        with self._lock:
            entry = self._entry_by_claim(claim_token)
            if entry is None:
                raise TicketQueueError("claim_not_found", "That claim is no longer current.", status=409)
            if entry["state"] != "claimed":
                raise TicketQueueError("claim_not_current", "That claim already has a job.", status=409)
            entry["state"] = "dispatched"
            entry["job_id"] = _text(job_id, 64)
            if chat_id:
                entry["chat_id"] = _text(chat_id, 64)
                # Every chat this entry's attempts used, so work Janus finishes on its own clears them all.
                chats = [item for item in entry.get("chat_ids") or [] if isinstance(item, str) and item]
                if entry["chat_id"] not in chats:
                    chats.append(entry["chat_id"])
                entry["chat_ids"] = chats[-MAX_CHATS_PER_ENTRY:]
            entry["claim_token"] = None
            entry["claim_expires_at"] = None
            entry["updated_at"] = self._now()
            self._append_history(entry, "dispatched", details={"job_id": entry["job_id"]})
            self._audit("entry_dispatched", entry=entry, details={"job_id": entry["job_id"]})
            self._save()
            return self._public_entry(entry)

    def release(self, claim_token: str, *, reason: str = "") -> dict:
        with self._lock:
            entry = self._entry_by_claim(claim_token)
            if entry is None:
                raise TicketQueueError("claim_not_found", "That claim is no longer current.", status=409)
            if entry["state"] != "claimed":
                raise TicketQueueError("claim_not_current", "That claim already has a job.", status=409)
            entry["state"] = "queued"
            entry["attempts"] = max(0, int(entry.get("attempts") or 0) - 1)
            entry["next_attempt_at"] = (self._clock() + timedelta(
                seconds=self._state["retry_delay_seconds"])).strftime("%Y-%m-%dT%H:%M:%SZ")
            entry["claim_token"] = None
            entry["claim_expires_at"] = None
            entry["submission_id"] = None
            entry["chat_id"] = None
            entry["last_error"] = _text(reason, MAX_ERROR) or "dispatch_failed"
            entry["updated_at"] = self._now()
            self._append_history(entry, "claim_released", details={"reason": entry["last_error"]})
            self._audit("claim_released", entry=entry, details={"reason": entry["last_error"]})
            self._save()
            return self._public_entry(entry)

    # ---------------------------------------------------------------- outcomes

    def outcome(self, *, submission_id: str | None = None, job_id: str | None = None, status: str,
                error: str | None = None, retryable: bool = True, evidence: list | None = None,
                changed: bool | None = None, planned_change: bool | None = None) -> dict | None:
        """Record a finished job for its entry; success may complete the ticket when the owner allowed it.

        ``evidence`` is the job's trusted result lines (``services/ticket_result_comment.evidence_lines``).
        ``changed`` says whether a governed change was verified; ``planned_change`` whether the job's plan held a
        change at all. A completed job that changed nothing is finished work only when its plan was reads and it
        produced evidence (owner, 15 Dec 2026: "Reads and ticket comments run on their own"); a planned change that
        never happened goes to the owner. The ticket's own need counts too: an entry whose draft said resolving it
        changes something (``entry["planned_change"]``) is a planned change even when the job only planned a read.
        Callers that pass neither keep the earlier rule (completed = success).
        """
        with self._lock:
            entry = self._find_by_job(submission_id=submission_id, job_id=job_id)
            if entry is None or entry["state"] in TERMINAL_STATES:
                return None
            final = str(status or "").strip().lower()
            entry["updated_at"] = self._now()
            self._keep_evidence(entry, evidence)
            planned = planned_change is True or (changed is False and entry.get("planned_change") is True)
            if final in {"completed", "success", "succeeded"}:
                if changed is False and planned:
                    self._comment_result(entry)
                    self._needs_owner(entry, "no_change_made", "no_change_made")
                elif changed is False and not entry.get("evidence"):
                    self._needs_owner(entry, "no_action", "no_action")
                else:
                    self._succeed(entry, source="job")
            elif final in {"waiting_approval", "approval_required", "awaiting_approval", "approval"}:
                entry["state"] = "awaiting_approval"
                entry["outcome"] = "waiting_approval"
                self._append_history(entry, "waiting_approval")
                self._audit("entry_waiting_approval", entry=entry)
            elif final in {"denied", "rejected"}:
                self._needs_owner(entry, "denied", "denied")
            elif final in {"outcome_unknown", "unresolved"}:
                self._needs_owner(entry, "outcome_unknown", "outcome_unknown")
            elif final in {"no_action", "clarification_required"}:
                # The job finished without a governed action: a prose answer or a question never closes a ticket.
                self._needs_owner(entry, "no_action", "no_action")
            elif final in {"cancelled", "canceled"}:
                entry["state"] = "cancelled"
                entry["outcome"] = "cancelled"
                entry["last_error"] = "job_cancelled"
                entry["next_attempt_at"] = None
                self._append_history(entry, "job_cancelled")
                self._audit("job_cancelled", entry=entry)
            else:
                self._fail(entry, _text(error, MAX_ERROR) or "job_failed", retryable=retryable)
            self._save()
            return self._public_entry(entry)

    def approval(self, submission_id: str | None, *, execution_status: str, error: str | None = None,
                 evidence: list | None = None) -> dict | None:
        """A waiting entry's approval was decided; only a succeeded action counts as finished work."""
        with self._lock:
            entry = self._find_by_job(submission_id=submission_id)
            if entry is None or entry["state"] not in {"awaiting_approval", "dispatched", "claimed"}:
                return None
            final = str(execution_status or "").strip().lower()
            entry["updated_at"] = self._now()
            if final == "succeeded":
                self._keep_evidence(entry, evidence)
                self._succeed(entry, source="approval")
            elif final == "rejected":
                self._needs_owner(entry, "approval_rejected", "approval_rejected")
            elif final == "failed":
                self._needs_owner(entry, _text(error, MAX_ERROR) or "approval_failed", "approval_failed")
            else:
                self._needs_owner(entry, "outcome_unknown", "outcome_unknown")
            self._save()
            return self._public_entry(entry)

    def _succeed(self, entry: dict, *, source: str) -> None:
        entry["outcome"] = "succeeded"
        entry["last_error"] = None
        self._append_history(entry, "work_succeeded", details={"source": source})
        self._audit("work_succeeded", entry=entry, details={"source": source})
        if entry.get("information_request"):
            entry["state"] = "completed"
            entry["completion_note"] = "information_request"
            self._append_history(entry, "ticket_not_closed", details={"reason": "information_request"})
            self._audit("ticket_not_closed", entry=entry, details={"reason": "information_request"})
            return
        # The ticket hears what was done before anything closes it (owner, 15 Dec 2026). A comment that did not
        # land, or whose outcome is unknown, leaves the ticket open for the owner.
        commented = self._comment_result(entry)
        if commented is not None and not commented.get("ok"):
            self._needs_owner(entry, _text(commented.get("error"), MAX_ERROR) or "ticket_comment_failed",
                              "ticket_comment_failed")
            return
        if not self._state["auto_complete"]:
            entry["state"] = "completed"
            entry["completion_note"] = "auto_complete_off"
            self._append_history(entry, "ticket_not_closed", details={"reason": "auto_complete_off"})
            self._audit("ticket_not_closed", entry=entry, details={"reason": "auto_complete_off"})
            return
        outcome = self._finish_ticket(entry, automatic=True)
        if not outcome.get("ok"):
            entry["state"] = "needs_owner"
            entry["last_error"] = _text(outcome.get("error"), MAX_ERROR) or "auto_complete_failed"
            self._append_history(entry, "auto_complete_failed", details={"error": entry["last_error"]})
            self._audit("auto_complete_failed", entry=entry, details={"error": entry["last_error"]})
        elif source == "job":
            # Janus did all of it on its own (no owner decision on the way), so its auto-work chats are cleared.
            self._request_chat_clearing(entry)

    def _keep_evidence(self, entry: dict, evidence: list | None) -> None:
        """Add a finished step's trusted result lines to the entry (bounded); earlier lines are kept first."""
        if not evidence:
            return
        lines = [line for line in (entry.get("evidence") or []) if isinstance(line, str)]
        for line in evidence:
            if isinstance(line, str) and line.strip():
                text = _text(line, MAX_EVIDENCE_LINE)
                if text not in lines:
                    lines.append(text)
        entry["evidence"] = lines[:MAX_EVIDENCE]

    def _comment_result(self, entry: dict) -> dict | None:
        """Post the entry's result comment once per attempt; None when there is nothing to post or no commenter.

        The attempt is marked before the call, so a crash or an unknown outcome never leads to a second comment:
        a comment Janus could not confirm goes to the owner instead (``ticket_comment_outcome_unknown``).
        """
        entry.setdefault("result_commented", False)
        if self._commenter is None or entry.get("result_comment_attempt") == entry.get("attempts"):
            return None
        from services.ticket_result_comment import result_comment

        lines = [line for line in (entry.get("evidence") or []) if isinstance(line, str)]
        text = result_comment(entry["ticket_key"], {"results": []}, job_id=entry.get("job_id"),
                              lines=lines)
        if text is None:
            return None
        entry["result_comment_attempt"] = entry.get("attempts")
        try:
            outcome = self._commenter(entry, text)
        except Exception as exc:  # noqa: BLE001 - a provider failure is reported, never raised into a job
            print(f"[TICKET_QUEUE] result comment failed ticket={entry['ticket_key']} error={type(exc).__name__}")
            outcome = {"ok": False, "error": "ticket_comment_failed"}
        if not isinstance(outcome, dict) or not outcome.get("ok"):
            error = _text(outcome.get("error") if isinstance(outcome, dict) else "", MAX_ERROR) \
                or "ticket_comment_failed"
            self._append_history(entry, "result_comment_failed", details={"error": error})
            self._audit("result_comment_failed", entry=entry, details={"error": error})
            return {"ok": False, "error": error}
        entry["result_commented"] = True
        entry["result_comment_id"] = _text(outcome.get("comment_id"), 64) or None
        if entry["result_comment_id"]:
            entry.setdefault("own_comments", []).append(entry["result_comment_id"])
        self._append_history(entry, "result_commented", details={"comment_id": entry["result_comment_id"]})
        self._audit("ticket_commented_automatically", entry=entry,
                    details={"comment_id": entry["result_comment_id"]})
        self._ledger_record("ticket_commented_automatically", entry,
                            "the owner's ticket queue reports finished work on the ticket",
                            details={"entry_id": entry["id"], "job_id": entry.get("job_id"),
                                     "comment_id": entry["result_comment_id"]})
        return {"ok": True}

    def _finish_ticket(self, entry: dict, *, automatic: bool, by: str | None = None) -> dict:
        before = entry.get("ticket_status_before") or ""
        if self._completer is None:
            return {"ok": False, "error": "ticket_completion_unavailable"}
        try:
            outcome = self._completer(entry)
        except Exception as exc:  # noqa: BLE001 - a provider failure is reported, never raised into a job
            print(f"[TICKET_QUEUE] completion failed ticket={entry['ticket_key']} "
                  f"error={type(exc).__name__}")
            return {"ok": False, "error": "ticket_completion_failed"}
        if not isinstance(outcome, dict) or not outcome.get("ok"):
            return {"ok": False, "error": _text((outcome or {}).get("error") if isinstance(outcome, dict)
                                                else "", MAX_ERROR) or "ticket_completion_failed"}
        entry["state"] = "completed"
        entry["auto_completed"] = True
        entry["completed_by"] = "janus" if automatic else _text(by, 200)
        entry["ticket_status_before"] = _text(outcome.get("previous_status") or before, 80) or None
        entry["ticket_status_after"] = _text(outcome.get("status"), 80) or None
        entry["completion_note"] = "auto_complete" if automatic else "owner_complete"
        entry["last_error"] = None
        entry["updated_at"] = self._now()
        self._append_history(entry, "ticket_completed", details={
            "automatic": automatic, "status": entry["ticket_status_after"]})
        self._audit("ticket_completed_automatically" if automatic else "ticket_completed_by_owner",
                    entry=entry, by=by, details={"status": entry["ticket_status_after"],
                                                 "previous_status": entry["ticket_status_before"]})
        self._ledger_record(
            "ticket_completed_automatically" if automatic else "ticket_completed_by_owner",
            entry,
            "auto-complete is on for the owner's ticket queue" if automatic
            else "the owner marked the finished ticket complete",
            details={"entry_id": entry["id"], "job_id": entry.get("job_id"),
                     "previous_status": entry["ticket_status_before"],
                     "status": entry["ticket_status_after"]},
        )
        return outcome

    # ---------------------------------------------------------------- clearing finished chats

    def _request_chat_clearing(self, entry: dict) -> None:
        """Janus finished the ticket entirely on its own, so its auto-work chats are cleared.

        Owner, 21 Dec 2026: "if janus succeed then clear the chat on auto ticketing (what i meant by auto is janus
        auto delegate everything) and also the jira ticket". The ticket itself is closed by ``_finish_ticket``,
        its evidence comment kept. Phoenix archives the chats (``chats_to_clear``, ``chat_cleared``). Work that
        waited for an owner decision, asks the requester, fails, or is completed by the owner keeps its chat.
        """
        chats = [item for item in entry.get("chat_ids") or [] if isinstance(item, str) and item]
        if not chats and isinstance(entry.get("chat_id"), str) and entry["chat_id"]:
            chats = [entry["chat_id"]]
        if not chats:
            return
        entry["chat_ids"] = chats[-MAX_CHATS_PER_ENTRY:]
        entry["chat_clear"] = "pending"
        entry["chat_clear_outcomes"] = {}
        self._append_history(entry, "chat_clear_requested", details={"chats": len(entry["chat_ids"])})

    def chats_to_clear(self, limit: int = 20) -> list[dict]:
        """The auto-work chats of tickets Janus finished on its own that Phoenix has not decided yet."""
        limit = max(1, min(50, int(limit)))
        with self._lock:
            rows: list[dict] = []
            for entry in self._state["entries"]:
                if entry.get("chat_clear") != "pending":
                    continue
                decided = entry.get("chat_clear_outcomes") or {}
                for chat_id in entry.get("chat_ids") or []:
                    if chat_id in decided:
                        continue
                    rows.append({"entry_id": entry["id"], "chat_id": chat_id, "owner": self.owner,
                                 "ticket_key": entry["ticket_key"]})
                    if len(rows) >= limit:
                        return rows
            return rows

    def chat_cleared(self, entry_id: str, chat_id: str, outcome: str) -> dict:
        """Phoenix's decision on one listed chat.

        ``cleared`` means archived; ``gone`` means there is no such chat; ``refused`` means it was not this
        ticket's auto-work chat of the owner. Each listed chat is decided once, and the entry's clearing ends
        when all of them are decided.
        """
        entry_id = _checked_id(entry_id)
        chat_id = str(chat_id or "").strip()
        outcome = str(outcome or "").strip().lower()
        if outcome not in CHAT_CLEAR_OUTCOMES or not re.fullmatch(r"[a-f0-9]{32}", chat_id):
            raise TicketQueueError("chat_clear_invalid", "That chat decision is not valid.", status=422)
        with self._lock:
            entry = self._find(entry_id)
            decided = dict(entry.get("chat_clear_outcomes") or {})
            if entry.get("chat_clear") != "pending" or chat_id not in (entry.get("chat_ids") or []) \
                    or chat_id in decided:
                raise TicketQueueError("chat_not_listed", "That chat is not waiting to be cleared.", status=409)
            decided[chat_id] = outcome
            entry["chat_clear_outcomes"] = decided
            if all(item in decided for item in entry["chat_ids"]):
                entry["chat_clear"] = "done"
            entry["updated_at"] = self._now()
            self._append_history(entry, "chat_cleared", details={"outcome": outcome})
            self._audit("chat_cleared", entry=entry, details={"outcome": outcome})
            if outcome == "cleared":
                self._ledger_record("ticket_chat_cleared", entry,
                                    "Janus finished the ticket on its own, so its auto-work chat was cleared",
                                    details={"entry_id": entry["id"], "chat_id": chat_id})
            self._save()
            return self._public_entry(entry)

    def _fail(self, entry: dict, reason: str, *, retryable: bool) -> None:
        attempts = int(entry.get("attempts") or 0)
        max_attempts = int(entry.get("max_attempts") or self._state["max_attempts"])
        entry["last_error"] = reason
        entry["outcome"] = "failed"
        if retryable and attempts < max_attempts:
            delay = min(300, self._state["retry_delay_seconds"] * (2 ** max(0, attempts - 1)))
            entry["state"] = "retry_wait"
            entry["next_attempt_at"] = (self._clock() + timedelta(seconds=delay)).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
            self._append_history(entry, "retry_scheduled", details={"attempt": attempts, "delay": delay})
            self._audit("retry_scheduled", entry=entry,
                        details={"attempt": attempts, "max_attempts": max_attempts, "delay": delay})
        else:
            entry["state"] = "failed"
            entry["next_attempt_at"] = None
            self._append_history(entry, "failed", details={"attempt": attempts, "reason": reason})
            self._audit("entry_failed", entry=entry,
                        details={"attempt": attempts, "max_attempts": max_attempts, "reason": reason})

    def _needs_owner(self, entry: dict, reason: str, outcome: str) -> None:
        entry["state"] = "needs_owner"
        entry["outcome"] = outcome
        entry["last_error"] = _text(reason, MAX_ERROR)
        self._append_history(entry, "needs_owner", details={"reason": entry["last_error"]})
        self._audit("needs_owner", entry=entry, details={"reason": entry["last_error"]})

    # ---------------------------------------------------------------- reconciliation

    def _reconcile(self) -> bool:
        """Recover a claim whose Phoenix reply was lost, and stale dispatches whose job outcome never arrived."""
        changed = False
        now = self._clock()
        for entry in self._state["entries"]:
            if entry["state"] == "claimed":
                expires = _parse(entry.get("claim_expires_at"))
                if expires is not None and expires <= now:
                    entry["state"] = "queued"
                    entry["attempts"] = max(0, int(entry.get("attempts") or 0) - 1)
                    entry["claim_token"] = None
                    entry["claim_expires_at"] = None
                    entry["submission_id"] = None
                    entry["chat_id"] = None
                    entry["last_error"] = "claim_expired"
                    entry["updated_at"] = self._now()
                    self._append_history(entry, "claim_expired")
                    self._audit("claim_expired", entry=entry)
                    changed = True
            elif entry["state"] == "dispatched":
                updated = _parse(entry.get("updated_at"))
                if updated is not None and (now - updated).total_seconds() > self._stale_dispatch_seconds:
                    entry["state"] = "needs_owner"
                    entry["last_error"] = "outcome_unknown"
                    entry["outcome"] = "outcome_unknown"
                    entry["updated_at"] = self._now()
                    self._append_history(entry, "stale_dispatch")
                    self._audit("stale_dispatch", entry=entry)
                    changed = True
        return changed

    # ---------------------------------------------------------------- helpers

    def _find(self, entry_id: str) -> dict:
        row = next((item for item in self._state["entries"] if item["id"] == entry_id), None)
        if row is None:
            raise TicketQueueError("entry_not_found", "That queue entry was not found.", status=404)
        return row

    def _entry_by_claim(self, claim_token: str) -> dict | None:
        token = str(claim_token or "").strip()
        if not token:
            return None
        return next((row for row in self._state["entries"] if row.get("claim_token") == token), None)

    def _find_by_job(self, *, submission_id: str | None = None, job_id: str | None = None) -> dict | None:
        submission = str(submission_id or "").strip()
        job = str(job_id or "").strip()
        for entry in reversed(self._state["entries"]):
            if submission and entry.get("submission_id") == submission:
                return entry
            if job and entry.get("job_id") == job:
                return entry
        return None

    def _append_history(self, entry: dict, action: str, *, by: str | None = None,
                        details: dict | None = None) -> None:
        entry.setdefault("history", []).append({
            "at": self._now(), "action": action, "by": _text(by, 200) or None,
            "details": details or {},
        })
        entry["history"] = entry["history"][-20:]

    def _trim_entries(self) -> None:
        rows = self._state["entries"]
        if len(rows) <= MAX_ENTRIES:
            return
        active = [row for row in rows if row["state"] not in TERMINAL_STATES]
        finished = [row for row in rows if row["state"] in TERMINAL_STATES]
        room = max(0, MAX_ENTRIES - len(active))
        self._state["entries"] = active + finished[-room:] if room else active
