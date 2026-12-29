"""The result comment Janus writes on a queued ticket when its work finished (owner decision, 15 December 2026,
22:3x WIB: "Janus comments what it did, with evidence, and moves the ticket to Done").

The comment is composed in trusted code from evidence only:

* each successful step's tool name and the tool's own formatted answer (``tools.registry.format_tool_result``,
  the text Janus already shows in chat), or an approved change's execution answer (``api/app._with_tool_answer``);
* never model prose: a step without a tool, or one that failed or was refused, is not reported as done;
* every line passes the shared sensitive-content check, and the whole comment stays far below Jira's limit.

``None`` means there is nothing verified to report, and nothing is written.
"""
from __future__ import annotations

import re
from typing import Any

MAX_COMMENT = 2000
MAX_LINE = 400
TICKET_KEY = re.compile(r"[A-Z][A-Z0-9_]{0,9}-[1-9][0-9]{0,8}")
TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{1,63}")
WITHHELD = "[withheld by Janus: sensitive content]"


def _line(tool: Any, answer: Any) -> str | None:
    """``tool: answer`` as one line of at most MAX_LINE characters, the tool name included.

    A longer reading is cut between words and marked with "…". Live 17 Dec 2026 (SUP-38): the answer alone was cut
    to MAX_LINE, the tool name then pushed the line past the queue's own bound, and the queue cut it again
    mid-timestamp without a mark ("Observed at 2026-12-16T22:").
    """
    if not isinstance(tool, str) or not TOOL_NAME.fullmatch(tool):
        return None
    text = " ".join(str(answer or "").split())
    if not text:
        return None
    from services.extensions.store import sensitive_content

    if sensitive_content(text):
        text = WITHHELD
    prefix = f"{tool}: "
    room = MAX_LINE - len(prefix)
    if len(text) > room:
        cut = text[: room - 1]
        word_end = cut.rfind(" ")
        text = (cut[:word_end] if word_end > room // 2 else cut).rstrip() + "…"
    return prefix + text


def _reads_ticket(tool: Any, tool_result: dict, ticket_key: str | None) -> bool:
    """Whether a step only read ``ticket_key`` itself: a look at the question, not work on it."""
    from tools.registry import get_tool

    ticket = tool_result.get("ticket")
    read = tool_result.get("ticket_key") or (ticket.get("key") if isinstance(ticket, dict) else None)
    return ticket_key is not None and read == ticket_key and (get_tool(str(tool)) or {}).get("effect") == "read"


def evidence_lines(job_result: dict | None, ticket_key: str | None = None) -> list[str]:
    """One line per successful tool step of a finished job, from its trusted formatted answer.

    ``ticket_key`` is the ticket the job works on: reading that ticket again is no evidence of work (live 29 Dec 2026, a
    draft for SUP-33 was only "Read all comments on SUP-33").
    """
    lines: list[str] = []
    results = (job_result or {}).get("results")
    if not isinstance(results, list):
        return lines
    for row in results:
        if not isinstance(row, dict) or row.get("status") != "success":
            continue
        tool_result = row.get("tool_result")
        if not isinstance(tool_result, dict) or tool_result.get("ok") is not True:
            continue
        if _reads_ticket(row.get("proposed_tool"), tool_result, ticket_key):
            continue
        line = _line(row.get("proposed_tool"), row.get("answer"))
        if line is not None:
            lines.append(line)
    return lines


def approval_evidence_line(tool: Any, execution_result: Any) -> str | None:
    """The evidence line of an approved, succeeded change: its tool name and the tool's own formatted answer."""
    if not isinstance(execution_result, dict):
        return None
    return _line(tool, execution_result.get("answer"))


def result_comment(
    ticket_key: str,
    job_result: dict | None,
    *,
    job_id: str | None = None,
    approval: tuple[str, dict] | None = None,
    lines: list[str] | None = None,
) -> str | None:
    """The comment text for ``ticket_key``, or None when there is nothing verified to report.

    ``lines`` are evidence lines already taken from earlier steps (``evidence_lines``), kept first and in order.
    """
    if not isinstance(ticket_key, str) or not TICKET_KEY.fullmatch(ticket_key):
        raise ValueError("A ticket key looks like SUP-41.")
    lines = [line for line in (lines or []) if isinstance(line, str) and line.strip()] + evidence_lines(job_result)
    if approval is not None:
        tool, execution = approval
        if isinstance(execution, dict):
            line = _line(tool, execution.get("answer"))
            if line is not None:
                lines.append(line)
    if not lines:
        return None
    header = f"Janus worked on {ticket_key} automatically. What it did, from the tools' own results:"
    footer = f"(Janus job {job_id})" if isinstance(job_id, str) and re.fullmatch(r"[a-f0-9]{1,64}", job_id) else ""
    body: list[str] = [header]
    used = len(header) + len(footer) + 2
    for line in lines:
        entry = f"- {line}"
        if used + len(entry) + 1 > MAX_COMMENT:
            body.append("- (more steps; see the job in Janus)")
            break
        body.append(entry)
        used += len(entry) + 1
    if footer:
        body.append(footer)
    return "\n".join(body)
