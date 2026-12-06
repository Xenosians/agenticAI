"""Plain-text answers for the local CLI agent's capabilities (the hub writes its reply from these)."""
from typing import Any


def format_cli_lookup_result(result: dict[str, Any]) -> str:
    installed = [item for item in result.get("installed") or [] if isinstance(item, dict)]
    installable = [item for item in result.get("installable") or [] if isinstance(item, dict)]
    need = result.get("need") or "that job"
    lines = []
    if installed:
        lines.append(f"Installed programs for {need}:")
        for item in installed:
            summary = f": {item['summary']}" if item.get("summary") else ""
            lines.append(f"- {item.get('program')}{summary}")
        if result.get("unmatched"):
            lines.append("No installed program covers: " + ", ".join(result["unmatched"]) + ".")
    else:
        lines.append(f"No installed program matches {need}.")
    if installable:
        lines.append("Not installed, available from CLI-Hub (installing needs the owner's approval):")
        for item in installable:
            summary = f": {item['summary']}" if item.get("summary") else ""
            lines.append(f"- {item.get('name')} ({item.get('entry_point')}){summary}")
    return "\n".join(lines)


def format_cli_usage_result(result: dict[str, Any]) -> str:
    program = result.get("program") or "The program"
    text = result.get("text") or ""
    return f"{program} {result.get('flag') or '--help'}:\n{text}".rstrip()


def format_cli_run_result(result: dict[str, Any]) -> str:
    program = result.get("program") or "The program"
    code = result.get("exit_code")
    stdout = (result.get("stdout") or "").rstrip()
    stderr = (result.get("stderr") or "").rstrip()
    parts = [f"{program} exited with code {code}." if code not in (None, 0) else f"{program} ran (exit code 0)."]
    binary = result.get("binary_output") is True
    if binary:
        parts.append(f"It wrote {result.get('stdout_bytes')} bytes of binary output, not shown as text.")
    if stdout:
        parts.append("Output:\n" + stdout)
    if stderr and (code not in (None, 0) or not stdout):
        parts.append("Error output:\n" + stderr)
    if not stdout and not stderr and not binary:
        parts.append("It printed nothing.")
    if result.get("truncated"):
        parts.append("(Output was cut to the size limit.)")
    return "\n".join(parts)


def format_cli_run_approval(arguments: dict[str, Any]) -> str:
    program = arguments.get("program") or "a program"
    args = arguments.get("args") or []
    shown = " ".join(str(arg) for arg in args)[:300]
    stdin = arguments.get("stdin")
    extra = " with text on its standard input" if isinstance(stdin, str) and stdin else ""
    return (f"Run {program} {shown}".rstrip() + extra
            + " in the sandbox (no network, no user files, nothing kept afterwards).")
