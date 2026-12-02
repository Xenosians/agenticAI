"""The change guard: one reviewed Lua policy judges every change (owner decisions 20 and 26 Nov 2026).

Zero trust for changes: nothing a model proposes is trusted because of who asked or where it came from. Each
change is judged twice, when Janus proposes it and again right before an approved change runs, by the
owner-editable policy ``plugins/change_guard.lua`` (or the machine profile's pinned copy). The host gathers
the facts from the providers themselves, never from a model; the policy only decides.

Any failure refuses the change: an unreadable or changed policy file, a Lua error, a timeout, or a verdict
that is not exactly ``{allowed, code, message}`` with a known shape.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from pathlib import Path
from typing import Any

from services.lua_adapters.runtime import AdapterLimits, LuaAdapterError, run_adapter

PLUGIN_ID = "tool.change_guard"
PACKAGED_POLICY = Path(__file__).with_name("plugins") / "change_guard.lua"
PHASES = frozenset({"propose", "execute"})
SCOPES = frozenset({"guest", "new_guest", "device", "tailnet", "other"})
OPERATION_KINDS = frozenset({"create", "update", "delete", "action"})
FACT_FIELDS = frozenset({"tool", "phase", "owner_known", "changes_last_hour", "operation_kind", "destructive",
                         "typed_name_required", "scope", "pool", "tags", "target_known", "principal",
                         "lab_running"})
# Who asks for the change: a person's account (owner), or Janus acting on its own (automation).
PRINCIPALS = frozenset({"owner", "automation"})
CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
UNAVAILABLE = "The change guard could not judge this change, so it is refused."
LIMITS = AdapterLimits(instructions=200_000, memory_bytes=8 * 1024 * 1024, output_bytes=4_000, cpu_seconds=2,
                       wall_seconds=5.0)


@dataclass(frozen=True)
class PolicyArtifact:
    path: Path
    sha256: str
    source: str
    packaged: bool


def _profile_selection() -> dict | None:
    """The machine profile's pinned copy of the policy, if it selects one (lazy import: no loader cycle)."""
    from services.lua_adapters.profile import plugin_artifact

    return plugin_artifact(PLUGIN_ID)


def policy_artifact() -> PolicyArtifact:
    """The exact policy bytes in force; a selected file must match its pinned digest."""
    from services.lua_adapters.plugins import _read_regular

    selected = _profile_selection()
    if selected is None:
        source, digest = _read_regular(PACKAGED_POLICY, None)
        return PolicyArtifact(PACKAGED_POLICY, digest, source, True)
    if type(selected) is not dict or set(selected) != {"file", "sha256"}:
        raise LuaAdapterError("lua_adapter_configuration_invalid")
    path = Path(selected["file"])
    source, digest = _read_regular(path, selected["sha256"])
    return PolicyArtifact(path, digest, source, False)


def allowlisted_tools() -> list[str]:
    """The tool names the packaged policy allows (read from the Lua file itself, for review and tests)."""
    source = PACKAGED_POLICY.read_text(encoding="utf-8")
    block = re.search(r"local ALLOWED_TOOLS = \{(.*?)\n\}", source, re.S)
    return re.findall(r'"([a-z0-9_]+)"', block.group(1)) if block else []


def _checked(facts: dict[str, Any]) -> dict[str, Any]:
    if type(facts) is not dict or set(facts) != FACT_FIELDS:
        raise ValueError("The change guard needs exactly its fact fields.")
    if type(facts["tool"]) is not str or not CODE.fullmatch(facts["tool"]):
        raise ValueError("The change guard needs a tool name.")
    if facts["phase"] not in PHASES or facts["scope"] not in SCOPES or facts["operation_kind"] not in OPERATION_KINDS:
        raise ValueError("The change guard got an unknown phase, scope or operation kind.")
    if type(facts["changes_last_hour"]) is not int or facts["changes_last_hour"] < 0:
        raise ValueError("The change guard needs the account's change count.")
    if any(type(facts[name]) is not bool for name in ("owner_known", "destructive", "typed_name_required",
                                                      "target_known")):
        raise ValueError("The change guard's flags must be booleans.")
    if facts["pool"] is not None and (type(facts["pool"]) is not str or len(facts["pool"]) > 64):
        raise ValueError("The change guard's pool must be text or None.")
    if (type(facts["tags"]) is not list or len(facts["tags"]) > 64
            or not all(type(tag) is str and 0 < len(tag) <= 128 for tag in facts["tags"])):
        raise ValueError("The change guard's tags must be a list of short texts.")
    if facts["principal"] not in PRINCIPALS:
        raise ValueError("The change guard needs to know who asks: the owner or Janus on its own.")
    if facts["lab_running"] is not None and (type(facts["lab_running"]) is not int or facts["lab_running"] < 0):
        raise ValueError("The change guard's count of running lab VMs must be a whole number.")
    return facts


def _refused(code: str = "guard_unavailable", message: str = UNAVAILABLE, digest: str | None = None) -> dict:
    return {"allowed": False, "code": code, "message": message, "policy_sha256": digest}


def judge(facts: dict[str, Any]) -> dict[str, Any]:
    """The policy's verdict on one change: ``{allowed, code, message, policy_sha256}``; any failure refuses."""
    facts = _checked(dict(facts) if type(facts) is dict else facts)
    try:
        artifact = policy_artifact()
    except LuaAdapterError:
        return _refused()
    try:
        result = run_adapter(kind="tool", phase="admission", payload=facts,
                             binding={"plugin_id": PLUGIN_ID, "plugin_source_sha256": artifact.sha256,
                                      "tool": facts["tool"], "phase": facts["phase"]},
                             source=artifact.source, limits=LIMITS, require_mapping=True)
    except LuaAdapterError:
        return _refused(digest=artifact.sha256)
    verdict = result.payload
    if (type(verdict) is not dict or set(verdict) != {"allowed", "code", "message"}
            or type(verdict["allowed"]) is not bool or type(verdict["code"]) is not str
            or not CODE.fullmatch(verdict["code"]) or type(verdict["message"]) is not str
            or not 0 < len(verdict["message"]) <= 400
            or (verdict["allowed"] and verdict["code"] != "allowed")
            or (not verdict["allowed"] and verdict["code"] == "allowed")):
        return _refused(digest=artifact.sha256)
    return {**verdict, "policy_sha256": artifact.sha256}


def source_digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()
