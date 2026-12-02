"""Admission of every change through the Lua change guard (owner decisions 20 and 26 November 2026).

Zero trust: a change is judged when Janus proposes it and again right before the approved change runs. The
facts come from the host and the providers themselves (which account asked, how many changes it made in the
last hour, where the target lives), never from a model. The verdict comes from the reviewed Lua policy
(``services/lua_adapters/change_guard.py``). Anything Janus cannot read refuses the change.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Changes that destroy or replace their target. The approval authority asks for the typed name of each.
DESTRUCTIVE_TOOLS = frozenset({
    "proxmox_guest_delete", "proxmox_snapshot_delete", "proxmox_snapshot_rollback", "proxmox_backup_restore",
    "network_tailnet_device_remove", "network_tailnet_grant_remove", "network_tailnet_key_revoke",
})
NEW_GUEST_TOOLS = frozenset({"proxmox_guest_create", "proxmox_backup_restore", "proxmox_database_create",
                             "proxmox_vm_create"})
TAILNET_WIDE_TOOLS = frozenset({"network_tailnet_dns_set", "network_tailnet_grant_add",
                                "network_tailnet_grant_remove", "network_tailnet_key_revoke"})
DEVICE_TOOLS = frozenset({"network_tailnet_device_set", "network_tailnet_device_remove"})


def _tool(name: str) -> dict:
    from tools.registry import get_tool

    tool = get_tool(name)
    return tool if isinstance(tool, dict) else {}


def scope_of(name: str) -> str:
    """Where a change tool's target lives: a guest, a new guest, a tailnet device, the whole tailnet, other."""
    if name in NEW_GUEST_TOOLS:
        return "new_guest"
    if name in DEVICE_TOOLS:
        return "device"
    if name in TAILNET_WIDE_TOOLS:
        return "tailnet"
    if str(_tool(name).get("resource_type") or "") == "proxmox.guest":
        return "guest"
    return "other"


def _proxmox():
    from config import Settings
    from services.provider_links import owner_proxmox_service

    return owner_proxmox_service(Settings())


def _tailnet():
    from config import Settings
    from services.provider_links import owner_tailnet_service

    return owner_tailnet_service(Settings())


def _guest_placement(node, vmid) -> dict:
    service = _proxmox()
    if service is None:
        raise LookupError("This account has no Proxmox connection.")
    try:
        return service.guest_placement(node, vmid)
    finally:
        service.close()


def _device_placement(device) -> dict:
    from services.tailnet_changes import device_tags

    service = _tailnet()
    if service is None:
        raise LookupError("This account has no Tailscale connection.")
    try:
        return {"pool": None, "tags": device_tags(service, device)}
    finally:
        service.close()


def _new_guest_placement(name: str, arguments: dict) -> dict:
    if name in ("proxmox_database_create", "proxmox_vm_create"):
        # The frozen plan the approval executes (services/database_guests.py, services/vm_profiles.py): its
        # create form names the pool and the plan the tags set right after the create.
        plan = arguments.get("plan")
        plan = plan if isinstance(plan, dict) else {}
        create = plan.get("create")
        create = create if isinstance(create, dict) else {}
        pool, tags = create.get("pool"), str(plan.get("tags") or "")
        return {"pool": pool if isinstance(pool, str) and pool else None,
                "tags": sorted({part.strip() for part in tags.replace(";", ",").split(",") if part.strip()})}
    pool = arguments.get("pool")
    return {"pool": pool if isinstance(pool, str) and pool else None, "tags": []}


def _placement(name: str, scope: str, arguments: dict) -> Callable[[], dict] | None:
    if scope == "guest":
        return lambda: _guest_placement(arguments.get("node"), arguments.get("vmid"))
    if scope == "device":
        return lambda: _device_placement(arguments.get("device"))
    if scope == "new_guest":
        return lambda: _new_guest_placement(name, arguments)
    return None


def change_facts(name: str, arguments: dict[str, Any], *, owner: str | None, phase: str, changes_last_hour: int,
                 target: Callable[[], dict] | None = None, principal: str = "owner",
                 lab_running: int | None = None) -> dict[str, Any]:
    """The guard's facts for one change; ``target`` overrides where the target's placement is read from.

    ``principal`` is ``"automation"`` when Janus acts on its own (no person asked), with ``lab_running``, the lab
    VMs running now as Proxmox reports them; the policy decides what Janus may do on its own.
    """
    tool = _tool(name)
    scope = scope_of(name)
    kind = str(tool.get("operation_kind") or "action")
    destructive = name in DESTRUCTIVE_TOOLS or kind == "delete"
    reader = target if target is not None else _placement(name, scope, dict(arguments or {}))
    pool, tags, known = None, [], True
    if reader is not None:
        try:
            placement = reader()
            pool = placement.get("pool") if isinstance(placement.get("pool"), str) else None
            tags = sorted({str(tag)[:128] for tag in placement.get("tags") or [] if str(tag).strip()})[:64]
        except Exception:  # noqa: BLE001 - an unreadable target is unknown, never guessed
            pool, tags, known = None, [], False
    return {"tool": name, "phase": phase, "owner_known": isinstance(owner, str) and bool(owner),
            "changes_last_hour": changes_last_hour, "operation_kind": kind if kind in {
                "create", "update", "delete", "action"} else "action",
            "destructive": destructive,
            "typed_name_required": destructive and bool(tool.get("confirmation_argument")),
            "scope": scope, "pool": pool, "tags": tags, "target_known": known, "principal": principal,
            "lab_running": lab_running}


def admit_change(name: str, arguments: dict[str, Any], *, owner: str | None, phase: str,
                 changes_last_hour: int, principal: str = "owner", lab_running: int | None = None,
                 target: Callable[[], dict] | None = None) -> dict[str, Any]:
    """Judge one change with the Lua policy: ``{allowed, code, message, policy_sha256}``."""
    from services.lua_adapters.change_guard import judge

    try:
        facts = change_facts(name, arguments, owner=owner, phase=phase, changes_last_hour=changes_last_hour,
                             target=target, principal=principal, lab_running=lab_running)
        return judge(facts)
    except ValueError:
        return {"allowed": False, "code": "guard_unavailable",
                "message": "The change guard could not judge this change, so it is refused.", "policy_sha256": None}
