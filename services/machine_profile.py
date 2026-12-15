"""Who may use this machine's own provider setup (owner decision, 15 December 2026).

Owner, 15 Dec 2026 22:30: "My admin account becomes the machine owner; the test logins keep machine connections for
Playwright". Every account connects its own Proxmox, Tailscale and Jira (owner decision, 17 November); the machine
profile's settings are this machine's own, so they serve:

* the machine owner, ``CONTINUAL_SELF_LEARNING_OWNER`` (the account the owner automation belongs to);
* the accounts listed in ``MACHINE_PROFILE_ACCOUNTS`` (comma separated; the Playwright acceptance logins);
* the machine itself: a call outside any request (start-up checks, automation with no account).

Any other signed-in account gets no machine connection. Proxmox, Tailscale and Jira then resolve only the account's
own saved link or one-request credential (``services/provider_links.py``, ``services/ticketing/factory.py``); the
providers that exist only as this machine's setup (directory, OpenWrt, the local CLI, the workspace, ...) are refused
before any policy, approval or provider call, with the same typed ``not_configured`` result a missing setup gives.
"""
from __future__ import annotations

import os
import secrets

# Provider families whose only setup is this machine's own (services/integration_readiness.PROVIDER_FAMILIES).
# Proxmox, Tailscale and the Jira ticket tools resolve each account's own link per call instead, and the knowledge
# base and the public DNS check use nothing of this machine's.
MACHINE_ONLY_FAMILIES = frozenset({
    "directory", "mailbox_lab", "service_desk", "jira_admin", "atlassian_admin", "assets", "openwrt",
    "operations", "cli_agent", "workspace",
})


def _listed_accounts() -> tuple[str, ...]:
    owner = os.getenv("CONTINUAL_SELF_LEARNING_OWNER", "").strip()
    listed = [item.strip() for item in os.getenv("MACHINE_PROFILE_ACCOUNTS", "").split(",")]
    return tuple(account for account in [owner, *listed] if account)


def machine_profile_allowed(owner: str | None = None) -> bool:
    """Whether ``owner`` (default: the account of the executing request) may use this machine's own setup."""
    if owner is None:
        from services.extensions.context import current_owner

        owner = current_owner()
    if owner is None:
        return True
    return any(secrets.compare_digest(owner.encode(), account.encode()) for account in _listed_accounts())


def machine_profile_refusal(tool_name: str, owner: str | None = None) -> dict | None:
    """A typed ``not_configured`` result when the account may not use the machine-only provider behind
    ``tool_name``; None when the tool may run (its family resolves per account, or the account may use it)."""
    from services.integration_readiness import PROVIDER_FAMILIES, provider_for_capability

    family = provider_for_capability(tool_name)
    if family not in MACHINE_ONLY_FAMILIES or machine_profile_allowed(owner):
        return None
    name = next((row.name for row in PROVIDER_FAMILIES if row.id == family), family)
    return {
        "ok": False,
        "status": "error",
        "error_code": "not_configured",
        "provider": family,
        "error": f"{name} is set up on this machine for its owner only; your account has no connection to it.",
    }
