"""The Proxmox and Tailscale service of the account a request serves (owner decision, 17 November).

Every caller (the MCP tools, the dashboard reads and the pre-approval checks)
asks here instead of building a client from the machine's settings. The
account's own link (services/extensions/links.py) wins; the machine profile's
link is the default only for the accounts that may use this machine's own
setup (services/machine_profile.py: the machine owner, the listed accounts and
calls outside a request); with neither there is no service, and the failure
names the account's missing connection.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import services.proxmox as proxmox
import services.tailnet as tailnet
from services.machine_profile import machine_profile_allowed

PROXMOX_LINK_MISSING = ("Proxmox link in Connections",)
TAILSCALE_LINK_MISSING = ("Tailscale link in Connections",)


def _owner_link(kind: str) -> dict | None:
    """The account's one-time credential for this request, else its saved link, else None.

    Raises ``LeaseExpired`` when this request had a one-time credential for ``kind`` that has expired or was
    removed: the request must never continue on another connection.
    """
    from services.extensions.context import current_owner, current_submission_id

    owner = current_owner()
    if owner is None:
        return None
    submission_id = current_submission_id()
    if submission_id:
        from services.extensions.credential_leases import CredentialLeases
        from services.extensions.service import extension_store
        lease = CredentialLeases(extension_store()).get_for_submission(owner, submission_id, kind)
        if lease is not None:
            return lease
    from services.extensions.links import owner_links

    return owner_links().get(owner, kind)


def _resolved_link(kind: str) -> tuple[dict | None, bool]:
    """(link, expired): an expired one-time credential gives no link and no machine default."""
    from services.extensions.credential_leases import LeaseExpired

    try:
        return _owner_link(kind), False
    except LeaseExpired:
        return None, True


def owner_proxmox_service(settings) -> proxmox.ProxmoxService | None:
    """The requesting account's Proxmox, else the machine default when it may use it, else None."""
    link, expired = _resolved_link("proxmox")
    if expired:
        return None
    if link is None:
        return proxmox.build_proxmox_service(settings) if machine_profile_allowed() else None
    return proxmox.ProxmoxService(proxmox.ProxmoxConfig(
        base_url=link["url"],
        token_id=link["token_id"],
        token_secret=link["token_secret"],
        verify_tls=link["verify_tls"],
        server_name=link["server_name"],
        timeout_seconds=settings.proxmox_timeout_seconds,
        read_attempts=getattr(settings, "proxmox_read_attempts", 3),
        retry_wait_seconds=getattr(settings, "proxmox_retry_wait_seconds", 0.5),
        ca_pem=link.get("ca_pem"),
        checked_addresses=True))


def owner_tailnet_service(settings) -> tailnet.TailnetService | None:
    """The requesting account's Tailscale, else the machine default when it may use it, else None."""
    link, expired = _resolved_link("tailscale")
    if expired:
        return None
    if link is None:
        return tailnet.build_tailnet_service(settings) if machine_profile_allowed() else None
    return tailnet.TailnetService(tailnet.TailnetConfig(
        link["client_id"], link["client_secret"], settings.tailscale_timeout_seconds,
        getattr(settings, "tailscale_read_attempts", 3),
        getattr(settings, "tailscale_retry_wait_seconds", 0.5)))


def proxmox_setup_missing(settings) -> tuple[str, ...]:
    """What the requesting account still has to connect for Proxmox; empty when it can be read."""
    link, expired = _resolved_link("proxmox")
    if not expired and (link is not None or (
            machine_profile_allowed() and proxmox.proxmox_integration_status(settings)["configured"])):
        return ()
    return PROXMOX_LINK_MISSING


def tailnet_setup_missing(settings) -> tuple[str, ...]:
    """What the requesting account still has to connect for Tailscale; empty when it can be read."""
    link, expired = _resolved_link("tailscale")
    if not expired and (link is not None or (
            machine_profile_allowed() and tailnet.tailnet_integration_status(settings)["configured"])):
        return ()
    return TAILSCALE_LINK_MISSING


@contextmanager
def as_owner(owner: str | None) -> Iterator[None]:
    """Run a block for ``owner`` (a dashboard read Phoenix authenticated), then restore."""
    from services.extensions.context import request_owner

    token = request_owner.set(owner)
    try:
        yield
    finally:
        request_owner.reset(token)


def service_for_request(build: Callable) -> Callable:
    """A resolver for the MCP tools: each call gets the current owner's service and closes it after."""
    @contextmanager
    def for_request():
        service = build()
        try:
            yield service
        finally:
            if service is not None:
                service.close()
    return for_request
