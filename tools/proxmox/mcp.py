"""Register the fixed Proxmox reads and the approval-gated guest power actions and changes with the MCP server."""
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from pydantic import BaseModel, ConfigDict

from services.proxmox import ProxmoxService
from tools.provider_reads import not_configured, provider_read

PROVIDER = "proxmox"
LABEL = "Proxmox VE"


class ProxmoxReadResult(BaseModel):
    ok: bool
    status: str
    provider: str = PROVIDER
    observed_at: str | None = None
    data: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None


class ProxmoxPowerResult(BaseModel):
    """The receipt of one approved power action: its task and the guest read back."""
    ok: bool
    status: str
    provider: str = PROVIDER
    operation: str = "guest_power"
    action: str | None = None
    node: str | None = None
    vmid: int | None = None
    type: str | None = None
    name: str | None = None
    expected_status: str | None = None
    observed_status: str | None = None
    upid: str | None = None
    task_exit_status: str | None = None
    changed: bool = False
    verification_ok: bool = False
    retry_safe: bool = True
    observed_at: str | None = None
    error: str | None = None
    error_code: str | None = None


class ProxmoxChangeResult(BaseModel):
    """The receipt of one approved guest change: its task, what changed and the read-back."""
    model_config = ConfigDict(extra="allow")

    ok: bool
    status: str
    provider: str = PROVIDER
    operation: str | None = None
    node: str | None = None
    vmid: int | None = None
    type: str | None = None
    name: str | None = None
    upid: str | None = None
    task_exit_status: str | None = None
    changed: bool = False
    verification_ok: bool = False
    retry_safe: bool = True
    observed_at: str | None = None
    error: str | None = None
    error_code: str | None = None


def fixed_service(service) -> Callable[[], AbstractContextManager]:
    """A resolver that hands every call the same service (tests and single-account hosts)."""
    @contextmanager
    def for_request():
        yield service
    return for_request


def reachable(address: str, port: int, timeout: float = 3.0) -> bool:
    """One TCP connect to a database guest over the tailnet bridge (the health read after a create)."""
    import socket

    try:
        with socket.create_connection((address, port), timeout=timeout):
            return True
    except OSError:
        return False


def store_credential(owner: str, plan: dict, password: str) -> None:
    from services.extensions.database_credentials import database_credentials

    database_credentials().save(owner, node=plan["node"], vmid=plan["vmid"], name=plan["hostname"],
                                engine=plan["engine"], address=plan["address"], port=plan["port"],
                                username=plan["superuser"], password=password)


def forget_credential(owner: str, plan: dict) -> None:
    from services.extensions.database_credentials import database_credentials

    try:
        database_credentials().remove(owner, plan["node"], plan["vmid"])
    except Exception:  # noqa: BLE001 - a stale login for an absent guest is harmless and listed
        pass


def register_proxmox_tools(server, service: ProxmoxService | None = None, missing_settings: Iterable[str] = (),
                           *, for_request: Callable[[], AbstractContextManager] | None = None) -> None:
    """Each read returns observed data, or a typed failure naming the cause (see tools.provider_reads).

    ``for_request`` yields the Proxmox service of the account the call serves
    (its own link, else the machine default, else None) and closes it after
    the call; without it every call gets ``service``. A power action runs only
    with the approved, policy-frozen target (expected type and name) and
    returns the provider's receipt; it is never retried here.
    """
    from services.provider_links import PROXMOX_LINK_MISSING

    # Resolved per account, the fix is that account's own link, not a server setting.
    missing = PROXMOX_LINK_MISSING if for_request is not None else tuple(missing_settings)
    resolve = for_request or fixed_service(service)

    def proxmox(read) -> ProxmoxReadResult:
        with resolve() as current:
            if current is None:
                return ProxmoxReadResult(**not_configured(PROVIDER, LABEL, missing))
            return ProxmoxReadResult(**provider_read(PROVIDER, LABEL, lambda: read(current)))

    def power(node: str, vmid: int, action: str, expected_type: str, expected_name: str | None) -> ProxmoxPowerResult:
        with resolve() as current:
            if current is None:
                return ProxmoxPowerResult(**not_configured(PROVIDER, LABEL, missing), action=action, node=node,
                                          vmid=vmid)
            return ProxmoxPowerResult(**current.guest_power(node, vmid, action, expected_type=expected_type,
                                                            expected_name=expected_name))

    def change(call) -> ProxmoxChangeResult:
        """Run one approved change on the account's Proxmox; never retried here."""
        with resolve() as current:
            if current is None:
                return ProxmoxChangeResult(**not_configured(PROVIDER, LABEL, missing))
            return ProxmoxChangeResult(**call(current))

    def effective_vmid(requested: int | None, allocated: int | None) -> int | None:
        """The VMID the owner approved: the one they named, or Proxmox's next free one."""
        return allocated if allocated is not None else requested

    @server.tool()
    def proxmox_cluster_status() -> ProxmoxReadResult:
        """Read Proxmox VE cluster membership and reported online state."""
        return proxmox(lambda current: current.cluster_status())

    @server.tool()
    def proxmox_nodes() -> ProxmoxReadResult:
        """List Proxmox VE nodes with reported resource counters."""
        return proxmox(lambda current: current.nodes())

    @server.tool()
    def proxmox_guests() -> ProxmoxReadResult:
        """List QEMU virtual machines and LXC containers with status and resource counters."""
        return proxmox(lambda current: current.guests())

    @server.tool()
    def proxmox_guest_status(node: str, vmid: int) -> ProxmoxReadResult:
        """Read one exact guest's status; tagged QEMU database VMs also report guest-agent filesystem use."""
        return proxmox(lambda current: current.guest_status(node, vmid))

    @server.tool()
    def proxmox_guest_config(node: str, vmid: int) -> ProxmoxReadResult:
        """Read the allow-listed, non-secret configuration for one exact node and VMID."""
        return proxmox(lambda current: current.guest_config(node, vmid))

    @server.tool()
    def proxmox_node_storage(node: str) -> ProxmoxReadResult:
        """Read storage pools for one exact Proxmox node name."""
        return proxmox(lambda current: current.node_storage(node))

    @server.tool()
    def proxmox_vm_profiles(node: str) -> ProxmoxReadResult:
        """List the VM profiles, their pinned images and which images the node already stores."""
        return proxmox(lambda current: current.vm_profile_catalogue(node))

    @server.tool()
    def proxmox_recent_tasks(node: str) -> ProxmoxReadResult:
        """Read recent tasks for one exact Proxmox node name."""
        return proxmox(lambda current: current.recent_tasks(node))

    @server.tool()
    def proxmox_database_inventory() -> ProxmoxReadResult:
        """List guests tagged as database hosts with their state, capacity and backup coverage."""
        return proxmox(lambda current: current.database_inventory())

    @server.tool()
    def proxmox_backups() -> ProxmoxReadResult:
        """Show each guest's newest backup, the backup jobs and which guests are overdue."""
        return proxmox(lambda current: current.backups())

    @server.tool()
    def proxmox_guest_snapshots(node: str, vmid: int) -> ProxmoxReadResult:
        """List one exact guest's snapshots: name, age, parent and whether RAM was saved."""
        return proxmox(lambda current: current.guest_snapshots(node, vmid))

    @server.tool()
    def proxmox_ha_status() -> ProxmoxReadResult:
        """Show HA quorum, manager, node and resource states in fixed words."""
        return proxmox(lambda current: current.ha_status())

    @server.tool()
    def proxmox_node_network(node: str) -> ProxmoxReadResult:
        """Show one exact node's bridges, bonds and ports; never addresses."""
        return proxmox(lambda current: current.node_network(node))

    @server.tool()
    def proxmox_node_maintenance(node: str) -> ProxmoxReadResult:
        """Show one exact node's version, kernel, services, certificates and update source."""
        return proxmox(lambda current: current.node_maintenance(node))

    @server.tool()
    def proxmox_node_load(node: str, timeframe: str = "day") -> ProxmoxReadResult:
        """Show one exact node's average and peak load over the last hour, day, week or month."""
        return proxmox(lambda current: current.node_load(node, timeframe))

    @server.tool()
    def proxmox_disk_smart(node: str, disk: str) -> ProxmoxReadResult:
        """Show one listed disk's SMART numbers; never serials."""
        return proxmox(lambda current: current.disk_smart(node, disk))

    @server.tool()
    def proxmox_node_disks(node: str) -> ProxmoxReadResult:
        """Show one exact node's physical disks with SMART health and SSD wear."""
        return proxmox(lambda current: current.node_disks(node))

    # The expected_* values are trusted policy arguments frozen at approval;
    # they are never model-facing parameters.

    @server.tool()
    def proxmox_guest_start(node: str, vmid: int, expected_type: str = "",
                            expected_name: str | None = None) -> ProxmoxPowerResult:
        """Start one approved, exact Proxmox guest and read it back."""
        return power(node, vmid, "start", expected_type, expected_name)

    @server.tool()
    def proxmox_guest_shutdown(node: str, vmid: int, expected_type: str = "",
                               expected_name: str | None = None) -> ProxmoxPowerResult:
        """Cleanly shut down one approved, exact Proxmox guest and read it back."""
        return power(node, vmid, "shutdown", expected_type, expected_name)

    @server.tool()
    def proxmox_guest_reboot(node: str, vmid: int, expected_type: str = "",
                             expected_name: str | None = None) -> ProxmoxPowerResult:
        """Cleanly reboot one approved, exact Proxmox guest and read it back."""
        return power(node, vmid, "reboot", expected_type, expected_name)

    @server.tool()
    def proxmox_guest_force_stop(node: str, vmid: int, expected_type: str = "",
                                 expected_name: str | None = None) -> ProxmoxPowerResult:
        """Force stop one approved, exact Proxmox guest and read it back."""
        return power(node, vmid, "force_stop", expected_type, expected_name)

    # Approved guest changes. The expected_*/allocated_* values are trusted
    # policy arguments frozen at approval; they are never model-facing.

    @server.tool()
    def proxmox_guest_set_resources(node: str, vmid: int, cores: int | None = None,
                                    memory_mib: int | None = None, expected_type: str = "",
                                    expected_name: str | None = None,
                                    expected_digest: str | None = None) -> ProxmoxChangeResult:
        """Set one approved guest's CPU cores and/or memory and read it back."""
        return change(lambda current: current.guest_set_resources(
            node, vmid, cores=cores, memory_mib=memory_mib, expected_type=expected_type,
            expected_name=expected_name, expected_digest=expected_digest))

    @server.tool()
    def proxmox_guest_resize_disk(node: str, vmid: int, disk: str, grow_gib: int, expected_type: str = "",
                                  expected_name: str | None = None,
                                  expected_digest: str | None = None) -> ProxmoxChangeResult:
        """Grow one approved guest disk and read its size back."""
        return change(lambda current: current.guest_resize_disk(
            node, vmid, disk=disk, grow_gib=grow_gib, expected_type=expected_type,
            expected_name=expected_name, expected_digest=expected_digest))

    @server.tool()
    def proxmox_guest_set_options(node: str, vmid: int, tags: str | None = None, on_boot: bool | None = None,
                                  expected_type: str = "", expected_name: str | None = None,
                                  expected_digest: str | None = None) -> ProxmoxChangeResult:
        """Set one approved guest's tags and/or start-at-boot and read it back."""
        return change(lambda current: current.guest_set_options(
            node, vmid, tags=tags, on_boot=on_boot, expected_type=expected_type,
            expected_name=expected_name, expected_digest=expected_digest))

    @server.tool()
    def proxmox_snapshot_create(node: str, vmid: int, snapshot: str, description: str | None = None,
                                expected_type: str = "", expected_name: str | None = None) -> ProxmoxChangeResult:
        """Take one approved snapshot of an exact guest and confirm it is listed."""
        return change(lambda current: current.guest_snapshot_create(
            node, vmid, snapshot=snapshot, description=description, expected_type=expected_type,
            expected_name=expected_name))

    @server.tool()
    def proxmox_snapshot_delete(node: str, vmid: int, snapshot: str, expected_type: str = "",
                                expected_name: str | None = None) -> ProxmoxChangeResult:
        """Delete one approved snapshot of an exact guest and confirm it is gone."""
        return change(lambda current: current.guest_snapshot_delete(
            node, vmid, snapshot=snapshot, expected_type=expected_type, expected_name=expected_name))

    @server.tool()
    def proxmox_snapshot_rollback(node: str, vmid: int, snapshot: str, expected_type: str = "",
                                  expected_name: str | None = None) -> ProxmoxChangeResult:
        """Roll one approved guest back to a snapshot and confirm the guest follows it."""
        return change(lambda current: current.guest_snapshot_rollback(
            node, vmid, snapshot=snapshot, expected_type=expected_type, expected_name=expected_name))

    @server.tool()
    def proxmox_backup_now(node: str, vmid: int, storage: str, mode: str = "snapshot", expected_type: str = "",
                           expected_name: str | None = None) -> ProxmoxChangeResult:
        """Back up one approved guest now and confirm a new backup volume."""
        return change(lambda current: current.backup_now(
            node, vmid, storage=storage, mode=mode, expected_type=expected_type, expected_name=expected_name))

    @server.tool()
    def proxmox_backup_restore(node: str, volume: str, name: str, newid: int | None = None,
                               storage: str | None = None, pool: str | None = None,
                               allocated_vmid: int | None = None) -> ProxmoxChangeResult:
        """Restore one approved backup into a new guest at the approved free VMID."""
        target = effective_vmid(newid, allocated_vmid)
        if target is None:
            return ProxmoxChangeResult(ok=False, status="error",
                                       error="No VMID was approved for the restored guest.")
        return change(lambda current: current.backup_restore(
            node, volume=volume, newid=target, name=name, storage=storage, pool=pool))

    @server.tool()
    def proxmox_guest_clone(node: str, vmid: int, name: str, full: bool, newid: int | None = None,
                            pool: str | None = None, expected_type: str = "", expected_name: str | None = None,
                            allocated_vmid: int | None = None) -> ProxmoxChangeResult:
        """Clone one approved guest to a new guest at the approved free VMID."""
        target = effective_vmid(newid, allocated_vmid)
        if target is None:
            return ProxmoxChangeResult(ok=False, status="error", node=node, vmid=vmid,
                                       error="No VMID was approved for the clone.")
        return change(lambda current: current.guest_clone(
            node, vmid, newid=target, name=name, full=full, pool=pool, expected_type=expected_type,
            expected_name=expected_name))

    @server.tool()
    def proxmox_guest_create(node: str, hostname: str, template: str, cores: int, memory_mib: int,
                             disk_gib: int, storage: str, vmid: int | None = None, pool: str | None = None,
                             description: str | None = None,
                             allocated_vmid: int | None = None) -> ProxmoxChangeResult:
        """Create one approved LXC container at the approved free VMID."""
        target = effective_vmid(vmid, allocated_vmid)
        if target is None:
            return ProxmoxChangeResult(ok=False, status="error", node=node,
                                       error="No VMID was approved for the new container.")
        return change(lambda current: current.guest_create_lxc(
            node, target, hostname=hostname, template=template, cores=cores, memory_mib=memory_mib,
            disk_gib=disk_gib, storage=storage, pool=pool, description=description))

    @server.tool()
    def proxmox_guest_delete(node: str, vmid: int, expected_type: str = "",
                             expected_name: str | None = None) -> ProxmoxChangeResult:
        """Delete one approved, stopped guest and confirm it is gone."""
        receipt = change(lambda current: current.guest_delete(
            node, vmid, expected_type=expected_type, expected_name=expected_name))
        if receipt.ok and getattr(receipt, "deleted", False) is True:
            # A database guest's stored login goes with the guest, and only once it is confirmed gone.
            from services.extensions.context import current_owner

            owner = current_owner()
            if owner is not None:
                forget_credential(owner, {"node": node, "vmid": vmid})
        return receipt

    @server.tool()
    def proxmox_image_download(node: str, image: str) -> ProxmoxChangeResult:
        """Download one approved image from the pinned catalogue; Proxmox checks its SHA-256 before storing it."""
        return change(lambda current: current.image_download(node, image))

    @server.tool()
    def proxmox_vm_create(node: str, profile: str, name: str | None = None, vmid: int | None = None,
                          allocated_vmid: int | None = None, plan: dict | None = None) -> ProxmoxChangeResult:
        """Create, tag and size one approved profile VM exactly as its frozen plan says; it stays stopped."""
        if not isinstance(plan, dict) or plan.get("node") != node or plan.get("profile") != profile \
                or plan.get("vmid") != effective_vmid(vmid, allocated_vmid) \
                or (name is not None and plan.get("name") != name):
            return ProxmoxChangeResult(ok=False, status="denied", node=node,
                                       error="The approval carries no VM plan matching the request.")
        try:
            return change(lambda current: current.vm_create_from_plan(plan))
        except ValueError as error:
            return ProxmoxChangeResult(ok=False, status="denied", node=node, error=str(error))

    @server.tool()
    def proxmox_database_create(node: str, engine: str, version: str, hostname: str | None = None,
                                vmid: int | None = None,
                                storage: str | None = None, cores: int | None = None,
                                memory_mib: int | None = None, disk_gib: int | None = None,
                                data_gib: int | None = None, allocated_vmid: int | None = None,
                                plan: dict | None = None) -> ProxmoxChangeResult:
        """Create, configure, start and health-check one approved database guest as the frozen plan says.

        The superuser password is generated here, when the approved change runs; only its verifier
        reaches Proxmox, and the password itself is kept in the account's encrypted store before the
        guest starts (a guest whose password was not stored is never started).
        """
        from services.database_guests import default_hostname

        # A hostname the request left out is the derived default the approval showed, nothing else.
        expected_hostname = hostname if hostname is not None else default_hostname(engine, version)
        if not isinstance(plan, dict) or plan.get("node") != node or plan.get("engine") != engine \
                or plan.get("version") != version or plan.get("hostname") != expected_hostname \
                or plan.get("vmid") != effective_vmid(vmid, allocated_vmid):
            return ProxmoxChangeResult(ok=False, status="denied", node=node,
                                       error="The approval carries no database plan matching the request.")
        from services.database_guests import generate_password
        from services.extensions.context import current_owner

        owner = current_owner()
        if owner is None:
            return ProxmoxChangeResult(ok=False, status="denied", node=node,
                                       error="A database guest is created for a signed-in account only; "
                                             "nothing was sent.")
        password = generate_password()
        try:
            store_credential(owner, plan, password)
        except Exception:  # noqa: BLE001 - no secret store, no database: nothing was sent
            return ProxmoxChangeResult(ok=False, status="error", node=node,
                                       error="The account's credential store could not keep the database "
                                             "login; nothing was sent.")
        receipt = None
        try:
            receipt = change(lambda current: current.database_guest_create(plan, password=password,
                                                                           reachable=reachable))
            return receipt
        finally:
            # The login is kept whenever a guest may exist; only a create never sent (or refused) drops it.
            if receipt is None or getattr(receipt, "guest_may_exist", True) is False:
                forget_credential(owner, plan)
