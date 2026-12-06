from __future__ import annotations

from typing import Any


SEMANTIC_FIELDS = (
    "resource_type",
    "operation_kind",
    "effect",
    "permission",
)


CAPABILITY_SEMANTICS: dict[str, dict[str, str]] = {
    "network_system_info": {"resource_type": "network.device", "operation_kind": "read", "effect": "read", "permission": "network.device.read"},
    "network_interface_status": {"resource_type": "network.interface", "operation_kind": "read", "effect": "read", "permission": "network.interface.read"},
    "network_firewall_config": {"resource_type": "network.firewall", "operation_kind": "read", "effect": "read", "permission": "network.firewall.read"},
    "account_create": {"resource_type": "account", "operation_kind": "create", "effect": "mutation", "permission": "account.create"},
    "account_status": {"resource_type": "account", "operation_kind": "read", "effect": "read", "permission": "account.read"},
    "mailbox_create": {"resource_type": "mailbox", "operation_kind": "create", "effect": "mutation", "permission": "mailbox.create"},
    "mailbox_status": {"resource_type": "mailbox", "operation_kind": "read", "effect": "read", "permission": "mailbox.read"},
    "asset_assign": {"resource_type": "asset", "operation_kind": "action", "effect": "mutation", "permission": "asset.assign"},
    "asset_get": {"resource_type": "asset", "operation_kind": "read", "effect": "read", "permission": "asset.read"},
    "asset_search": {"resource_type": "asset", "operation_kind": "search", "effect": "read", "permission": "asset.search"},
    "asset_unassign": {"resource_type": "asset", "operation_kind": "action", "effect": "mutation", "permission": "asset.unassign"},
    "atlassian_api_token_metadata": {"resource_type": "atlassian.api_token", "operation_kind": "read", "effect": "read", "permission": "atlassian.api_token.read"},
    "atlassian_credential_status": {"resource_type": "atlassian.credentials", "operation_kind": "read", "effect": "read", "permission": "atlassian.credentials.read"},
    "atlassian_org_get": {"resource_type": "atlassian.organization", "operation_kind": "read", "effect": "read", "permission": "atlassian.organization.read"},
    "atlassian_org_list": {"resource_type": "atlassian.organization", "operation_kind": "search", "effect": "read", "permission": "atlassian.organization.search"},
    "atlassian_user_invite": {"resource_type": "atlassian.user_access", "operation_kind": "action", "effect": "mutation", "permission": "atlassian.user_access.invite"},
    "atlassian_workspace_list": {"resource_type": "atlassian.workspace", "operation_kind": "search", "effect": "read", "permission": "atlassian.workspace.search"},
    "check_access": {"resource_type": "access", "operation_kind": "read", "effect": "read", "permission": "access.read"},
    "disable_user": {"resource_type": "account", "operation_kind": "action", "effect": "mutation", "permission": "account.disable"},
    "enable_user": {"resource_type": "account", "operation_kind": "action", "effect": "mutation", "permission": "account.enable"},
    "grant_access": {"resource_type": "access", "operation_kind": "action", "effect": "mutation", "permission": "access.grant"},
    "jira_project_archive": {"resource_type": "jira.project", "operation_kind": "action", "effect": "mutation", "permission": "jira.project.archive"},
    "jira_project_create": {"resource_type": "jira.project", "operation_kind": "create", "effect": "mutation", "permission": "jira.project.create"},
    "jira_project_delete": {"resource_type": "jira.project", "operation_kind": "delete", "effect": "mutation", "permission": "jira.project.delete"},
    "jira_project_get": {"resource_type": "jira.project", "operation_kind": "read", "effect": "read", "permission": "jira.project.read"},
    "jira_project_list": {"resource_type": "jira.project", "operation_kind": "search", "effect": "read", "permission": "jira.project.search"},
    "jira_project_update": {"resource_type": "jira.project", "operation_kind": "update", "effect": "mutation", "permission": "jira.project.update"},
    "knowledge_get": {"resource_type": "knowledge", "operation_kind": "read", "effect": "read", "permission": "knowledge.read"},
    "knowledge_search": {"resource_type": "knowledge", "operation_kind": "search", "effect": "read", "permission": "knowledge.search"},
    "cli_lookup": {"resource_type": "cli.installed_program", "operation_kind": "search", "effect": "read", "permission": "cli.program.lookup"},
    "cli_usage": {"resource_type": "cli.program_usage_help", "operation_kind": "read", "effect": "read", "permission": "cli.program.usage"},
    "cli_run": {"resource_type": "cli.program_run", "operation_kind": "action", "effect": "mutation", "permission": "cli.program.run"},
    "process_exec": {"resource_type": "workspace.process", "operation_kind": "action", "effect": "mutation", "permission": "workspace.process.execute"},
    "proxmox_cluster_status": {"resource_type": "proxmox.cluster", "operation_kind": "read", "effect": "read", "permission": "proxmox.cluster.read"},
    "proxmox_backups": {"resource_type": "proxmox.backup", "operation_kind": "read", "effect": "read", "permission": "proxmox.backup.list"},
    "proxmox_database_inventory": {"resource_type": "proxmox.database", "operation_kind": "read", "effect": "read", "permission": "proxmox.database.inventory"},
    "proxmox_guest_config": {"resource_type": "proxmox.guest", "operation_kind": "read", "effect": "read", "permission": "proxmox.guest.config"},
    "proxmox_guest_force_stop": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.guest.force_stop"},
    "proxmox_guest_reboot": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.guest.reboot"},
    "proxmox_guest_shutdown": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.guest.shutdown"},
    "proxmox_guest_start": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.guest.start"},
    "proxmox_guest_snapshots": {"resource_type": "proxmox.snapshot", "operation_kind": "read", "effect": "read", "permission": "proxmox.snapshot.list"},
    "proxmox_guest_status": {"resource_type": "proxmox.guest", "operation_kind": "read", "effect": "read", "permission": "proxmox.guest.status"},
    "proxmox_guests": {"resource_type": "proxmox.guest", "operation_kind": "read", "effect": "read", "permission": "proxmox.guest.list"},
    "proxmox_node_storage": {"resource_type": "proxmox.storage", "operation_kind": "read", "effect": "read", "permission": "proxmox.storage.read"},
    "proxmox_disk_smart": {"resource_type": "proxmox.disk.smart", "operation_kind": "read", "effect": "read", "permission": "proxmox.disk.smart"},
    "proxmox_node_maintenance": {"resource_type": "proxmox.node.maintenance", "operation_kind": "read", "effect": "read", "permission": "proxmox.node.maintenance"},
    "proxmox_node_load": {"resource_type": "proxmox.node.load", "operation_kind": "read", "effect": "read", "permission": "proxmox.node.load"},
    "proxmox_node_disks": {"resource_type": "proxmox.disk", "operation_kind": "read", "effect": "read", "permission": "proxmox.disk.list"},
    "proxmox_ha_status": {"resource_type": "proxmox.ha", "operation_kind": "read", "effect": "read", "permission": "proxmox.ha.status"},
    "proxmox_guest_set_resources": {"resource_type": "proxmox.guest", "operation_kind": "update", "effect": "mutation", "permission": "proxmox.guest.set_resources"},
    "proxmox_guest_resize_disk": {"resource_type": "proxmox.guest", "operation_kind": "update", "effect": "mutation", "permission": "proxmox.guest.resize_disk"},
    "proxmox_guest_set_options": {"resource_type": "proxmox.guest", "operation_kind": "update", "effect": "mutation", "permission": "proxmox.guest.set_options"},
    "proxmox_snapshot_create": {"resource_type": "proxmox.guest", "operation_kind": "create", "effect": "mutation", "permission": "proxmox.snapshot.create"},
    "proxmox_snapshot_delete": {"resource_type": "proxmox.guest", "operation_kind": "delete", "effect": "mutation", "permission": "proxmox.snapshot.delete"},
    "proxmox_snapshot_rollback": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.snapshot.rollback"},
    "proxmox_backup_now": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.backup.now"},
    "proxmox_backup_restore": {"resource_type": "proxmox.guest", "operation_kind": "action", "effect": "mutation", "permission": "proxmox.backup.restore"},
    "proxmox_guest_clone": {"resource_type": "proxmox.guest", "operation_kind": "create", "effect": "mutation", "permission": "proxmox.guest.clone"},
    "proxmox_guest_create": {"resource_type": "proxmox.guest", "operation_kind": "create", "effect": "mutation", "permission": "proxmox.guest.create"},
    "proxmox_guest_delete": {"resource_type": "proxmox.guest", "operation_kind": "delete", "effect": "mutation", "permission": "proxmox.guest.delete"},
    "proxmox_database_create": {"resource_type": "proxmox.database", "operation_kind": "create", "effect": "mutation", "permission": "proxmox.database.create"},
    "proxmox_image_download": {"resource_type": "proxmox.os_image", "operation_kind": "create", "effect": "mutation", "permission": "proxmox.image.download"},
    "proxmox_vm_create": {"resource_type": "proxmox.vm_profile", "operation_kind": "create", "effect": "mutation", "permission": "proxmox.vm.create"},
    "proxmox_vm_profiles": {"resource_type": "proxmox.vm_profile", "operation_kind": "read", "effect": "read", "permission": "proxmox.vm_profile.list"},
    "proxmox_node_network": {"resource_type": "proxmox.network", "operation_kind": "read", "effect": "read", "permission": "proxmox.network.list"},
    "proxmox_nodes": {"resource_type": "proxmox.node", "operation_kind": "read", "effect": "read", "permission": "proxmox.node.list"},
    "proxmox_recent_tasks": {"resource_type": "proxmox.task", "operation_kind": "read", "effect": "read", "permission": "proxmox.task.list"},
    "reset_password": {"resource_type": "account", "operation_kind": "action", "effect": "mutation", "permission": "account.reset_password"},
    "revoke_access": {"resource_type": "access", "operation_kind": "action", "effect": "mutation", "permission": "access.revoke"},
    "runbook_get": {"resource_type": "runbook", "operation_kind": "read", "effect": "read", "permission": "runbook.read"},
    "ticket_add_comment": {"resource_type": "ticket.comment", "operation_kind": "create", "effect": "mutation", "permission": "ticket.comment.create"},
    "ticket_assign": {"resource_type": "ticket", "operation_kind": "action", "effect": "mutation", "permission": "ticket.assign"},
    "ticket_comments": {"resource_type": "ticket.comment", "operation_kind": "read", "effect": "read", "permission": "ticket.comment.read"},
    "ticket_create": {"resource_type": "ticket", "operation_kind": "create", "effect": "mutation", "permission": "ticket.create"},
    "ticket_get": {"resource_type": "ticket", "operation_kind": "read", "effect": "read", "permission": "ticket.read"},
    "ticket_history": {"resource_type": "ticket.history", "operation_kind": "read", "effect": "read", "permission": "ticket.history.read"},
    "ticket_search": {"resource_type": "ticket", "operation_kind": "search", "effect": "read", "permission": "ticket.search"},
    "ticket_transition": {"resource_type": "ticket", "operation_kind": "action", "effect": "mutation", "permission": "ticket.transition"},
    "unlock_user": {"resource_type": "account", "operation_kind": "action", "effect": "mutation", "permission": "account.unlock"},
    "workspace_file_info": {"resource_type": "workspace.file", "operation_kind": "read", "effect": "read", "permission": "workspace.file.read"},
    "workspace_git_branches": {"resource_type": "workspace.git", "operation_kind": "search", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_changed_files": {"resource_type": "workspace.git", "operation_kind": "search", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_commit": {"resource_type": "workspace.git", "operation_kind": "action", "effect": "mutation", "permission": "workspace.git.commit"},
    "workspace_git_create_branch": {"resource_type": "workspace.git", "operation_kind": "create", "effect": "mutation", "permission": "workspace.git.branch.create"},
    "workspace_git_diff": {"resource_type": "workspace.git", "operation_kind": "read", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_log": {"resource_type": "workspace.git", "operation_kind": "search", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_commit_info": {"resource_type": "workspace.git", "operation_kind": "read", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_push": {"resource_type": "workspace.git", "operation_kind": "action", "effect": "mutation", "permission": "workspace.git.push"},
    "workspace_git_stage_all": {"resource_type": "workspace.git", "operation_kind": "action", "effect": "mutation", "permission": "workspace.git.stage"},
    "workspace_git_stage_files": {"resource_type": "workspace.git", "operation_kind": "action", "effect": "mutation", "permission": "workspace.git.stage"},
    "workspace_git_staged_diff": {"resource_type": "workspace.git", "operation_kind": "read", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_status": {"resource_type": "workspace.git", "operation_kind": "read", "effect": "read", "permission": "workspace.git.read"},
    "workspace_git_switch_branch": {"resource_type": "workspace.git", "operation_kind": "action", "effect": "mutation", "permission": "workspace.git.branch.switch"},
    "workspace_git_unstage_files": {"resource_type": "workspace.git", "operation_kind": "action", "effect": "mutation", "permission": "workspace.git.unstage"},
    "workspace_list": {"resource_type": "workspace.directory", "operation_kind": "search", "effect": "read", "permission": "workspace.directory.search"},
    "workspace_mkdir": {"resource_type": "workspace.directory", "operation_kind": "create", "effect": "mutation", "permission": "workspace.directory.create"},
    "workspace_process_snapshot": {"resource_type": "workspace.process", "operation_kind": "read", "effect": "read", "permission": "workspace.process.read"},
    "workspace_project_info": {"resource_type": "workspace.project", "operation_kind": "read", "effect": "read", "permission": "workspace.project.read"},
    "workspace_read_text": {"resource_type": "workspace.file", "operation_kind": "read", "effect": "read", "permission": "workspace.file.read"},
    "workspace_run_build": {"resource_type": "workspace.build", "operation_kind": "action", "effect": "mutation", "permission": "workspace.build.run"},
    "workspace_run_tests": {"resource_type": "workspace.test", "operation_kind": "action", "effect": "mutation", "permission": "workspace.test.run"},
    "workspace_search": {"resource_type": "workspace.file", "operation_kind": "search", "effect": "read", "permission": "workspace.file.search"},
    "workspace_service_logs": {"resource_type": "workspace.service", "operation_kind": "read", "effect": "read", "permission": "workspace.service.read"},
    "workspace_service_status": {"resource_type": "workspace.service", "operation_kind": "read", "effect": "read", "permission": "workspace.service.read"},
    # --- Jira depth ---
    "ticket_assigned": {"resource_type": "ticket", "operation_kind": "search", "effect": "read", "permission": "ticket.assigned.read"},
    "ticket_link": {"resource_type": "ticket.link", "operation_kind": "create", "effect": "mutation", "permission": "ticket.link.create"},
    "ticket_links": {"resource_type": "ticket.link", "operation_kind": "read", "effect": "read", "permission": "ticket.link.read"},
    "ticket_update": {"resource_type": "ticket", "operation_kind": "update", "effect": "mutation", "permission": "ticket.update"},
    "ticket_worklog_add": {"resource_type": "ticket.worklog", "operation_kind": "create", "effect": "mutation", "permission": "ticket.worklog.create"},

    # --- identity depth ---
    "account_search": {"resource_type": "account", "operation_kind": "search", "effect": "read", "permission": "account.search"},
    "user_groups": {"resource_type": "group_membership", "operation_kind": "read", "effect": "read", "permission": "group_membership.read"},
    "group_members": {"resource_type": "group_membership", "operation_kind": "search", "effect": "read", "permission": "group_membership.search"},
    "access_explain": {"resource_type": "access", "operation_kind": "read", "effect": "read", "permission": "access.explain"},

    # --- operations ---
    "container_status": {"resource_type": "platform.container", "operation_kind": "read", "effect": "read", "permission": "platform.container.read"},
    "container_logs": {"resource_type": "platform.container", "operation_kind": "read", "effect": "read", "permission": "platform.container.logs.read"},
    "service_health": {"resource_type": "platform.service", "operation_kind": "read", "effect": "read", "permission": "platform.service.health.read"},
    "notify_user": {"resource_type": "user.notification", "operation_kind": "action", "effect": "mutation", "permission": "user.notification.send"},

    # --- service desk ---
    "queue_list": {"resource_type": "service_desk.queue", "operation_kind": "search", "effect": "read", "permission": "service_desk.queue.read"},
    "service_request_create": {"resource_type": "service_desk.request", "operation_kind": "create", "effect": "mutation", "permission": "service_desk.request.create"},
    "sla_status": {"resource_type": "service_desk.sla", "operation_kind": "read", "effect": "read", "permission": "service_desk.sla.read"},

    # --- network clients ---
    "network_dhcp_leases": {"resource_type": "network.dhcp_lease", "operation_kind": "read", "effect": "read", "permission": "network.dhcp_lease.read"},
    "network_wireless_clients": {"resource_type": "network.wireless_client", "operation_kind": "read", "effect": "read", "permission": "network.wireless_client.read"},
    "network_router_health": {"resource_type": "network.device.health", "operation_kind": "read", "effect": "read", "permission": "network.device.health.read"},
    "network_interfaces": {"resource_type": "network.interface", "operation_kind": "read", "effect": "read", "permission": "network.interface.list"},
    "network_known_hosts": {"resource_type": "network.host", "operation_kind": "read", "effect": "read", "permission": "network.host.read"},
    "network_dns_config": {"resource_type": "network.dns", "operation_kind": "read", "effect": "read", "permission": "network.dns.read"},
    "network_tailnet_devices": {"resource_type": "network.tailnet.device", "operation_kind": "read", "effect": "read", "permission": "network.tailnet.device.read"},
    "network_tailnet_dns": {"resource_type": "network.tailnet.dns", "operation_kind": "read", "effect": "read", "permission": "network.tailnet.dns.read"},
    "network_tailnet_policy": {"resource_type": "network.tailnet.policy", "operation_kind": "read", "effect": "read", "permission": "network.tailnet.policy.read"},
    "network_tailnet_posture": {"resource_type": "network.tailnet.posture", "operation_kind": "read", "effect": "read", "permission": "network.tailnet.posture.read"},
    "network_tailnet_coverage": {"resource_type": "network.tailnet.coverage", "operation_kind": "read", "effect": "read", "permission": "network.tailnet.coverage.read"},
    "network_tailnet_grant_add": {"resource_type": "network.tailnet.policy", "operation_kind": "create", "effect": "mutation", "permission": "network.tailnet.policy.grant.add"},
    "network_tailnet_grant_remove": {"resource_type": "network.tailnet.policy", "operation_kind": "delete", "effect": "mutation", "permission": "network.tailnet.policy.grant.remove"},
    "network_tailnet_device_set": {"resource_type": "network.tailnet.device", "operation_kind": "update", "effect": "mutation", "permission": "network.tailnet.device.update"},
    "network_tailnet_device_remove": {"resource_type": "network.tailnet.device", "operation_kind": "delete", "effect": "mutation", "permission": "network.tailnet.device.remove"},
    "network_tailnet_dns_set": {"resource_type": "network.tailnet.dns", "operation_kind": "update", "effect": "mutation", "permission": "network.tailnet.dns.update"},
    "network_tailnet_key_revoke": {"resource_type": "network.tailnet.key", "operation_kind": "delete", "effect": "mutation", "permission": "network.tailnet.key.revoke"},
    "network_dns_integrity_check": {"resource_type": "network.dns.integrity", "operation_kind": "read", "effect": "read", "permission": "network.dns.integrity.read"},
}


def apply_capability_semantics(
    tools: dict[str, dict[str, Any]],
) -> None:
    tool_names = set(tools)
    semantic_names = set(CAPABILITY_SEMANTICS)

    missing = sorted(tool_names - semantic_names)
    unknown = sorted(semantic_names - tool_names)

    if missing or unknown:
        raise ValueError(
            "Capability semantic catalog coverage mismatch; "
            f"missing={missing} unknown={unknown}"
        )

    for tool_name in sorted(tool_names):
        tool = tools[tool_name]
        semantic = CAPABILITY_SEMANTICS[tool_name]

        if not isinstance(tool, dict):
            raise ValueError(
                f"Capability '{tool_name}' metadata must be a mutable dict."
            )

        for field in SEMANTIC_FIELDS:
            expected = semantic[field].strip().lower()
            existing = tool.get(field)

            if isinstance(existing, str) and existing.strip():
                normalized = existing.strip().lower()
                if normalized != expected:
                    raise ValueError(
                        f"Capability '{tool_name}' {field} disagrees with "
                        f"the explicit semantic catalog; "
                        f"catalog={normalized!r} semantic={expected!r}"
                    )

            tool[field] = expected
