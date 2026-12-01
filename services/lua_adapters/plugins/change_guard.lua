-- Janus change guard: zero trust for every change (owner decisions 20 and 26 November 2026).
--
-- The host sends the facts of one change; this policy answers whether it may go ahead. It runs when Janus
-- proposes a change and again right before an approved change runs. The host gathers the facts from the
-- providers themselves (never from a model); this file only decides.
--
-- facts: tool, phase ("propose" | "execute"), owner_known, changes_last_hour, operation_kind
-- ("create" | "update" | "delete" | "action"), destructive, typed_name_required, scope ("guest" | "new_guest"
-- | "device" | "tailnet" | "other"), pool, tags, target_known.
-- verdict: {allowed = true|false, code = "<snake_case>", message = "<one sentence for the owner>"}.
--
-- To change the rules, copy this file next to the machine profile, edit it, and select it there with its
-- SHA-256: plugins = {["tool.change_guard"] = {file = "change_guard.lua", sha256 = "<sha256>"}}.
-- A file whose bytes do not match the pinned digest refuses every change.

-- Every change tool Janus had on 1 December 2026 (the image download and profile VM create were added
-- the same day by the owner's "if mutation tools isn't available yet then create it"). A tool added later
-- stays refused until it is listed here.
local ALLOWED_TOOLS = {
  "account_create", "asset_assign", "asset_unassign", "atlassian_user_invite", "disable_user", "enable_user",
  "grant_access", "jira_project_archive", "jira_project_create", "jira_project_delete",
  "jira_project_update", "mailbox_create", "network_tailnet_device_remove", "network_tailnet_device_set",
  "network_tailnet_dns_set", "network_tailnet_grant_add", "network_tailnet_grant_remove",
  "network_tailnet_key_revoke", "notify_user", "process_exec", "proxmox_backup_now",
  "proxmox_backup_restore", "proxmox_database_create", "proxmox_guest_clone", "proxmox_guest_create",
  "proxmox_guest_delete", "proxmox_guest_force_stop", "proxmox_guest_reboot", "proxmox_guest_resize_disk",
  "proxmox_guest_set_options", "proxmox_guest_set_resources", "proxmox_guest_shutdown",
  "proxmox_guest_start", "proxmox_image_download", "proxmox_snapshot_create",
  "proxmox_snapshot_delete", "proxmox_snapshot_rollback", "proxmox_vm_create",
  "reset_password", "revoke_access", "service_request_create", "ticket_add_comment", "ticket_assign",
  "ticket_create", "ticket_link", "ticket_transition", "ticket_update", "ticket_worklog_add", "unlock_user",
  "workspace_git_commit", "workspace_git_create_branch", "workspace_git_push", "workspace_git_stage_all",
  "workspace_git_stage_files", "workspace_git_switch_branch", "workspace_git_unstage_files",
  "workspace_mkdir", "workspace_run_build", "workspace_run_tests"
}

local MAX_CHANGES_PER_HOUR = 20
local POOL = "janus"
local GUEST_TAG = "^janus%-"
local DEVICE_TAG = "^tag:janus%-"

local allowed = {}
for _, name in ipairs(ALLOWED_TOOLS) do
  allowed[name] = true
end

local function any_tag(tags, pattern)
  for _, tag in ipairs(tags) do
    if type(tag) == "string" and string.find(tag, pattern) then
      return true
    end
  end
  return false
end

local function verdict(ok, code, message)
  return {allowed = ok, code = code, message = message}
end

local function decide(f)
  if f.owner_known ~= true then
    return verdict(false, "owner_unknown",
      "Janus could not tell which account asked for this change, so the change guard refuses it.")
  end
  if not allowed[f.tool] then
    return verdict(false, "tool_not_allowlisted",
      "The change guard does not allow " .. f.tool .. ": it is not on the allowlist of change tools.")
  end
  if f.changes_last_hour >= MAX_CHANGES_PER_HOUR then
    return verdict(false, "rate_limited",
      "This account has made " .. MAX_CHANGES_PER_HOUR .. " changes in the last hour, the most the change "
      .. "guard allows. Try again later.")
  end
  if f.destructive == true and f.typed_name_required ~= true then
    return verdict(false, "typed_name_missing",
      "This change destroys or replaces its target, and the change guard allows that only when the owner "
      .. "types the target's name to approve it.")
  end
  if f.target_known ~= true then
    return verdict(false, "target_unknown",
      "Janus could not read where this change's target lives, so the change guard refuses it.")
  end
  if f.scope == "guest" then
    if f.pool ~= POOL and not any_tag(f.tags, GUEST_TAG) then
      return verdict(false, "target_outside_janus",
        "Janus changes only guests in pool janus or tagged janus-<role>; this guest is neither.")
    end
  elseif f.scope == "new_guest" then
    if f.pool ~= POOL and not any_tag(f.tags, GUEST_TAG) then
      return verdict(false, "target_outside_janus",
        "Janus creates guests only in pool janus or tagged janus-<role>; name pool janus for the new guest.")
    end
  elseif f.scope == "device" then
    if not any_tag(f.tags, DEVICE_TAG) then
      return verdict(false, "target_outside_janus",
        "Janus changes only tailnet devices tagged tag:janus-<role>; the owner's own devices stay out of its "
        .. "reach.")
    end
  end
  return verdict(true, "allowed", "The change guard allows this change.")
end

return function(event)
  assert(event.kind == "tool" and event.phase == "admission", "the change guard judges change admissions")
  event.payload = decide(event.payload)
  return event
end
