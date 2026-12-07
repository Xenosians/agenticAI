"""The Lua change guard (owner decisions 20 Nov and 26 Nov 2026): zero trust for every change.

Every change Janus proposes, and again every approved change right before it runs, is judged by one reviewed
Lua policy, run in the isolated Lua worker. These tests run the real packaged policy in that worker.

Defaults decided by the owner: deny by default; one allowlist for every account holding every change tool
Janus has today (a new tool stays denied until the owner adds it); destructive changes need the typed name;
at most 20 changes per hour per account; Proxmox targets only in pool ``janus`` or tagged ``janus-*``;
tailnet devices only when tagged ``tag:janus-*`` (the owner's own untagged devices are out of reach);
tailnet-wide changes (DNS, access rules, keys) allowed when on the allowlist, still only with approval.
"""
import hashlib

import pytest

from services.lua_adapters import change_guard
from services.lua_adapters.runtime import LuaAdapterError


def facts(**values):
    base = {"tool": "proxmox_guest_start", "phase": "propose", "owner_known": True, "changes_last_hour": 0,
            "operation_kind": "action", "destructive": False, "typed_name_required": False,
            "scope": "guest", "pool": None, "tags": [], "target_known": True, "principal": "owner",
            "lab_running": None}
    return base | values


def judge(**values):
    return change_guard.judge(facts(**values))


def test_a_janus_tagged_guest_on_the_allowlist_is_allowed():
    verdict = judge(tags=["janus-fixture"])

    assert verdict["allowed"] is True
    assert verdict["code"] == "allowed"
    assert verdict["policy_sha256"] == change_guard.policy_artifact().sha256


def test_a_guest_in_pool_janus_is_allowed_whatever_its_tags():
    assert judge(pool="janus", tags=[])["allowed"] is True


@pytest.mark.parametrize("tags,pool", [([], None), (["lab"], None), (["janusx"], None), (["janus"], None),
                                       ([], "production")])
def test_a_guest_outside_pool_janus_and_without_a_janus_tag_is_refused(tags, pool):
    verdict = judge(tags=tags, pool=pool)

    assert verdict["allowed"] is False
    assert verdict["code"] == "target_outside_janus"
    assert "janus-" in verdict["message"]


def test_a_tool_that_is_not_on_the_allowlist_is_refused_by_default():
    verdict = judge(tool="proxmox_node_reboot", tags=["janus-fixture"])

    assert verdict["allowed"] is False
    assert verdict["code"] == "tool_not_allowlisted"


def test_every_change_tool_janus_has_today_is_on_the_allowlist():
    from tools.registry import TOOLS

    changes = sorted(name for name, tool in TOOLS.items() if tool.get("effect") != "read")

    assert changes
    assert sorted(change_guard.allowlisted_tools()) == changes


def test_the_twenty_first_change_in_an_hour_is_refused():
    assert judge(tags=["janus-fixture"], changes_last_hour=19)["allowed"] is True
    verdict = judge(tags=["janus-fixture"], changes_last_hour=20)

    assert verdict["allowed"] is False
    assert verdict["code"] == "rate_limited"
    assert "20" in verdict["message"]


def test_a_destructive_change_without_a_typed_name_is_refused():
    verdict = judge(tool="proxmox_guest_delete", operation_kind="delete", destructive=True,
                    typed_name_required=False, tags=["janus-fixture"])

    assert verdict["allowed"] is False
    assert verdict["code"] == "typed_name_missing"
    assert judge(tool="proxmox_guest_delete", operation_kind="delete", destructive=True,
                 typed_name_required=True, tags=["janus-fixture"])["allowed"] is True


def test_the_owners_own_untagged_devices_are_out_of_reach():
    verdict = judge(tool="network_tailnet_device_set", scope="device", tags=[])

    assert verdict["allowed"] is False
    assert verdict["code"] == "target_outside_janus"
    assert judge(tool="network_tailnet_device_set", scope="device", tags=["tag:janus-fixture"])["allowed"] is True
    assert judge(tool="network_tailnet_device_set", scope="device", tags=["tag:lab"])["allowed"] is False


def test_tailnet_wide_changes_pass_when_allowlisted():
    for tool in ("network_tailnet_dns_set", "network_tailnet_grant_add", "network_tailnet_key_revoke"):
        assert judge(tool=tool, scope="tailnet")["allowed"] is True


def test_a_new_guest_is_judged_by_where_it_will_be_created():
    assert judge(tool="proxmox_guest_create", operation_kind="create", scope="new_guest", pool="janus")["allowed"]
    verdict = judge(tool="proxmox_guest_create", operation_kind="create", scope="new_guest", pool=None)
    assert verdict["allowed"] is False
    assert verdict["code"] == "target_outside_janus"


def test_changes_outside_proxmox_and_the_tailnet_are_judged_by_the_allowlist_and_the_rate():
    assert judge(tool="ticket_create", operation_kind="create", scope="other")["allowed"] is True
    assert judge(tool="ticket_create", operation_kind="create", scope="other",
                 changes_last_hour=20)["code"] == "rate_limited"


def test_an_unknown_target_or_account_is_refused():
    assert judge(tags=["janus-fixture"], target_known=False)["code"] == "target_unknown"
    assert judge(tags=["janus-fixture"], owner_known=False)["code"] == "owner_unknown"


@pytest.mark.parametrize("bad", [
    {"tool": 5}, {"phase": "later"}, {"changes_last_hour": -1}, {"changes_last_hour": True},
    {"scope": "planet"}, {"tags": "test-lab-guest"}, {"extra": 1}, {"principal": "root"}, {"principal": None},
    {"lab_running": -1}, {"lab_running": True}, {"lab_running": "1"},
])
def test_malformed_facts_are_refused_before_lua_runs(bad):
    with pytest.raises(ValueError):
        change_guard.judge(facts(**bad))


def test_a_policy_that_returns_no_verdict_or_crashes_refuses_the_change(tmp_path, monkeypatch):
    for source in ("return function(event) return event end",
                   "return function(event) error('broken policy') end",
                   "return function(event) event.payload = {allowed = 'yes'}; return event end"):
        path = tmp_path / "policy.lua"
        path.write_text(source, encoding="utf-8")
        monkeypatch.setattr(change_guard, "_profile_selection",
                            lambda path=path: {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        verdict = judge(tags=["janus-fixture"])

        assert verdict["allowed"] is False
        assert verdict["code"] == "guard_unavailable"


def test_an_owner_edited_policy_is_used_when_its_digest_matches(tmp_path, monkeypatch):
    path = tmp_path / "policy.lua"
    path.write_text("return function(event)\n"
                    "  event.payload = {allowed = false, code = 'owner_rule', message = 'Closed today.'}\n"
                    "  return event\nend\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(change_guard, "_profile_selection", lambda: {"file": str(path), "sha256": digest})

    verdict = judge(tags=["janus-fixture"])

    assert verdict == {"allowed": False, "code": "owner_rule", "message": "Closed today.", "policy_sha256": digest}


def test_an_owner_edited_policy_with_a_wrong_digest_refuses_every_change(tmp_path, monkeypatch):
    path = tmp_path / "policy.lua"
    path.write_text("return function(event) event.payload = {allowed = true}; return event end\n", encoding="utf-8")
    monkeypatch.setattr(change_guard, "_profile_selection", lambda: {"file": str(path), "sha256": "0" * 64})

    verdict = judge(tags=["janus-fixture"])

    assert verdict["allowed"] is False
    assert verdict["code"] == "guard_unavailable"


def test_a_verdict_cannot_be_forged_through_an_unknown_code(tmp_path, monkeypatch):
    path = tmp_path / "policy.lua"
    path.write_text("return function(event)\n"
                    "  event.payload = {allowed = true, code = 'allowed', message = 'ok', extra = 'x'}\n"
                    "  return event\nend\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(change_guard, "_profile_selection", lambda: {"file": str(path), "sha256": digest})

    assert judge(tags=["janus-fixture"])["code"] == "guard_unavailable"


def test_the_lua_runtime_failure_is_reported_as_unavailable(monkeypatch):
    def broken(**_):
        raise LuaAdapterError("lua_adapter_unavailable")

    monkeypatch.setattr(change_guard, "run_adapter", broken)

    verdict = judge(tags=["janus-fixture"])

    # The policy that was in force is still named, so the refusal can be traced to exact bytes.
    assert verdict == {"allowed": False, "code": "guard_unavailable",
                       "message": "The change guard could not judge this change, so it is refused.",
                       "policy_sha256": change_guard.policy_artifact().sha256}


# ---- Janus acting on its own (owner, 2 Dec 2026: "lab VM start/stop may be automatic: lab VMs only, at most 2
# running, stopped afterwards"; 3 Dec: "fully autonomous but knew boundaries") --------------------------------

LAB = ["janus-ci-build", "janus-vm"]


def automation(**values):
    return judge(**({"principal": "automation", "phase": "execute", "tags": LAB, "lab_running": 0} | values))


def test_janus_may_start_and_stop_its_own_lab_vms_on_its_own():
    for tool in ("proxmox_guest_start", "proxmox_guest_shutdown", "proxmox_guest_force_stop"):
        assert automation(tool=tool)["allowed"] is True


def test_janus_never_starts_a_third_lab_vm_on_its_own():
    assert automation(lab_running=1)["allowed"] is True
    verdict = automation(lab_running=2)
    assert (verdict["allowed"], verdict["code"]) == (False, "lab_full")
    assert "2" in verdict["message"]
    # Stopping is never limited: it is how the lab gets back to rest.
    assert automation(tool="proxmox_guest_shutdown", lab_running=4)["allowed"] is True


def test_an_automatic_start_without_a_count_of_running_lab_vms_is_refused():
    assert judge(principal="automation", phase="execute", tags=LAB, lab_running=None)["code"] == "lab_full"


@pytest.mark.parametrize("tool", ["proxmox_guest_delete", "proxmox_guest_reboot", "proxmox_guest_set_options",
                                  "proxmox_snapshot_rollback", "ticket_create", "network_tailnet_grant_add",
                                  "process_exec"])
def test_on_its_own_janus_does_nothing_but_start_and_stop_lab_vms(tool):
    verdict = automation(tool=tool, destructive=False)
    assert (verdict["allowed"], verdict["code"]) == (False, "automation_not_allowed")


@pytest.mark.parametrize("tags", [["janus-fixture"], ["janus-training-fixture"], ["janus-control-fixture"], [], ["vm"]])
def test_on_its_own_janus_never_touches_a_guest_that_is_not_a_lab_vm(tags):
    verdict = judge(principal="automation", phase="execute", tags=tags, lab_running=0, pool="janus")
    assert (verdict["allowed"], verdict["code"]) == (False, "automation_outside_lab")


def test_the_owners_changes_are_judged_as_before():
    assert judge(tags=["janus-training-fixture"], tool="proxmox_guest_reboot")["allowed"] is True
    assert judge(tags=["janus-training-fixture"], lab_running=2)["allowed"] is True
