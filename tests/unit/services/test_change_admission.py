"""The facts the change guard judges, gathered by the host from the providers themselves (never from a model).

``change_facts`` turns one change (its tool and the exact arguments the approval freezes) into the guard's
facts: which account asked and how many changes it made in the last hour, what kind of change it is, whether
it is destructive and needs the typed name, and where its target lives (a guest's pool and tags read from
Proxmox, a device's tags read from Tailscale).
"""
import httpx
import pytest

from services import change_admission
from services.change_admission import change_facts
from services.tailnet import TailnetConfig, TailnetService


class Proxmox:
    def __init__(self, guests=(), pools=None, broken=False):
        self.guests, self.pools, self.broken, self.closed = list(guests), pools or {}, broken, False

    def guest_placement(self, node, vmid):
        if self.broken:
            raise RuntimeError("Proxmox VE returned an invalid answer.")
        for guest in self.guests:
            if guest["node"] == node and guest["vmid"] == vmid:
                return {"pool": self.pools.get(vmid), "tags": guest["tags"]}
        raise LookupError(f"Proxmox VMID {vmid} was not found on node {node}.")

    def close(self):
        self.closed = True


class Tailnet:
    """A real TailnetService against a fake control API that lists devices as the live one does."""

    def __init__(self, devices=()):
        self.devices, self.closed = list(devices), False

    def service(self):
        def handler(request):
            if request.url.path == "/api/v2/oauth/token":
                return httpx.Response(200, json={"access_token": "token", "expires_in": 3600})
            assert (request.method, request.url.path) == ("GET", "/api/v2/tailnet/-/devices")
            return httpx.Response(200, json={"devices": [
                {"nodeId": f"n{index:03d}XXXXXXXCNTRL", "hostname": row["name"],
                 "name": f"{row['name']}.tail1234.ts.net", "tags": row["tags"] or None}
                for index, row in enumerate(self.devices)]})

        tailnet = self

        class Recording(TailnetService):
            def close(self):
                tailnet.closed = True
                super().close()

        return Recording(TailnetConfig("id", "secret", read_attempts=1, retry_wait_seconds=0),
                         httpx.Client(transport=httpx.MockTransport(handler)))


GUESTS = [{"node": "fixture-node", "vmid": 991, "tags": ["fixture-training-guest"]},
          {"node": "fixture-node", "vmid": 990, "tags": ["lab"]},
          {"node": "fixture-node", "vmid": 100, "tags": []}]


@pytest.fixture
def providers(monkeypatch):
    proxmox, tailnet = Proxmox(GUESTS), Tailnet([{"name": "fixture-control-guest", "tags": ["tag:fixture-control-guest"]},
                                                  {"name": "fixture-node", "tags": []}])
    monkeypatch.setattr(change_admission, "_proxmox", lambda: proxmox)
    monkeypatch.setattr(change_admission, "_tailnet", tailnet.service)
    return proxmox, tailnet


def test_a_guest_change_reads_the_guests_tags_from_proxmox(providers):
    proxmox, _ = providers

    facts = change_facts("proxmox_guest_start", {"node": "fixture-node", "vmid": 991, "expected_type": "lxc",
                                                 "expected_name": "fixture-training-guest"},
                         owner="owner-a", phase="propose", changes_last_hour=3)

    assert facts == {"tool": "proxmox_guest_start", "phase": "propose", "owner_known": True,
                     "changes_last_hour": 3, "operation_kind": "action", "destructive": False,
                     "typed_name_required": False, "scope": "guest", "pool": None,
                     "tags": ["fixture-training-guest"], "target_known": True, "principal": "owner", "lab_running": None}
    assert proxmox.closed is True


def test_janus_acting_on_its_own_is_named_with_the_lab_vms_running_now(providers):
    facts = change_facts("proxmox_guest_start", {"node": "fixture-node", "vmid": 991, "expected_type": "lxc",
                                                 "expected_name": "fixture-training-guest"},
                         owner="automation:lab", phase="execute", changes_last_hour=1, principal="automation",
                         lab_running=1)
    assert (facts["principal"], facts["lab_running"], facts["owner_known"]) == ("automation", 1, True)


def test_a_destructive_change_is_marked_with_its_typed_name():
    facts = change_facts("proxmox_guest_delete", {"node": "fixture-node", "vmid": 991, "expected_type": "lxc",
                                                  "expected_name": "fixture-training-guest"},
                         owner="owner-a", phase="execute", changes_last_hour=0,
                         target=lambda: {"pool": None, "tags": ["fixture-training-guest"]})

    assert facts["operation_kind"] == "delete"
    assert facts["destructive"] is True
    assert facts["typed_name_required"] is True


def test_a_rollback_and_a_restore_are_destructive_too():
    for tool in ("proxmox_snapshot_rollback", "proxmox_backup_restore", "network_tailnet_device_remove",
                 "network_tailnet_grant_remove", "network_tailnet_key_revoke", "proxmox_snapshot_delete"):
        facts = change_facts(tool, {}, owner="owner-a", phase="propose", changes_last_hour=0,
                             target=lambda: {"pool": None, "tags": ["test-lab-guest", "tag:test-lab-guest"]})
        assert facts["destructive"] is True, tool
        assert facts["typed_name_required"] is True, tool


def test_a_new_guest_is_placed_by_the_pool_the_change_names():
    facts = change_facts("proxmox_guest_create", {"node": "fixture-node", "hostname": "ci", "pool": "janus"},
                         owner="owner-a", phase="propose", changes_last_hour=0)

    assert facts["scope"] == "new_guest"
    assert facts["pool"] == "janus"
    assert facts["target_known"] is True


def test_a_database_guest_is_placed_by_its_frozen_plan():
    plan = {"create": {"pool": "janus"}, "tags": "janus-db,db-postgresql"}
    facts = change_facts("proxmox_database_create", {"node": "fixture-node", "plan": plan},
                         owner="owner-a", phase="execute", changes_last_hour=0)

    assert facts["scope"] == "new_guest"
    assert facts["pool"] == "janus"
    assert facts["tags"] == ["db-postgresql", "janus-db"]


def test_a_clone_is_judged_by_the_guest_it_copies(providers):
    facts = change_facts("proxmox_guest_clone", {"node": "fixture-node", "vmid": 990, "name": "copy", "full": True},
                         owner="owner-a", phase="propose", changes_last_hour=0)

    assert facts["scope"] == "guest"
    assert facts["tags"] == ["lab"]


def test_a_device_change_reads_the_devices_tags_from_tailscale(providers):
    _, tailnet = providers

    facts = change_facts("network_tailnet_device_set", {"device": "fixture-control-guest", "tags": ["tag:x"]},
                         owner="owner-a", phase="propose", changes_last_hour=0)

    assert facts["scope"] == "device"
    assert facts["tags"] == ["tag:fixture-control-guest"]
    assert tailnet.closed is True


def test_tailnet_wide_and_other_changes_need_no_target_read(providers):
    assert change_facts("network_tailnet_dns_set", {"magic_dns": True}, owner="owner-a", phase="propose",
                        changes_last_hour=0)["scope"] == "tailnet"
    assert change_facts("ticket_create", {"project_key": "OPS"}, owner="owner-a", phase="propose",
                        changes_last_hour=0)["scope"] == "other"


def test_a_target_that_cannot_be_read_is_unknown_never_guessed(monkeypatch):
    monkeypatch.setattr(change_admission, "_proxmox", lambda: Proxmox(GUESTS, broken=True))
    facts = change_facts("proxmox_guest_start", {"node": "fixture-node", "vmid": 991}, owner="owner-a",
                         phase="propose", changes_last_hour=0)

    assert facts["target_known"] is False
    assert facts["tags"] == [] and facts["pool"] is None

    monkeypatch.setattr(change_admission, "_proxmox", lambda: None)
    assert change_facts("proxmox_guest_start", {"node": "fixture-node", "vmid": 991}, owner="owner-a",
                        phase="propose", changes_last_hour=0)["target_known"] is False


def test_a_change_without_an_account_is_marked_unknown(providers):
    assert change_facts("ticket_create", {}, owner=None, phase="propose", changes_last_hour=0)["owner_known"] is False


def test_a_pool_member_is_read_from_the_guests_own_resource_row(providers, monkeypatch):
    proxmox, _ = providers
    proxmox.pools = {990: "janus"}

    facts = change_facts("proxmox_guest_start", {"node": "fixture-node", "vmid": 990}, owner="owner-a",
                         phase="propose", changes_last_hour=0)

    assert facts["pool"] == "janus"


def test_every_change_tool_has_a_known_scope():
    from tools.registry import TOOLS

    for name, tool in TOOLS.items():
        if tool.get("effect") == "read":
            continue
        assert change_admission.scope_of(name) in {"guest", "new_guest", "device", "tailnet", "other"}, name
