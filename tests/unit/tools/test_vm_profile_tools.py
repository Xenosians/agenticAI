"""proxmox_image_download, proxmox_vm_create and proxmox_vm_profiles as governed tools (owner, 1 Dec 2026).

The trusted policy freezes everything before the approval: the pinned image (URL, file, SHA-256) for a
download; for a VM the next free VMID, a free address in 10.250.0.100-149, the name and the whole create form
built from the reviewed profile. The executable refuses a plan that does not match the request and creates
exactly what was approved. The change guard judges a new VM by the pool and tags in its frozen plan.
"""
from urllib.parse import unquote

import httpx
import pytest

from services import change_admission
from services.change_admission import change_facts
from services.lua_adapters import change_guard
from services.proxmox import ProxmoxConfig, ProxmoxService
from services.vm_profiles import IMAGES
from subagents.core.tooling.gateway import resolve_policy_execution_arguments
from tools.proxmox import catalog as proxmox_catalog
from tools.proxmox.mcp import register_proxmox_tools
from tools.registry import TOOLS, format_approval_required

NODE = "fixture-node"
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl fixture-control-guest"
UPID = f"UPID:{NODE}:000F1C2B:0A1B2C3D:6738A1B2:qmcreate:101:janus@pve!dashboard:"
GIB = 2**30
PLACEMENT = {"subnet": "10.250.0.0/24", "gateway": "10.250.0.1", "vnet": "fixturev", "pool": "janus",
             "image_storage": "local", "disk_storage": "fixture-storage", "template_storage": "local",
             "vm_hosts": (100, 149), "database_hosts": (20, 99), "nameservers": ("1.1.1.1", "9.9.9.9")}


def ok(data):
    return httpx.Response(200, json={"data": data})


class Node:
    """fixture-node: trainer .10 and control .11 on fixturev, a stored Fedora image, next free VMID 101."""

    def __init__(self, stored=(IMAGES["fedora-cloud-45"].volume("local"),)):
        self.stored = set(stored)
        self.guests = {991: ("fixture-training-guest", "ip=10.250.0.10/24"), 992: ("fixture-control-guest", "ip=10.250.0.11/24")}
        self.created = {}
        self.posts = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api2/json")
        body = dict(httpx.QueryParams(request.content.decode())) if request.content else {}
        if request.method in ("POST", "PUT"):
            self.posts.append((request.method, path, body))
        if path == "/cluster/nextid":
            return ok("101")
        if path == "/nodes":
            return ok([{"node": NODE, "status": "online"}])
        if path == "/cluster/resources":
            rows = [{"type": "lxc", "vmid": vmid, "node": NODE, "status": "running", "name": name}
                    for vmid, (name, _) in self.guests.items()]
            rows += [{"type": "qemu", "vmid": vmid, "node": NODE, "status": "stopped", "name": vm["name"]}
                     for vmid, vm in self.created.items()]
            return ok(rows)
        for vmid, (name, ip) in self.guests.items():
            if path == f"/nodes/{NODE}/lxc/{vmid}/config":
                return ok({"hostname": name, "net0": f"name=eth0,bridge=fixturev,{ip},gw=10.250.0.1"})
        if path == f"/nodes/{NODE}/storage":
            return ok([{"storage": "local", "type": "dir", "content": "iso,import", "avail": 72 * GIB, "active": 1}])
        if path == f"/nodes/{NODE}/storage/local/content":
            wanted = dict(request.url.params).get("content")
            return ok([{"volid": volume} for volume in self.stored if volume.split(":", 1)[1].startswith(f"{wanted}/")])
        if path == f"/nodes/{NODE}/storage/local/download-url":
            self.stored.add(f"local:{body['content']}/{body['filename']}")
            return ok(UPID.replace("qmcreate:101", "download:x"))
        if "/tasks/" in path:
            return ok({"status": "stopped", "exitstatus": "OK"})
        if path == f"/nodes/{NODE}/qemu" and request.method == "POST":
            config = {key: value for key, value in body.items() if key not in ("vmid", "pool")}
            config["scsi0"] = "fixture-storage:vm-101-disk-0,size=5G"
            self.created[int(body["vmid"])] = {"name": body["name"], "config": config}
            return ok(UPID)
        if path.startswith(f"/nodes/{NODE}/qemu/101/"):
            vm = self.created[101]
            if path.endswith("/config") and request.method == "GET":
                return ok({"name": vm["name"], **vm["config"]})
            if path.endswith("/config"):
                vm["config"]["tags"] = body["tags"].replace(",", ";")
                return ok(None)
            if path.endswith("/resize"):
                vm["config"]["scsi0"] = f"fixture-storage:vm-101-disk-0,size={body['size']}"
                return ok(UPID.replace("qmcreate", "resize"))
        return httpx.Response(404, json={"data": None})

    def service(self):
        client = httpx.Client(transport=httpx.MockTransport(self.handler))
        return ProxmoxService(ProxmoxConfig("https://pve.example.test", "janus@pve!dashboard", "secret"), client)


class Server:
    def __init__(self):
        self.tools = {}

    def tool(self):
        return lambda function: self.tools.setdefault(function.__name__, function)


@pytest.fixture(autouse=True)
def machine_profile(monkeypatch):
    """This deployment's guest placement, as its pinned machine profile declares it (FR-106)."""
    from services.lua_adapters import profile

    monkeypatch.setattr(profile, "guest_policy", lambda: PLACEMENT)


@pytest.fixture
def node(monkeypatch, tmp_path):
    fake = Node()
    key_file = tmp_path / "vm_keys.pub"
    key_file.write_text(KEY + "\n", encoding="utf-8")
    monkeypatch.setattr(proxmox_catalog, "_policy_service", lambda: fake.service())
    monkeypatch.setattr(proxmox_catalog, "_vm_ssh_key_file", lambda: key_file)
    return fake


def resolved(name, asked):
    tool = TOOLS[name]
    result = tool["policy_resolver"](**asked)
    assert result["ok"] is True, result
    arguments, error = resolve_policy_execution_arguments(tool_name=name, tool=tool, original_arguments=dict(asked),
                                                          policy_result=result)
    assert error is None and arguments is not None
    return arguments


def test_the_three_tools_are_registered_with_their_risk_and_kind():
    assert TOOLS["proxmox_vm_profiles"]["effect"] == "read"
    download, create = TOOLS["proxmox_image_download"], TOOLS["proxmox_vm_create"]
    assert (download["effect"], download["requires_approval"], download["operation_kind"]) == ("mutation", True,
                                                                                               "create")
    assert (create["effect"], create["requires_approval"], create["operation_kind"]) == ("mutation", True, "create")
    assert create["risk"] == "medium" and download["risk"] == "low"
    assert set(create["trusted_policy_arguments"]) == {"allocated_vmid", "plan"}


def test_a_download_freezes_the_pinned_image_and_says_what_proxmox_checks(node):
    arguments = resolved("proxmox_image_download", {"node": NODE, "image": "opnsense-26.7"})
    text = format_approval_required("proxmox_image_download", arguments, "a1b2c3d4")
    image = IMAGES["opnsense-26.7"]
    assert image.url in text and image.sha256 in text and "local:iso/OPNsense-26.7-dvd-amd64.iso" in text
    assert "bz2" in text and node.posts == []


def test_an_unknown_image_or_one_already_stored_is_refused_before_approval(node):
    tool = TOOLS["proxmox_image_download"]
    assert tool["policy_resolver"](node=NODE, image="windows-11")["status"] == "denied"
    already = tool["policy_resolver"](node=NODE, image="fedora-cloud-45")
    assert already["status"] == "denied" and "already stored" in already["error"]


def test_the_everyday_image_and_profile_words_name_one_exact_value():
    images = TOOLS["proxmox_image_download"]["argument_values_resolver"]()["image"]
    profiles = TOOLS["proxmox_vm_create"]["argument_values_resolver"]()["profile"]
    assert "kali" in images["kali-2026.3-installer"] and "opnsense" in images["opnsense-26.7"]
    assert "rag server" in profiles["ai-server"] and "kali" in profiles["pentest"]


def test_a_vm_plan_is_frozen_with_the_next_vmid_and_the_first_free_vm_address(node):
    arguments = resolved("proxmox_vm_create", {"node": NODE, "profile": "ai-server"})
    plan = arguments["plan"]
    assert arguments["allocated_vmid"] == 101 == plan["vmid"] and plan["name"] == "janus-ai-server"
    assert plan["address"] == "10.250.0.100" and plan["create"]["pool"] == "janus"
    assert unquote(plan["create"]["sshkeys"]) == KEY and plan["tags"] == "janus-vm,janus-ai-server"
    text = format_approval_required("proxmox_vm_create", arguments, "a1b2c3d4")
    assert "VM 101 (janus-ai-server)" in text and "10.250.0.100" in text and "4 core" in text
    assert "4096 MiB" in text and "40 GiB" in text and IMAGES["fedora-cloud-45"].sha256 in text
    assert plan["ssh_key_fingerprints"][0] in text and "stays stopped" in text
    assert node.posts == []


def test_a_vm_whose_image_is_not_stored_is_refused_with_the_download_to_run(node):
    refused = TOOLS["proxmox_vm_create"]["policy_resolver"](node=NODE, profile="ci-build")
    assert refused["status"] == "denied" and "proxmox_image_download" in refused["error"]


def test_the_approved_plan_is_created_tagged_and_grown_and_a_tampered_one_is_refused(node):
    arguments = resolved("proxmox_vm_create", {"node": NODE, "profile": "ai-server"})
    server = Server()
    register_proxmox_tools(server, node.service())
    tampered = server.tools["proxmox_vm_create"](**{**arguments, "profile": "pentest"})
    assert (tampered.ok, tampered.status) == (False, "denied") and node.posts == []
    receipt = server.tools["proxmox_vm_create"](**arguments)
    assert (receipt.ok, receipt.status, receipt.verification_ok) == (True, "executed", True), receipt
    assert [(method, path) for method, path, _ in node.posts] == [
        ("POST", f"/nodes/{NODE}/qemu"), ("PUT", f"/nodes/{NODE}/qemu/101/config"),
        ("PUT", f"/nodes/{NODE}/qemu/101/resize")]


def test_the_approved_download_stores_the_image(node):
    arguments = resolved("proxmox_image_download", {"node": NODE, "image": "kali-2026.3-installer"})
    server = Server()
    register_proxmox_tools(server, node.service())
    receipt = server.tools["proxmox_image_download"](**arguments)
    assert (receipt.ok, receipt.status) == (True, "executed"), receipt
    assert IMAGES["kali-2026.3-installer"].volume("local") in node.stored


def test_the_guard_allows_both_tools_and_judges_a_new_vm_by_its_frozen_plan():
    assert {"proxmox_image_download", "proxmox_vm_create"} <= set(change_guard.allowlisted_tools())
    plan = {"create": {"pool": "janus"}, "tags": "janus-vm,janus-pentest"}
    facts = change_facts("proxmox_vm_create", {"node": NODE, "plan": plan}, owner="owner-a", phase="execute",
                         changes_last_hour=0)
    assert facts["scope"] == "new_guest" and facts["pool"] == "janus"
    assert facts["tags"] == ["janus-pentest", "janus-vm"]
    assert change_guard.judge(facts)["allowed"] is True
    download = change_facts("proxmox_image_download", {"node": NODE, "image": "fedora-cloud-45"},
                            owner="owner-a", phase="propose", changes_last_hour=0)
    assert download["scope"] == "other" and change_guard.judge(download)["allowed"] is True
    assert change_admission.scope_of("proxmox_vm_profiles") == "other"
