"""VM profiles on Proxmox (owner decisions 1 December 2026): pinned image downloads and new profile VMs.

Two governed changes Janus did not have: store one official image whose bytes Proxmox checks against the
SHA-256 pinned in ``services/vm_profiles.py``, and create one stopped VM from a profile's frozen plan (create
in pool ``janus``, then tag it, then grow a cloud image's disk). Each request is sent once, its task is
followed to the end and the result is read back; an answer that cannot be confirmed is an unknown outcome,
never a retried change. Pool ``janus`` is not listed to Janus's key (no Pool.Audit), so nothing here reads it.
"""
from urllib.parse import unquote

import httpx
import pytest

from services.proxmox import ProxmoxConfig, ProxmoxService
from services.vm_profiles import (
    IMAGES,
    PROFILES,
    VmProfileRefused,
    default_name,
    free_address,
    ssh_key_fingerprint,
    ssh_keys_from_text,
    vm_plan,
)

UPID = "UPID:pve-a:000F1C2B:0A1B2C3D:6738A1B2:download:fedora:janus@pve!dashboard:"
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl fixture-control-guest"
GIB = 2**30
PLACEMENT = {"subnet": "10.250.0.0/24", "gateway": "10.250.0.1", "vnet": "fixturev", "pool": "janus",
             "image_storage": "local", "disk_storage": "fixture-storage", "template_storage": "local",
             "vm_hosts": (100, 149), "database_hosts": (20, 99), "nameservers": ("1.1.1.1", "9.9.9.9")}


def ok(request, data):
    return httpx.Response(200, json={"data": data}, request=request)


class FakeNode:
    """fixture-node as the key sees it: storage content, tasks, guests (no pool listing: no Pool.Audit)."""

    def __init__(self, *, stored=(), exitstatus="OK", avail_gib=72, refuse_tags=False, resize_status="OK"):
        self.stored = set(stored)
        self.exitstatus = exitstatus
        self.avail = avail_gib * GIB
        self.refuse_tags = refuse_tags
        self.resize_status = resize_status
        self.calls = []
        self.vms = {}

    def __call__(self, request):
        path, method = request.url.path, request.method
        body = dict(httpx.QueryParams(request.content.decode())) if method in ("POST", "PUT") and request.content \
            else dict(request.url.params)
        self.calls.append((method, path, body))
        if path == "/api2/json/nodes/pve-a/storage":
            return ok(request, [{"storage": "local", "type": "dir", "content": "iso,vztmpl,import,backup",
                                 "avail": self.avail, "total": 94 * GIB, "active": 1},
                                {"storage": "fixture-storage", "type": "lvmthin", "content": "images,rootdir",
                                 "avail": 340 * GIB, "total": 351 * GIB, "active": 1}])
        if path == "/api2/json/nodes/pve-a/storage/local/content":
            wanted = body.get("content")
            return ok(request, [{"volid": volume, "size": 1} for volume in sorted(self.stored)
                                if not wanted or volume.split(":", 1)[1].startswith(wanted + "/")])
        if path == "/api2/json/nodes/pve-a/storage/local/download-url" and method == "POST":
            if self.exitstatus == "OK":
                self.stored.add(f"local:{body['content']}/{body['filename']}")
            return ok(request, UPID)
        if "/tasks/" in path and path.endswith("/status"):
            exit_status = self.resize_status if "resize" in path else self.exitstatus
            return ok(request, {"status": "stopped", "exitstatus": exit_status})
        if path == "/api2/json/cluster/resources":
            return ok(request, [{"type": "qemu", "vmid": vmid, "node": "pve-a", "name": vm["name"],
                                 "status": "stopped"} for vmid, vm in self.vms.items()])
        if path == "/api2/json/nodes/pve-a/qemu" and method == "POST":
            vmid = int(body["vmid"])
            config = {key: value for key, value in body.items() if key not in ("vmid", "pool")}
            if "import-from" in config.get("scsi0", ""):
                config["scsi0"] = f"fixture-storage:vm-{vmid}-disk-0,discard=on,iothread=1,size=5G,ssd=1"
            elif "scsi0" in config:
                size = config["scsi0"].split(":", 1)[1].split(",", 1)[0]
                config["scsi0"] = f"fixture-storage:vm-{vmid}-disk-0,discard=on,iothread=1,size={size}G,ssd=1"
            self.vms[vmid] = {"name": body["name"], "config": config}
            return ok(request, UPID.replace("download:fedora", f"qmcreate:{vmid}"))
        parts = path.strip("/").split("/")
        if len(parts) >= 7 and parts[4] == "qemu" and parts[5].isdigit():
            vm = self.vms.get(int(parts[5]))
            if vm is None:
                return httpx.Response(500, json={"data": None, "message": "no such VM"}, request=request)
            tail = parts[6:]
            if tail == ["config"] and method == "GET":
                return ok(request, {"name": vm["name"], "digest": f"d{len(self.calls)}", **vm["config"]})
            if tail == ["config"] and method == "PUT":
                if self.refuse_tags and "tags" in body:
                    return httpx.Response(403, json={"data": None, "message": "Permission check failed"},
                                          request=request)
                vm["config"]["tags"] = ";".join(sorted(body["tags"].split(",")))
                return ok(request, None)
            if tail == ["resize"] and method == "PUT":
                if self.resize_status == "OK":
                    vm["config"]["scsi0"] = vm["config"]["scsi0"].replace("size=5G", f"size={body['size']}")
                return ok(request, UPID.replace("download:fedora", f"resize:{parts[5]}"))
            if tail == ["status", "current"]:
                return ok(request, {"status": "stopped", "vmid": int(parts[5]), "name": vm["name"]})
        return httpx.Response(404, json={"data": None, "message": "not found"}, request=request)

    def writes(self):
        return [(method, path) for method, path, _ in self.calls if method in ("POST", "PUT", "DELETE")]


def service_for(fake):
    client = httpx.Client(transport=httpx.MockTransport(fake))
    return ProxmoxService(ProxmoxConfig("https://pve.example.test", "janus@pve!dashboard", "secret"), client)


@pytest.fixture(autouse=True)
def machine_profile(monkeypatch):
    """This deployment's guest placement, as its pinned machine profile declares it (FR-106)."""
    from services.lua_adapters import profile

    monkeypatch.setattr(profile, "guest_policy", lambda: PLACEMENT)


def no_sleep(seconds):
    return None


def plan(profile_key="ai-server", vmid=900, address="10.250.0.100", keys=(KEY,)):
    return vm_plan(PLACEMENT, profile_key=profile_key, node="pve-a", vmid=vmid, name=f"janus-{profile_key}",
                   address=address, ssh_public_keys=list(keys) if keys else None)


# -- the pinned catalogue ----------------------------------------------------------------------------------

def test_every_profile_names_a_pinned_official_image_with_a_full_sha256():
    assert set(PROFILES) == {"ai-server", "ci-build", "network-dash", "pentest"}
    for profile in PROFILES.values():
        image = IMAGES[profile.image]
        assert image.url.startswith("https://") and len(image.sha256) == 64 and int(image.sha256, 16) >= 0
        assert image.size_bytes > 0
    assert IMAGES["opnsense-26.7"].compression == "bz2"
    assert {IMAGES[PROFILES[key].image].content for key in ("ai-server", "ci-build")} == {"import"}
    assert {IMAGES[PROFILES[key].image].content for key in ("network-dash", "pentest")} == {"iso"}
    # The isolated pentest VM installs offline: the full installer, not netinst.
    assert "netinst" not in IMAGES[PROFILES["pentest"].image].filename


def test_a_cloud_image_vm_imports_its_disk_and_logs_in_only_with_ssh_keys():
    frozen = plan()
    create = frozen["create"]
    assert create["scsi0"].startswith("fixture-storage:0,import-from=local:import/Fedora-Cloud-Base-Generic-45-1.4")
    assert create["ide2"] == "fixture-storage:cloudinit" and unquote(create["sshkeys"]) == KEY
    assert create["ipconfig0"] == "ip=10.250.0.100/24,gw=10.250.0.1" and create["nameserver"] == "1.1.1.1 9.9.9.9"
    assert "cipassword" not in create and create["onboot"] == "0" and create["pool"] == "janus"
    # Tags follow the create: Proxmox checks them before the new VM is in the pool.
    assert "tags" not in create and "start" not in create
    assert frozen["tags"] == "janus-vm,janus-ai-server" and frozen["resize_disk"] == "scsi0"
    assert frozen["ssh_key_fingerprints"] == [ssh_key_fingerprint(KEY)]
    with pytest.raises(VmProfileRefused, match="SSH public key"):
        plan(profile_key="ci-build", keys=None)


def test_an_installer_vm_boots_its_iso_and_the_pentest_vm_starts_unplugged():
    dash = plan(profile_key="network-dash", keys=None)["create"]
    assert dash["ide2"] == "local:iso/OPNsense-26.7-dvd-amd64.iso,media=cdrom"
    assert dash["boot"] == "order=ide2;scsi0" and "link_down" not in dash["net0"] and "sshkeys" not in dash
    kali = plan(profile_key="pentest", keys=None)
    assert kali["create"]["net0"].endswith(",link_down=1") and kali["isolated"] is True
    assert kali["resize_disk"] is None and kali["create"]["scsi0"].startswith("fixture-storage:32,")
    with pytest.raises(VmProfileRefused):
        plan(profile_key="palo-alto")


@pytest.mark.parametrize("address", ["10.250.0.20", "10.250.0.10", "10.250.0.150", "10.78.0.100", "not-an-ip"])
def test_a_vm_address_comes_only_from_the_vm_range(address):
    with pytest.raises(VmProfileRefused):
        plan(address=address)


def test_the_first_free_vm_address_and_a_name_that_is_not_taken():
    assert free_address(PLACEMENT, {"10.250.0.10", "10.250.0.11"}) == "10.250.0.100"
    assert free_address(PLACEMENT, {"10.250.0.100", "10.250.0.101"}) == "10.250.0.102"
    assert free_address(PLACEMENT, {f"10.250.0.{host}" for host in range(100, 150)}) is None
    assert default_name("pentest", set(), 903) == "janus-pentest"
    assert default_name("pentest", {"janus-pentest"}, 903) == "janus-pentest-903"


# A private key's header is built here, so the repository never holds the literal marker secret scans look for.
@pytest.mark.parametrize("text", ["", "ssh-ed25519 not-base64!", "-----BEGIN OPENSSH " + "PRIVATE KEY-----",
                                  "\n".join([KEY] * 5)])
def test_only_one_to_four_public_key_lines_are_accepted(text):
    with pytest.raises(VmProfileRefused):
        ssh_keys_from_text(text)


# -- image download ----------------------------------------------------------------------------------------

def test_an_image_is_downloaded_once_with_proxmox_checking_the_pinned_sha256():
    fake = FakeNode()
    receipt = service_for(fake).image_download("pve-a", "fedora-cloud-45", sleep=no_sleep)
    assert (receipt["ok"], receipt["status"], receipt["verification_ok"]) == (True, "executed", True)
    [(method, path, form)] = [call for call in fake.calls if call[0] == "POST"]
    image = IMAGES["fedora-cloud-45"]
    assert path.endswith("/storage/local/download-url")
    assert form == {"content": "import", "filename": image.filename, "url": image.url, "checksum": image.sha256,
                    "checksum-algorithm": "sha256", "verify-certificates": "1"}
    assert receipt["volume"] == image.volume("local") and receipt["sha256"] == image.sha256


def test_a_compressed_iso_is_decompressed_by_proxmox_after_the_checksum():
    fake = FakeNode()
    service_for(fake).image_download("pve-a", "opnsense-26.7", sleep=no_sleep)
    [(_, _, form)] = [call for call in fake.calls if call[0] == "POST"]
    assert form["compression"] == "bz2" and form["filename"] == "OPNsense-26.7-dvd-amd64.iso"
    assert form["checksum"] == IMAGES["opnsense-26.7"].sha256


def test_an_image_already_stored_is_not_downloaded_again():
    image = IMAGES["kali-2026.3-installer"]
    fake = FakeNode(stored=[image.volume("local")])
    receipt = service_for(fake).image_download("pve-a", "kali-2026.3-installer", sleep=no_sleep)
    assert receipt["ok"] is True and receipt["status"] == "unchanged" and fake.writes() == []


def test_an_image_the_storage_has_no_room_for_is_refused_before_anything_is_sent():
    fake = FakeNode(avail_gib=1)
    receipt = service_for(fake).image_download("pve-a", "ubuntu-26.04-cloud", sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "denied" and fake.writes() == []
    assert "free" in receipt["error"]


def test_a_failed_download_task_is_reported_with_proxmoxs_reason():
    fake = FakeNode(exitstatus="checksum mismatch: got 'abc' != expect '50bd'")
    receipt = service_for(fake).image_download("pve-a", "fedora-cloud-45", sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "failed" and "checksum mismatch" in receipt["error"]


def test_only_a_catalogue_image_can_be_downloaded():
    with pytest.raises(ValueError, match="pinned catalogue"):
        service_for(FakeNode()).image_download("pve-a", "https://example.com/any.iso", sleep=no_sleep)


def test_the_image_catalogue_read_says_which_images_are_stored():
    fake = FakeNode(stored=[IMAGES["opnsense-26.7"].volume("local")])
    data = service_for(fake).vm_profile_catalogue("pve-a")["data"]
    stored = {row["image"]: row["stored"] for row in data["images"]}
    assert stored == {"fedora-cloud-45": False, "ubuntu-26.04-cloud": False, "opnsense-26.7": True,
                      "kali-2026.3-installer": False}
    assert {row["profile"] for row in data["profiles"]} == set(PROFILES)
    assert data["image_storage_free_bytes"] == 72 * GIB and fake.writes() == []


# -- creating a profile VM ---------------------------------------------------------------------------------

def test_a_cloud_vm_is_created_stopped_then_tagged_then_its_disk_grown_and_read_back():
    fake = FakeNode(stored=[IMAGES["fedora-cloud-45"].volume("local")])
    frozen = plan()
    receipt = service_for(fake).vm_create_from_plan(frozen, sleep=no_sleep)
    assert (receipt["ok"], receipt["status"], receipt["verification_ok"]) == (True, "executed", True), receipt
    assert fake.writes() == [("POST", "/api2/json/nodes/pve-a/qemu"),
                             ("PUT", "/api2/json/nodes/pve-a/qemu/900/config"),
                             ("PUT", "/api2/json/nodes/pve-a/qemu/900/resize")]
    [(_, _, form)] = [call for call in fake.calls if call[0] == "POST"]
    # Proxmox's `sshkeys` is "urlencoded" format: after the form layer decodes the body once, the value must
    # STILL be URL-encoded (its own UI sends encodeURIComponent(keys) inside the form). Live, 1 Dec 2026, the
    # plain key lines were refused: "sshkeys: invalid format - invalid urlencoded string".
    assert form == frozen["create"] and form["sshkeys"].startswith("ssh-ed25519%20")
    assert unquote(form["sshkeys"]) == KEY
    resize = [call[2] for call in fake.calls if call[1].endswith("/resize")][0]
    assert resize == {"disk": "scsi0", "size": "40G"}
    config = fake.vms[900]["config"]
    assert config["tags"] == "janus-ai-server;janus-vm" and "size=40G" in config["scsi0"]
    assert receipt["type"] == "qemu" and receipt["name"] == "janus-ai-server" and receipt["address"] == "10.250.0.100"


def test_an_installer_vm_is_created_and_tagged_without_a_resize():
    fake = FakeNode(stored=[IMAGES["opnsense-26.7"].volume("local")])
    receipt = service_for(fake).vm_create_from_plan(plan(profile_key="network-dash", keys=None), sleep=no_sleep)
    assert receipt["ok"] is True and receipt["status"] == "executed", receipt
    assert [path for _, path in fake.writes()] == ["/api2/json/nodes/pve-a/qemu",
                                                    "/api2/json/nodes/pve-a/qemu/900/config"]


def test_a_vm_needs_its_image_stored_first():
    fake = FakeNode()
    receipt = service_for(fake).vm_create_from_plan(plan(), sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "denied" and fake.writes() == []
    assert "proxmox_image_download" in receipt["error"]


def test_a_used_vmid_or_address_is_never_overwritten():
    fake = FakeNode(stored=[IMAGES["fedora-cloud-45"].volume("local")])
    fake.vms[900] = {"name": "someone-else", "config": {}}
    receipt = service_for(fake).vm_create_from_plan(plan(), sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "conflict" and fake.writes() == []
    taken = FakeNode(stored=[IMAGES["fedora-cloud-45"].volume("local")])
    taken.vms[905] = {"name": "other", "config": {"ipconfig0": "ip=10.250.0.100/24,gw=10.250.0.1"}}
    receipt = service_for(taken).vm_create_from_plan(plan(), sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "conflict" and taken.writes() == []
    assert "10.250.0.100" in receipt["error"]


def test_a_tag_refusal_leaves_the_untagged_vm_and_says_so():
    fake = FakeNode(stored=[IMAGES["fedora-cloud-45"].volume("local")], refuse_tags=True)
    receipt = service_for(fake).vm_create_from_plan(plan(), sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "failed"
    assert "VM 900 was created" in receipt["error"] and "not tagged" in receipt["error"]
    assert 900 in fake.vms and not any(path.endswith("/resize") for _, path in fake.writes())


def test_a_failed_resize_leaves_a_working_vm_with_its_image_size_and_says_so():
    fake = FakeNode(stored=[IMAGES["fedora-cloud-45"].volume("local")], resize_status="no space left")
    receipt = service_for(fake).vm_create_from_plan(plan(), sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "failed"
    assert "VM 900 was created and tagged" in receipt["error"] and "no space left" in receipt["error"]


def test_a_refused_create_names_the_parameters_proxmox_refused():
    """Live, 1 Dec 2026: "Proxmox refused the action (HTTP 400): Parameter verification failed." said nothing
    about which parameter. Proxmox names each refused parameter and its reason in `errors`; keep them."""

    class Refusing(FakeNode):
        def __call__(self, request):
            if request.url.path == "/api2/json/nodes/pve-a/qemu" and request.method == "POST":
                self.calls.append(("POST", request.url.path, {}))
                return httpx.Response(400, json={"data": None, "message": "Parameter verification failed.\n",
                                                 "errors": {"sshkeys": "invalid urlencoded string: %0A",
                                                            "scsi0": "value does not match the regex pattern"}},
                                      request=request)
            return super().__call__(request)

    fake = Refusing(stored=[IMAGES["fedora-cloud-45"].volume("local")])
    receipt = service_for(fake).vm_create_from_plan(plan(), sleep=no_sleep)
    assert receipt["ok"] is False and receipt["status"] == "failed" and 900 not in fake.vms
    assert "Parameter verification failed" in receipt["error"]
    assert "sshkeys: invalid urlencoded string" in receipt["error"]
    assert "scsi0: value does not match the regex pattern" in receipt["error"]


def test_a_plan_that_was_not_built_from_a_profile_is_refused():
    frozen = plan()
    tampered = {**frozen, "create": {**frozen["create"], "args": "-device x"}}
    fake = FakeNode(stored=[IMAGES["fedora-cloud-45"].volume("local")])
    with pytest.raises(ValueError, match="frozen plan"):
        service_for(fake).vm_create_from_plan(tampered, sleep=no_sleep)
    assert fake.writes() == []
