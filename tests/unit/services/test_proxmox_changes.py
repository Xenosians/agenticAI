"""Governed Proxmox guest changes: exact target, one request, task, read-back.

Each change re-reads the frozen guest, refuses a different identity or a
concurrently edited configuration, sends exactly one request, follows the
Proxmox task and verifies the expected state. An unconfirmable answer is an
unknown outcome, never a retried change.
"""
import httpx
import pytest

from services.proxmox import ProxmoxConfig, ProxmoxService

TOKEN_ID = "janus@pve!dashboard"
TOKEN_SECRET = "fixture-token-secret"
UPID = "UPID:pve-a:000F1C2B:0A1B2C3D:6738A1B2:vzsnapshot:990:janus@pve!dashboard:"


def ok(request, data):
    return httpx.Response(200, json={"data": data}, request=request)


class FakeCluster:
    """A small Proxmox: inventory, configs, snapshots, tasks, storage and new guests."""

    def __init__(self, *, digests=None, task_polls=1, exitstatus="OK", inventory_lag=False, resize_task=False):
        self.guests = {
            990: {"type": "lxc", "node": "pve-a", "name": "test-lab-guest", "status": "stopped",
                  "config": {"cores": 1, "memory": 128, "onboot": 0, "tags": "lab",
                             "rootfs": "fixture-storage:vm-990-disk-0,size=1G"}},
            101: {"type": "qemu", "node": "pve-a", "name": "db", "status": "running",
                  "config": {"cores": 4, "memory": "current=4096", "onboot": 1,
                             "scsi0": "fixture-storage:vm-101-disk-0,size=8G"}},
        }
        self.digests = dict(digests or {990: "d990", 101: "d101"})
        self.snapshots = {990: [{"name": "current", "parent": None}], 101: [{"name": "current"}]}
        self.volumes = []
        self.task_polls = task_polls
        self.exitstatus = exitstatus
        self.calls = []
        self.created_forms = []
        # Live Proxmox (20 Nov 2026): right after a create, clone or restore, /cluster/resources
        # lists the new guest without its name for a few seconds; its own config and
        # status/current already carry it.
        self.inventory_lag = inventory_lag
        self.fresh = set()
        # Live Proxmox 9.2 (29 Dec 2026): a resize answers with its task, and the configuration shows the
        # new size only once that task has ended. Older versions answered with nothing.
        self.resize_task = resize_task
        self.growing = []

    def rows(self):
        rows = []
        for vmid, guest in self.guests.items():
            row = {"id": f"{guest['type']}/{vmid}", "type": guest["type"], "vmid": vmid, "node": guest["node"],
                   "name": guest["name"], "status": guest["status"]}
            if vmid in self.fresh:
                del row["name"]
            rows.append(row)
        return rows

    def __call__(self, request):
        path = request.url.path
        method = request.method
        body = {}
        if method in ("POST", "PUT") and request.content:
            body = dict(httpx.QueryParams(request.content.decode()))
        params = dict(request.url.params)
        self.calls.append((method, path, body or params))

        if path == "/api2/json/cluster/resources":
            return ok(request, self.rows())
        if path == "/api2/json/nodes":
            return ok(request, [{"node": "pve-a", "status": "online"}])
        if path == "/api2/json/cluster/nextid":
            return ok(request, "992")
        if "/tasks/" in path and path.endswith("/status"):
            if len([call for call in self.calls if call[1] == path]) < self.task_polls:
                return ok(request, {"status": "running"})
            if self.exitstatus == "OK":
                for config, name, value in self.growing:
                    config[name] = value
            self.growing = []
            return ok(request, {"status": "stopped", "exitstatus": self.exitstatus})
        if path.startswith("/api2/json/nodes/pve-a/storage/") and path.endswith("/content"):
            return ok(request, self.volumes)

        parts = path.strip("/").split("/")
        # /api2/json/nodes/pve-a/{type}/{vmid}[/...]
        if len(parts) >= 6 and parts[:3] == ["api2", "json", "nodes"] and parts[3] == "pve-a":
            guest_type = parts[4]
            vmid = int(parts[5]) if parts[5].isdigit() else None
            tail = parts[6:]
            if guest_type in ("lxc", "qemu") and vmid in self.guests:
                guest = self.guests[vmid]
                if tail == [] and method == "DELETE":
                    del self.guests[vmid]
                    return ok(request, UPID)
                if tail == ["status", "current"]:
                    live = {"status": guest["status"], "vmid": vmid}
                    if guest.get("lock"):
                        live["lock"] = guest["lock"]
                    if guest.get("name"):
                        live["name"] = guest["name"]
                    return ok(request, live)
                if tail == ["config"] and method == "GET":
                    config = {**guest["config"], "digest": self.digests.get(vmid)}
                    if guest.get("name"):
                        config["hostname" if guest_type == "lxc" else "name"] = guest["name"]
                    return ok(request, config)
                if tail == ["config"] and method == "PUT":
                    for key, value in body.items():
                        if key == "tags":
                            # Proxmox takes a comma list and keeps it semicolon-separated.
                            guest["config"][key] = ";".join(part for part in value.replace(";", ",").split(",")
                                                            if part)
                        else:
                            guest["config"][key] = int(value) if key in {"cores", "memory", "onboot"} else value
                    self.digests[vmid] = f"d{vmid}-{len(self.calls)}"
                    return ok(request, None)
                if tail == ["snapshot"] and method == "GET":
                    return ok(request, self.snapshots.get(vmid, [{"name": "current"}]))
                if tail == ["snapshot"] and method == "POST":
                    self.snapshots.setdefault(vmid, [{"name": "current"}]).append(
                        {"name": body.get("snapname"), "parent": "current",
                         "description": body.get("description")})
                    return ok(request, UPID)
                if len(tail) == 2 and tail[0] == "snapshot" and method == "DELETE":
                    self.snapshots[vmid] = [row for row in self.snapshots[vmid] if row["name"] != tail[1]]
                    return ok(request, UPID)
                if len(tail) == 3 and tail[0] == "snapshot" and tail[2] == "rollback":
                    self.snapshots[vmid] = [{"name": "current", "parent": tail[1]}]
                    return ok(request, UPID)
                if tail == ["resize"] and method == "PUT":
                    name = body["disk"]
                    value = guest["config"][name]
                    previous = int(value.split("size=")[1].split("G")[0])
                    grown = previous + int(body["size"].lstrip("+").rstrip("G"))
                    grown_value = value.split(",size=")[0] + f",size={grown}G"
                    self.digests[vmid] = f"d{vmid}-{len(self.calls)}"
                    if self.resize_task:
                        self.growing.append((guest["config"], name, grown_value))
                        return ok(request, UPID)
                    guest["config"][name] = grown_value
                    return ok(request, None)
                if tail == ["clone"] and method == "POST":
                    newid = int(body["newid"])
                    self.guests[newid] = {"type": guest_type, "node": guest["node"],
                                          "name": body.get("name") or body.get("hostname"),
                                          "status": "stopped",
                                          "config": dict(guest["config"])}
                    self.digests[newid] = f"d{newid}"
                    if self.inventory_lag:
                        self.fresh.add(newid)
                    return ok(request, UPID)
        if path == "/api2/json/nodes/pve-a/vzdump" and method == "POST":
            self.volumes.append({"volid": f"local:backup/vzdump-lxc-{body['vmid']}-2026_11_17.tar.zst",
                                 "vmid": int(body["vmid"]), "ctime": int(__import__("time").time()),
                                 "format": "tar.zst"})
            return ok(request, UPID)
        if path == "/api2/json/nodes/pve-a/lxc" and method == "POST":
            vmid = int(body["vmid"])
            if "restore" in body:
                self.guests[vmid] = {"type": "lxc", "node": "pve-a", "name": body.get("hostname"),
                                     "status": "stopped", "config": {"rootfs": "fixture-storage:vm-x,size=1G"}}
            else:
                self.created_forms.append(dict(body))
                self.guests[vmid] = {"type": "lxc", "node": "pve-a", "name": body.get("hostname"),
                                     "status": "stopped", "config": {"rootfs": body.get("rootfs")}}
            self.digests[vmid] = f"d{vmid}"
            if self.inventory_lag:
                self.fresh.add(vmid)
            return ok(request, UPID)
        return httpx.Response(404, json={"data": None, "message": "not found"}, request=request)

    def writes(self):
        return [(method, path) for method, path, _ in self.calls if method in ("POST", "PUT", "DELETE")]


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def service_for(fake):
    client = httpx.Client(transport=httpx.MockTransport(fake))
    return ProxmoxService(ProxmoxConfig("https://pve.example.test", TOKEN_ID, TOKEN_SECRET), client), client


def run(fake, call):
    service, client = service_for(fake)
    clock = Clock()
    try:
        return call(service, clock)
    finally:
        client.close()


def test_set_resources_writes_once_and_reads_the_new_values_back():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_set_resources(
        "pve-a", 990, cores=2, memory_mib=256, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["status"], receipt["verification_ok"]) == (True, "executed", True)
    # Proxmox accepted the write, so resending it is never "safe" (as for power actions).
    assert receipt["changed"] is True and receipt["retry_safe"] is False
    assert receipt["previous"] == {"cores": 1, "memory_mib": 128}
    assert receipt["observed"] == {"cores": 2, "memory_mib": 256}
    assert fake.writes() == [("PUT", "/api2/json/nodes/pve-a/lxc/990/config")]


def test_a_concurrently_changed_configuration_is_refused_before_any_write():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_set_resources(
        "pve-a", 990, cores=2, memory_mib=None, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="stale", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["status"], receipt["retry_safe"]) == (False, "conflict", True)
    assert "configuration changed" in receipt["error"]
    assert fake.writes() == []


def test_set_options_normalizes_tags_and_verifies_start_at_boot():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_set_options(
        "pve-a", 990, tags="db, prod, db", on_boot=True, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert receipt["tags"] == "db,prod" and receipt["on_boot"] is True
    # Proxmox keeps the tags semicolon-separated, whatever the request used.
    assert fake.guests[990]["config"]["tags"] == "db;prod"
    assert fake.guests[990]["config"]["onboot"] == 1


class TagsInProxmoxOrder:
    """The same cluster, but a config read lists the tags in its own order."""

    def __init__(self, cluster):
        self.cluster = cluster

    def __call__(self, request):
        response = self.cluster(request)
        if request.method == "GET" and request.url.path.endswith("/config"):
            data = response.json()["data"]
            data["tags"] = ";".join(reversed((data.get("tags") or "").split(";")))
            return httpx.Response(200, json={"data": data}, request=request)
        return response


def test_set_options_compares_tags_as_a_set_not_as_typed_text():
    fake = FakeCluster()
    receipt = run(TagsInProxmoxOrder(fake), lambda service, clock: service.guest_set_options(
        "pve-a", 990, tags="lab,matrix", on_boot=None, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"], receipt["status"]) == (True, True, "executed")
    assert receipt["observed"]["tags"] == "matrix;lab"
    assert fake.guests[990]["config"]["tags"] == "lab;matrix"


def test_a_containers_console_returns_to_a_login_prompt_and_is_read_back():
    fake = FakeCluster()
    fake.guests[990]["config"]["cmode"] = "shell"
    receipt = run(fake, lambda service, clock: service.guest_set_options(
        "pve-a", 990, tags=None, on_boot=None, console_mode="tty", expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert receipt["observed"]["console_mode"] == "tty"
    assert fake.guests[990]["config"]["cmode"] == "tty"
    with pytest.raises(ValueError):                      # a VM has no container console mode
        run(fake, lambda service, clock: service.guest_set_options(
            "pve-a", 101, tags=None, on_boot=None, console_mode="tty", expected_type="qemu", expected_name="db",
            expected_digest="d101"))


def test_grow_only_disk_resize_reads_the_new_size_back():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_resize_disk(
        "pve-a", 101, disk="scsi0", grow_gib=4, expected_type="qemu", expected_name="db",
        expected_digest="d101", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert receipt["previous_bytes"] == 8 * 1024 ** 3 and receipt["new_bytes"] == 12 * 1024 ** 3
    assert fake.writes() == [("PUT", "/api2/json/nodes/pve-a/qemu/101/resize")]


def _grow_db(fake):
    return run(fake, lambda service, clock: service.guest_resize_disk(
        "pve-a", 101, disk="scsi0", grow_gib=4, expected_type="qemu", expected_name="db",
        expected_digest="d101", sleep=clock.sleep, clock=clock.monotonic))


def test_a_disk_resize_waits_for_its_task_before_reading_the_size_back():
    """Live 29 Dec 2026: growing VM 994's disk answered "failed" although it worked, because the size was read
    back while Proxmox's own task was still running."""
    fake = FakeCluster(resize_task=True, task_polls=3)
    receipt = _grow_db(fake)
    assert (receipt["ok"], receipt["status"], receipt["verification_ok"]) == (True, "executed", True)
    assert receipt["new_bytes"] == 12 * 1024 ** 3 and receipt["upid"] == UPID
    assert fake.writes() == [("PUT", "/api2/json/nodes/pve-a/qemu/101/resize")]


def test_a_disk_resize_reports_a_failed_or_unfinished_task_as_what_it_is():
    failed = _grow_db(FakeCluster(resize_task=True, exitstatus="lvextend failed: no space left"))
    assert (failed["ok"], failed["status"]) == (False, "failed")
    assert "no space left" in failed["error"]
    unfinished = _grow_db(FakeCluster(resize_task=True, task_polls=10 ** 6))
    assert (unfinished["ok"], unfinished["status"], unfinished["retry_safe"]) == (False, "outcome_unknown", False)


def test_a_disk_that_is_not_part_of_the_guest_is_refused_before_any_write():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_resize_disk(
        "pve-a", 990, disk="scsi9", grow_gib=4, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["status"]) == (False, "conflict")
    assert fake.writes() == []


def test_snapshot_create_follows_its_task_and_confirms_the_snapshot_is_listed():
    fake = FakeCluster(task_polls=2)
    receipt = run(fake, lambda service, clock: service.guest_snapshot_create(
        "pve-a", 990, snapshot="before-upgrade", description="test", expected_type="lxc",
        expected_name="test-lab-guest", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert receipt["upid"] == UPID and receipt["task_exit_status"] == "OK"
    assert [row["name"] for row in fake.snapshots[990]] == ["current", "before-upgrade"]


def test_snapshot_delete_is_confirmed_gone():
    fake = FakeCluster()
    fake.snapshots[990].append({"name": "old"})
    receipt = run(fake, lambda service, clock: service.guest_snapshot_delete(
        "pve-a", 990, snapshot="old", expected_type="lxc", expected_name="test-lab-guest",
        sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert [row["name"] for row in fake.snapshots[990]] == ["current"]


def test_rollback_is_confirmed_by_the_current_state_following_the_snapshot():
    fake = FakeCluster()
    fake.snapshots[990].append({"name": "known-good"})
    receipt = run(fake, lambda service, clock: service.guest_snapshot_rollback(
        "pve-a", 990, snapshot="known-good", expected_type="lxc", expected_name="test-lab-guest",
        sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert receipt["current_parent"] == "known-good"


def test_delete_refuses_a_running_guest_and_deletes_a_stopped_one():
    fake = FakeCluster()
    refused = run(fake, lambda service, clock: service.guest_delete(
        "pve-a", 101, expected_type="qemu", expected_name="db", sleep=clock.sleep, clock=clock.monotonic))
    assert (refused["ok"], refused["status"]) == (False, "conflict")
    assert fake.writes() == []

    receipt = run(fake, lambda service, clock: service.guest_delete(
        "pve-a", 990, expected_type="lxc", expected_name="test-lab-guest", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"], receipt["deleted"]) == (True, True, True)
    assert 990 not in fake.guests


def test_create_builds_the_container_and_confirms_it():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_create_lxc(
        "pve-a", 993, hostname="lab-2", template="local:vztmpl/alpine-3.23-default_20260116_amd64.tar.xz",
        cores=1, memory_mib=128, disk_gib=2, storage="fixture-storage", pool="janus", description=None,
        sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert fake.guests[993]["name"] == "lab-2" and fake.guests[993]["type"] == "lxc"
    # Without the optional settings the request is exactly the minimal container.
    assert fake.created_forms == [{"vmid": "993", "ostemplate": "local:vztmpl/alpine-3.23-default_20260116_amd64.tar.xz",
                                   "hostname": "lab-2", "cores": "1", "memory": "128", "rootfs": "fixture-storage:2",
                                   "unprivileged": "1", "pool": "janus"}]


PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMdV8iaJ0lYvGbM3hJmW0sQyJ7dU6m8rM2r6QJ0Z1aBc fixture-training-guest"


def test_create_sends_the_approved_container_settings_and_nothing_else():
    # The trainer container (owner decision, 18 Nov 2026): swap, a fixed address on the NAT VNet, its own
    # nameservers, a public SSH key, nesting for systemd, a root-shell console for first boot, start at boot.
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_create_lxc(
        "pve-a", 991, hostname="fixture-training-guest", template="local:vztmpl/debian-13-standard_13.6-1_amd64.tar.zst",
        cores=4, memory_mib=3584, disk_gib=48, storage="fixture-storage", pool=None, description="Janus training worker",
        swap_mib=4096, net0="name=eth0,bridge=fixturev,ip=10.250.0.10/24,gw=10.250.0.1,firewall=1",
        nameserver="1.1.1.1 9.9.9.9", ssh_public_keys=PUBLIC_KEY, nesting=True, console_mode="shell",
        on_boot=True, tags="fixture-training-guest", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    form = fake.created_forms[0]
    assert {key: form[key] for key in ("swap", "net0", "nameserver", "ssh-public-keys", "features", "cmode",
                                       "onboot", "tags")} == {
        "swap": "4096", "net0": "name=eth0,bridge=fixturev,ip=10.250.0.10/24,gw=10.250.0.1,firewall=1",
        "nameserver": "1.1.1.1 9.9.9.9", "ssh-public-keys": PUBLIC_KEY, "features": "nesting=1", "cmode": "shell",
        "onboot": "1", "tags": "fixture-training-guest"}
    assert form["unprivileged"] == "1" and "password" not in form


@pytest.mark.parametrize("field, value", [
    ("ssh_public_keys", "-----BEGIN OPENSSH " + "PRIVATE KEY-----"),        # only a public key is ever sent
    ("ssh_public_keys", PUBLIC_KEY + "\nssh-rsa AAAAB3Nza second"),        # one key, one line
    ("net0", "name=eth0,bridge=vmbr0,ip=dhcp;rm -rf /"),
    ("net0", "name=eth0,bridge=fixturev,ip=10.250.0.10/24,hwaddr=AA:BB"),    # only the fields Janus sets
    ("nameserver", "1.1.1.1 evil.example"),
    ("console_mode", "console"),
    ("swap_mib", -1),
    ("tags", "a;b"),
])
def test_create_refuses_settings_outside_their_shape_before_any_request(field, value):
    fake = FakeCluster()
    arguments = dict(hostname="fixture-training-guest", template="local:vztmpl/debian-13-standard_13.6-1_amd64.tar.zst",
                     cores=4, memory_mib=3584, disk_gib=48, storage="fixture-storage", pool=None, description=None)
    arguments[field] = value
    service, client = service_for(fake)
    try:
        with pytest.raises(ValueError):
            service.guest_create_lxc("pve-a", 991, **arguments)
    finally:
        client.close()
    assert fake.calls == []


def test_clone_creates_the_new_guest_and_confirms_its_name():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_clone(
        "pve-a", 990, newid=994, name="lab-clone", full=True, pool=None, expected_type="lxc",
        expected_name="test-lab-guest", sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert fake.guests[994]["name"] == "lab-clone"


# Live, 20 Nov 2026: CT 100 was created exactly as approved (task OK, its own config named it), but
# /cluster/resources listed it without a name for a few seconds, and the create was reported as a
# failure: "guest 100 does not match the request". A new guest's identity is read from the guest itself.
NEW_GUEST_CASES = {
    "create": (993, lambda service, clock: service.guest_create_lxc(
        "pve-a", 993, hostname="lab-2", template="local:vztmpl/alpine-3.23-default_20260116_amd64.tar.xz",
        cores=1, memory_mib=128, disk_gib=2, storage="fixture-storage", pool="janus", description=None,
        sleep=clock.sleep, clock=clock.monotonic)),
    "clone": (994, lambda service, clock: service.guest_clone(
        "pve-a", 990, newid=994, name="lab-clone", full=True, pool=None, expected_type="lxc",
        expected_name="test-lab-guest", sleep=clock.sleep, clock=clock.monotonic)),
    "restore": (995, lambda service, clock: service.backup_restore(
        "pve-a", volume="local:backup/vzdump-lxc-990-2026_11_17.tar.zst", newid=995, name="restored",
        storage=None, pool=None, sleep=clock.sleep, clock=clock.monotonic)),
}


@pytest.mark.parametrize("case", sorted(NEW_GUEST_CASES))
def test_a_new_guest_is_confirmed_from_its_own_config_while_the_inventory_lags(case):
    fake = FakeCluster(inventory_lag=True)
    vmid, call = NEW_GUEST_CASES[case]
    receipt = run(fake, call)
    assert (receipt["ok"], receipt["status"], receipt["verification_ok"]) == (True, "executed", True), receipt
    assert len(fake.writes()) == 1
    reads = [path for method, path, _ in fake.calls if method == "GET"]
    assert any(path.endswith(f"/{vmid}/config") for path in reads)


@pytest.mark.parametrize("case", sorted(NEW_GUEST_CASES))
def test_a_new_guest_whose_own_config_names_another_guest_is_a_failure(case):
    fake = FakeCluster(inventory_lag=True)
    vmid, call = NEW_GUEST_CASES[case]

    def renamed(request):
        response = fake(request)
        if request.method == "GET" and request.url.path.endswith(f"/{vmid}/config"):
            data = response.json()["data"]
            for key in ("hostname", "name"):
                if key in data:
                    data[key] = "someone-else"
            return httpx.Response(200, json={"data": data}, request=request)
        return response

    receipt = run(renamed, call)
    assert (receipt["ok"], receipt["status"], receipt["verification_ok"]) == (False, "failed", False)
    assert "someone-else" not in receipt["error"]
    assert receipt["retry_safe"] is False


def test_backup_starts_one_run_and_confirms_a_new_volume():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.backup_now(
        "pve-a", 990, storage="local", expected_type="lxc", expected_name="test-lab-guest",
        sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert receipt["new_backups"] == 1 and receipt["storage"] == "local"


def test_restore_creates_a_new_guest_and_never_overwrites_one():
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.backup_restore(
        "pve-a", volume="local:backup/vzdump-lxc-990-2026_11_17.tar.zst", newid=995, name="restored",
        storage="fixture-storage", pool=None, sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["verification_ok"]) == (True, True)
    assert fake.guests[995]["name"] == "restored"

    conflict = run(fake, lambda service, clock: service.backup_restore(
        "pve-a", volume="local:backup/vzdump-lxc-990-2026_11_17.tar.zst", newid=995, name="again",
        storage=None, pool=None, sleep=clock.sleep, clock=clock.monotonic))
    assert (conflict["ok"], conflict["status"]) == (False, "conflict")


def test_next_vmid_is_proxmox_own_answer_not_a_local_range():
    fake = FakeCluster()
    service, client = service_for(fake)
    try:
        assert service.next_vmid() == 992
    finally:
        client.close()


def test_an_unanswered_change_keeps_the_approved_target_and_nothing_is_retried():
    fake = FakeCluster()

    def answer(request):
        if request.method == "POST":
            raise httpx.ReadTimeout("no answer", request=request)
        return fake(request)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    service = ProxmoxService(ProxmoxConfig("https://pve.example.test", TOKEN_ID, TOKEN_SECRET), client)
    try:
        receipt = service.guest_snapshot_create(
            "pve-a", 990, snapshot="before-upgrade", description=None, expected_type="lxc",
            expected_name="test-lab-guest", sleep=Clock().sleep, clock=Clock().monotonic)
    finally:
        client.close()
    assert (receipt["ok"], receipt["status"], receipt["retry_safe"]) == (False, "outcome_unknown", False)
    assert "fixture-token-secret" not in repr(receipt)


@pytest.mark.parametrize("expected_type,expected_name", [("qemu", "test-lab-guest"), ("lxc", "other")])
def test_a_guest_that_no_longer_matches_the_approval_is_not_touched(expected_type, expected_name):
    fake = FakeCluster()
    receipt = run(fake, lambda service, clock: service.guest_snapshot_create(
        "pve-a", 990, snapshot="before-upgrade", description=None, expected_type=expected_type,
        expected_name=expected_name, sleep=clock.sleep, clock=clock.monotonic))
    assert (receipt["ok"], receipt["status"]) == (False, "conflict")
    assert fake.writes() == []


def _readback_fails(fake, path_test):
    """Proxmox accepts the change, then every read of its result goes unanswered."""
    def answer(request):
        if request.method == "GET" and any(call[0] in ("POST", "PUT", "DELETE") for call in fake.calls) \
                and path_test(request.url.path) and "/tasks/" not in request.url.path:
            raise httpx.ReadTimeout("no answer", request=request)
        return fake(request)
    return answer


READBACK_CASES = {
    "set_resources": (lambda path: path.endswith("/config"), lambda service, clock: service.guest_set_resources(
        "pve-a", 990, cores=2, memory_mib=None, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic)),
    "set_options": (lambda path: path.endswith("/config"), lambda service, clock: service.guest_set_options(
        "pve-a", 990, tags="db", on_boot=None, expected_type="lxc", expected_name="test-lab-guest",
        expected_digest="d990", sleep=clock.sleep, clock=clock.monotonic)),
    "resize_disk": (lambda path: path.endswith("/config"), lambda service, clock: service.guest_resize_disk(
        "pve-a", 101, disk="scsi0", grow_gib=4, expected_type="qemu", expected_name="db",
        expected_digest="d101", sleep=clock.sleep, clock=clock.monotonic)),
    "rollback": (lambda path: path.endswith("/snapshot"), lambda service, clock: service.guest_snapshot_rollback(
        "pve-a", 990, snapshot="known-good", expected_type="lxc", expected_name="test-lab-guest",
        sleep=clock.sleep, clock=clock.monotonic)),
    "create": (lambda path: path.endswith("/cluster/resources"), lambda service, clock: service.guest_create_lxc(
        "pve-a", 993, hostname="lab-2", template="local:vztmpl/alpine-3.23-default_20260116_amd64.tar.xz",
        cores=1, memory_mib=128, disk_gib=2, storage="fixture-storage", pool=None, description=None,
        sleep=clock.sleep, clock=clock.monotonic)),
    "clone": (lambda path: path.endswith("/cluster/resources"), lambda service, clock: service.guest_clone(
        "pve-a", 990, newid=994, name="lab-clone", full=True, pool=None, expected_type="lxc",
        expected_name="test-lab-guest", sleep=clock.sleep, clock=clock.monotonic)),
    "backup": (lambda path: path.endswith("/content"), lambda service, clock: service.backup_now(
        "pve-a", 990, storage="local", expected_type="lxc", expected_name="test-lab-guest",
        sleep=clock.sleep, clock=clock.monotonic)),
    "restore": (lambda path: path.endswith("/cluster/resources"), lambda service, clock: service.backup_restore(
        "pve-a", volume="local:backup/vzdump-lxc-990-2026_11_17.tar.zst", newid=995, name="restored",
        storage=None, pool=None, sleep=clock.sleep, clock=clock.monotonic)),
}


@pytest.mark.parametrize("case", sorted(READBACK_CASES))
def test_an_unreadable_result_after_an_accepted_change_is_unknown_and_never_retried(case):
    # Proxmox accepted the change (and finished its task); only the read-back
    # failed. The change probably happened, so the receipt must not say
    # "failed" or invite a retry: it is an unknown outcome to check by hand.
    fake = FakeCluster()
    fake.snapshots[990].append({"name": "known-good"})
    path_test, call = READBACK_CASES[case]
    client = httpx.Client(transport=httpx.MockTransport(_readback_fails(fake, path_test)))
    service = ProxmoxService(ProxmoxConfig("https://pve.example.test", TOKEN_ID, TOKEN_SECRET), client)
    try:
        receipt = call(service, Clock())
    finally:
        client.close()
    assert len(fake.writes()) == 1, fake.writes()
    assert (receipt["ok"], receipt["status"], receipt["retry_safe"]) == (False, "outcome_unknown", False)
    assert receipt["verification_ok"] is False
    assert "could not be read back" in receipt["error"]
