"""The janus-data container: the model store on Proxmox (owner, 2 Dec 2026, "Yes: create janus-data exactly as
described"). What Janus sends Proxmox, what the first boot runs, and how Garage is installed and published."""
import hashlib
import re

import pytest

from learning.data_guest import (DATA_PROFILE, DATA_TAG, DATA_TAGS, GARAGE_SHA256, GARAGE_URL, GARAGE_VERSION,
                                 DataGuestError, bootstrap_script, container_arguments, data_address,
                                 garage_config, garage_setup_script, store_file)

KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMdV8iaJ0lYvGbM3hJmW0sQyJ7dU6m8rM2r6QJ0Z1aBc janus-data"
TEMPLATE = "local:vztmpl/debian-13-standard_13.6-1_amd64.tar.zst"


def test_the_container_is_exactly_what_the_owner_approved():
    arguments = container_arguments(template=TEMPLATE, public_key=KEY, vnet="janusnat", cidr="10.77.0.0/24")
    assert arguments["hostname"] == "janus-data"
    # 1 core, 512 MiB RAM, a 128 GiB thin disk on local-lvm, in pool janus, on janusnat.
    assert (arguments["cores"], arguments["memory_mib"]) == (1, 512)
    assert (arguments["storage"], arguments["disk_gib"]) == ("local-lvm", 128)
    assert arguments["pool"] == "janus"
    assert arguments["net0"] == "name=eth0,bridge=janusnat,ip=10.77.0.12/24,gw=10.77.0.1,firewall=1"
    assert arguments["nameserver"] == "1.1.1.1 9.9.9.9"
    assert arguments["ssh_public_keys"] == KEY and arguments["nesting"] is True
    assert arguments["console_mode"] == "shell" and arguments["on_boot"] is True
    # Tags are set after the pool membership exists (Proxmox checks them on /vms/<id>).
    assert "tags" not in arguments and DATA_TAGS == "janus-data" and DATA_TAG == "tag:janus-data"
    assert "password" not in arguments
    assert DATA_PROFILE["hostname"] == "janus-data"


def test_only_a_debian_13_template_a_public_key_and_a_private_slash_24_are_accepted():
    with pytest.raises(DataGuestError):
        container_arguments(template="local:vztmpl/ubuntu-24.04-standard_24.04-2_amd64.tar.zst", public_key=KEY,
                            vnet="janusnat", cidr="10.77.0.0/24")
    with pytest.raises(DataGuestError):
        container_arguments(template=TEMPLATE, public_key="-----BEGIN OPENSSH " + "PRIVATE KEY-----",
                            vnet="janusnat", cidr="10.77.0.0/24")
    with pytest.raises(DataGuestError):
        data_address("8.8.8.0/24")
    assert data_address("10.77.0.0/24") == ("10.77.0.12/24", "10.77.0.1")


def test_first_boot_enrols_the_tailnet_as_janus_data_and_prepares_nothing_else():
    script = bootstrap_script(auth_key_file="/run/janus/ts-key")
    assert "FLAGS=\"--tun=userspace-networking\"" in script
    assert "tailscale up --auth-key=file:/run/janus/ts-key --advertise-tags=tag:janus-data " \
           "--hostname=janus-data" in script
    assert "rm -f /run/janus/ts-key" in script
    assert "--ssh" not in script and "tskey-" not in script


def test_garage_is_the_pinned_release_checked_before_it_is_installed():
    script = garage_setup_script()
    assert GARAGE_VERSION == "v2.5.0"
    assert GARAGE_SHA256 == "2ff667286217cd73ebcb1c03af993822365000441dfe31a80cb64c5189a9dea8"
    assert GARAGE_URL == "https://garagehq.deuxfleurs.fr/_releases/v2.5.0/x86_64-unknown-linux-musl/garage"
    download = script.index(GARAGE_URL)
    check = script.index(f"{GARAGE_SHA256}  /usr/local/bin/garage.new")
    install = script.index("mv -f /usr/local/bin/garage.new /usr/local/bin/garage")
    assert download < check < install
    assert "sha256sum -c" in script
    # Never "the newest tag", never code from a moving branch, never a piped installer for Garage.
    assert "api.github.com" not in script and "/main/" not in script
    assert not re.search(r"\|\s*(sh|bash)\b", script)
    assert "jq" not in script


def test_every_garage_api_binds_loopback_and_only_s3_is_published_on_the_tailnet():
    config = garage_config(rpc_secret="a" * 64, admin_token="b" * 44, metrics_token="c" * 44)
    for line in ("metadata_dir = \"/var/lib/garage/meta\"", "data_dir = \"/var/lib/garage/data\"",
                 "db_engine = \"sqlite\"", "replication_factor = 1", "s3_region = \"garage\""):
        assert line in config
    binds = re.findall(r"(?:api_bind_addr|rpc_bind_addr|bind_addr) = \"([^\"]+)\"", config)
    assert binds and all(bind.startswith("127.0.0.1:") for bind in binds)
    assert "[::]" not in config and "0.0.0.0" not in config
    script = garage_setup_script()
    assert "tailscale serve --bg --https=443 http://127.0.0.1:3900" in script
    assert "3903" not in script.split("tailscale serve", 1)[1].splitlines()[0]


def test_secrets_are_made_in_the_guest_and_never_written_where_others_read_them():
    script = garage_setup_script()
    assert "openssl rand -hex 32" in script                       # the RPC secret, in the guest
    assert "umask 077" in script
    assert "install -m 600" in script or "chmod 600 /etc/garage.toml" in script
    # No console autologin, no root password login (the community defaults Janus does not take).
    assert "autologin" not in script and "PermitRootLogin yes" not in script


def test_the_bucket_and_key_are_created_once_and_the_key_is_allowed_only_that_bucket():
    script = garage_setup_script()
    assert "garage layout assign" in script and "garage layout apply" in script
    # A staged layout left by an interrupted earlier run is applied, not assigned twice.
    assert script.index("garage layout assign") < script.index("apply --version")
    assert "garage bucket create janus-models" in script
    assert "garage key create janus-models" in script
    assert "garage bucket allow --read --write janus-models --key janus-models" in script
    assert "--owner" not in script                                 # no admin rights on other buckets
    # Each step is skipped when it already holds, so a retried first setup does not duplicate anything.
    assert "garage bucket info janus-models >/dev/null 2>&1 ||" in script
    assert "garage key info janus-models >/dev/null 2>&1 ||" in script
    # The CLI reads the default config path, the same file the unit names.
    assert "ExecStart=/usr/local/bin/garage -c /etc/garage.toml server" in script


def test_the_store_file_holds_the_tailnet_endpoint_and_the_key_pair_and_nothing_else():
    data = store_file(dns_name="janus-data.taila64401.ts.net.", access_key="GK0123456789abcdef01234567",
                      secret_key="s" * 64)
    assert data == {"endpoint": "https://janus-data.taila64401.ts.net", "bucket": "janus-models",
                    "region": "garage", "access_key": "GK0123456789abcdef01234567", "secret_key": "s" * 64}
    with pytest.raises(DataGuestError):
        store_file(dns_name="10.77.0.12", access_key="GK0123456789abcdef01234567", secret_key="s" * 64)


def test_the_pinned_hash_is_a_sha256():
    assert re.fullmatch(r"[0-9a-f]{64}", GARAGE_SHA256)
    assert hashlib.sha256(b"").hexdigest() != GARAGE_SHA256
