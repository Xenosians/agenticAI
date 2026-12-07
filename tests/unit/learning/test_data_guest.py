"""The object-store guest request, first boot and private Garage configuration."""
import hashlib
import re

import pytest

from learning.data_guest import (GARAGE_SHA256, GARAGE_URL, GARAGE_VERSION, DataGuestError, bootstrap_script,
                                container_arguments, data_address, garage_config, garage_setup_script, store_file)
from learning.guest_profiles import GuestProfile

KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMdV8iaJ0lYvGbM3hJmW0sQyJ7dU6m8rM2r6QJ0Z1aBc fixture-store"
TEMPLATE = "local:vztmpl/debian-13-standard_13.6-1_amd64.tar.zst"
PROFILE = GuestProfile("data", "fixture-store", 1, 512, 512, 24, "fixture-disk", "fixture-pool",
                       "tag:fixture-store", 12, ("192.0.2.53",), "fixture-models", "test-region", 3900)


def test_the_container_uses_the_supplied_deployment_profile():
    arguments = container_arguments(template=TEMPLATE, public_key=KEY, vnet="fixturev", cidr="10.250.0.0/24",
                                    profile=PROFILE)
    assert arguments["hostname"] == "fixture-store"
    assert (arguments["cores"], arguments["memory_mib"]) == (1, 512)
    assert (arguments["storage"], arguments["disk_gib"]) == ("fixture-disk", 24)
    assert arguments["pool"] == "fixture-pool"
    assert arguments["net0"] == "name=eth0,bridge=fixturev,ip=10.250.0.12/24,gw=10.250.0.1,firewall=1"
    assert arguments["nameserver"] == "192.0.2.53"
    assert arguments["ssh_public_keys"] == KEY and arguments["nesting"] is True
    assert arguments["console_mode"] == "shell" and arguments["on_boot"] is True
    # Tags are set after the pool membership exists (Proxmox checks them on /vms/<id>).
    assert "tags" not in arguments
    assert "password" not in arguments


def test_only_a_debian_13_template_a_public_key_and_a_private_slash_24_are_accepted():
    with pytest.raises(DataGuestError):
        container_arguments(template="local:vztmpl/ubuntu-24.04-standard_24.04-2_amd64.tar.zst", public_key=KEY,
                            vnet="fixturev", cidr="10.250.0.0/24", profile=PROFILE)
    with pytest.raises(DataGuestError):
        container_arguments(template=TEMPLATE, public_key="-----BEGIN OPENSSH " + "PRIVATE KEY-----",
                            vnet="fixturev", cidr="10.250.0.0/24", profile=PROFILE)
    with pytest.raises(DataGuestError):
        data_address("8.8.8.0/24")
    assert data_address("10.250.0.0/24", profile=PROFILE) == ("10.250.0.12/24", "10.250.0.1")


def test_first_boot_uses_the_supplied_tailnet_guest_identity():
    script = bootstrap_script(auth_key_file="/run/janus/ts-key", profile=PROFILE)
    assert "FLAGS=\"--tun=userspace-networking\"" in script
    assert "tailscale up --auth-key=file:/run/janus/ts-key --advertise-tags=tag:fixture-store " \
           "--hostname=fixture-store" in script
    assert "rm -f /run/janus/ts-key" in script
    assert "--ssh" not in script and "tskey-" not in script


def test_garage_is_the_pinned_release_checked_before_it_is_installed():
    script = garage_setup_script(profile=PROFILE)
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
    config = garage_config(rpc_secret="a" * 64, admin_token="b" * 44, metrics_token="c" * 44, profile=PROFILE)
    for line in ("metadata_dir = \"/var/lib/garage/meta\"", "data_dir = \"/var/lib/garage/data\"",
                 "db_engine = \"sqlite\"", "replication_factor = 1", "s3_region = \"test-region\""):
        assert line in config
    binds = re.findall(r"(?:api_bind_addr|rpc_bind_addr|bind_addr) = \"([^\"]+)\"", config)
    assert binds and all(bind.startswith("127.0.0.1:") for bind in binds)
    assert "[::]" not in config and "0.0.0.0" not in config
    script = garage_setup_script(profile=PROFILE)
    assert "tailscale serve --bg --https=443 http://127.0.0.1:3900" in script
    assert "3903" not in script.split("tailscale serve", 1)[1].splitlines()[0]


def test_secrets_are_made_in_the_guest_and_never_written_where_others_read_them():
    script = garage_setup_script(profile=PROFILE)
    assert "openssl rand -hex 32" in script                       # the RPC secret, in the guest
    assert "umask 077" in script
    assert "install -m 600" in script or "chmod 600 /etc/garage.toml" in script
    # No console autologin, no root password login (the community defaults Janus does not take).
    assert "autologin" not in script and "PermitRootLogin yes" not in script


def test_the_bucket_and_key_are_created_once_and_the_key_is_allowed_only_that_bucket():
    script = garage_setup_script(profile=PROFILE)
    assert "garage layout assign" in script and "garage layout apply" in script
    # A staged layout left by an interrupted earlier run is applied, not assigned twice.
    assert script.index("garage layout assign") < script.index("apply --version")
    assert "garage bucket create fixture-models" in script
    assert "garage key create fixture-models" in script
    assert "garage bucket allow --read --write fixture-models --key fixture-models" in script
    assert "--owner" not in script                                 # no admin rights on other buckets
    # Each step is skipped when it already holds, so a retried first setup does not duplicate anything.
    assert "garage bucket info fixture-models >/dev/null 2>&1 ||" in script
    assert "garage key info fixture-models >/dev/null 2>&1 ||" in script
    # The CLI reads the default config path, the same file the unit names.
    assert "ExecStart=/usr/local/bin/garage -c /etc/garage.toml server" in script


def test_the_store_file_holds_the_tailnet_endpoint_and_the_key_pair_and_nothing_else():
    data = store_file(dns_name="store.example.ts.net.", access_key="GK0123456789abcdef01234567",
                      secret_key="s" * 64, profile=PROFILE)
    assert data == {"endpoint": "https://store.example.ts.net", "bucket": "fixture-models",
                    "region": "test-region", "access_key": "GK0123456789abcdef01234567", "secret_key": "s" * 64}
    with pytest.raises(DataGuestError):
        store_file(dns_name="10.250.0.12", access_key="GK0123456789abcdef01234567", secret_key="s" * 64,
                   profile=PROFILE)


def test_the_pinned_hash_is_a_sha256():
    assert re.fullmatch(r"[0-9a-f]{64}", GARAGE_SHA256)
    assert hashlib.sha256(b"").hexdigest() != GARAGE_SHA256
