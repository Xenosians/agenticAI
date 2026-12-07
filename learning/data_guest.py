"""Build a private object-store guest request from explicit deployment-local placement."""

from __future__ import annotations

import ipaddress
import re
import shlex
from learning.guest_profiles import GuestProfile, get_guest_profile

GARAGE_VERSION = "v2.5.0"
GARAGE_URL = f"https://garagehq.deuxfleurs.fr/_releases/{GARAGE_VERSION}/x86_64-unknown-linux-musl/garage"
# The release download and the binary in the official dxflrs/garage:v2.5.0 image are byte-identical (2 Dec 2026).
GARAGE_SHA256 = "2ff667286217cd73ebcb1c03af993822365000441dfe31a80cb64c5189a9dea8"

PUBLIC_KEY = re.compile(r"^(ssh-ed25519|ecdsa-sha2-nistp256|ssh-rsa) [A-Za-z0-9+/=]{16,}( [A-Za-z0-9@._-]{1,64})?$")
VNET = re.compile(r"^[a-z][a-z0-9]{1,7}$")
DEBIAN_TEMPLATE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_.-]{0,63}:vztmpl/debian-13-standard_[0-9A-Za-z_.+-]+\.tar\.(zst|xz|gz)$")
PATH = re.compile(r"/[A-Za-z0-9._/-]{1,200}")
TAILNET_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}(\.[a-z0-9][a-z0-9-]{0,62})*\.ts\.net$")
ACCESS_KEY = re.compile(r"^GK[0-9a-f]{24}$|^[A-Za-z0-9]{16,128}$")


class DataGuestError(ValueError):
    pass


def data_address(cidr: str, *, profile: GuestProfile | None = None) -> tuple[str, str]:
    """The configured store address (with its prefix) and the NAT gateway."""
    network = ipaddress.ip_network(cidr)
    if network.version != 4 or not network.is_private or network.prefixlen != 24:
        raise DataGuestError("the NAT subnet is one private IPv4 /24")
    hosts = list(network.hosts())
    host_number = get_guest_profile("data", profile).address_host
    return f"{hosts[host_number - 1]}/24", str(hosts[0])


def container_arguments(*, template: str, public_key: str, vnet: str, cidr: str,
                        profile: GuestProfile | None = None) -> dict:
    """Keyword arguments of ``ProxmoxService.guest_create_lxc`` for the configured store."""
    if not PUBLIC_KEY.match(public_key or ""):
        raise DataGuestError("only an OpenSSH public key line is sent to Proxmox")
    if not VNET.match(vnet or ""):
        raise DataGuestError("the VNet name is 2-8 lowercase letters and digits")
    if not DEBIAN_TEMPLATE.match(template or ""):
        raise DataGuestError("the store uses the Debian 13 standard template from the node's storage")
    profile = get_guest_profile("data", profile)
    address, gateway = data_address(cidr, profile=profile)
    return {"hostname": profile.hostname, "template": template, "cores": profile.cores,
            "memory_mib": profile.memory_mib, "swap_mib": profile.swap_mib, "disk_gib": profile.disk_gib,
            "storage": profile.storage, "pool": profile.pool,
            "description": "Janus model store; removable any time",
            "net0": f"name=eth0,bridge={vnet},ip={address},gw={gateway},firewall=1",
            "nameserver": " ".join(profile.nameservers),
            "ssh_public_keys": public_key, "nesting": True,
            # A root shell on the console until first boot is done; guest_set_options(console_mode="tty") ends it.
            "console_mode": "shell", "on_boot": True}


def bootstrap_script(*, auth_key_file: str, profile: GuestProfile | None = None) -> str:
    """First boot inside the container: SSH, Tailscale (userspace) and enrollment with the configured tag.

    The one-time auth key arrives as a file and is deleted after ``tailscale up``; nothing echoes it.
    """
    if not PATH.fullmatch(auth_key_file or "") or ".." in auth_key_file:
        raise DataGuestError("the auth key file is one absolute path")
    key = shlex.quote(auth_key_file)
    profile = get_guest_profile("data", profile)
    return "\n".join([
        "#!/bin/sh",
        "set -eu",
        "export DEBIAN_FRONTEND=noninteractive",
        "apt-get update -q",
        "apt-get install -y -q --no-install-recommends ca-certificates curl gnupg openssl openssh-server",
        "systemctl enable --now ssh",
        "curl -fsSL https://tailscale.com/install.sh | sh",
        "if grep -q '^FLAGS=' /etc/default/tailscaled; then "
        "sed -i 's/^FLAGS=.*/FLAGS=\"--tun=userspace-networking\"/' /etc/default/tailscaled; "
        "else echo 'FLAGS=\"--tun=userspace-networking\"' >> /etc/default/tailscaled; fi",
        "systemctl enable tailscaled",
        "systemctl restart tailscaled",
        f"tailscale up --auth-key=file:{auth_key_file} --advertise-tags={profile.tag} --hostname={profile.hostname}",
        f"rm -f {key}",
    ]) + "\n"


def garage_config(*, rpc_secret: str, admin_token: str, metrics_token: str,
                  profile: GuestProfile | None = None) -> str:
    """``/etc/garage.toml``: community-scripts' layout, every API on loopback (the builder for tests and docs;
    the guest writes the same text with secrets it generates itself, see ``garage_setup_script``)."""
    profile = get_guest_profile("data", profile)
    return "\n".join([
        'metadata_dir = "/var/lib/garage/meta"',
        'data_dir = "/var/lib/garage/data"',
        'db_engine = "sqlite"',
        "replication_factor = 1",
        "",
        'rpc_bind_addr = "127.0.0.1:3901"',
        'rpc_public_addr = "127.0.0.1:3901"',
        f'rpc_secret = "{rpc_secret}"',
        "",
        "[s3_api]",
        f's3_region = "{profile.region}"',
        f'api_bind_addr = "127.0.0.1:{profile.s3_port}"',
        'root_domain = ".s3.garage.localhost"',
        "",
        "[admin]",
        'api_bind_addr = "127.0.0.1:3903"',
        f'admin_token = "{admin_token}"',
        f'metrics_token = "{metrics_token}"',
    ]) + "\n"


def garage_setup_script(*, profile: GuestProfile | None = None) -> str:
    """Install the pinned Garage, configure it on loopback, create the model bucket and its key, publish S3.

    Every step is skipped when it already holds, so a retried setup never duplicates a bucket or a key. The
    key's secret stays in the guest under its configured bucket name (mode 0600); Janus reads it once over SSH.
    """
    profile = get_guest_profile("data", profile)
    template = garage_config(rpc_secret="${RPC_SECRET}", admin_token="${ADMIN_TOKEN}",
                             metrics_token="${METRICS_TOKEN}", profile=profile)
    return "\n".join([
        "#!/bin/bash",
        "set -euo pipefail",
        "umask 077",
        "if ! echo \"" + GARAGE_SHA256 + "  /usr/local/bin/garage\" | sha256sum -c --status 2>/dev/null; then",
        f"  curl -fsSL --retry 3 -o /usr/local/bin/garage.new {GARAGE_URL}",
        f"  echo \"{GARAGE_SHA256}  /usr/local/bin/garage.new\" | sha256sum -c --status",
        "  chmod 755 /usr/local/bin/garage.new",
        "  mv -f /usr/local/bin/garage.new /usr/local/bin/garage",
        "fi",
        "mkdir -p /var/lib/garage/data /var/lib/garage/meta /var/lib/garage/snapshots",
        "if [ ! -s /etc/garage.toml ]; then",
        "  RPC_SECRET=$(openssl rand -hex 32)",
        "  ADMIN_TOKEN=$(openssl rand -base64 32)",
        "  METRICS_TOKEN=$(openssl rand -base64 32)",
        "  cat > /etc/garage.toml.new <<EOF",
        template.rstrip("\n"),
        "EOF",
        "  install -m 600 /etc/garage.toml.new /etc/garage.toml",
        "  rm -f /etc/garage.toml.new",
        "fi",
        "chmod 600 /etc/garage.toml",
        "cat > /etc/systemd/system/garage.service <<'EOF'",
        "[Unit]",
        "Description=Garage Object Storage (Deuxfleurs)",
        "After=network-online.target",
        "Wants=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        "ExecStart=/usr/local/bin/garage -c /etc/garage.toml server",
        "Restart=always",
        "RestartSec=5",
        "WorkingDirectory=/var/lib/garage",
        "Environment=RUST_LOG=info",
        "LimitNOFILE=65536",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "EOF",
        "systemctl daemon-reload",
        "systemctl enable --now garage",
        # The CLI reads /etc/garage.toml by default: the same file the unit names.
        "for attempt in $(seq 1 30); do garage status >/dev/null 2>&1 && break; sleep 2; done",
        "NODE=$(garage node id -q | cut -c1-16)",
        "if ! garage layout show 2>/dev/null | grep -q \"$NODE\"; then",
        "  garage layout assign -z dc1 -c 120G \"$NODE\"",
        "fi",
        # Apply what is staged (a fresh assignment, or one an interrupted earlier run left staged).
        "VERSION=$(garage layout show | sed -n 's/.*apply --version \\([0-9]*\\).*/\\1/p' | head -n1)",
        "if [ -n \"$VERSION\" ]; then garage layout apply --version \"$VERSION\"; fi",
        f"garage bucket info {profile.bucket} >/dev/null 2>&1 || garage bucket create {profile.bucket}",
        f"garage key info {profile.bucket} >/dev/null 2>&1 || garage key create {profile.bucket} > /root/{profile.bucket}.key",
        f"garage bucket allow --read --write {profile.bucket} --key {profile.bucket}",
        f"chmod 600 /root/{profile.bucket}.key 2>/dev/null || true",
        f"tailscale serve --bg --https=443 http://127.0.0.1:{profile.s3_port}",
    ]) + "\n"


def store_file(*, dns_name: str, access_key: str, secret_key: str,
               profile: GuestProfile | None = None) -> dict:
    """The 0600 store file Janus keeps (``learning.model_store.load_store_config`` reads it)."""
    profile = get_guest_profile("data", profile)
    host = (dns_name or "").rstrip(".")
    if not TAILNET_NAME.match(host):
        raise DataGuestError("the store is reached by its tailnet name only")
    if not ACCESS_KEY.match(access_key or "") or not 16 <= len(secret_key or "") <= 256:
        raise DataGuestError("the store key is an access key id and its secret")
    return {"endpoint": f"https://{host}", "bucket": profile.bucket, "region": profile.region, "access_key": access_key,
            "secret_key": secret_key}


__all__ = ["DataGuestError", "GARAGE_SHA256", "GARAGE_URL", "GARAGE_VERSION", "bootstrap_script",
           "container_arguments", "data_address", "garage_config", "garage_setup_script", "store_file"]
