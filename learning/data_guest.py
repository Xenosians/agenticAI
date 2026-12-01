"""The ``janus-data`` Proxmox container: Janus's model store (owner, 2 Dec 2026).

Owner, verbatim choices: "Yes: create janus-data exactly as described" (a Debian 13 container with 1 core,
512 MiB RAM and a 128 GiB thin disk on local-lvm, in pool janus, tagged janus-data, on janusnat, Garage S3, joining
the tailnet as tag:janus-data) and "Stored on Proxmox; the laptop GPU keeps serving them".

Garage follows community-scripts' setup (pinned 23 Nov: ``install/garage-install.sh`` at ``5515363c``) with its
unsafe defaults removed (see ``Implementation_Direction_Idea.md``, 2 Dec): the release is pinned by version and
SHA-256 instead of "the newest tag"; every Garage API binds 127.0.0.1 instead of every interface; only S3 is
published, on the guest's own HTTPS tailnet name by ``tailscale serve``; no console autologin; nothing is
sourced from a moving branch. Secrets are generated in the guest and never typed, logged or printed.

Like ``janus-control`` the unprivileged container has no ``/dev/net/tun``: Tailscale runs in userspace and
``tailscale serve`` terminates HTTPS on the tailnet name. This module only builds requests and scripts; the live
steps run through the governed Proxmox service and are read back.
"""
from __future__ import annotations

import ipaddress
import re
import shlex

DATA_PROFILE = {"hostname": "janus-data", "cores": 1, "memory_mib": 512, "swap_mib": 512, "disk_gib": 128,
                "storage": "local-lvm"}
DATA_TAG = "tag:janus-data"
DATA_TAGS = "janus-data"
DATA_POOL = "janus"
DATA_HOST = 12                                     # .12 of the NAT subnet (.10 trainer, .11 control, .1 gateway)
NAMESERVERS = "1.1.1.1 9.9.9.9"
BUCKET = "janus-models"
REGION = "garage"
S3_PORT = 3900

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


def data_address(cidr: str) -> tuple[str, str]:
    """The store's fixed address (with its prefix) and the gateway the NAT zone provides."""
    network = ipaddress.ip_network(cidr)
    if network.version != 4 or not network.is_private or network.prefixlen != 24:
        raise DataGuestError("the NAT subnet is one private IPv4 /24")
    hosts = list(network.hosts())
    return f"{hosts[DATA_HOST - 1]}/24", str(hosts[0])


def container_arguments(*, template: str, public_key: str, vnet: str, cidr: str) -> dict:
    """Keyword arguments of ``ProxmoxService.guest_create_lxc`` for the approved store container."""
    if not PUBLIC_KEY.match(public_key or ""):
        raise DataGuestError("only an OpenSSH public key line is sent to Proxmox")
    if not VNET.match(vnet or ""):
        raise DataGuestError("the VNet name is 2-8 lowercase letters and digits")
    if not DEBIAN_TEMPLATE.match(template or ""):
        raise DataGuestError("the store uses the Debian 13 standard template from the node's storage")
    profile = DATA_PROFILE
    address, gateway = data_address(cidr)
    return {"hostname": profile["hostname"], "template": template, "cores": profile["cores"],
            "memory_mib": profile["memory_mib"], "swap_mib": profile["swap_mib"], "disk_gib": profile["disk_gib"],
            "storage": profile["storage"], "pool": DATA_POOL,
            "description": "Janus model store, Garage S3 (owner decision 2 Dec 2026); removable any time",
            "net0": f"name=eth0,bridge={vnet},ip={address},gw={gateway},firewall=1", "nameserver": NAMESERVERS,
            "ssh_public_keys": public_key, "nesting": True,
            # A root shell on the console until first boot is done; guest_set_options(console_mode="tty") ends it.
            "console_mode": "shell", "on_boot": True}


def bootstrap_script(*, auth_key_file: str) -> str:
    """First boot inside the container: SSH, Tailscale (userspace) and the tailnet enrolment as tag:janus-data.

    The one-time auth key arrives as a file and is deleted after ``tailscale up``; nothing echoes it.
    """
    if not PATH.fullmatch(auth_key_file or "") or ".." in auth_key_file:
        raise DataGuestError("the auth key file is one absolute path")
    key = shlex.quote(auth_key_file)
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
        f"tailscale up --auth-key=file:{auth_key_file} --advertise-tags={DATA_TAG} --hostname=janus-data",
        f"rm -f {key}",
    ]) + "\n"


def garage_config(*, rpc_secret: str, admin_token: str, metrics_token: str) -> str:
    """``/etc/garage.toml``: community-scripts' layout, every API on loopback (the builder for tests and docs;
    the guest writes the same text with secrets it generates itself, see ``garage_setup_script``)."""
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
        f's3_region = "{REGION}"',
        f'api_bind_addr = "127.0.0.1:{S3_PORT}"',
        'root_domain = ".s3.garage.localhost"',
        "",
        "[admin]",
        'api_bind_addr = "127.0.0.1:3903"',
        f'admin_token = "{admin_token}"',
        f'metrics_token = "{metrics_token}"',
    ]) + "\n"


def garage_setup_script() -> str:
    """Install the pinned Garage, configure it on loopback, create the model bucket and its key, publish S3.

    Every step is skipped when it already holds, so a retried setup never duplicates a bucket or a key. The
    key's secret stays in the guest (``/root/janus-models.key``, 0600); Janus reads it once over SSH.
    """
    template = garage_config(rpc_secret="${RPC_SECRET}", admin_token="${ADMIN_TOKEN}",
                             metrics_token="${METRICS_TOKEN}")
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
        f"garage bucket info {BUCKET} >/dev/null 2>&1 || garage bucket create {BUCKET}",
        f"garage key info {BUCKET} >/dev/null 2>&1 || garage key create {BUCKET} > /root/{BUCKET}.key",
        f"garage bucket allow --read --write {BUCKET} --key {BUCKET}",
        f"chmod 600 /root/{BUCKET}.key 2>/dev/null || true",
        f"tailscale serve --bg --https=443 http://127.0.0.1:{S3_PORT}",
    ]) + "\n"


def store_file(*, dns_name: str, access_key: str, secret_key: str) -> dict:
    """The 0600 store file Janus keeps (``learning.model_store.load_store_config`` reads it)."""
    host = (dns_name or "").rstrip(".")
    if not TAILNET_NAME.match(host):
        raise DataGuestError("the store is reached by its tailnet name only")
    if not ACCESS_KEY.match(access_key or "") or not 16 <= len(secret_key or "") <= 256:
        raise DataGuestError("the store key is an access key id and its secret")
    return {"endpoint": f"https://{host}", "bucket": BUCKET, "region": REGION, "access_key": access_key,
            "secret_key": secret_key}


__all__ = ["BUCKET", "DATA_HOST", "DATA_POOL", "DATA_PROFILE", "DATA_TAG", "DATA_TAGS", "DataGuestError",
           "GARAGE_SHA256", "GARAGE_URL", "GARAGE_VERSION", "REGION", "bootstrap_script", "container_arguments",
           "data_address", "garage_config", "garage_setup_script", "store_file"]
