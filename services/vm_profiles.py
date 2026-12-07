"""VM profiles from official images (owner decisions 1 December 2026).

Each profile is one use case the owner named, built from its vendor's official image at a pinned version:

* ``ai-server``    — Fedora Cloud 45 (Generic qcow2): RAG/LLM/AI deployment;
* ``ci-build``     — Ubuntu 26.04 LTS server cloud image: general CI/CD and build trials before Docker;
* ``network-dash`` — OPNsense 26.7 (DVD installer ISO): the network dashboard (owner chose it over PAN-OS);
* ``pentest``      — Kali Linux 2026.3 (full offline installer ISO): penetration testing, isolated.

Every image's SHA-256 below was read from the vendor's checksum file after that file's signature verified
against the vendor's signing key on 1 December 2026 (``tmp/hermes/vm_image_pins_verify*.sh``): Fedora
4F50A6114CD5C6976A7F1179655A4B02F577861E, Ubuntu Cloud Image D2EB44626FDDC30B513D5BB71A5D6C4C7DB87C81, Kali
827C8569F2518CC677FECA1AED65462EC8D5E4C5, OPNsense's release key (openssl, "Verified OK"). Proxmox checks the
downloaded bytes against that SHA-256 before it stores the file (``download-url`` with ``checksum``; a
compressed ISO is checked before it is unpacked), so an image that differs is never stored. A new release is
a reviewed change to this file.

Every VM is created stopped, in the deployment's pool, not started at boot, and then tagged ``janus-vm`` and
``janus-<profile>`` (a pool key may tag a guest only once it is a member of the pool: Proxmox checks the tags
before it adds a new guest to its pool). The guest VNet has no DHCP (Proxmox serves SDN DHCP only through
dnsmasq, which its API cannot install), so each VM gets a fixed address from the profile's VM range, recorded
in ``ipconfig0`` so no other guest is ever given it. Cloud images boot with cloud-init: that address, the
deployment's nameservers and the configured SSH keys, never a password. Installer ISOs boot the vendor's
installer for the owner on the console. The pentest VM's network is created unplugged (``link_down=1``): it
stays isolated until the owner connects it, which is why it uses Kali's full installer (the netinst one
needs the network to install).

The subnet, gateway, VNet, pool, storages, address ranges and nameservers are the machine profile's
(``links.guests``, read through ``guest_policy()``), never this file's: a deployment declares its own and an
undeclared profile leaves guest creation off (FR-106).
"""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

MAX_SSH_KEYS = 4
NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
SSH_KEY = re.compile(r"(ssh-ed25519|ecdsa-sha2-nistp256|ssh-rsa) ([A-Za-z0-9+/=]{16,8192})(?: [A-Za-z0-9@._-]{1,64})?")


@dataclass(frozen=True)
class VmImage:
    """One official image, as Proxmox stores it: where it comes from and what its bytes must hash to."""

    key: str
    content: str                 # "import" (a disk image to import) or "iso" (an installer)
    url: str
    filename: str                # the name Proxmox stores it under
    sha256: str                  # of the downloaded bytes (before any decompression)
    compression: str | None      # "bz2" when the vendor ships the ISO compressed
    size_bytes: int              # as the vendor's mirror reported it, for the approval and the space check
    vendor: str
    aliases: tuple[str, ...] = ()

    def volume(self, image_storage: str) -> str:
        """The volume Proxmox stores this image at, on the deployment's image storage."""
        return f"{image_storage}:{self.content}/{self.filename}"


@dataclass(frozen=True)
class VmProfile:
    key: str
    title: str
    image: str
    cores: int
    memory_mib: int
    disk_gib: int
    ostype: str = "l26"
    cloud_init: bool = False
    isolated: bool = False
    aliases: tuple[str, ...] = ()


IMAGES = {
    "fedora-cloud-45": VmImage(
        key="fedora-cloud-45", content="import",
        url="https://dl.fedoraproject.org/pub/fedora/linux/releases/45/Cloud/x86_64/images/"
            "Fedora-Cloud-Base-Generic-45-1.4.x86_64.qcow2",
        filename="Fedora-Cloud-Base-Generic-45-1.4.x86_64.qcow2",
        sha256="50bdc5e70f6a24f540932d15411c1c6ae9fcfa40fb990d876d83c5cc823b2ad0", compression=None,
        size_bytes=606_732_288, vendor="Fedora Project",
        aliases=("fedora", "fedora cloud", "fedora 45", "fedora cloud 45")),
    # Ubuntu publishes its cloud image as ".img" (qcow2 inside); Proxmox imports only .qcow2/.raw/.vmdk names,
    # and the checksum is of the bytes, so the stored name says what the file is.
    "ubuntu-26.04-cloud": VmImage(
        key="ubuntu-26.04-cloud", content="import",
        url="https://cloud-images.ubuntu.com/releases/resolute/release/ubuntu-26.04-server-cloudimg-amd64.img",
        filename="ubuntu-26.04-server-cloudimg-amd64.qcow2",
        sha256="7b90593f5532b49b7e3fe3d2743f0d1f0d822e5b07cebcd8e00c0df8069ecab9", compression=None,
        size_bytes=861_563_904, vendor="Canonical",
        aliases=("ubuntu", "ubuntu cloud", "ubuntu 26.04", "ubuntu cloud image")),
    "opnsense-26.7": VmImage(
        key="opnsense-26.7", content="iso",
        url="https://pkg.opnsense.org/releases/26.7/OPNsense-26.7-dvd-amd64.iso.bz2",
        filename="OPNsense-26.7-dvd-amd64.iso",
        sha256="95cafedda6d5b22ce832e249dc2309110fbee19f813ad78cf28bb3d387186bfb", compression="bz2",
        size_bytes=494_298_945, vendor="Deciso (OPNsense)",
        aliases=("opnsense", "opnsense iso", "opnsense 26.7")),
    "kali-2026.3-installer": VmImage(
        key="kali-2026.3-installer", content="iso",
        url="https://kali.download/base-images/kali-2026.3/kali-linux-2026.3-installer-amd64.iso",
        filename="kali-linux-2026.3-installer-amd64.iso",
        sha256="db9cbed33edb45727d16911813c2434fcd1419585007884153be22a03b30ec2f", compression=None,
        size_bytes=5_047_031_808, vendor="OffSec (Kali Linux)",
        aliases=("kali", "kali linux", "kali installer", "kali iso")),
}

# Profiles stay within a conservative host budget. Each VM is created stopped,
# and starts only after the owner's approval and a fresh resource-capacity check.
PROFILES = {
    "ai-server": VmProfile(key="ai-server", title="Fedora Cloud AI server (RAG/LLM)", image="fedora-cloud-45",
                           cores=4, memory_mib=4096, disk_gib=40, cloud_init=True,
                           aliases=("ai server", "rag server", "llm server", "fedora server", "ai vm")),
    "ci-build": VmProfile(key="ci-build", title="Ubuntu CI/build host", image="ubuntu-26.04-cloud",
                          cores=2, memory_mib=2048, disk_gib=32, cloud_init=True,
                          aliases=("ci", "ci/cd", "ci server", "build server", "build host", "ubuntu ci")),
    "network-dash": VmProfile(key="network-dash", title="OPNsense network dashboard", image="opnsense-26.7",
                              cores=2, memory_mib=2048, disk_gib=16, ostype="other",
                              aliases=("network dashboard", "network-dashboard", "opnsense", "firewall")),
    "pentest": VmProfile(key="pentest", title="Kali Linux pentest (isolated)", image="kali-2026.3-installer",
                         cores=2, memory_mib=2048, disk_gib=32, isolated=True,
                         aliases=("kali", "pen test", "pen-test", "pentesting", "penetration testing")),
}


class VmProfileRefused(ValueError):
    """A profile request that cannot be built; the message is safe to show the owner."""


def profile(key: str) -> VmProfile:
    if key not in PROFILES:
        raise VmProfileRefused("Choose one VM profile: " + ", ".join(sorted(PROFILES)) + ".")
    return PROFILES[key]


def image(key: str) -> VmImage:
    if key not in IMAGES:
        raise VmProfileRefused("Choose one image from Janus's pinned catalogue: " + ", ".join(sorted(IMAGES)) + ".")
    return IMAGES[key]


def default_name(profile_key: str, taken: set[str], vmid: int) -> str:
    """``janus-<profile>``, or ``janus-<profile>-<vmid>`` when a guest already has that name."""
    base = f"janus-{profile(profile_key).key}"
    return base if base not in taken else f"{base}-{vmid}"


def free_address(placement: dict, used: set[str]) -> str | None:
    """The first VM address in the deployment's VM range that no guest's configuration names."""
    subnet = ipaddress.ip_network(placement["subnet"])
    first, last = placement["vm_hosts"]
    return next((str(subnet[host]) for host in range(first, last + 1) if str(subnet[host]) not in used), None)


def ssh_key_fingerprint(public_key: str) -> str:
    """OpenSSH's SHA256 fingerprint of one public key line (what ``ssh-keygen -l`` prints)."""
    match = SSH_KEY.fullmatch(public_key or "")
    if match is None:
        raise VmProfileRefused("Only OpenSSH public key lines are accepted for a VM's first login.")
    try:
        blob = base64.b64decode(match.group(2), validate=True)
    except ValueError:
        raise VmProfileRefused("An SSH public key is not valid base64.") from None
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")


def ssh_keys_from_text(text: str) -> list[str]:
    """The public key lines of an authorized_keys-style text: 1-4 OpenSSH public keys, nothing else."""
    keys = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not keys or len(keys) > MAX_SSH_KEYS:
        raise VmProfileRefused(f"The VM SSH key file must hold 1-{MAX_SSH_KEYS} OpenSSH public key lines.")
    for key in keys:
        ssh_key_fingerprint(key)
    return keys


def ssh_keys_from_file(path: Path | None) -> list[str]:
    if path is None:
        raise VmProfileRefused("A cloud-image VM needs the SSH public key for its first login; none is configured "
                               "(PROXMOX_VM_SSH_PUBLIC_KEY_FILE).")
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise VmProfileRefused("The configured VM SSH public key file could not be read.") from None
    return ssh_keys_from_text(text)


def vm_plan(placement: dict, *, profile_key: str, node: str, vmid: int, name: str, address: str,
            ssh_public_keys: list[str] | None) -> dict:
    """The exact approved change for one profile VM: the ``POST /nodes/{node}/qemu`` form plus its follow-ups.

    The create form carries no tags (they are set once the VM is in the pool). A cloud image is imported as
    the boot disk and grown to the profile's size afterwards; an installer gets an empty disk and its ISO as
    the first boot device. Everything the deployment decides (pool, storages, VNet, subnet, gateway, DNS) comes
    from ``placement`` (the machine profile's ``guests`` block).
    """
    chosen = profile(profile_key)
    picked = image(chosen.image)
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise VmProfileRefused("Enter a VM name of letters, digits and hyphens, starting and ending with one.")
    if type(vmid) is not int or not (100 <= vmid <= 999_999_999):
        raise VmProfileRefused("Proxmox did not name a valid free VMID for the VM.")
    subnet = ipaddress.ip_network(placement["subnet"])
    first, last = placement["vm_hosts"]
    try:
        host = ipaddress.ip_address(address)
    except ValueError:
        raise VmProfileRefused("The VM's address is not an IPv4 address.") from None
    if host not in subnet or int(host) - int(subnet.network_address) not in range(first, last + 1):
        raise VmProfileRefused(f"A VM's address comes from {subnet} host {first}-{last} on the "
                               f"{placement['vnet']} network.")
    net = f"virtio,bridge={placement['vnet']},firewall=1" + (",link_down=1" if chosen.isolated else "")
    create = {"vmid": str(vmid), "name": name, "pool": placement["pool"], "ostype": chosen.ostype,
              "cores": str(chosen.cores), "sockets": "1", "cpu": "x86-64-v2-AES", "memory": str(chosen.memory_mib),
              "scsihw": "virtio-scsi-single", "net0": net, "onboot": "0",
              # Records the address so no other guest is given it; a cloud image's cloud-init applies it.
              "ipconfig0": f"ip={host}/{subnet.prefixlen},gw={placement['gateway']}",
              "description": f"Janus VM profile {chosen.key}: {chosen.title}. Image {picked.filename} "
                             f"({picked.vendor}, SHA-256 {picked.sha256}). Address {host}/{subnet.prefixlen}, "
                             f"gateway {placement['gateway']}."}
    fingerprints: list[str] = []
    if chosen.cloud_init:
        if not ssh_public_keys:
            raise VmProfileRefused("A cloud-image VM needs the SSH public key for its first login; none is "
                                   "configured (PROXMOX_VM_SSH_PUBLIC_KEY_FILE).")
        keys = ssh_keys_from_text("\n".join(ssh_public_keys))
        fingerprints = [ssh_key_fingerprint(key) for key in keys]
        create.update({"scsi0": f"{placement['disk_storage']}:0,import-from="
                                f"{picked.volume(placement['image_storage'])},discard=on,iothread=1,ssd=1",
                       "ide2": f"{placement['disk_storage']}:cloudinit", "boot": "order=scsi0", "serial0": "socket",
                       "vga": "serial0", "nameserver": " ".join(placement["nameservers"]),
                       # Proxmox takes the keys URL-encoded (its own UI sends encodeURIComponent(keys)).
                       "sshkeys": quote("\n".join(keys), safe="")})
    else:
        create.update({"scsi0": f"{placement['disk_storage']}:{chosen.disk_gib},discard=on,iothread=1,ssd=1",
                       "ide2": f"{picked.volume(placement['image_storage'])},media=cdrom",
                       "boot": "order=ide2;scsi0"})
    return {"profile": chosen.key, "title": chosen.title, "node": node, "vmid": vmid, "name": name,
            "image": picked.key, "image_volume": picked.volume(placement["image_storage"]),
            "image_sha256": picked.sha256, "address": str(host), "gateway": placement["gateway"],
            "vnet": placement["vnet"], "disk_storage": placement["disk_storage"], "cores": chosen.cores,
            "memory_mib": chosen.memory_mib, "disk_gib": chosen.disk_gib,
            "resize_disk": "scsi0" if chosen.cloud_init else None,
            "cloud_init": chosen.cloud_init, "isolated": chosen.isolated, "ssh_key_fingerprints": fingerprints,
            "tags": f"janus-vm,janus-{chosen.key}", "create": create}
