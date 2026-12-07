"""Machine-local placement for the optional learning guests.

Keep hostnames, tags, pool/storage names, network positions, sizing and store identity out of the package. The
deployment writes those values to ``~/.config/janus-live/learning-guests.json`` with mode 0600. Tests pass an
explicit synthetic profile and never read an operator's machine configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import re
import stat


class GuestProfileError(ValueError):
    pass


@dataclass(frozen=True)
class GuestProfile:
    role: str
    hostname: str
    cores: int
    memory_mib: int
    swap_mib: int
    disk_gib: int
    storage: str
    pool: str
    tag: str
    address_host: int
    nameservers: tuple[str, ...]
    bucket: str | None = None
    region: str | None = None
    s3_port: int | None = None


def _profile(role: str, value: object) -> GuestProfile:
    common = {"hostname", "cores", "memory_mib", "swap_mib", "disk_gib", "storage", "pool", "tag",
              "address_host", "nameservers"}
    data_keys = {"bucket", "region", "s3_port"}
    if type(value) is not dict or set(value) != common | (data_keys if role == "data" else set()):
        raise GuestProfileError("learning guest profile is invalid")
    name = re.compile(r"[a-z][a-z0-9-]{0,62}")
    short = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")
    if (type(value["hostname"]) is not str or not name.fullmatch(value["hostname"])
            or type(value["tag"]) is not str or not re.fullmatch(r"tag:[a-z][a-z0-9-]{0,62}", value["tag"])
            or any(type(value[key]) is not str or not short.fullmatch(value[key]) for key in ("storage", "pool"))):
        raise GuestProfileError("learning guest profile is invalid")
    bounds = {"cores": (1, 128), "memory_mib": (128, 1_048_576), "swap_mib": (0, 1_048_576),
              "disk_gib": (1, 1_048_576), "address_host": (2, 254)}
    for key, (low, high) in bounds.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise GuestProfileError("learning guest profile is invalid")
    servers = value["nameservers"]
    if (type(servers) is not list or not 1 <= len(servers) <= 3 or len(set(servers)) != len(servers)
            or any(type(item) is not str for item in servers)):
        raise GuestProfileError("learning guest profile is invalid")
    try:
        for server in servers:
            if ipaddress.ip_address(server).version != 4:
                raise ValueError
    except ValueError:
        raise GuestProfileError("learning guest profile is invalid") from None
    extra = {}
    if role == "data":
        if (type(value["bucket"]) is not str or not short.fullmatch(value["bucket"])
                or type(value["region"]) is not str or not short.fullmatch(value["region"])
                or type(value["s3_port"]) is not int or not 1 <= value["s3_port"] <= 65535):
            raise GuestProfileError("learning guest profile is invalid")
        extra = {key: value[key] for key in data_keys}
    selected = {key: value[key] for key in common - {"nameservers"}}
    return GuestProfile(role=role, nameservers=tuple(servers), **selected, **extra)


def load_guest_profiles(path: Path | None = None) -> dict[str, GuestProfile]:
    """Read and validate the owner-local deployment file without following links or accepting broad permissions."""
    source = path or (Path.home() / ".config" / "janus-live" / "learning-guests.json")
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size > 16_384:
                raise GuestProfileError("learning guest profile is invalid")
            content = stream.read(16_385)
        raw = json.loads(content)
    except GuestProfileError:
        raise
    except (OSError, ValueError, UnicodeError):
        raise GuestProfileError("learning guest profile is unavailable or invalid") from None
    if type(raw) is not dict or set(raw) != {"trainer", "control", "data"}:
        raise GuestProfileError("learning guest profile is invalid")
    return {role: _profile(role, value) for role, value in raw.items()}


def get_guest_profile(role: str, profile: GuestProfile | None = None) -> GuestProfile:
    """Use an explicitly injected profile or load the selected role from deployment-local configuration."""
    if role not in {"trainer", "control", "data"}:
        raise GuestProfileError("learning guest profile is invalid")
    selected = profile or load_guest_profiles()[role]
    if not isinstance(selected, GuestProfile) or selected.role != role:
        raise GuestProfileError("learning guest profile is invalid")
    return selected


__all__ = ["GuestProfile", "GuestProfileError", "get_guest_profile", "load_guest_profiles"]
