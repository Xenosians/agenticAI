"""Read reviewed machine links and codec references without giving Lua secrets.

The pinned machine profile can declare the deployment's link families, seven named plugin
artifacts and an optional generic event mapper. The isolated worker evaluates
the declarations; the host resolves protected credential references afterwards.
Declared Settings sections replace stale deployment values rather than merging
them. See ``docs/lua-machine-profiles.md`` for the supported contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import copy
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit

from services.lua_adapters.runtime import MAX_SOURCE_BYTES, LuaAdapterError, run_adapter

MAX_SECRETS_BYTES = 64_000
MAX_ENTRIES = 64
SECRET_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
HOST = re.compile(rf"(?=.{{1,253}}\Z){LABEL}(?:\.{LABEL})*")
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
TEXT = re.compile(r"[^\x00-\x1f\x7f]{1,512}")
GUEST_KEYS = {"subnet", "gateway", "vnet", "pool", "image_storage", "disk_storage", "template_storage",
              "vm_hosts", "database_hosts", "nameservers"}
SECTIONS = {
    "directory": {"host", "port", "tls", "ca_file", "server_name", "base_dn", "account_container", "email_domain",
                  "groups", "read", "write"},
    "router": {"url", "user", "secret", "verify_tls", "allow_loopback_http"},
    "proxmox": {"url", "token_id", "secret", "verify_tls", "ca_file", "server_name"},
    "jira": {"url", "email", "secret"},
    "atlassian": {"org_id", "jira_resource", "secret"},
    "mailbox": {"enabled", "domain", "smtp_port", "imap_port"},
    "models": {"hub", "profiles", "allowed_origins", "insecure_http_origins"},
    "sources": {"allowed_origins", "insecure_http_origins", "private_networks", "user_sites"},
    "automation": {"enabled", "lab_subnet", "ci", "scans", "yields", "every_days"},
    "guests": GUEST_KEYS,
}
PLUGIN_IDS = frozenset({"model.local", "model.openai", "model.anthropic", "model.harness",
                        "connection.default", "source.default", "tool.default",
                        # The change guard's policy (services/lua_adapters/change_guard.py); the owner may select
                        # an edited copy here, pinned by its SHA-256.
                        "tool.change_guard"})
CONTROLLED_FIELDS = {
    "directory": {"directory_backend", "ad_host", "ad_port", "ad_use_ssl", "ad_tls_ca_file", "ad_tls_server_name",
                  "ad_base_dn", "ad_account_container_dn", "account_email_domain", "ad_access_groups", "ad_bind_user",
                  "ad_bind_dn", "ad_bind_password", "ad_write_bind_user", "ad_write_bind_dn", "ad_write_bind_password"},
    "router": {"openwrt_base_url", "openwrt_username", "openwrt_password", "openwrt_verify_tls", "openwrt_allow_loopback_http"},
    "proxmox": {"proxmox_base_url", "proxmox_api_token_id", "proxmox_api_token_secret",
                "proxmox_verify_tls", "proxmox_ca_file", "proxmox_server_name"},
    "jira": {"ticketing_backend", "jira_base_url", "jira_email", "jira_api_token"},
    "atlassian": {"atlassian_org_id", "atlassian_jira_resource_ari", "atlassian_admin_api_key"},
    "mailbox": {"mailbox_lab_enabled", "mailbox_lab_domain", "mailbox_smtp_port", "mailbox_imap_port"},
    "models": {"hub_model_key", "model_profiles"},
    "sources": set(),  # Read by the knowledge crawler through source_policy(), never Settings.
    "automation": set(),  # Read by the owner's lab automation through automation_policy(), never Settings.
    "guests": set(),  # Read by the VM and database tools through guest_policy(), never Settings.
}


@dataclass(frozen=True)
class Links:
    declared: dict          # As written in Lua: secret names, never values.
    secrets: dict | None = field(repr=False)  # Never included in diagnostic object representations.
    plugins: dict = field(default_factory=dict)
    profile_path: Path | None = None


def _invalid():
    return LuaAdapterError("lua_adapter_configuration_invalid")


def _read_secrets() -> dict | None:
    filename = os.environ.get("ITSM_LINK_SECRETS_FILE", "")
    if not filename:
        return None
    path = Path(filename)
    try:
        if not path.is_absolute():
            raise _invalid()
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size > MAX_SECRETS_BYTES):
                raise _invalid()
            raw = handle.read(MAX_SECRETS_BYTES + 1)
            if len(raw) > MAX_SECRETS_BYTES:
                raise _invalid()
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate secret reference")
                result[key] = value
            return result
        values = json.loads(raw, object_pairs_hook=unique)
    except (OSError, ValueError, UnicodeError):
        raise _invalid() from None
    if type(values) is not dict or len(values) > MAX_ENTRIES or not all(
            type(name) is str and SECRET_NAME.fullmatch(name) and type(value) is str and 0 < len(value) <= 16_384
            for name, value in values.items()):
        raise _invalid()
    return values


@lru_cache(maxsize=4)
def _read_declared(source: str) -> dict:
    result = run_adapter(kind="source", phase="admission", payload={}, binding={"profile": "links"},
                         source=source, read_profile=True)
    if (type(result.payload) is not dict or set(result.payload) != {"links", "plugins", "adapts"}
            or type(result.payload["links"]) is not dict or type(result.payload["plugins"]) is not dict
            or type(result.payload["adapts"]) is not bool):
        raise _invalid()
    return result.payload


def load_links() -> Links:
    """Verify pinned bytes each time; cache Lua evaluation, never credential reads."""
    from services.lua_adapters.host_boundaries import configured_source
    source = configured_source()
    if source is None:
        return Links({}, None)
    snapshot = copy.deepcopy(_read_declared(source))
    declared, plugins = snapshot["links"], snapshot["plugins"]
    if set(declared) - set(SECTIONS) or set(plugins) - PLUGIN_IDS:
        raise _invalid()
    for artifact in plugins.values():
        if (type(artifact) is not dict or set(artifact) != {"file", "sha256"}
                or type(artifact["file"]) is not str or not artifact["file"].strip()
                or len(artifact["file"]) > 512 or any(ord(c) < 32 for c in artifact["file"])
                or type(artifact["sha256"]) is not str or not re.fullmatch(r"[a-f0-9]{64}", artifact["sha256"])):
            raise _invalid()
    return Links(declared, _read_secrets() if declared else None, plugins,
                 Path(os.environ["ITSM_LUA_ADAPTER_FILE"]))


def model_text_unchanged() -> bool:
    """Whether Lua returns a model's visible text exactly as the provider wrote it.

    True only with the packaged model codecs and no machine-wide mapping
    function: then the response phase of every model call is a pass-through,
    so text shown while it is written equals the checked answer (FR-080).
    """
    from services.lua_adapters.host_boundaries import configured_source
    source = configured_source()
    if source is None:
        return True
    declared = _read_declared(source)
    return not declared["adapts"] and not any(plugin.startswith("model.") for plugin in declared["plugins"])


def plugin_artifact(plugin_id: str) -> dict | None:
    """Resolve one reviewed Lua file inside the machine profile's directory tree."""
    if plugin_id not in PLUGIN_IDS:
        raise _invalid()
    links = load_links()
    artifact = links.plugins.get(plugin_id)
    if artifact is None:
        return None
    if links.profile_path is None:
        raise _invalid()
    base = links.profile_path.parent
    candidate = Path(artifact["file"])
    if ".." in candidate.parts or candidate.suffix != ".lua":
        raise _invalid()
    candidate = candidate if candidate.is_absolute() else base / candidate
    try:
        cursor = Path(candidate.anchor)
        for part in candidate.parts[1:]:
            cursor /= part
            if cursor.is_symlink():
                raise _invalid()
        resolved = candidate.resolve()
        if not resolved.is_relative_to(base.resolve()):
            raise _invalid()
        descriptor = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise _invalid()
            content = handle.read(MAX_SOURCE_BYTES + 1)
        if len(content) > MAX_SOURCE_BYTES or hashlib.sha256(content).hexdigest() != artifact["sha256"]:
            raise _invalid()
    except OSError:
        raise _invalid() from None
    return {"file": str(resolved), "sha256": artifact["sha256"]}


def configuration_identity() -> str | None:
    """Cache identity rechecks the pinned source and protected credentials."""
    links = load_links()
    if links.profile_path is None:
        return None
    snapshot = {"profile": str(links.profile_path), "source_sha256": os.environ.get("ITSM_LUA_ADAPTER_SHA256"), "links": links.declared,
                "plugins": links.plugins, "credentials": links.secrets}
    return hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def _section(declared: dict, name: str) -> dict:
    """One declared section; a key the host does not read is refused, never ignored."""
    value = declared.get(name, {})
    if type(value) is not dict or set(value) - SECTIONS[name]:
        raise _invalid()
    return value


def _text(value, pattern=TEXT):
    if type(value) is not str or not value.strip() or not pattern.fullmatch(value):
        raise _invalid()
    return value


def _host(value):
    text = _text(value)
    try:
        ipaddress.ip_address(text)
    except ValueError:
        if not HOST.fullmatch(text):
            raise _invalid() from None
    return text


def _port(value):
    if type(value) is not int or not 1 <= value <= 65535:
        raise _invalid()
    return value


def _flag(value):
    if type(value) is not bool:
        raise _invalid()
    return value


def _origin(value):
    """An exact web origin: scheme, host and optional port, nothing else."""
    text = _text(value)
    try:
        parts = urlsplit(text)
        port = parts.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise _invalid() from None
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None or parts.password is not None
            or parts.path not in {"", "/"} or parts.query or parts.fragment or "?" in text or "#" in text or "\\" in text):
        raise _invalid()
    _host(parts.hostname)
    return text.rstrip("/")


def _origins(value):
    if value == {}:
        value = []  # A plain empty Lua table is unambiguous at this list field.
    if type(value) is not list or len(value) > MAX_ENTRIES:
        raise _invalid()
    return [_origin(item) for item in value]


def _copy(section: dict, values: dict, fields):
    for key, check, field in fields:
        if key in section:
            values[field] = check(section[key])


def _secret(section: dict, secrets: dict | None, field: str, values: dict):
    """Resolve a `secret = "name"` reference on the host; Lua only ever saw the name."""
    if "secret" not in section:
        return
    name = _text(section["secret"], SECRET_NAME)
    if secrets is None:
        return  # This process was given no credentials (e.g. the trainer).
    if name not in secrets:
        raise _invalid()  # Never connect with a missing credential.
    values[field] = secrets[name]


def _directory(section, secrets, values, base: Path | None):
    if not section:
        return
    values["directory_backend"] = "ldap"
    _copy(section, values, (("host", _host, "ad_host"), ("port", _port, "ad_port"), ("tls", _flag, "ad_use_ssl"),
                            ("server_name", _host, "ad_tls_server_name"),
                            ("base_dn", _text, "ad_base_dn"), ("account_container", _text, "ad_account_container_dn"),
                            ("email_domain", _host, "account_email_domain")))
    if "ca_file" in section:
        from config.path_portability import resolve_portable_path

        # The CA that signs the directory's certificate; a relative path resolves beside the profile.
        values["ad_tls_ca_file"] = str(resolve_portable_path(Path(_text(section["ca_file"])), base=base))
    if "groups" in section:
        groups = section["groups"]
        if type(groups) is not dict or len(groups) > MAX_ENTRIES:
            raise _invalid()
        values["ad_access_groups"] = {_text(name, KEY): _text(dn) for name, dn in groups.items()}
    for role, user_field, password_field in (("read", "ad_bind_user", "ad_bind_password"),
                                             ("write", "ad_write_bind_user", "ad_write_bind_password")):
        if role in section:
            account = section[role]
            if type(account) is not dict or set(account) - {"user", "secret"}:
                raise _invalid()
            _copy(account, values, (("user", _text, user_field),))
            _secret(account, secrets, password_field, values)


def _router(section, secrets, values):
    _copy(section, values, (("url", _origin, "openwrt_base_url"), ("user", _text, "openwrt_username"),
                            ("verify_tls", _flag, "openwrt_verify_tls"),
                            ("allow_loopback_http", _flag, "openwrt_allow_loopback_http")))
    _secret(section, secrets, "openwrt_password", values)


def _proxmox(section, secrets, values, base):
    token_id = re.compile(r"[A-Za-z0-9_.-]{1,64}@[A-Za-z0-9_.-]{1,64}![A-Za-z0-9_.-]{1,64}")
    _copy(section, values, (("url", _origin, "proxmox_base_url"),
                            ("token_id", lambda value: _text(value, token_id), "proxmox_api_token_id"),
                            ("verify_tls", _flag, "proxmox_verify_tls"),
                            ("server_name", _host, "proxmox_server_name")))
    _secret(section, secrets, "proxmox_api_token_secret", values)
    if "ca_file" in section:
        from config.path_portability import resolve_portable_path

        values["proxmox_ca_file"] = str(resolve_portable_path(Path(_text(section["ca_file"])), base=base))


def _jira(section, secrets, values):
    if not section:
        return
    values["ticketing_backend"] = "jira"
    _copy(section, values, (("url", _origin, "jira_base_url"), ("email", _text, "jira_email")))
    _secret(section, secrets, "jira_api_token", values)


def _atlassian(section, secrets, values):
    _copy(section, values, (("org_id", _text, "atlassian_org_id"),
                            ("jira_resource", _text, "atlassian_jira_resource_ari")))
    _secret(section, secrets, "atlassian_admin_api_key", values)


def _mailbox(section, values):
    if section.get("enabled") is True and "domain" not in section:
        raise _invalid()
    _copy(section, values, (("enabled", _flag, "mailbox_lab_enabled"), ("domain", _host, "mailbox_lab_domain"),
                            ("smtp_port", _port, "mailbox_smtp_port"), ("imap_port", _port, "mailbox_imap_port")))


def _models(section, values, base: Path | None):
    from config.settings import ModelProfileSettings
    from config.path_portability import resolve_portable_path

    _copy(section, values, (("hub", lambda value: _text(value, KEY), "hub_model_key"),))
    if "profiles" in section:
        profiles = section["profiles"]
        if type(profiles) is not dict or len(profiles) > MAX_ENTRIES:
            raise _invalid()
        known = set(ModelProfileSettings.model_fields)
        for key, entry in profiles.items():
            # The model would silently ignore a misspelled field; refuse it here instead.
            if type(key) is not str or not KEY.fullmatch(key) or type(entry) is not dict or set(entry) - known:
                raise _invalid()
            normalized = dict(entry)
            try:
                for name in ("model_path", "adapter_path", "offload_folder"):
                    if normalized.get(name) is not None:
                        normalized[name] = resolve_portable_path(Path(_text(normalized[name])), base=base)
                ModelProfileSettings.model_validate(normalized, strict=True)
            except (TypeError, ValueError):
                raise _invalid() from None
            profiles[key] = {name: str(value) if isinstance(value, Path) else value for name, value in normalized.items()}
        values["model_profiles"] = profiles


def settings_values() -> dict:
    """Settings fields this machine's profile defines, with credentials resolved."""
    links = load_links()
    declared, secrets = links.declared, links.secrets
    if set(declared) - set(SECTIONS):
        raise _invalid()
    from config.settings import Settings
    controlled = set().union(*(CONTROLLED_FIELDS[name] for name in declared)) if declared else set()
    values: dict = {name: Settings.model_fields[name].get_default(call_default_factory=True) for name in controlled}
    base = links.profile_path.parent if links.profile_path else None
    _directory(_section(declared, "directory"), secrets, values, base)
    _router(_section(declared, "router"), secrets, values)
    _proxmox(_section(declared, "proxmox"), secrets, values, base)
    _jira(_section(declared, "jira"), secrets, values)
    _atlassian(_section(declared, "atlassian"), secrets, values)
    _mailbox(_section(declared, "mailbox"), values)
    _models(_section(declared, "models"), values, base)
    return values


def _origin_lists(section: dict) -> tuple[list[str], list[str]]:
    """Allowed origins and the plain-HTTP exceptions, each of which must also be allowed."""
    allowed = _origins(section.get("allowed_origins", []))
    insecure = _origins(section.get("insecure_http_origins", []))
    if any(urlsplit(origin).scheme != "http" or origin not in allowed for origin in insecure):
        raise _invalid()  # Plain HTTP is an explicit exception for an origin already allowed.
    return allowed, insecure


def process_policy() -> dict:
    """The outbound model origins this machine allows, as the transport's environment."""
    links = load_links()
    allowed, insecure = _origin_lists(_section(links.declared, "models"))
    policy = {}
    if "models" in links.declared:
        policy["EXTENSION_ALLOWED_ORIGINS"] = ",".join(allowed)
        policy["EXTENSION_INSECURE_HTTP_ORIGINS"] = ",".join(insecure)
    return policy


def _private_network(value):
    """A private address range in CIDR form: never public, unspecified, link-local or multicast."""
    try:
        network = ipaddress.ip_network(_text(value), strict=True)
    except ValueError:
        raise _invalid() from None
    if (network.is_global or network.is_multicast or network.is_link_local
            or network.network_address.is_unspecified):
        raise _invalid()
    return str(network)


def source_policy() -> dict:
    """What the knowledge crawler may read on this machine, and where it may connect.

    ``allowed_origins`` are sites every user may crawl; with ``user_sites = true`` each
    user may also register their own sites from the browser. A crawl connects only to
    public internet addresses and to the ``private_networks`` named here (an intranet's
    or lab's address ranges), checked on the address each connection actually uses.
    Separate from the model origins: a crawlable site never becomes a model endpoint,
    and a model endpoint is never crawled. Undeclared means nothing can be crawled.
    """
    section = _section(load_links().declared, "sources")
    allowed, insecure = _origin_lists(section)
    networks = section.get("private_networks", [])
    if networks == {}:
        networks = []  # A plain empty Lua table is unambiguous at this list field.
    if type(networks) is not list or len(networks) > MAX_ENTRIES:
        raise _invalid()
    return {"allowed_origins": allowed, "insecure_http_origins": insecure,
            "private_networks": [_private_network(item) for item in networks],
            "user_sites": _flag(section.get("user_sites", False))}


# ---- where this deployment's guests are placed (FR-106) -------------------------------------------------------
# Owner, 4 Dec 2026 (answer ~13:45): "the VM-create/database tools read their network from the customer's own
# profile". A deployment declares its subnet, gateway, VNet, pool, storages, address ranges and nameservers here;
# absent, guest creation stays off and no product code carries a lab's values.

STORAGE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")
VNET = re.compile(r"[a-z][a-z0-9]{1,7}")
MAX_NAMESERVERS = 3


def _host_range(value) -> tuple[int, int]:
    """A low-high pair of host numbers inside one /24 (the gateway and the network are checked by the caller)."""
    if type(value) is not list or len(value) != 2 or any(type(item) is not int for item in value):
        raise _invalid()
    first, last = value
    if not 2 <= first <= last <= 254:
        raise _invalid()
    return first, last


def guest_policy() -> dict | None:
    """Where this machine's guests are placed, or None: guest creation is unavailable.

    Declared as the profile's ``guests`` block. The block is checked whole (a malformed value refuses the
    profile, never places half a guest somewhere): one private IPv4 /24, its gateway, one SDN VNet id, one pool,
    three Proxmox storage names and two disjoint host-number ranges, and one to three IPv4 nameservers.
    """
    section = _section(load_links().declared, "guests")
    if section == {} or section == []:
        return None
    if set(section) != GUEST_KEYS:
        raise _invalid()
    subnet = ipaddress.ip_network(_private_network(section["subnet"]), strict=True)
    if subnet.version != 4 or subnet.prefixlen != 24:
        raise _invalid()
    gateway = _lab_address(section["gateway"], subnet)
    vnet = section["vnet"]
    if type(vnet) is not str or not VNET.fullmatch(vnet):
        raise _invalid()
    for value in (section["pool"], section["image_storage"], section["disk_storage"], section["template_storage"]):
        if type(value) is not str or not STORAGE.fullmatch(value):
            raise _invalid()
    vm_hosts = _host_range(section["vm_hosts"])
    database_hosts = _host_range(section["database_hosts"])
    if vm_hosts[0] <= database_hosts[1] and database_hosts[0] <= vm_hosts[1]:
        raise _invalid()
    gateway_host = int(ipaddress.ip_address(gateway))
    for first, last in (vm_hosts, database_hosts):
        if any(int(subnet.network_address) + host == gateway_host for host in range(first, last + 1)):
            raise _invalid()
    servers = section["nameservers"]
    if type(servers) is not list or not 1 <= len(servers) <= MAX_NAMESERVERS or len(set(servers)) != len(servers):
        raise _invalid()
    addresses = []
    for value in servers:
        if type(value) is not str:
            raise _invalid()
        try:
            address = ipaddress.IPv4Address(value)
        except ValueError:
            raise _invalid() from None
        if address in (subnet.network_address, subnet.broadcast_address) or address.is_unspecified \
                or address.is_multicast or address.is_link_local:
            raise _invalid()
        addresses.append(str(address))
    return {"subnet": str(subnet), "gateway": gateway, "vnet": vnet, "pool": section["pool"],
            "image_storage": section["image_storage"], "disk_storage": section["disk_storage"],
            "template_storage": section["template_storage"], "vm_hosts": vm_hosts,
            "database_hosts": database_hosts, "nameservers": tuple(addresses)}


# ---- the owner's personal lab automation ---------------------------------------------------------------------
# Owner, 4 Dec 2026 (answer ~13:45): "Move every machine value out of code into one 'operator automation' block of
# your machine profile (lab network, VM ids, CI repos, Kali/scan targets, yield VM), with one explicit switch that's
# off by default. Your live setup is unchanged. Enterprise deployments get none of it".

AUTOMATION_CI_KEYS = {"vmid", "host", "user", "repositories"}
AUTOMATION_SCAN_KEYS = {"kali_vmid", "kali_host", "user", "targets"}
AUTOMATION_TARGET_KEYS = {"vmid", "address"}
CI_SUITES = frozenset({"ai", "backend", "frontend"})   # the suites services/ci_runner.py knows how to run
ACCOUNT = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9._-]{1,100}")


def _vmid(value):
    if type(value) is not int or not 100 <= value <= 999_999_999:
        raise _invalid()   # Proxmox guest ids
    return value


def _lab_address(value, subnet):
    """One usable IPv4 address inside the declared lab subnet (not its network or broadcast address)."""
    try:
        address = ipaddress.IPv4Address(_text(value))
    except ValueError:
        raise _invalid() from None
    if address not in subnet or address in (subnet.network_address, subnet.broadcast_address):
        raise _invalid()
    return str(address)


def _plain(value, keys):
    """A table with only the named keys (an empty Lua table counts as one)."""
    if value == []:
        value = {}
    if type(value) is not dict or set(value) - keys:
        raise _invalid()
    return value


def _automation_ci(value, subnet):
    section = _plain(value, AUTOMATION_CI_KEYS)
    if set(section) != AUTOMATION_CI_KEYS:
        raise _invalid()
    repositories = _plain(section["repositories"], CI_SUITES)
    if not repositories:
        raise _invalid()
    return {"vmid": _vmid(section["vmid"]), "host": _lab_address(section["host"], subnet),
            "user": _text(section["user"], ACCOUNT),
            "repositories": {suite: _text(name, REPOSITORY) for suite, name in sorted(repositories.items())}}


def _automation_scans(value, subnet):
    section = _plain(value, AUTOMATION_SCAN_KEYS)
    if set(section) != AUTOMATION_SCAN_KEYS:
        raise _invalid()
    kali_vmid, kali_host = _vmid(section["kali_vmid"]), _lab_address(section["kali_host"], subnet)
    rows = section["targets"]
    if type(rows) is not list or not 0 < len(rows) <= MAX_ENTRIES:
        raise _invalid()
    targets: dict[int, str] = {}
    for row in rows:
        row = _plain(row, AUTOMATION_TARGET_KEYS)
        if set(row) != AUTOMATION_TARGET_KEYS:
            raise _invalid()
        vmid, address = _vmid(row["vmid"]), _lab_address(row["address"], subnet)
        # One address per VM and one VM per address; Kali never scans itself.
        if vmid in targets or address in targets.values() or vmid == kali_vmid or address == kali_host:
            raise _invalid()
        targets[vmid] = address
    return {"kali_vmid": kali_vmid, "kali_host": kali_host, "user": _text(section["user"], ACCOUNT),
            "targets": targets}


def automation_policy() -> dict | None:
    """The lab this machine's owner automates (CI, scans, VMs that yield room), or None: off.

    Off unless the machine profile declares ``automation`` with ``enabled = true``. A declared block is checked
    whole (a malformed value refuses the profile, never runs half of it): VM ids are Proxmox ids, every address
    is a usable IPv4 address inside the private ``lab_subnet``, repositories are GitHub ``owner/name`` for a
    suite Janus has, Kali never scans itself, and the CI VM, when also a scan target, has one address.
    """
    section = _section(load_links().declared, "automation")
    if section == {} or section == []:
        return None
    if _flag(section.get("enabled", False)) is False:
        return None
    subnet = ipaddress.ip_network(_private_network(section.get("lab_subnet")))
    if subnet.version != 4:
        raise _invalid()
    ci = _automation_ci(section["ci"], subnet) if "ci" in section else None
    scans = _automation_scans(section["scans"], subnet) if "scans" in section else None
    if ci and scans and ci["vmid"] in scans["targets"] and scans["targets"][ci["vmid"]] != ci["host"]:
        raise _invalid()
    yields = section.get("yields", [])
    if yields == {}:
        yields = []
    if type(yields) is not list or len(yields) > MAX_ENTRIES:
        raise _invalid()
    yields = tuple(_vmid(vmid) for vmid in yields)
    if len(set(yields)) != len(yields):
        raise _invalid()
    policy = {"lab_subnet": str(subnet), "ci": ci, "scans": scans, "yields": yields}
    if "every_days" in section:
        # How often the lab VMs run (owner, 29 Dec 2026: about once a week); without it, the usual rhythm.
        days = section["every_days"]
        if type(days) is not int or not 1 <= days <= 31:
            raise _invalid()
        policy["every_days"] = days
    return policy
