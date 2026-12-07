"""Where this machine's guests are placed is one block of the machine profile (FR-106).

Owner, 4 Dec 2026 (answer ~13:45): "Move every machine value out of code into one 'operator automation' block of
your machine profile ..., with one explicit switch that's off by default. Your live setup is unchanged. Enterprise
deployments get none of it, and the VM-create/database tools read their network from the customer's own profile".
The guest block is the second half: subnet, gateway, VNet, pool, storages, the address ranges and the nameservers
are the deployment's, never product code. A declared block is checked whole; a missing one leaves guest creation
off.
"""
import hashlib

import pytest

from services.lua_adapters import profile
from services.lua_adapters.runtime import LuaAdapterError

BLOCK = """
    guests = {
      subnet = "10.250.0.0/24",
      gateway = "10.250.0.1",
      vnet = "fixturev",
      pool = "janus",
      image_storage = "local",
      disk_storage = "fixture-storage",
      template_storage = "local",
      vm_hosts = {100, 149},
      database_hosts = {20, 99},
      nameservers = {"1.1.1.1", "9.9.9.9"},
    },
"""


@pytest.fixture
def install(tmp_path, monkeypatch):
    def install(block=BLOCK):
        script = tmp_path / "machine.lua"
        script.write_text("return {links = {sources = {user_sites = true}," + block + "}}", encoding="utf-8")
        monkeypatch.setenv("ITSM_LUA_ADAPTER_FILE", str(script))
        monkeypatch.setenv("ITSM_LUA_ADAPTER_SHA256", hashlib.sha256(script.read_bytes()).hexdigest())
        monkeypatch.delenv("ITSM_LINK_SECRETS_FILE", raising=False)
    return install


def test_without_a_machine_profile_guest_creation_is_off(monkeypatch):
    for name in ("ITSM_LUA_ADAPTER_FILE", "ITSM_LUA_ADAPTER_SHA256", "ITSM_LINK_SECRETS_FILE"):
        monkeypatch.delenv(name, raising=False)
    assert profile.guest_policy() is None


def test_a_profile_without_the_block_or_with_it_empty_leaves_guest_creation_off(install):
    install(block="")
    assert profile.guest_policy() is None
    install(block="guests = {},")
    assert profile.guest_policy() is None


def test_the_declared_block_is_where_guests_are_placed(install):
    install()
    assert profile.guest_policy() == {
        "subnet": "10.250.0.0/24", "gateway": "10.250.0.1", "vnet": "fixturev", "pool": "janus",
        "image_storage": "local", "disk_storage": "fixture-storage", "template_storage": "local",
        "vm_hosts": (100, 149), "database_hosts": (20, 99), "nameservers": ("1.1.1.1", "9.9.9.9"),
    }


def test_the_block_is_not_a_settings_section(install):
    install()
    assert profile.settings_values() == {}


@pytest.mark.parametrize("old, new", [
    ('subnet = "10.250.0.0/24"', 'subnet = "8.8.8.0/24"'),                # a deployment network is private
    ('subnet = "10.250.0.0/24"', 'subnet = "10.250.0.0/16"'),             # one exact private /24
    ('subnet = "10.250.0.0/24"', 'subnet = "10.250.0.1/24"'),            # the network address, not a host
    ('gateway = "10.250.0.1"', 'gateway = "10.78.0.1"'),                 # the gateway is inside the subnet
    ('gateway = "10.250.0.1"', 'gateway = "10.250.0.0"'),                 # never the network address
    ('vnet = "fixturev"', 'vnet = "JanusNat"'),                         # an SDN VNet id
    ('vnet = "fixturev"', 'vnet = "not a vnet"'),
    ('pool = "janus"', 'pool = "janus pool"'),                          # a Proxmox pool name
    ('image_storage = "local"', 'image_storage = "local disk"'),        # a Proxmox storage name
    ('disk_storage = "fixture-storage"', 'disk_storage = "fixture-storage; rm"'),
    ('template_storage = "local"', 'template_storage = "-local"'),
    ('vm_hosts = {100, 149}', 'vm_hosts = {149, 100}'),                 # a low-high pair
    ('vm_hosts = {100, 149}', 'vm_hosts = {100}'),                      # exactly two numbers
    ('vm_hosts = {100, 149}', 'vm_hosts = {"100", 149}'),               # host numbers are integers
    ('vm_hosts = {100, 149}', 'vm_hosts = {99, 254}'),                  # not the network/broadcast address
    ('vm_hosts = {100, 149}', 'vm_hosts = {20, 40}'),                   # the two ranges never overlap
    ('database_hosts = {20, 99}', 'database_hosts = {1, 99}'),          # never the gateway or network
    ('nameservers = {"1.1.1.1", "9.9.9.9"}', 'nameservers = {}'),       # at least one resolver
    ('nameservers = {"1.1.1.1", "9.9.9.9"}', 'nameservers = {"dns.example"}'),
    ('nameservers = {"1.1.1.1", "9.9.9.9"}', 'nameservers = {"1.1.1.1", "1.1.1.1"}'),
    ('nameservers = {"1.1.1.1", "9.9.9.9"}', 'nameservers = "1.1.1.1"'),
    ('gateway = "10.250.0.1",', 'gateway = "10.250.0.1", extra = true,'),  # unknown keys are refused
    ('gateway = "10.250.0.1",', ''),                                    # every part is required
])
def test_malformed_guest_placement_is_refused(install, old, new):
    assert BLOCK.count(old) >= 1
    install(block=BLOCK.replace(old, new, 1))
    with pytest.raises(LuaAdapterError):
        profile.guest_policy()
