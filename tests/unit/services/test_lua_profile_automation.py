"""The owner's personal lab automation is one block of the machine profile, off by default.

Owner, 4 Dec 2026 (answer ~13:45): "Move every machine value out of code into one 'operator automation' block of
your machine profile (lab network, VM ids, CI repos, Kali/scan targets, yield VM), with one explicit switch that's
off by default. Your live setup is unchanged. Enterprise deployments get none of it". The block is plain data the
host checks: VM ids are Proxmox ids, every address lies inside the declared private lab subnet, repositories are
owner/name, and Kali never scans itself.
"""
import hashlib

import pytest

from services.lua_adapters import profile
from services.lua_adapters.runtime import LuaAdapterError

BLOCK = """
    automation = {
      enabled = true,
      lab_subnet = "10.250.0.0/24",
      ci = {vmid = 102, host = "10.250.0.101", user = "ubuntu",
            repositories = {ai = "Example/agentic-ai", backend = "Example/agentic-backend"}},
      scans = {kali_vmid = 104, kali_host = "10.250.0.103", user = "kali",
               targets = {{vmid = 101, address = "10.250.0.100"}, {vmid = 102, address = "10.250.0.101"},
                          {vmid = 103, address = "10.250.0.102"}}},
      yields = {101},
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


def test_without_a_machine_profile_the_personal_automation_is_off(monkeypatch):
    for name in ("ITSM_LUA_ADAPTER_FILE", "ITSM_LUA_ADAPTER_SHA256", "ITSM_LINK_SECRETS_FILE"):
        monkeypatch.delenv(name, raising=False)
    assert profile.automation_policy() is None


def test_a_profile_without_the_block_or_with_the_switch_off_runs_no_personal_automation(install):
    install(block="")
    assert profile.automation_policy() is None
    install(block=BLOCK.replace("enabled = true", "enabled = false"))
    assert profile.automation_policy() is None
    install(block="automation = {},")
    assert profile.automation_policy() is None


def test_the_enabled_block_is_the_lab_this_machine_automates(install):
    install()
    assert profile.automation_policy() == {
        "lab_subnet": "10.250.0.0/24",
        "ci": {"vmid": 102, "host": "10.250.0.101", "user": "ubuntu",
               "repositories": {"ai": "Example/agentic-ai", "backend": "Example/agentic-backend"}},
        "scans": {"kali_vmid": 104, "kali_host": "10.250.0.103", "user": "kali",
                  "targets": {101: "10.250.0.100", 102: "10.250.0.101", 103: "10.250.0.102"}},
        "yields": (101,),
    }


def test_each_part_of_the_block_is_optional(install):
    install(block='automation = {enabled = true, lab_subnet = "10.250.0.0/24"},')
    assert profile.automation_policy() == {"lab_subnet": "10.250.0.0/24", "ci": None, "scans": None, "yields": ()}


def test_the_owner_may_say_how_often_the_lab_vms_run(install):
    """Owner, 29 Dec 2026: the lab VMs "can periodically turned on and off when needed like... per week"."""
    install(block=BLOCK.replace("enabled = true,", "enabled = true, every_days = 7,"))
    assert profile.automation_policy()["every_days"] == 7
    for wrong in ("0", "32", "1.5", '"7"', "true"):
        install(block=BLOCK.replace("enabled = true,", f"enabled = true, every_days = {wrong},"))
        with pytest.raises(LuaAdapterError):
            profile.automation_policy()


def test_the_block_is_not_a_settings_section(install):
    install()
    assert profile.settings_values() == {}


@pytest.mark.parametrize("old, new", [
    ('enabled = true', 'enabled = "yes"'),                                   # the switch is a boolean
    ('lab_subnet = "10.250.0.0/24"', 'lab_subnet = "8.8.8.0/24"'),             # a lab is a private network
    ('lab_subnet = "10.250.0.0/24"', 'lab_subnet = "10.250.0.1/24"'),           # an exact network
    ('lab_subnet = "10.250.0.0/24"', 'lab_subnet = "fd00::/64"'),              # IPv4 lab
    ('host = "10.250.0.101"', 'host = "192.168.1.10"'),                        # outside the lab subnet
    ('host = "10.250.0.101"', 'host = "10.250.0.255"'),                         # the subnet's broadcast address
    ('host = "10.250.0.101"', 'host = "ci.example.org"'),                      # an address, not a name
    ('vmid = 102, host', 'vmid = "102", host'),                               # VM ids are integers
    ('vmid = 102, host', 'vmid = 99, host'),                                  # Proxmox VM ids start at 100
    ('user = "ubuntu"', 'user = "ubuntu; rm -rf /"'),                         # a plain account name
    ('ai = "Example/agentic-ai"', 'ai = "https://github.com/Example/x"'),    # owner/name only
    ('ai = "Example/agentic-ai"', 'docs = "Example/agentic-ai"'),            # a suite Janus has
    ('kali_vmid = 104', 'kali_vmid = 101'),                                   # Kali never scans itself
    ('kali_host = "10.250.0.103"', 'kali_host = "10.250.0.100"'),
    ('{vmid = 103, address = "10.250.0.102"}', '{vmid = 103, address = "10.250.0.101"}'),   # one VM per address
    ('{vmid = 103, address = "10.250.0.102"}', '{vmid = 102, address = "10.250.0.102"}'),   # one address per VM
    ('{vmid = 102, address = "10.250.0.101"}', '{vmid = 102, address = "10.250.0.104"}'),   # CI VM's address agrees
    ('yields = {101}', 'yields = {"101"}'),
    ('yields = {101}', 'yields = {101, 101}'),
    ('yields = {101}', 'yield = {101}'),                                      # unknown keys are refused
    ('user = "kali"', 'user = "kali", ports = "1-65535"'),
])
def test_malformed_automation_values_are_refused(install, old, new):
    assert BLOCK.count(old) >= 1
    install(block=BLOCK.replace(old, new, 1))
    with pytest.raises(LuaAdapterError):
        profile.automation_policy()
