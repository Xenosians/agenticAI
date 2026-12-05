"""Automation tests never reach the machine they run on.

On the owner's machine the ci-build and Kali VM keys exist in ~/.config/janus-live, so a service built in a test
would build a real CI runner (git ls-remote to GitHub) and a real lab scanner (real lab leases). A test cycle then
waited on the network: under load that took longer than the idle window a test measures, and the result depended
on the machine (4 Dec 2026, full suite: test_specialist_training_waits_for_an_idle_machine failed once).

Every test here starts with no CI runner and no lab scanner, because the key paths point into the test's own
temporary directory. A test that needs one sets it explicitly (service.ci_runner = ...), or monkeypatches the key
paths to files it creates.
"""
import pytest

from learning.continual.automation import service as service_module


@pytest.fixture(autouse=True)
def no_real_lab_or_ci(tmp_path_factory, monkeypatch):
    keys = tmp_path_factory.mktemp("janus-live")
    monkeypatch.setattr(service_module, "CI_KEY", keys / "janus-vm_ed25519")
    monkeypatch.setattr(service_module, "CI_KNOWN_HOSTS", keys / "janus-ci-build_known_hosts")
    monkeypatch.setattr(service_module, "KALI_KNOWN_HOSTS", keys / "janus-pentest_known_hosts")
    # Nor the owner's Snyk credentials (a test that scans writes its own file there).
    monkeypatch.setattr(service_module, "SNYK_CREDENTIALS", keys / "snyk.json")
    # The owner's lab automation block of this machine's profile is not read either: off unless a test sets it.
    monkeypatch.setattr(service_module, "automation_policy", lambda: None)
    monkeypatch.delenv("CONTINUAL_SELF_LEARNING", raising=False)
    monkeypatch.delenv("CONTINUAL_SELF_LEARNING_OWNER", raising=False)
