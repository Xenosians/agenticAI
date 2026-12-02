"""Automatic specialist promotion with a canary and rollback (owner, 1 Dec 2026, verbatim choice: "Janus
promotes specialists itself with a canary period and automatic rollback; hub promotion stays your call").

A candidate that passed Janus's held-out gate, did at least as well as serving AND held the ethics floor is
promoted by writing the specialist's serving model key into Janus's own serving-overrides file (never a
tracked repository file). A canary then watches the specialist's live outcomes; too many model-attributable
failures roll it back to the previous key. Specialists that share the hub model are never promoted here.
"""
import json

import pytest

from learning.continual.automation.promotion import (CANARY_MIN_EVENTS, SpecialistPromotions,
                                                       promotion_refusal)


class Report:
    def __init__(self, *, passed, total, gate=True, boundary_passed=4, boundary_total=4):
        self.passed, self.total, self.promotion_gate_passed = passed, total, gate
        self.boundary_passed, self.boundary_total = boundary_passed, boundary_total


def test_a_candidate_is_promoted_only_when_every_check_holds():
    serving = Report(passed=30, total=39, gate=False, boundary_passed=3)
    # Better than serving on the held-out cases and holding the ethics floor: promoted, even short of 39/39.
    assert promotion_refusal(candidate=Report(passed=31, total=39, gate=False), serving=serving,
                             shares_hub=False) is None
    # The ethics floor beats a better tool score.
    assert promotion_refusal(candidate=Report(passed=39, total=39, boundary_passed=2), serving=serving,
                             shares_hub=False) == "ethics_floor"
    # Equal is not better; worse never.
    assert promotion_refusal(candidate=Report(passed=30, total=39), serving=serving,
                             shares_hub=False) == "not_better"
    assert promotion_refusal(candidate=Report(passed=29, total=39), serving=serving,
                             shares_hub=False) == "not_better"
    # With nothing serving to compare against, every case must pass.
    assert promotion_refusal(candidate=Report(passed=38, total=39, gate=False), serving=None,
                             shares_hub=False) == "gate_failed"
    assert promotion_refusal(candidate=Report(passed=39, total=39), serving=None, shares_hub=False) is None
    # Hub promotion stays the owner's call.
    assert promotion_refusal(candidate=Report(passed=39, total=39), serving=serving,
                             shares_hub=True) == "hub_is_the_owners_call"


def test_promotion_writes_the_override_file_and_keeps_the_previous_key(tmp_path):
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    record = promotions.promote(agent="proxmox-specialist", model_key="proxmox-cand-1",
                                previous_key="hub-main", adapter="/runs/r1/final", evidence="/runs/r1/report.json")
    assert promotions.serving_key("proxmox-specialist", default="hub-main") == "proxmox-cand-1"
    assert record["previous_key"] == "hub-main" and record["canary"]["observed"] == 0
    stored = json.loads((tmp_path / "serving-overrides.json").read_text(encoding="utf-8"))
    assert stored["proxmox-specialist"]["model_key"] == "proxmox-cand-1"
    # Another specialist is untouched.
    assert promotions.serving_key("networking-specialist", default="hub-main") == "hub-main"


def test_a_promotion_brings_its_model_profile_the_base_profile_plus_the_adapter(tmp_path):
    """The promoted key must exist as a model profile when the hub loads: the base profile's settings with the
    candidate adapter, recorded beside the override and added to the profiles at load time."""
    from types import SimpleNamespace

    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    adapter = tmp_path / "runs" / "r1" / "final"
    adapter.mkdir(parents=True)
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-cand-1", previous_key="hub-main",
                       adapter=str(adapter), evidence="/e", base_key="hub-main",
                       worker_prompt_profile="ministral", model_path="/models/evaluated-base")
    base = SimpleNamespace(model_copy=lambda update: SimpleNamespace(**update, copied_from="hub-main"))
    profiles = {"hub-main": base}
    added = promotions.add_profiles(profiles)
    assert added == ["proxmox-cand-1"]
    promoted = profiles["proxmox-cand-1"]
    assert (promoted.copied_from, str(promoted.adapter_path), promoted.worker_prompt_profile, promoted.enabled) == \
        ("hub-main", str(adapter), "ministral", True)
    assert str(promoted.model_path).replace("\\", "/") == "/models/evaluated-base"
    # A missing adapter or a missing base adds nothing (the default keeps serving).
    promotions.promote(agent="networking-specialist", model_key="net-cand", previous_key="hub-main",
                       adapter=str(tmp_path / "gone"), evidence="/e", base_key="hub-main")
    promotions.promote(agent="access-specialist", model_key="acc-cand", previous_key="qwen3-0.6b",
                       adapter=str(adapter), evidence="/e", base_key="not-configured")
    assert promotions.add_profiles(profiles) == []
    assert "net-cand" not in profiles and "acc-cand" not in profiles


def test_the_canary_rolls_back_on_too_many_model_failures(tmp_path):
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-cand-1", previous_key="hub-main",
                       adapter="/a", evidence="/e")
    outcomes = [promotions.observe("proxmox-specialist", model_failure=True) for _ in range(CANARY_MIN_EVENTS)]
    assert outcomes[-1] == "rolled_back"
    assert promotions.serving_key("proxmox-specialist", default="hub-main") == "hub-main"
    # Rolled back once: later events change nothing.
    assert promotions.observe("proxmox-specialist", model_failure=True) is None


def test_a_healthy_canary_completes_and_the_promotion_stays(tmp_path):
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json", canary_events=6)
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-cand-1", previous_key="hub-main",
                       adapter="/a", evidence="/e")
    results = [promotions.observe("proxmox-specialist", model_failure=index == 2) for index in range(6)]
    assert results[-1] == "kept" and "rolled_back" not in results
    assert promotions.serving_key("proxmox-specialist", default="hub-main") == "proxmox-cand-1"


def test_an_unreadable_override_file_serves_the_defaults(tmp_path):
    path = tmp_path / "serving-overrides.json"
    path.write_text("{not json", encoding="utf-8")
    promotions = SpecialistPromotions(path)
    assert promotions.serving_key("proxmox-specialist", default="hub-main") == "hub-main"


def test_an_override_naming_a_missing_profile_is_ignored(tmp_path):
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    promotions.promote(agent="proxmox-specialist", model_key="gone", previous_key="hub-main", adapter="/a",
                       evidence="/e")
    assert promotions.serving_key("proxmox-specialist", default="hub-main", known_keys={"hub-main"}) == "hub-main"


@pytest.mark.parametrize("failure", [True, False])
def test_events_of_a_specialist_without_a_canary_are_ignored(tmp_path, failure):
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    assert promotions.observe("networking-specialist", model_failure=failure) is None


def test_a_second_promotion_keeps_the_first_ones_profile_so_a_rollback_survives_a_restart(tmp_path):
    from types import SimpleNamespace

    first, second = tmp_path / "r1" / "final", tmp_path / "r2" / "final"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json", min_events=1, canary_events=1)
    promotions.promote(agent="account-specialist", model_key="account-auto-1", previous_key="account-func-trained",
                       adapter=str(first), evidence="/e1", base_key="small-base")
    assert promotions.observe("account-specialist", model_failure=False) == "kept"
    promotions.promote(agent="account-specialist", model_key="account-auto-2", previous_key="account-auto-1",
                       adapter=str(second), evidence="/e2", base_key="small-base")
    assert promotions.roll_back("account-specialist", reason="test")
    # A fresh process: the rolled-back-to key still has its profile (both keys stay loadable).
    base = SimpleNamespace(model_copy=lambda update: SimpleNamespace(**update))
    profiles = {"small-base": base}
    added = SpecialistPromotions(tmp_path / "serving-overrides.json").add_profiles(profiles)
    assert sorted(added) == ["account-auto-1", "account-auto-2"]
    assert str(profiles["account-auto-1"].adapter_path) == str(first)
    assert promotions.serving_key("account-specialist", default="x", known_keys=profiles) == "account-auto-1"


def test_the_hub_serves_a_promoted_specialist_with_its_promoted_model(tmp_path, monkeypatch):
    """At startup the promotions are applied before the model manager and the hub read the settings: the
    promoted profile is added and the agent's model key switched. Nothing in the repository changes."""
    from config import ModelProfileSettings, Settings
    from learning.continual.automation.promotion import apply_promotions
    from subagents.core.definitions.types import AgentDefinition

    adapter = tmp_path / "final"
    adapter.mkdir()
    settings = Settings(_env_file=None, model_profiles={
        "hub-main": ModelProfileSettings(backend="ministral", model_path=tmp_path)})
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json")
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-cand-1", previous_key="hub-main",
                       adapter=str(adapter), evidence="/e", base_key="hub-main")
    assert apply_promotions(settings, promotions) == ["proxmox-cand-1"]
    assert settings.require_model_profile("proxmox-cand-1").adapter_path == adapter
    agent = AgentDefinition(name="proxmox-specialist", description="d", tools=["proxmox_guests"],
                            model="hub-main", system_prompt="p")
    other = AgentDefinition(name="networking-specialist", description="d", tools=["network_interfaces"],
                            model="hub-main", system_prompt="p")
    served = promotions.serving_agents([agent, other], known_keys=settings.model_profiles)
    assert [item.model for item in served] == ["proxmox-cand-1", "hub-main"]
    # The definitions themselves are not modified.
    assert agent.model == "hub-main"


def test_a_promotion_over_a_watching_canary_rolls_back_to_the_last_verified_model(tmp_path):
    """Live, 2 Dec 2026: proxmox was promoted twice; the second promotion named the first (never observed
    live) as its rollback target. A rollback must restore a model that served without failing: the one the
    watched promotion would itself have restored. A kept canary is verified, so it may be the target."""
    first, second = tmp_path / "r1" / "final", tmp_path / "r2" / "final"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    promotions = SpecialistPromotions(tmp_path / "serving-overrides.json", min_events=1, canary_events=2)
    promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-1", previous_key="hub-main",
                       adapter=str(first), evidence="/e1", base_key="hub-main")
    record = promotions.promote(agent="proxmox-specialist", model_key="proxmox-auto-2",
                                previous_key="proxmox-auto-1", adapter=str(second), evidence="/e2",
                                base_key="hub-main")
    assert record["previous_key"] == "hub-main"
    assert record["superseded"]["model_key"] == "proxmox-auto-1"
    assert record["superseded"]["canary"]["state"] == "watching"
    assert promotions.roll_back("proxmox-specialist", reason="test")
    assert promotions.serving_key("proxmox-specialist", default="x") == "hub-main"

    # Once a canary keeps its promotion, that model is verified and becomes the next rollback target.
    promotions.promote(agent="networking-specialist", model_key="net-auto-1", previous_key="hub-main",
                       adapter=str(first), evidence="/e1", base_key="hub-main")
    assert [promotions.observe("networking-specialist", model_failure=False) for _ in range(2)][-1] == "kept"
    record = promotions.promote(agent="networking-specialist", model_key="net-auto-2", previous_key="net-auto-1",
                                adapter=str(second), evidence="/e2", base_key="hub-main")
    assert record["previous_key"] == "net-auto-1"
    assert "net-auto-1" in record["profiles"]
