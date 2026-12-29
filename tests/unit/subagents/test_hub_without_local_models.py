"""An installation without any local model still has its hub (provider-agnostic handoff, 4.3 and 14.1: "Start the
application without a local model"; owner, 29 Dec 2026: deploy everything to Coolify).

An empty MODEL_PROFILES says that this installation has no model of its own: every specialist is then served by the
user's connection. As soon as one profile is configured, a wrong or missing key is a mistake and is refused as before.
"""
import pytest

import subagents.hub as hub_module
from config import ModelProfileSettings, Settings
from subagents.core.definitions.loader import load_agent_directory
from subagents.llm.runtime.model_manager import ModelManager


@pytest.fixture(autouse=True)
def own_signatures(monkeypatch):
    from tools import runtime_schema

    # Building the hub captures executable signatures; keep them to this test.
    monkeypatch.setattr(runtime_schema, "_SCHEMAS", {})


def _settings(**overrides):
    return Settings(_env_file=None, directory_backend="mock", ticketing_backend="mock", asset_backend="mock",
                    knowledge_backend="mock", model_artifact_cache_enabled=False, **overrides)


def _build(settings):
    return hub_module.build_hub(settings=settings, model_manager=ModelManager(settings=settings), inference=object(),
                                tool_gateway=object(), hub_fallback=True)


def test_every_specialist_is_available_without_a_local_model():
    settings = _settings(model_profiles={})
    hub = _build(settings)
    expected = {agent.name for agent in hub_module.registered_agents(load_agent_directory(settings.agents_dir))}
    assert expected and {agent.name for agent in hub.router.registry.list_agents()} == expected
    # The prompt every connection already gets, and no second try on a hub model that does not exist.
    assert hub.router.router_prompt_profile == "compact"
    assert hub.runtime.fallback_model_key is None


def test_a_wrong_hub_key_is_still_refused_when_local_models_are_configured(tmp_path):
    settings = _settings(hub_model_key="another-hub",
                         model_profiles={"hub-main": ModelProfileSettings(backend="ministral", model_path=tmp_path)})
    with pytest.raises(RuntimeError, match="HUB_MODEL_KEY references"):
        _build(settings)


def test_a_specialist_without_its_profile_is_still_refused_when_local_models_are_configured(tmp_path):
    settings = _settings(model_profiles={"hub-main": ModelProfileSettings(backend="ministral", model_path=tmp_path)})
    with pytest.raises(RuntimeError, match="references model profile"):
        _build(settings)
