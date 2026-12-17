"""The specialist-call constraint switch is on by default and reaches the live hub runtime (17 Dec 2026)."""
from config import ModelProfileSettings, Settings
from subagents.hub import build_hub


def _settings(tmp_path, **overrides):
    return Settings(
        _env_file=None,
        asset_backend="mock",
        knowledge_backend="mock",
        agents_dir=tmp_path,
        model_profiles={"hub-main": ModelProfileSettings(backend="ministral", model_path=tmp_path)},
        **overrides,
    )


def _hub(tmp_path, monkeypatch, settings):
    import subagents.hub as hub_module

    monkeypatch.setattr(hub_module, "load_agent_directory", lambda _directory: [])

    class Models:
        def exists(self, _key):
            return True

        def model_profile(self, key):
            return settings.require_model_profile(key)

    return build_hub(settings=settings, model_manager=Models(), inference=object(), tool_gateway=object())


def test_the_specialist_constraint_defaults_on_and_can_be_switched_off(tmp_path):
    assert _settings(tmp_path).hub_specialist_constraint is True
    assert _settings(tmp_path, hub_specialist_constraint=False).hub_specialist_constraint is False


def test_the_environment_can_turn_the_specialist_constraint_off(tmp_path, monkeypatch):
    monkeypatch.setenv("HUB_SPECIALIST_CONSTRAINT", "false")
    assert _settings(tmp_path).hub_specialist_constraint is False


def test_the_hub_passes_the_specialist_constraint_switch_to_its_runtime(tmp_path, monkeypatch):
    assert _hub(tmp_path, monkeypatch, _settings(tmp_path)).runtime.specialist_constraint is True
    assert _hub(
        tmp_path, monkeypatch, _settings(tmp_path, hub_specialist_constraint=False),
    ).runtime.specialist_constraint is False
