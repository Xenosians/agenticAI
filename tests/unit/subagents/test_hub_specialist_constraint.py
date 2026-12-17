"""The specialist-call constraint switch defaults off until it wins the fixed test set, and reaches the live hub
runtime (17 Dec 2026).

Measured on the Jira held-out set (40 cases, served jira-func-trained): 32/40 without the constraint, 29/40 with it.
It removed both invalid-JSON answers, but its name-first order made the trained model (which writes "arguments"
first) close six calls before an argument the user gave. Owner rule (15 Dec 2026): a decoding change switches on
only when it wins the fixed set.
"""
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


def test_the_specialist_constraint_defaults_off_until_it_wins_the_fixed_set(tmp_path):
    assert _settings(tmp_path).hub_specialist_constraint is False
    assert _settings(tmp_path, hub_specialist_constraint=True).hub_specialist_constraint is True


def test_the_environment_can_turn_the_specialist_constraint_on(tmp_path, monkeypatch):
    monkeypatch.setenv("HUB_SPECIALIST_CONSTRAINT", "true")
    assert _settings(tmp_path).hub_specialist_constraint is True


def test_the_hub_passes_the_specialist_constraint_switch_to_its_runtime(tmp_path, monkeypatch):
    assert _hub(tmp_path, monkeypatch, _settings(tmp_path)).runtime.specialist_constraint is False
    assert _hub(
        tmp_path, monkeypatch, _settings(tmp_path, hub_specialist_constraint=True),
    ).runtime.specialist_constraint is True
