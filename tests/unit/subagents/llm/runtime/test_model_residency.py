import pytest

import subagents.llm.runtime.model_manager as model_manager_module

from config import (
    ModelProfileSettings,
    Settings,
)

from subagents.llm.runtime.base import (
    LLMBackend,
)

from subagents.llm.runtime.model_manager import (
    ModelManager,
)

from subagents.llm.runtime.residency import (
    ModelResidencyController,
)


class FakeBackend(
    LLMBackend
):
    def __init__(
        self,
        name: str,
    ) -> None:
        self.name = name
        self.closed = False

    def generate(
        self,
        messages,
        max_new_tokens=256,
    ) -> str:
        return self.name

    def close(
        self,
    ) -> None:
        self.closed = True


def _profile(
    tmp_path,
    backend: str,
):
    path = (
        tmp_path
        / backend
    )

    path.mkdir(
        exist_ok=True,
    )

    return (
        ModelProfileSettings(
            backend="hf-causal",
            model_path=path,
            quantization="none",
            model_dtype="float32",
            compute_dtype="float32",
            device_map="cpu",
        )
    )


def test_residency_controller_uses_lru_and_never_selects_pinned():
    residency = (
        ModelResidencyController(
            max_loaded_models=2,
            pinned_model_keys=[
                "hub-main",
            ],
        )
    )

    residency.touch(
        "hub-main"
    )
    residency.touch(
        "account-func"
    )

    victims = (
        residency.plan_load(
            target_model_key=(
                "jira-func"
            ),
            loaded_model_keys=[
                "hub-main",
                "account-func",
            ],
        )
    )

    assert victims == [
        "account-func",
    ]


def test_residency_fails_closed_when_only_pinned_models_can_be_evicted():
    residency = (
        ModelResidencyController(
            max_loaded_models=1,
            pinned_model_keys=[
                "hub-main",
            ],
        )
    )

    with pytest.raises(
        RuntimeError,
        match="pinned models",
    ):
        residency.plan_load(
            target_model_key=(
                "jira-func"
            ),
            loaded_model_keys=[
                "hub-main",
            ],
        )


def test_model_manager_keeps_hub_and_evicts_previous_specialist(
    monkeypatch,
    tmp_path,
):
    built: list[
        FakeBackend
    ] = []

    def fake_build(
        profile,
    ):
        backend = (
            FakeBackend(
                profile.model_path.name
            )
        )

        built.append(
            backend
        )

        return backend

    monkeypatch.setattr(
        model_manager_module,
        "build_model_backend",
        fake_build,
    )

    settings = (
        Settings(
            _env_file=None,
            model_max_loaded_models=2,
            model_pinned_keys=[
                "hub-main",
            ],
            model_profiles={
                "hub-main":
                    _profile(
                        tmp_path,
                        "hub-main",
                    ),

                "account-func":
                    _profile(
                        tmp_path,
                        "account-func",
                    ),

                "jira-func":
                    _profile(
                        tmp_path,
                        "jira-func",
                    ),
            },
        )
    )

    manager = (
        ModelManager(
            settings=settings,
        )
    )

    hub = manager.load(
        "hub-main"
    )

    account = manager.load(
        "account-func"
    )

    assert set(
        manager.list_loaded_models()
    ) == {
        "hub-main",
        "account-func",
    }

    jira = manager.load(
        "jira-func"
    )

    assert hub.closed is False
    assert account.closed is True
    assert jira.closed is False

    assert set(
        manager.list_loaded_models()
    ) == {
        "hub-main",
        "jira-func",
    }

    snapshot = (
        manager
        .residency_snapshot()
    )

    assert (
        snapshot.max_loaded_models
        == 2
    )

    assert (
        snapshot.pinned_models
        == (
            "hub-main",
        )
    )


def test_model_manager_lru_refreshes_when_loaded_model_is_reused(
    monkeypatch,
    tmp_path,
):
    def fake_build(
        profile,
    ):
        return (
            FakeBackend(
                profile.model_path.name
            )
        )

    monkeypatch.setattr(
        model_manager_module,
        "build_model_backend",
        fake_build,
    )

    settings = (
        Settings(
            _env_file=None,
            model_max_loaded_models=2,
            model_pinned_keys=[],
            model_profiles={
                "first":
                    _profile(
                        tmp_path,
                        "first",
                    ),

                "second":
                    _profile(
                        tmp_path,
                        "second",
                    ),

                "third":
                    _profile(
                        tmp_path,
                        "third",
                    ),
            },
        )
    )

    manager = (
        ModelManager(
            settings=settings,
        )
    )

    first = manager.load(
        "first"
    )
    second = manager.load(
        "second"
    )

    # first is now the most recently used resident.
    assert (
        manager.load(
            "first"
        )
        is first
    )

    manager.load(
        "third"
    )

    assert first.closed is False
    assert second.closed is True

    assert set(
        manager.list_loaded_models()
    ) == {
        "first",
        "third",
    }



def test_model_manager_can_evict_unpinned_hub_on_single_model_deployment(
    monkeypatch,
    tmp_path,
):
    """
    Constrained deployments may keep only one large model resident.

    The Hub participates in ordinary LRU residency when model_pin_hub
    is false.

    No model identity or specialist name receives a special eviction
    branch.
    """

    def fake_build(
        profile,
    ):
        return (
            FakeBackend(
                profile.model_path.name
            )
        )

    monkeypatch.setattr(
        model_manager_module,
        "build_model_backend",
        fake_build,
    )

    settings = (
        Settings(
            _env_file=None,

            hub_model_key=(
                "hub-main"
            ),

            model_max_loaded_models=1,

            model_pin_hub=False,

            model_pinned_keys=[],

            model_profiles={
                "hub-main":
                    _profile(
                        tmp_path,
                        "hub-main",
                    ),

                "developer-worker":
                    _profile(
                        tmp_path,
                        "developer-worker",
                    ),
            },
        )
    )

    manager = (
        ModelManager(
            settings=settings,
        )
    )

    hub = (
        manager.load(
            "hub-main"
        )
    )

    assert (
        manager.list_loaded_models()
        == [
            "hub-main",
        ]
    )

    worker = (
        manager.load(
            "developer-worker"
        )
    )

    assert (
        hub.closed
        is True
    )

    assert (
        worker.closed
        is False
    )

    assert (
        manager.list_loaded_models()
        == [
            "developer-worker",
        ]
    )

    snapshot = (
        manager
        .residency_snapshot()
    )

    assert (
        snapshot.max_loaded_models
        == 1
    )

    assert (
        snapshot.pinned_models
        == ()
    )

    # Loading the Hub again reverses residency using the exact same
    # generic mechanism.
    hub_again = (
        manager.load(
            "hub-main"
        )
    )

    assert (
        worker.closed
        is True
    )

    assert (
        hub_again.closed
        is False
    )

    assert (
        manager.list_loaded_models()
        == [
            "hub-main",
        ]
    )


def _single_model_settings(tmp_path, **overrides):
    values = dict(
        _env_file=None,
        hub_model_key="hub-main",
        model_max_loaded_models=2,
        model_pin_hub=False,
        model_pinned_keys=[],
        model_profiles={
            "hub-main": _profile(tmp_path, "hub-main"),
            "qwen3-0.6b": _profile(tmp_path, "qwen3-0.6b"),
            "jira-func": _profile(tmp_path, "jira-func"),
        },
    )
    values.update(overrides)
    return Settings(**values)


def test_the_hub_generates_alone_when_the_single_model_rule_is_on(monkeypatch, tmp_path):
    """Owner, 8 Dec 2026: "strictly one model in VRAM at a time" for the 3B hub on the 6 GB GPU. Measured live
    (tmp/hermes/hub_with_secondary.py): long-prompt hub generations ran below 1 tok/s in 7.7% of cases alone and in
    29.2% while a second model (mostly qwen3-0.6b) stayed resident. With the rule on, the hub's generation unloads
    every other resident backend first; a specialist still loads beside the hub (residency limit unchanged), so the
    shared-base switches and the hub's own residency stay as they are."""
    monkeypatch.setattr(model_manager_module, "build_model_backend",
                        lambda profile: FakeBackend(profile.model_path.name))
    manager = ModelManager(settings=_single_model_settings(tmp_path, model_hub_generates_alone=True))
    hub = manager.load("hub-main")
    small = manager.load("qwen3-0.6b")
    assert set(manager.list_loaded_models()) == {"hub-main", "qwen3-0.6b"}

    assert manager.generate("hub-main", [{"role": "user", "content": "route"}], max_new_tokens=8) == "hub-main"
    assert small.closed is True and hub.closed is False
    assert manager.list_loaded_models() == ["hub-main"]

    # A specialist generation is not affected: it may run beside the resident hub.
    manager.load("qwen3-0.6b")
    assert manager.generate("qwen3-0.6b", [{"role": "user", "content": "x"}], max_new_tokens=8) == "qwen3-0.6b"
    assert set(manager.list_loaded_models()) == {"hub-main", "qwen3-0.6b"}


def test_the_single_model_rule_is_off_by_default_and_nothing_is_unloaded(monkeypatch, tmp_path):
    monkeypatch.setattr(model_manager_module, "build_model_backend",
                        lambda profile: FakeBackend(profile.model_path.name))
    manager = ModelManager(settings=_single_model_settings(tmp_path))
    manager.load("hub-main")
    small = manager.load("qwen3-0.6b")
    manager.generate("hub-main", [{"role": "user", "content": "route"}], max_new_tokens=8)
    assert small.closed is False
    assert set(manager.list_loaded_models()) == {"hub-main", "qwen3-0.6b"}


def test_a_pinned_model_is_never_unloaded_for_the_hub(monkeypatch, tmp_path):
    monkeypatch.setattr(model_manager_module, "build_model_backend",
                        lambda profile: FakeBackend(profile.model_path.name))
    manager = ModelManager(settings=_single_model_settings(
        tmp_path, model_hub_generates_alone=True, model_pinned_keys=["jira-func"]))
    manager.load("hub-main")
    pinned = manager.load("jira-func")
    manager.generate_observed("hub-main", [{"role": "user", "content": "route"}], max_new_tokens=8)
    assert pinned.closed is False
    assert set(manager.list_loaded_models()) == {"hub-main", "jira-func"}
