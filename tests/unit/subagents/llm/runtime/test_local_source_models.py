"""A saved local model from the model store or an allowed folder loads like an upload (owner direction 6 Dec 2026).

The runtime registers it under its own key: a store model with its store name and version, so the existing checked
fetch (every file's SHA-256 against the store's manifest) runs before it loads; a folder model with its folder.
Both are Transformers causal models in 4-bit with the compact worker prompt, as uploads are.
"""
from config import Settings
from subagents.llm.runtime.base import LLMBackend

import subagents.llm.runtime.model_manager as model_manager_module
from subagents.llm.runtime.model_manager import ModelManager


class FakeBackend(LLMBackend):
    def __init__(self, profile):
        self.profile = profile

    def generate(self, messages, max_new_tokens=256) -> str:
        return "ok"

    def close(self) -> None:
        pass


def manager(tmp_path, monkeypatch, prepared):
    built = []

    def fake_build(profile):
        built.append(profile)
        return FakeBackend(profile)

    monkeypatch.setattr(model_manager_module, "build_model_backend", fake_build)
    monkeypatch.setattr(ModelManager, "_prepare_profile_artifacts_locked",
                        lambda self, key: prepared.append((key, self.settings.model_profile(key))))
    monkeypatch.setenv("JANUS_MODEL_CACHE_ROOT", str(tmp_path / "cache"))
    settings = Settings(_env_file=None, model_profiles={})
    return ModelManager(settings=settings), built


def test_a_store_model_registers_its_pinned_store_artifact(tmp_path, monkeypatch):
    prepared = []
    runtime, built = manager(tmp_path, monkeypatch, prepared)
    key = runtime.register_user_model({"id": "a" * 32, "backend": "local", "source": "store",
                                       "model": "Qwen3-0.6B", "store_version": 2})
    assert key == "user-store-" + "a" * 32
    profile = runtime.settings.model_profile(key)
    assert (profile.backend, profile.model_store_name, profile.model_store_version) == ("hf-causal", "Qwen3-0.6B", 2)
    assert profile.quantization == "bnb4" and profile.worker_prompt_profile == "compact"
    # It lands in the server's model cache, not anywhere the request names: the store-pinned route resolves it.
    assert profile.model_path is None
    assert runtime.settings.model_store_cache_path("Qwen3-0.6B") == tmp_path / "cache" / "Qwen3-0.6B"
    (tmp_path / "cache" / "Qwen3-0.6B").mkdir(parents=True)
    runtime.load(key)
    assert prepared and prepared[0][0] == key
    assert built and built[0].model_path == tmp_path / "cache" / "Qwen3-0.6B"


def declared_bundle(tmp_path, monkeypatch, name="my-model"):
    import json

    root = tmp_path / "declared"
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}))
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"w")
    monkeypatch.setenv("LOCAL_MODEL_ROOTS", str(root))
    return folder


def test_a_folder_model_registers_its_folder(tmp_path, monkeypatch):
    prepared = []
    runtime, built = manager(tmp_path, monkeypatch, prepared)
    folder = declared_bundle(tmp_path, monkeypatch)
    key = runtime.register_user_model({"id": "b" * 32, "backend": "local", "source": "folder",
                                       "model": "my-model", "model_path": str(folder)})
    assert key == "user-folder-" + "b" * 32
    profile = runtime.settings.model_profile(key)
    assert profile.model_path == folder and profile.model_store_name is None
    runtime.load(key)
    assert built[0].model_path == folder


def test_an_upload_still_registers_as_before(tmp_path, monkeypatch):
    runtime, _ = manager(tmp_path, monkeypatch, [])
    folder = tmp_path / "upload"
    folder.mkdir()
    key = runtime.register_user_model({"id": "c" * 32, "backend": "uploaded", "model_path": str(folder)})
    assert key == "user-upload-" + "c" * 32
    assert runtime.settings.model_profile(key).model_path == folder


def test_registering_the_same_connection_twice_keeps_one_profile(tmp_path, monkeypatch):
    runtime, _ = manager(tmp_path, monkeypatch, [])
    row = {"id": "d" * 32, "backend": "local", "source": "store", "model": "Qwen3-0.6B", "store_version": 1}
    assert runtime.register_user_model(row) == runtime.register_user_model(row)
    # A connection re-pinned to another version gets that version, not the first one.
    repinned = runtime.register_user_model({**row, "store_version": 2})
    assert runtime.settings.model_profile(repinned).model_store_version == 2


def test_a_folder_no_longer_allowed_is_refused_when_it_loads(tmp_path, monkeypatch):
    """The operator can withdraw a folder: a saved folder connection stops loading once its root is undeclared."""
    import pytest

    runtime, built = manager(tmp_path, monkeypatch, [])
    folder = declared_bundle(tmp_path, monkeypatch)
    monkeypatch.setenv("LOCAL_MODEL_ROOTS", str(tmp_path / "some-other-root"))
    (tmp_path / "some-other-root").mkdir()
    with pytest.raises(ValueError, match="no longer allowed"):
        runtime.register_user_model({"id": "e" * 32, "backend": "local", "source": "folder", "model": "my-model",
                                     "model_path": str(folder)})
    assert built == []


def test_a_store_adapter_registers_on_its_pinned_store_base(tmp_path, monkeypatch):
    """Owner direction 8 Dec 2026: any model in the store can be chosen per agent. An adapter is served on the base
    it was trained on, both pinned to their store versions and checked before they load."""
    prepared = []
    runtime, built = manager(tmp_path, monkeypatch, prepared)
    key = runtime.register_user_model({"id": "f" * 32, "backend": "local", "source": "store", "store_kind": "adapter",
                                       "model": "runs/networking/networking-1", "store_version": 1,
                                       "base_model": "Qwen3-0.6B", "base_version": 2})
    profile = runtime.settings.model_profile(key)
    assert (profile.backend, profile.model_store_name, profile.model_store_version) == ("hf-causal", "Qwen3-0.6B", 2)
    assert (profile.adapter_store_name, profile.adapter_store_version) == ("runs/networking/networking-1", 1)


def test_a_store_model_the_operator_serves_uses_that_profiles_loader_and_base(tmp_path, monkeypatch):
    """Ministral 3 (the hub) needs the hub's own loader, not the generic one. A connection to the operator's served
    store model, or to an adapter on it, is that profile with the account's adapter: it shares the loaded base
    instead of loading a second copy."""
    from config.settings import ModelProfileSettings

    prepared = []
    runtime, built = manager(tmp_path, monkeypatch, prepared)
    runtime.settings.model_profiles["hub-main"] = ModelProfileSettings(
        backend="ministral", model_store_name="Ministral-3B", model_store_version=1, quantization="bnb4",
        router_prompt_profile="compact")
    adapter = runtime.register_user_model({"id": "1" * 32, "backend": "local", "source": "store",
                                           "store_kind": "adapter", "model": "runs/proxmox/proxmox-1",
                                           "store_version": 1, "base_model": "Ministral-3B", "base_version": 1})
    profile = runtime.settings.model_profile(adapter)
    assert (profile.backend, profile.quantization, profile.router_prompt_profile) == ("ministral", "bnb4", "compact")
    assert (profile.model_store_name, profile.adapter_store_name) == ("Ministral-3B", "runs/proxmox/proxmox-1")
    whole = runtime.register_user_model({"id": "2" * 32, "backend": "local", "source": "store", "store_kind": "model",
                                         "model": "Ministral-3B", "store_version": 1})
    assert runtime.settings.model_profile(whole).backend == "ministral"
    assert runtime.settings.model_profile(whole).adapter_store_name is None
    # Another version of the same model is not the served one: it takes the generic path.
    other = runtime.register_user_model({"id": "3" * 32, "backend": "local", "source": "store", "store_kind": "model",
                                         "model": "Ministral-3B", "store_version": 2})
    assert runtime.settings.model_profile(other).backend == "hf-causal"
