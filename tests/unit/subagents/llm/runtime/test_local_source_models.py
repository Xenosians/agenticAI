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
