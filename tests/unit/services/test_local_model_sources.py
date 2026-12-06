"""A local model from any source (owner direction 6 Dec 2026: "if the user were to select local default in wich they can
set the path to the env or proxmox virtualization or any platform (modularity and agnostic) they should be able too").

A model connection of backend ``local`` names where its weights come from:
- ``profile``: an installed profile, as before (the default when no source is given);
- ``store``: a model in the operator's model store (an S3-compatible store; on the owner's machine the Proxmox Fedora
  store), named by its store name and pinned to a version, fetched into the server's model cache and checked file by
  file before it loads;
- ``folder``: a model folder on the AI server, only inside a folder the operator declared in ``LOCAL_MODEL_ROOTS``, with
  the same bundle checks as an upload.
A model server (Ollama, LM Studio, vLLM, llama.cpp, a guest on Proxmox) stays the HTTP connection.
No path, store name or address of this machine appears here: the tests make their own.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from services.extensions.service import ModelConnectionError, command, extension_store


def bundle(folder, *, auto_map=False):
    folder.mkdir(parents=True)
    config = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}
    if auto_map:
        config["auto_map"] = {"AutoModelForCausalLM": "modeling_evil.EvilModel"}
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


class FakeStore:
    """The operator's model store: names and versions it holds, nothing fetched here."""

    def __init__(self, models):
        self.models = models

    def list_models(self):
        return sorted(self.models)

    reads = 0

    def manifest(self, name, *, version=None):
        self.reads += 1
        versions = self.models.get(name, {})
        if not versions:
            return None
        chosen = version if version is not None else max(versions)
        files = versions.get(chosen)
        if files is None:
            return None
        return {"schema": "janus-model-store.v2", "model": name, "version": chosen,
                "files": {path: {"size": size, "sha256": "0" * 64} for path, size in files.items()}}


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    from services.extensions import local_sources

    monkeypatch.setenv("EXTENSION_STORAGE_ROOT", str(tmp_path / "extensions"))
    extension_store.cache_clear()
    local_sources.clear_catalog_cache()
    yield extension_store()
    extension_store.cache_clear()
    local_sources.clear_catalog_cache()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    root = tmp_path / "declared-models"
    root.mkdir()
    monkeypatch.setenv("LOCAL_MODEL_ROOTS", str(root))
    return root


@pytest.fixture
def model_store(monkeypatch):
    fake = FakeStore({"Qwen3-0.6B": {1: {"config.json": 10, "tokenizer_config.json": 5, "model.safetensors": 900},
                                     2: {"config.json": 10, "tokenizer_config.json": 5, "model.safetensors": 950}},
                      "profiles/networking-func-trained-adapter": {1: {"adapter_config.json": 3,
                                                                       "adapter_model.safetensors": 40}}})
    monkeypatch.setattr("services.extensions.local_sources.configured_store", lambda settings: fake)
    return fake


SETTINGS = SimpleNamespace(model_profiles={})


def save(payload, owner="alice"):
    return asyncio.run(command(owner, "model", payload, SETTINGS))


def refusal(payload, owner="alice"):
    with pytest.raises(ModelConnectionError) as caught:
        save(payload, owner)
    return caught.value.public_detail()


def test_a_store_model_is_saved_pinned_to_the_version_the_store_holds_now(model_store):
    saved = save({"name": "Qwen3 from Proxmox", "backend": "local", "source": "store", "model": "Qwen3-0.6B"})
    assert (saved["backend"], saved["source"], saved["model"], saved["store_version"]) == (
        "local", "store", "Qwen3-0.6B", 2)
    assert saved["state"] == "ready"
    # The server's cache path is never listed back.
    assert "model_path" not in saved
    stored = extension_store().get("alice", saved["id"])
    assert stored["store_version"] == 2


def test_a_store_model_can_be_pinned_to_an_older_version(model_store):
    saved = save({"name": "Qwen3 v1", "backend": "local", "source": "store", "model": "Qwen3-0.6B",
                  "store_version": 1})
    assert saved["store_version"] == 1


def test_a_store_model_must_be_a_whole_model_in_the_store(model_store):
    assert refusal({"name": "x", "backend": "local", "source": "store", "model": "Missing-7B"})["code"] == \
        "model_store_unknown"
    assert refusal({"name": "x", "backend": "local", "source": "store", "model": "Qwen3-0.6B",
                    "store_version": 9})["code"] == "model_store_unknown"
    # An adapter alone has no base to load.
    detail = refusal({"name": "x", "backend": "local", "source": "store",
                      "model": "profiles/networking-func-trained-adapter"})
    assert (detail["code"], detail["field"]) == ("model_store_not_a_model", "model")
    for bad in ("../etc", "a/../../b", "a b", "a/b/c/d/e"):
        detail = refusal({"name": "x", "backend": "local", "source": "store", "model": bad})
        assert (detail["code"], detail["field"]) == ("model_store_name", "model"), bad


def test_without_a_configured_store_the_store_source_says_so(monkeypatch):
    monkeypatch.setattr("services.extensions.local_sources.configured_store", lambda settings: None)
    detail = refusal({"name": "x", "backend": "local", "source": "store", "model": "Qwen3-0.6B"})
    assert (detail["code"], detail["field"]) == ("model_store_not_configured", "source")


def test_a_folder_model_inside_a_declared_root_is_saved(roots):
    folder = bundle(roots / "my-model")
    saved = save({"name": "My model", "backend": "local", "source": "folder", "model": str(folder)})
    assert (saved["backend"], saved["source"]) == ("local", "folder")
    assert "model_path" not in saved
    assert saved["model"] == "my-model"


def test_a_folder_outside_every_declared_root_is_refused_without_echoing_the_path(roots, tmp_path):
    outside = bundle(tmp_path / "elsewhere" / "model")
    detail = refusal({"name": "x", "backend": "local", "source": "folder", "model": str(outside)})
    assert (detail["code"], detail["field"]) == ("model_folder_not_allowed", "model")
    assert str(outside) not in detail["message"]
    # A path that walks out of a root, or a link out of it, is refused the same way.
    escape = refusal({"name": "x", "backend": "local", "source": "folder", "model": str(roots / ".." / "elsewhere")})
    assert escape["code"] == "model_folder_not_allowed"
    (roots / "link").symlink_to(outside, target_is_directory=True)
    assert refusal({"name": "x", "backend": "local", "source": "folder",
                    "model": str(roots / "link")})["code"] == "model_folder_not_allowed"


def test_a_folder_must_be_a_safe_model_bundle(roots):
    custom_code = bundle(roots / "custom", auto_map=True)
    detail = refusal({"name": "x", "backend": "local", "source": "folder", "model": str(custom_code)})
    assert (detail["code"], detail["field"]) == ("model_folder_invalid", "model")
    empty = roots / "empty"
    empty.mkdir()
    assert refusal({"name": "x", "backend": "local", "source": "folder", "model": str(empty)})["code"] == \
        "model_folder_invalid"


def test_without_declared_roots_the_folder_source_says_so(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCAL_MODEL_ROOTS", raising=False)
    folder = bundle(tmp_path / "m")
    detail = refusal({"name": "x", "backend": "local", "source": "folder", "model": str(folder)})
    assert (detail["code"], detail["field"]) == ("model_folder_not_configured", "source")


def test_an_unknown_source_is_refused():
    detail = refusal({"name": "x", "backend": "local", "source": "nfs", "model": "m"})
    assert (detail["code"], detail["field"]) == ("model_source", "source")


def test_the_catalog_tells_the_form_which_sources_this_server_offers(model_store, roots):
    from config.settings import Settings

    catalog = asyncio.run(command("alice", "list", {}, Settings(_env_file=None)))
    sources = {row["id"]: row for row in catalog["local_sources"]}
    assert sources["profile"]["available"] is True
    assert sources["store"]["available"] is True
    assert sources["folder"]["available"] is True
    # The store's whole models are offered by name and version; adapters and paths are not.
    offered = {(row["name"], row["version"]) for row in catalog["store_models"]}
    assert ("Qwen3-0.6B", 2) in offered
    assert all("adapter" not in name for name, _ in offered)
    assert all("/" not in json.dumps(row.get("path", "")) for row in catalog["local_sources"])


def test_checking_a_store_model_asks_the_store_and_says_when_it_loads(model_store):
    saved = save({"name": "Qwen3", "backend": "local", "source": "store", "model": "Qwen3-0.6B"})
    checked = asyncio.run(command("alice", "probe", {"id": saved["id"]}, SETTINGS))
    assert checked["state"] == "configured" and checked["probe_complete"] is False
    assert "Qwen3-0.6B" in checked["message"] and "version 2" in checked["message"]
    # The pinned version is gone from the store: the check says so instead of claiming it is fine.
    model_store.models["Qwen3-0.6B"].pop(2)
    gone = asyncio.run(command("alice", "probe", {"id": saved["id"]}, SETTINGS))
    assert gone["state"] == "unavailable" and "no such model or version" in gone["message"]


def test_checking_a_folder_model_rechecks_the_folder(roots):
    folder = bundle(roots / "mine")
    saved = save({"name": "Mine", "backend": "local", "source": "folder", "model": str(folder)})
    assert asyncio.run(command("alice", "probe", {"id": saved["id"]}, SETTINGS))["state"] == "configured"
    (folder / "config.json").unlink()
    checked = asyncio.run(command("alice", "probe", {"id": saved["id"]}, SETTINGS))
    assert checked["state"] == "unavailable" and str(folder) not in checked["message"]


def test_the_store_listing_is_read_once_per_five_minutes(model_store, monkeypatch):
    """The settings page lists the catalog often; the store (63 folders on the owner's machine) is asked at most
    once per five minutes for its models, while a save always reads the store's current manifest."""
    from services.extensions import local_sources

    clock = [1000.0]
    monkeypatch.setattr(local_sources.time, "monotonic", lambda: clock[0])
    first = local_sources.catalog(SETTINGS)
    reads = model_store.reads
    assert local_sources.catalog(SETTINGS) == first and model_store.reads == reads
    clock[0] += 301
    local_sources.catalog(SETTINGS)
    assert model_store.reads > reads
    before = model_store.reads
    save({"name": "Qwen3", "backend": "local", "source": "store", "model": "Qwen3-0.6B"})
    assert model_store.reads == before + 1


def test_an_unreachable_store_is_asked_again_soon(model_store, monkeypatch):
    """The store's guest may be stopped for a while (it yields its memory to CI): an unreachable answer is kept
    only briefly, so the form offers the store's models soon after the store is back (seen live 6 Dec 2026)."""
    from services.extensions import local_sources

    clock = [5000.0]
    monkeypatch.setattr(local_sources.time, "monotonic", lambda: clock[0])
    down = {"on": True}
    real_list = model_store.list_models

    def flaky():
        if down["on"]:
            raise OSError("store down")
        return real_list()

    model_store.list_models = flaky
    sources, models = local_sources.catalog(SETTINGS)
    assert models == [] and {row["id"]: row for row in sources}["store"]["state"] == "unavailable"
    down["on"] = False
    clock[0] += 31
    sources, models = local_sources.catalog(SETTINGS)
    assert ("Qwen3-0.6B", 2) in {(row["name"], row["version"]) for row in models}
