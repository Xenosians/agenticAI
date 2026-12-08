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
    monkeypatch.setattr("services.extensions.local_sources.loadable_family", lambda store, manifest: True)
    monkeypatch.setattr("services.extensions.local_sources.adapter_base", lambda store, manifest: None)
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


def test_a_store_model_must_be_in_the_store_and_an_adapter_needs_its_base(model_store):
    assert refusal({"name": "x", "backend": "local", "source": "store", "model": "Missing-7B"})["code"] == \
        "model_store_unknown"
    assert refusal({"name": "x", "backend": "local", "source": "store", "model": "Qwen3-0.6B",
                    "store_version": 9})["code"] == "model_store_unknown"
    # An adapter whose base model is not in the store has nothing to load on.
    detail = refusal({"name": "x", "backend": "local", "source": "store",
                      "model": "profiles/networking-func-trained-adapter"})
    assert (detail["code"], detail["field"]) == ("model_store_base_missing", "model")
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
    sources, models, _index = local_sources.catalog(SETTINGS)
    assert models == [] and {row["id"]: row for row in sources}["store"]["state"] == "unavailable"
    down["on"] = False
    clock[0] += 31
    sources, models, _index = local_sources.catalog(SETTINGS)
    assert ("Qwen3-0.6B", 2) in {(row["name"], row["version"]) for row in models}


# ---- every store entry, for the searchable picker (owner, 8 Dec 2026: "list the entire local model that's available
# inside of proxmox (for individual selection as well, per agents)") ---------------------------------------------

class FullStore(FakeStore):
    """A store like the owner's: whole models, adapters naming their base, a leftover run folder and a probe."""

    def __init__(self):
        super().__init__({
            "Qwen3-0.6B": {1: {"config.json": 10, "tokenizer_config.json": 5, "model.safetensors": 900}},
            "Ministral-3B": {1: {"config.json": 12, "tokenizer_config.json": 5, "model.safetensors": 7000}},
            "runs/networking/networking-1": {1: {"adapter_config.json": 3, "adapter_model.safetensors": 40}},
            "runs/proxmox/proxmox-1": {1: {"adapter_config.json": 3, "adapter_model.safetensors": 40}},
            "runs/orphan/orphan-1": {1: {"adapter_config.json": 3, "adapter_model.safetensors": 40}},
            "Legacy-SFT": {1: {"latest-training.json": 2, "runs/1/adapter/adapter_config.json": 3}},
            "probes/transfer": {1: {"probe.bin": 1}},
        })
        # Where each adapter says its base was: a folder, a Hugging Face cache snapshot, a job folder.
        self.bases = {"runs/networking/networking-1": "/models/Qwen3-0.6B",
                      "runs/proxmox/proxmox-1": "/cache/models--org--Ministral-3B/snapshots/abc123",
                      "runs/orphan/orphan-1": "/kaggle/working/jobs/orphan-1/base"}


@pytest.fixture
def full_store(monkeypatch):
    fake = FullStore()
    monkeypatch.setattr("services.extensions.local_sources.configured_store", lambda settings: fake)
    monkeypatch.setattr("services.extensions.local_sources.adapter_base",
                        lambda store, manifest: fake.bases.get(manifest["model"]))
    # The generic store loader cannot load this family (Ministral 3 needs the hub's own loader).
    monkeypatch.setattr("services.extensions.local_sources.loadable_family",
                        lambda store, manifest: manifest["model"] != "Ministral-3B")
    return fake


def test_the_store_index_lists_every_entry_with_its_kind_and_whether_it_can_load(full_store):
    from services.extensions import local_sources

    state, entries = local_sources.store_index(SETTINGS)
    assert state == "ready"
    rows = {row["name"]: row for row in entries}
    assert set(rows) == set(full_store.models)
    assert rows["Qwen3-0.6B"]["kind"] == "model" and rows["Qwen3-0.6B"]["loadable"] is True
    assert rows["Qwen3-0.6B"]["bytes"] == 915 and rows["Qwen3-0.6B"]["version"] == 1
    # An adapter names the store model it extends, and loads when that base loads here.
    assert rows["runs/networking/networking-1"] == {
        "name": "runs/networking/networking-1", "kind": "adapter", "version": 1, "bytes": 43,
        "base": "Qwen3-0.6B", "group": "runs", "loadable": True, "reason": None, "shared_with": None}
    # The base is found from a Hugging Face cache path too; it is in the store but cannot load here.
    assert rows["Ministral-3B"]["loadable"] is False and rows["Ministral-3B"]["reason"] == "family_not_supported"
    assert rows["runs/proxmox/proxmox-1"]["base"] == "Ministral-3B"
    assert (rows["runs/proxmox/proxmox-1"]["loadable"], rows["runs/proxmox/proxmox-1"]["reason"]) == (
        False, "base_not_loadable")
    assert (rows["runs/orphan/orphan-1"]["base"], rows["runs/orphan/orphan-1"]["reason"]) == (None, "base_not_in_store")
    assert rows["Legacy-SFT"]["kind"] == "other" and rows["Legacy-SFT"]["reason"] == "not_a_model"
    assert rows["probes/transfer"]["kind"] == "other" and rows["probes/transfer"]["loadable"] is False
    # Names and numbers only: no path, address or key ever leaves.
    assert "/kaggle" not in json.dumps(entries) and "/cache" not in json.dumps(entries)


def test_a_store_model_the_operator_already_serves_loads_through_that_profile(full_store):
    """The operator's profile for Ministral (the hub) loads it with the hub's own loader; a store connection for it,
    or for an adapter on it, is served on that profile's loaded base instead of being refused."""
    from services.extensions import local_sources

    hub = SimpleNamespace(enabled=True, model_store_name="Ministral-3B", model_store_version=1,
                          adapter_path=None, adapter_store_name=None)
    tuned = SimpleNamespace(enabled=True, model_store_name="Ministral-3B", model_store_version=1,
                            adapter_path=None, adapter_store_name="runs/x")
    settings = SimpleNamespace(model_profiles={"hub-main": hub, "developer-tuned": tuned, "user-store-1": hub})
    _state, entries = local_sources.store_index(settings)
    rows = {row["name"]: row for row in entries}
    assert (rows["Ministral-3B"]["loadable"], rows["Ministral-3B"]["shared_with"]) == (True, "hub-main")
    assert (rows["runs/proxmox/proxmox-1"]["loadable"], rows["runs/proxmox/proxmox-1"]["shared_with"]) == (
        True, "hub-main")
    saved = asyncio.run(command("alice", "model", {"name": "Proxmox tuned", "backend": "local", "source": "store",
                                                   "model": "runs/proxmox/proxmox-1"}, settings))
    assert (saved["store_kind"], saved["base_model"], saved["base_version"]) == ("adapter", "Ministral-3B", 1)


def test_the_catalog_carries_the_store_index_beside_the_loadable_whole_models(full_store):
    from config.settings import Settings

    catalog = asyncio.run(command("alice", "list", {}, Settings(_env_file=None)))
    names = {row["name"] for row in catalog["store_index"]}
    assert "runs/networking/networking-1" in names and "probes/transfer" in names
    # The older field lists only whole models this server can load (existing clients).
    assert {row["name"] for row in catalog["store_models"]} == {"Qwen3-0.6B"}


def test_a_store_adapter_is_saved_with_its_base_and_both_versions_pinned(full_store):
    saved = save({"name": "Networking tuned", "backend": "local", "source": "store",
                  "model": "runs/networking/networking-1"})
    assert saved["model"] == "runs/networking/networking-1" and saved["store_kind"] == "adapter"
    assert (saved["base_model"], saved["base_version"], saved["store_version"]) == ("Qwen3-0.6B", 1, 1)
    assert saved["state"] == "ready"
    checked = asyncio.run(command("alice", "probe", {"id": saved["id"]}, SETTINGS))
    assert checked["state"] == "configured" and "adapter on Qwen3-0.6B version 1" in checked["message"]


def test_a_store_entry_that_cannot_load_is_refused_with_its_reason(full_store):
    detail = refusal({"name": "x", "backend": "local", "source": "store", "model": "Ministral-3B"})
    assert (detail["code"], detail["field"]) == ("model_store_not_loadable", "model")
    detail = refusal({"name": "x", "backend": "local", "source": "store", "model": "runs/proxmox/proxmox-1"})
    assert (detail["code"], detail["field"]) == ("model_store_base_not_loadable", "model")
    detail = refusal({"name": "x", "backend": "local", "source": "store", "model": "runs/orphan/orphan-1"})
    assert (detail["code"], detail["field"]) == ("model_store_base_missing", "model")
    for other in ("probes/transfer", "Legacy-SFT"):
        detail = refusal({"name": "x", "backend": "local", "source": "store", "model": other})
        assert (detail["code"], detail["field"]) == ("model_store_not_a_model", "model"), other


class BlobStore:
    """Manifests whose small files are really read (content-addressed, as in the operator's store)."""

    def __init__(self, files):
        self.blobs = {f"{index:064x}": data for index, data in enumerate(files.values(), start=1)}
        self.entries = {name: {"size": len(data), "sha256": f"{index:064x}"}
                        for index, (name, data) in enumerate(files.items(), start=1)}
        self.reads = 0

    def read_file(self, manifest, relative, *, limit=1_000_000):
        self.reads += 1
        entry = manifest["files"].get(relative)
        return self.blobs.get(entry["sha256"]) if entry else None


def test_an_adapters_base_and_a_models_family_are_read_from_the_store_once():
    from services.extensions import local_sources

    store = BlobStore({"adapter_config.json": json.dumps({"base_model_name_or_path": "C:\\models\\Qwen3-0.6B"}).encode(),
                       "config.json": json.dumps({"model_type": "qwen3"}).encode(),
                       "other/config.json": json.dumps({"model_type": "mistral3"}).encode()})
    adapter = {"model": "a", "files": {"adapter_config.json": store.entries["adapter_config.json"]}}
    qwen = {"model": "q", "files": {"config.json": store.entries["config.json"]}}
    ministral = {"model": "m", "files": {"config.json": store.entries["other/config.json"]}}
    assert local_sources.adapter_base(store, adapter) == "C:\\models\\Qwen3-0.6B"
    assert local_sources.loadable_family(store, qwen) is True
    assert local_sources.loadable_family(store, ministral) is False
    reads = store.reads
    # Content-addressed: the same file is never read twice.
    assert local_sources.adapter_base(store, adapter) == "C:\\models\\Qwen3-0.6B"
    assert local_sources.loadable_family(store, qwen) is True and store.reads == reads


def test_an_adapters_base_reference_maps_to_a_store_name():
    from services.extensions.local_sources import _base_in_store

    models = {"Ministral-3-3B-Instruct-2512-BF16", "qwen2.5-0.5b-funccall", "Qwen2.5-0.5B-Instruct"}
    assert _base_in_store("/home/u/.cache/huggingface/hub/models--mistralai--Ministral-3-3B-Instruct-2512-BF16/"
                          "snapshots/b6d637bef2393152b3da2b2fde72eecdee30557e", models) == \
        "Ministral-3-3B-Instruct-2512-BF16"
    assert _base_in_store("C:\\project\\models\\Qwen2.5-0.5B-Instruct", models) == "Qwen2.5-0.5B-Instruct"
    assert _base_in_store("qwen2.5-0.5b-funccall", models) == "qwen2.5-0.5b-funccall"
    assert _base_in_store("/kaggle/working/access/jobs/access-1/base", models) is None
    assert _base_in_store(None, models) is None and _base_in_store("", models) is None


def test_a_specialist_is_given_a_store_model_in_one_step(full_store, monkeypatch):
    """Per-agent choice from the whole store (owner, 8 Dec 2026): the server saves the store entry as the account's
    connection (once: choosing it again reuses it) and assigns it to the specialist."""
    from services.extensions import service as service_module

    roles = [{"id": "networking-specialist", "description": "", "local_model": "networking-base"}]
    monkeypatch.setattr(service_module, "specialist_roles", lambda settings: roles)
    result = asyncio.run(command("alice", "assign_role", {"role": "networking-specialist",
                                                         "store_model": "runs/networking/networking-1"}, SETTINGS))
    model_id = result["role_assignments"]["networking-specialist"]
    saved = extension_store().get("alice", model_id)
    assert (saved["source"], saved["model"], saved["store_kind"], saved["base_model"]) == (
        "store", "runs/networking/networking-1", "adapter", "Qwen3-0.6B")
    assert result["model"]["id"] == model_id and "model_path" not in result["model"]
    again = asyncio.run(command("alice", "assign_role", {"role": "networking-specialist",
                                                        "store_model": "runs/networking/networking-1"}, SETTINGS))
    assert again["role_assignments"]["networking-specialist"] == model_id
    assert sum(row["kind"] == "model" for row in extension_store().list("alice")) == 1
    # What cannot load here is refused with its reason, and the assignment stays as it was.
    with pytest.raises(ModelConnectionError) as caught:
        asyncio.run(command("alice", "assign_role", {"role": "networking-specialist",
                                                    "store_model": "runs/orphan/orphan-1"}, SETTINGS))
    assert caught.value.public_detail()["code"] == "model_store_base_missing"
    assert extension_store().role_assignments("alice")["networking-specialist"] == model_id
    with pytest.raises(ValueError):
        asyncio.run(command("alice", "assign_role", {"role": "networking-specialist", "model_id": model_id,
                                                    "store_model": "Qwen3-0.6B"}, SETTINGS))
