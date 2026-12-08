"""Where a local model's weights come from (owner direction 6 Dec 2026: a local model from "the env or proxmox
virtualization or any platform", modular and agnostic).

A ``local`` model connection names its source:
- ``profile``: an operator-installed profile (Settings.model_profiles), the default;
- ``store``: a model in the operator's model store, any S3-compatible store named by ``JANUS_MODEL_STORE_FILE``
  (on the owner's machine the Proxmox Fedora store), pinned to a manifest version and fetched into the server's model
  cache with every file's SHA-256 checked before it loads;
- ``folder``: a model folder on the AI server inside a folder the operator declared in ``LOCAL_MODEL_ROOTS``
  (``os.pathsep``-separated), held to the same bundle checks as an upload.

A model server (Ollama, LM Studio, vLLM, llama.cpp, TGI; also one running inside a Proxmox guest) is an ``http``
connection, not a source here. Nothing in this module names a host, path or store of any machine: the operator's
settings and files decide what exists, and an unconfigured source is refused with a fixed message.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

SOURCES = ("profile", "store", "folder")
# A store or folder name: letters, digits, '.', '_', '-', up to four path parts (the model store's own rule).
STORE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}(/[A-Za-z0-9][A-Za-z0-9._-]{0,127}){0,3}$")
# Files that make a folder a loadable whole model (an adapter alone has no base to load).
WHOLE_MODEL = ("config.json",)


class LocalSourceError(ValueError):
    """A refused local-model source: a stable code, the form field to fix and a fixed message (never a path)."""

    def __init__(self, code: str, field: str, message: str):
        super().__init__(message)
        self.code = code
        self.field = field
        self.message = message


def configured_store(settings):
    """The operator's model store, or None when no valid private store file is configured."""
    from learning.model_store import ModelStore, load_store_config

    path = getattr(settings, "model_store_file", None)
    if path is None:
        raw = os.environ.get("JANUS_MODEL_STORE_FILE") or os.environ.get("CONTINUAL_MODEL_STORE_FILE")
        path = Path(raw) if raw else None
    config = load_store_config(Path(path)) if path is not None else None
    return ModelStore(config) if config is not None else None


def declared_roots() -> list[Path]:
    """The folders the operator allows local models to be read from (``LOCAL_MODEL_ROOTS``); none by default."""
    roots = []
    for part in (os.environ.get("LOCAL_MODEL_ROOTS") or "").split(os.pathsep):
        part = part.strip()
        if part:
            path = Path(part).expanduser()
            if path.is_dir():
                roots.append(path.resolve())
    return roots


def _whole_model(manifest: dict) -> bool:
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict):
        return False
    return all(name in files for name in WHOLE_MODEL) and any(
        str(name).endswith(".safetensors") for name in files)


def _adapter(manifest: dict) -> bool:
    """A LoRA adapter stored on its own: the two files the adapter loader needs, at the top, no whole model."""
    files = manifest.get("files") if isinstance(manifest, dict) else None
    return (isinstance(files, dict) and "adapter_config.json" in files and "adapter_model.safetensors" in files
            and not _whole_model(manifest))


# A store file is content-addressed (its SHA-256 names it), so a small file read once is the same for good.
_SMALL_FILE_LIMIT = 1_000_000
_small_files: dict[str, object] = {}
_small_files_lock = threading.Lock()


def _small_json(store, manifest: dict, relative: str) -> dict | None:
    """A small JSON file of a stored entry (a model's or an adapter's config), read once per content hash."""
    import json

    entry = (manifest.get("files") or {}).get(relative)
    if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
        return None
    if int(entry.get("size", 0)) > _SMALL_FILE_LIMIT:
        return None
    digest = entry["sha256"]
    with _small_files_lock:
        if digest in _small_files:
            return _small_files[digest]
    raw = store.read_file(manifest, relative, limit=_SMALL_FILE_LIMIT)
    try:
        value = json.loads(raw) if raw is not None else None
    except ValueError:
        value = None
    value = value if isinstance(value, dict) else None
    if raw is not None:
        with _small_files_lock:
            _small_files[digest] = value
    return value


def adapter_base(store, manifest: dict) -> str | None:
    """The base an adapter was trained on, as its ``adapter_config.json`` names it (``base_model_name_or_path``)."""
    config = _small_json(store, manifest, "adapter_config.json")
    value = config.get("base_model_name_or_path") if config else None
    return value if isinstance(value, str) else None


def _base_in_store(reference: str | None, whole_models: set[str]) -> str | None:
    """The store name of an adapter's base: its folder name, the repository of a Hugging Face cache folder
    (``models--org--name/snapshots/<hash>``) or a repository id. None when the base is not a model in the store."""
    if not reference:
        return None
    parts = [part for part in re.split(r"[\\/]", reference) if part]
    candidates = list(reversed(parts))
    candidates += [part.split("--")[-1] for part in parts if part.startswith("models--")]
    for candidate in candidates:
        if candidate in whole_models:
            return candidate
    return None


def loadable_family(store, manifest: dict) -> bool:
    """Whether the generic store path (Transformers ``AutoModelForCausalLM``, no custom code) loads this whole model,
    read from its ``config.json``. Ministral 3, for one, needs the hub's own loader."""
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    config = _small_json(store, manifest, "config.json")
    model_type = config.get("model_type") if config else None
    return isinstance(model_type, str) and model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES


def served_profiles(profiles) -> dict[tuple[str, int], str]:
    """Store models the operator already serves through a profile of their own (the hub, a specialist base): the
    store name and version, mapped to the first such profile. A connection to one of them is served on that profile's
    loader and loaded base, so a family the generic path cannot load (Ministral 3) is still offered."""
    served: dict[tuple[str, int], str] = {}
    for key, profile in sorted((profiles or {}).items()):
        name = getattr(profile, "model_store_name", None)
        version = getattr(profile, "model_store_version", None)
        plain = getattr(profile, "adapter_path", None) is None and getattr(profile, "adapter_store_name", None) is None
        if (isinstance(name, str) and isinstance(version, int) and plain and getattr(profile, "enabled", True)
                and not str(key).startswith(("user-store-", "user-folder-", "user-upload-"))):
            served.setdefault((name, version), key)
    return served


def _entry(store, name: str, manifest: dict | None, families: dict[str, bool]) -> dict:
    files = (manifest or {}).get("files") or {}
    size = sum(int(entry.get("size", 0)) for entry in files.values() if isinstance(entry, dict))
    kind = "model" if _whole_model(manifest or {}) else "adapter" if _adapter(manifest or {}) else "other"
    row = {"name": name, "kind": kind, "version": int((manifest or {}).get("version") or 0), "bytes": size,
           "base": None, "group": name.split("/")[0] if "/" in name else "", "loadable": False,
           "reason": None, "shared_with": None}
    if kind == "model":
        families[name] = loadable_family(store, manifest)
    elif kind == "adapter":
        row["base_reference"] = adapter_base(store, manifest)
    else:
        row["reason"] = "not_a_model"
    return row


INDEX_WORKERS = 6       # manifests read in parallel (the owner's store: 71 entries, 5.1 s in turn, 2.3 s in parallel)


def _index_rows(store) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    names = store.list_models()[:MAX_LISTED]
    families: dict[str, bool] = {}

    def one(name: str) -> dict:
        return _entry(store, name, store.manifest(name), families)

    with ThreadPoolExecutor(max_workers=INDEX_WORKERS, thread_name_prefix="model-store-index") as pool:
        rows = list(pool.map(one, names))
    whole = {row["name"] for row in rows if row["kind"] == "model"}
    for row in rows:
        if row["kind"] == "model":
            row["loadable"] = families.get(row["name"], False)
            row["reason"] = None if row["loadable"] else "family_not_supported"
        elif row["kind"] == "adapter":
            row["base"] = _base_in_store(row.pop("base_reference"), whole)
    return rows


def _with_serving(rows: list[dict], settings) -> list[dict]:
    """The index as this server offers it: a model the operator serves through its own profile loads that way, and
    an adapter loads when its base does."""
    served = served_profiles(getattr(settings, "model_profiles", None))
    versions = {row["name"]: row["version"] for row in rows if row["kind"] == "model"}
    result = [dict(row) for row in rows]
    loadable: dict[str, bool] = {}
    for row in result:
        if row["kind"] == "model":
            row["shared_with"] = served.get((row["name"], row["version"]))
            if row["shared_with"]:
                row["loadable"], row["reason"] = True, None
            loadable[row["name"]] = row["loadable"]
    for row in result:
        if row["kind"] != "adapter":
            continue
        base = row["base"]
        if base is None:
            row["loadable"], row["reason"] = False, "base_not_in_store"
        elif not loadable.get(base):
            row["loadable"], row["reason"] = False, "base_not_loadable"
        else:
            row["loadable"], row["reason"] = True, None
            row["shared_with"] = served.get((base, versions[base]))
    return result


def resolve_store_model(settings, name, version) -> dict:
    """Check a store entry loads on this server and return its pinned descriptor.

    A whole model pins its name and version; an adapter also pins the store model it extends (``base_model``,
    ``base_version``), so both are fetched and checked before it loads.
    """
    store = configured_store(settings)
    if store is None:
        raise LocalSourceError("model_store_not_configured", "source",
                               "This server has no model store. Ask the operator to configure one, or choose another "
                               "source.")
    if not isinstance(name, str) or not STORE_NAME.match(name) or ".." in name.split("/"):
        raise LocalSourceError("model_store_name", "model",
                               "Enter the model's store name: letters, digits, '.', '_' or '-', up to four parts.")
    if version is not None and (type(version) is not int or version < 1):
        raise LocalSourceError("model_store_version", "store_version", "The version must be a whole number from 1.")
    from learning.model_store import ModelStoreRefused

    try:
        manifest = store.manifest(name, version=version)
        if manifest is None:
            raise LocalSourceError("model_store_unknown", "model", "The model store holds no such model or version.")
        size = sum(int(entry.get("size", 0)) for entry in manifest["files"].values() if isinstance(entry, dict))
        pinned = {"model": name, "store_version": int(manifest["version"]), "store_bytes": size}
        served = served_profiles(getattr(settings, "model_profiles", None))
        if _whole_model(manifest):
            if not ((name, pinned["store_version"]) in served or loadable_family(store, manifest)):
                raise LocalSourceError("model_store_not_loadable", "model",
                                       "This server cannot load that model's family yet. Choose another model.")
            return {**pinned, "store_kind": "model"}
        if not _adapter(manifest):
            raise LocalSourceError("model_store_not_a_model", "model",
                                   "That store entry is not a model or an adapter. Choose a model.")
        base = _base_in_store(adapter_base(store, manifest),
                              {row for row in store.list_models() if row != name})
        base_manifest = store.manifest(base) if base else None
        if base_manifest is None or not _whole_model(base_manifest):
            raise LocalSourceError("model_store_base_missing", "model",
                                   "The model this adapter was trained on is not in the model store. Choose a model.")
        base_version = int(base_manifest["version"])
        if not ((base, base_version) in served or loadable_family(store, base_manifest)):
            raise LocalSourceError("model_store_base_not_loadable", "model",
                                   "This server cannot load the model this adapter extends yet. Choose another.")
        return {**pinned, "store_kind": "adapter", "base_model": base, "base_version": base_version}
    except ModelStoreRefused:
        raise LocalSourceError("model_store_unavailable", "source",
                               "The model store did not answer. Try again, or choose another source.") from None


def resolve_folder_model(path) -> dict:
    """Check a folder is a safe model bundle inside a declared root; return its descriptor (the real path kept)."""
    roots = declared_roots()
    if not roots:
        raise LocalSourceError("model_folder_not_configured", "source",
                               "This server allows no model folders. Ask the operator to declare one in "
                               "LOCAL_MODEL_ROOTS, or choose another source.")
    if not isinstance(path, str) or not path.strip() or len(path) > 1000:
        raise LocalSourceError("model_folder_not_allowed", "model",
                               "Enter the path of a model folder inside a folder the operator allows.")
    candidate = Path(path.strip()).expanduser()
    try:
        # Every link is followed before the check, so a link out of a declared root is refused like the path.
        real = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise LocalSourceError("model_folder_not_allowed", "model",
                               "Enter the path of a model folder inside a folder the operator allows.") from None
    if not real.is_dir() or not any(real != root and real.is_relative_to(root) for root in roots):
        raise LocalSourceError("model_folder_not_allowed", "model",
                               "Enter the path of a model folder inside a folder the operator allows.")
    from services.extensions.service import validate_model_bundle

    try:
        if not (real / "config.json").is_file() or not (real / "tokenizer_config.json").is_file() or not list(
                real.glob("*.safetensors")):
            raise ValueError("incomplete")
        validate_model_bundle(real)
    except (ValueError, OSError):
        raise LocalSourceError("model_folder_invalid", "model",
                               "That folder is not a model Janus can load: it needs config.json, a tokenizer "
                               "configuration and safetensors weights, and no custom code.") from None
    return {"model": real.name[:120], "model_path": str(real)}


# The store's whole models, read at most once per CATALOG_TTL seconds per store (the settings page lists the catalog
# often; a save always reads the store's current manifest instead).
CATALOG_TTL = 300.0
UNAVAILABLE_TTL = 30.0          # an unreachable store (its guest may be yielding to CI) is asked again soon
MAX_LISTED = 200
_catalog_lock = threading.Lock()
_catalog_cache: dict[object, tuple[float, str, list[dict]]] = {}


def clear_catalog_cache() -> None:
    with _catalog_lock:
        _catalog_cache.clear()


def _store_key(store) -> object:
    config = getattr(store, "config", None)
    return (getattr(config, "endpoint", None), getattr(config, "bucket", None)) if config is not None else id(store)


def _cached_index(store) -> tuple[str, list[dict]]:
    key = _store_key(store)
    now = time.monotonic()
    with _catalog_lock:
        cached = _catalog_cache.get(key)
        if cached is not None and now - cached[0] < (CATALOG_TTL if cached[1] == "ready" else UNAVAILABLE_TTL):
            return cached[1], cached[2]
    state = "ready"
    try:
        rows = _index_rows(store)
    except Exception:  # noqa: BLE001 - an unreachable store is reported, never fatal to the catalog
        state, rows = "unavailable", []
    with _catalog_lock:
        _catalog_cache[key] = (now, state, rows)
    return state, rows


def store_index(settings) -> tuple[str, list[dict]]:
    """Every entry of the operator's model store, for the searchable picker (owner direction 8 Dec 2026: "list the
    entire local model that's available inside of proxmox (for individual selection as well, per agents)").

    Each row: name, kind (``model``, ``adapter`` or ``other``), version, size in bytes, the store model an adapter
    extends, and whether this server can load it (with the reason when not). Names and numbers only.
    """
    store = configured_store(settings)
    if store is None:
        return "not_configured", []
    state, rows = _cached_index(store)
    return state, _with_serving(rows, settings)


def catalog(settings) -> tuple[list[dict], list[dict], list[dict]]:
    """What the form may offer: each source and whether this server has it, the whole models this server can load
    from the store (the older list) and the full store index."""
    state, index = store_index(settings)
    store_available = state != "not_configured"
    sources = [
        {"id": "profile", "available": True},
        {"id": "store", "available": store_available, "state": state},
        {"id": "folder", "available": bool(declared_roots())},
    ]
    models = [{"name": row["name"], "version": row["version"]} for row in index
              if row["kind"] == "model" and row["loadable"]]
    return sources, models, index
