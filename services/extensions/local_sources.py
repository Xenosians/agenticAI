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


def resolve_store_model(settings, name, version) -> dict:
    """Check a store model exists as a whole model and return its pinned descriptor (name, version, bytes)."""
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
    except ModelStoreRefused:
        raise LocalSourceError("model_store_unavailable", "source",
                               "The model store did not answer. Try again, or choose another source.") from None
    if manifest is None:
        raise LocalSourceError("model_store_unknown", "model",
                               "The model store holds no such model or version.")
    if not _whole_model(manifest):
        raise LocalSourceError("model_store_not_a_model", "model",
                               "That store entry is not a whole model (an adapter needs its base). Choose a model.")
    size = sum(int(entry.get("size", 0)) for entry in manifest["files"].values() if isinstance(entry, dict))
    return {"model": name, "store_version": int(manifest["version"]), "store_bytes": size}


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


def _store_models(store) -> tuple[str, list[dict]]:
    key = _store_key(store)
    now = time.monotonic()
    with _catalog_lock:
        cached = _catalog_cache.get(key)
        if cached is not None and now - cached[0] < (CATALOG_TTL if cached[1] == "ready" else UNAVAILABLE_TTL):
            return cached[1], list(cached[2])
    models: list[dict] = []
    state = "ready"
    try:
        for name in store.list_models()[:MAX_LISTED]:
            manifest = store.manifest(name)
            if manifest is not None and _whole_model(manifest):
                models.append({"name": name, "version": int(manifest["version"])})
    except Exception:  # noqa: BLE001 - an unreachable store is reported, never fatal to the catalog
        state, models = "unavailable", []
    with _catalog_lock:
        _catalog_cache[key] = (now, state, models)
    return state, list(models)


def catalog(settings) -> tuple[list[dict], list[dict]]:
    """What the form may offer: each source and whether this server has it, and the store's whole models."""
    store_models: list[dict] = []
    store = configured_store(settings)
    store_state = "not_configured" if store is None else "ready"
    if store is not None:
        store_state, store_models = _store_models(store)
    sources = [
        {"id": "profile", "available": True},
        {"id": "store", "available": store is not None, "state": store_state},
        {"id": "folder", "available": bool(declared_roots())},
    ]
    return sources, store_models
