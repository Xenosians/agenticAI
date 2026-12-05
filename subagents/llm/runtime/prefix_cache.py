"""Reuse the KV cache of a long, stable prompt prefix across local generations (decision 5 Dec 2026).

Owner direction 4 Dec 2026: optimisation, "model waiting" first. Measured on the live hub (5 Dec,
tmp/hermes/hub-prefill-probe2.log): the broad routing prompt is 20,355 tokens, of which 20,347 are the same for every
question (the instructions and the whole compact catalog). Cold, one routing generation took 38.7 s; with that prefix's
KV cache reused it took 7.1 s and returned the same text.

Design:
- The cache lives in files (one per layer, keys and values), so it sits in the host page cache, which the kernel can
  evict under memory pressure; nothing is pinned in RAM or on the GPU between questions (the 6 GB GPU cannot hold
  ~2 GB of cache beside the model). Each generation copies it to the GPU and drops it afterwards.
- A prefix is used only when the prompt's first N token ids are exactly the remembered ones (compared in full, not
  by hash) and the identity (model artifact, adapter state, library versions) is the same. Anything else, and any
  read error, gives a normal cold generation; a damaged store is deleted.
- Greedy decoding with a reused prefix gives the same tokens as without (checked in the unit tests on a tiny model
  and live on the hub).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import DynamicCache

STORE_VERSION = 1


def _digest(ids: torch.Tensor) -> str:
    return hashlib.sha256(ids.to(torch.int64).cpu().numpy().tobytes()).hexdigest()


class PrefixCache:
    """One remembered prefix per store directory, reused when a prompt starts with exactly those token ids."""

    def __init__(self, root: Path | str, *, min_tokens: int = 4096, max_bytes: int = 3 * 2**30,
                 replace_margin: int = 1024):
        self.root = Path(root)
        self.min_tokens = min_tokens
        self.max_bytes = max_bytes
        # A prompt that shares all but at most this many of the stored tokens is a variant of the stored prompt (the
        # router's repair prompt shares 20,176 of the routing prompt's 20,347): it reuses the shared part and leaves
        # the store alone. One that shares less means the stored prefix is stale or another family: it is replaced.
        self.replace_margin = replace_margin
        self.hits = 0
        self.misses = 0
        self.dropped = 0
        self.stored = 0

    # ---- store ------------------------------------------------------------------------------------------------

    def _manifest(self) -> dict | None:
        try:
            manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return manifest if isinstance(manifest, dict) and manifest.get("version") == STORE_VERSION else None

    def _drop(self) -> None:
        self.dropped += 1
        shutil.rmtree(self.root, ignore_errors=True)

    def store(self, cache, ids: torch.Tensor, tokens: int, *, identity: str) -> bool:
        """Keep the first ``tokens`` positions of ``cache`` (a DynamicCache that has seen ``ids``), layer by layer.

        Only one layer at a time is copied to host memory. False when the prefix is too short or too large.
        """
        ids = ids.reshape(-1).to(torch.int64).cpu()
        if tokens < self.min_tokens or tokens > len(ids):
            return False
        expected = sum(2 * layer.keys[..., :tokens, :].numel() * layer.keys.element_size() for layer in cache.layers)
        if expected > self.max_bytes:
            return False
        self.root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".prefix-", dir=self.root.parent))
        try:
            total = 0
            for index, layer in enumerate(cache.layers):
                keys = layer.keys[..., :tokens, :].contiguous().to("cpu")
                values = layer.values[..., :tokens, :].contiguous().to("cpu")
                total += keys.numel() * keys.element_size() + values.numel() * values.element_size()
                torch.save({"keys": keys, "values": values}, staging / f"layer-{index:03d}.pt")
                del keys, values
            torch.save(ids[:tokens].clone(), staging / "prefix_ids.pt")
            (staging / "manifest.json").write_text(json.dumps({
                "version": STORE_VERSION, "identity": identity, "tokens": tokens,
                "digest": _digest(ids[:tokens]), "layers": len(cache.layers), "bytes": total,
            }), encoding="utf-8")
            shutil.rmtree(self.root, ignore_errors=True)
            os.replace(staging, self.root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        self.stored += 1
        return True

    def load(self, ids: torch.Tensor, *, identity: str, config, device) -> tuple[DynamicCache, int, int] | None:
        """(cache on ``device``, tokens reused, tokens stored) when ``ids`` shares at least ``min_tokens`` leading
        token ids with the remembered prefix; else None. The cache holds exactly the shared positions."""
        ids = ids.reshape(-1)
        manifest = self._manifest()
        stored_tokens = (manifest or {}).get("tokens")
        if (manifest is None or manifest.get("identity") != identity or not isinstance(stored_tokens, int)
                or stored_tokens < 1 or len(ids) < 2):
            self.misses += 1
            return None
        try:
            prefix_ids = torch.load(self.root / "prefix_ids.pt", map_location="cpu", weights_only=True)
            if (not isinstance(prefix_ids, torch.Tensor) or len(prefix_ids) != stored_tokens
                    or _digest(prefix_ids) != manifest.get("digest")):
                raise ValueError("stored prefix ids do not match the manifest")
        except Exception:  # noqa: BLE001 - a damaged store is dropped; the generation runs cold
            self.misses += 1
            self._drop()
            return None
        # At least one prompt token must be left for the model to read.
        common = min(stable_prefix_length(ids.to(torch.int64).cpu(), prefix_ids), len(ids) - 1)
        if common < self.min_tokens:
            self.misses += 1
            return None
        try:
            cache = DynamicCache(config=config)
            for index in range(manifest["layers"]):
                stored = torch.load(self.root / f"layer-{index:03d}.pt", map_location="cpu", weights_only=True)
                keys, values = stored["keys"], stored["values"]
                if keys.shape[-2] != stored_tokens or values.shape[-2] != stored_tokens:
                    raise ValueError("cached layer length differs from the remembered prefix")
                cache.update(keys[..., :common, :].contiguous().to(device),
                             values[..., :common, :].contiguous().to(device), index)
                del stored, keys, values
        except Exception:  # noqa: BLE001 - a damaged store is dropped; the generation runs cold
            self.misses += 1
            self._drop()
            return None
        self.hits += 1
        return cache, common, stored_tokens

    # ---- conveniences (tests, probes) -------------------------------------------------------------------------

    def remember(self, model, prefix_ids: torch.Tensor, *, identity: str) -> bool:
        """Compute the KV cache of ``prefix_ids`` with one forward pass and keep it."""
        prefix_ids = prefix_ids.reshape(-1).to(torch.int64).cpu()
        if len(prefix_ids) < self.min_tokens:
            return False
        cache = DynamicCache(config=_text_config(model))
        with torch.no_grad():
            model(input_ids=prefix_ids[None].to(model.device), past_key_values=cache, use_cache=True,
                  logits_to_keep=1)
        try:
            return self.store(cache, prefix_ids, len(prefix_ids), identity=identity)
        finally:
            del cache

    def generate(self, model, input_ids: torch.Tensor, *, identity: str, stable_tokens: int = 0,
                 **generate_kwargs) -> torch.Tensor:
        """model.generate over ``input_ids``, reusing the remembered prefix's shared part when there is one.

        The generation's own cache keeps the prompt's first ``stable_tokens`` positions when nothing usable is
        stored, or when the stored prefix diverges from this prompt by more than ``replace_margin`` tokens and this
        prompt's stable part goes further than what it shares.
        """
        ids = input_ids.reshape(-1)
        attention = torch.ones(1, len(ids), dtype=torch.long, device=model.device)
        config = _text_config(model)
        loaded = self.load(ids, identity=identity, config=config, device=model.device)
        cache, common, stored_tokens = loaded if loaded is not None else (None, 0, 0)
        keep = (self.min_tokens <= stable_tokens < len(ids)
                and (loaded is None or (stored_tokens - common > self.replace_margin and stable_tokens > common)))
        if cache is None and keep:
            cache = DynamicCache(config=config)
        if cache is not None:
            generate_kwargs["past_key_values"] = cache
        try:
            output = model.generate(input_ids=ids[None].to(model.device), attention_mask=attention, **generate_kwargs)
            if keep:
                self.store(cache, ids, stable_tokens, identity=identity)
            return output
        finally:
            generate_kwargs.pop("past_key_values", None)
            del cache, loaded


def _text_config(model):
    return model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config


def stable_prefix_length(full_ids: torch.Tensor, probe_ids: torch.Tensor) -> int:
    """The number of leading token ids two tokenizations share (the part a different request would not change)."""
    full, probe = full_ids.reshape(-1), probe_ids.reshape(-1)
    length = min(len(full), len(probe))
    if length == 0:
        return 0
    differs = (full[:length] != probe[:length]).nonzero()
    return int(differs[0]) if len(differs) else length
