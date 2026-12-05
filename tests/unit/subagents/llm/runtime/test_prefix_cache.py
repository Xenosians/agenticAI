"""Routing-prefix reuse for the local hub (owner direction 4 Dec 2026 "model waiting first"; decision 5 Dec 2026).

Measured on the live hub (5 Dec, tmp/hermes/hub-prefill-probe2.log): a broad routing prompt of 20,355 tokens took
38.7 s cold and 7.1 s with the stable 20,347-token prefix reused, with the same text. The prefix's KV cache is kept in
files (host page cache, evictable: no memory is pinned while the gates run) and copied to the GPU for one generation.

These tests use a tiny random model on the CPU: the reuse must give exactly the cold greedy output, and every
mismatch (another prefix, another model identity, a too-short prompt, a damaged store) must fall back to a cold
generation without an error.
"""
import torch
from transformers import MistralConfig, MistralForCausalLM

from subagents.llm.runtime.prefix_cache import PrefixCache, stable_prefix_length

torch.manual_seed(0)
CONFIG = MistralConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
MODEL = MistralForCausalLM(CONFIG).eval()
PREFIX = torch.randint(5, 500, (300,))


def prompt(tail_length, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.cat([PREFIX, torch.randint(5, 500, (tail_length,), generator=generator)])


def cold(ids):
    with torch.no_grad():
        output = MODEL.generate(input_ids=ids[None], attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                                max_new_tokens=12, do_sample=False)
    return output[0, len(ids):].tolist()


def warm(cache, ids, identity="hub-a", stable_tokens=0):
    with torch.no_grad():
        output = cache.generate(MODEL, ids, identity=identity, stable_tokens=stable_tokens, max_new_tokens=12,
                                do_sample=False)
    return output[0, len(ids):].tolist()


def test_a_reused_prefix_gives_exactly_the_cold_output(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    for seed, length in ((1, 20), (2, 7), (3, 33)):
        ids = prompt(length, seed)
        assert warm(cache, ids) == cold(ids)
    assert cache.hits == 3 and cache.misses == 0


def test_another_prefix_or_identity_is_a_cold_generation(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    other = torch.cat([torch.randint(5, 500, (300,), generator=torch.Generator().manual_seed(9)), PREFIX[:20]])
    assert warm(cache, other) == cold(other)
    ids = prompt(10, 4)
    assert warm(cache, ids, identity="hub-b") == cold(ids)       # another model or adapter
    assert cache.hits == 0 and cache.misses == 2


def test_a_prompt_no_longer_than_the_prefix_reuses_all_but_its_last_token(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    assert warm(cache, PREFIX.clone()) == cold(PREFIX.clone())
    assert warm(cache, PREFIX[:150].clone()) == cold(PREFIX[:150].clone())
    assert cache.hits == 2
    assert warm(cache, PREFIX[:50].clone()) == cold(PREFIX[:50].clone())   # shares fewer than min_tokens
    assert cache.hits == 2


def test_short_or_oversized_prefixes_are_not_kept(tmp_path):
    assert not PrefixCache(tmp_path / "a", min_tokens=1000, max_bytes=50_000_000).remember(MODEL, PREFIX, identity="x")
    assert not PrefixCache(tmp_path / "b", min_tokens=100, max_bytes=1_000).remember(MODEL, PREFIX, identity="x")
    assert list((tmp_path / "b").glob("*")) == [] or all(not path.is_file() for path in (tmp_path / "b").rglob("*"))


def test_a_damaged_store_is_dropped_and_the_generation_is_cold(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    for path in tmp_path.rglob("*.pt"):
        path.write_bytes(b"not a tensor")
    ids = prompt(15, 5)
    assert warm(cache, ids) == cold(ids)
    assert cache.hits == 0 and cache.dropped == 1
    assert not any(path.suffix == ".pt" for path in tmp_path.rglob("*"))


def test_a_new_process_reads_the_kept_prefix_from_disk(tmp_path):
    PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000).remember(MODEL, PREFIX, identity="hub-a")
    again = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    ids = prompt(12, 6)
    assert warm(again, ids) == cold(ids)
    assert again.hits == 1


def test_remembering_a_new_prefix_replaces_the_old_one(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    newer = torch.randint(5, 500, (250,), generator=torch.Generator().manual_seed(11))
    cache.remember(MODEL, newer, identity="hub-a")
    ids = prompt(10, 7)
    assert warm(cache, ids) == cold(ids)        # the old prefix is gone: cold
    assert cache.hits == 0
    follow = torch.cat([newer, torch.tensor([7, 8, 9])])
    assert warm(cache, follow) == cold(follow)
    assert cache.hits == 1


def test_a_cold_generation_keeps_its_stable_prefix_for_the_next_question(tmp_path):
    """The live path: no separate prefill; the first long question's own cache is kept (cropped to the prefix)."""
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000)
    first = prompt(20, 21)
    assert warm(cache, first, stable_tokens=300) == cold(first)      # cold, and its prefix is kept
    assert cache.misses == 1 and cache.stored == 1
    second = prompt(9, 22)
    assert warm(cache, second, stable_tokens=300) == cold(second)    # reused
    assert cache.hits == 1 and cache.stored == 1


def test_a_stable_part_shorter_than_the_minimum_is_never_kept(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=400, max_bytes=50_000_000)
    first = prompt(20, 23)
    assert warm(cache, first, stable_tokens=300) == cold(first)
    assert cache.stored == 0 and not (tmp_path / "manifest.json").exists()


def test_the_stable_prefix_is_where_two_tokenizations_first_differ():
    full = torch.tensor([1, 2, 3, 4, 5, 6])
    assert stable_prefix_length(full, torch.tensor([1, 2, 3, 9])) == 3
    assert stable_prefix_length(full, torch.tensor([7])) == 0
    assert stable_prefix_length(full, torch.tensor([1, 2])) == 2
    assert stable_prefix_length(full, torch.tensor([], dtype=torch.long)) == 0


def test_the_hub_backend_reuses_the_routing_prefix_only_when_configured(tmp_path, monkeypatch):
    """MinistralHubBackend._generate_output: off without HUB_PREFIX_CACHE_DIR; with it, the second long prompt that
    shares the first one's system part reuses it and returns the same text."""
    from types import SimpleNamespace

    from subagents.llm.backends import ministral_hub

    class Tokenizer:
        def apply_chat_template(self, messages, return_tensors="pt", return_dict=True):
            ids = [int(byte) % 500 + 5 for message in messages for byte in message["content"].encode()]
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}

        def decode(self, tokens):
            return " ".join(str(int(token)) for token in tokens)

    backend = ministral_hub.MinistralHubBackend.__new__(ministral_hub.MinistralHubBackend)
    backend.model, backend.tokenizer = MODEL, Tokenizer()
    backend.model_path = tmp_path / "hub-model"
    backend._active_profile_adapter, backend._hub_overlay_applied = None, False
    backend._clean_response = lambda text: text
    system = "s" * 300
    first = [{"role": "system", "content": system}, {"role": "user", "content": "question one"}]
    second = [{"role": "system", "content": system}, {"role": "user", "content": "another question"}]

    monkeypatch.delenv("HUB_PREFIX_CACHE_DIR", raising=False)
    backend._prefix_cache = None
    cold_first, cold_second = backend._generate_output(first, 8).text, backend._generate_output(second, 8).text
    assert backend._prefix_cache is None                      # off: nothing kept

    monkeypatch.setenv("HUB_PREFIX_CACHE_DIR", str(tmp_path / "prefix"))
    monkeypatch.setenv("HUB_PREFIX_CACHE_MIN_TOKENS", "100")
    assert backend._generate_output(first, 8).text == cold_first      # cold; keeps its system prefix
    assert backend._generate_output(second, 8).text == cold_second    # reuses it
    assert backend._prefix_cache.hits == 1 and backend._prefix_cache.stored == 1
    assert SimpleNamespace(**{"ok": True}).ok


def test_a_related_prompt_reuses_the_shared_part_and_keeps_the_stored_prefix(tmp_path):
    """Live 5 Dec: the router's repair prompt differs from the routing prompt only near the end of its system text
    (20,176 shared of 20,347 tokens). It reuses the shared part (cut back) and must not evict the routing prefix."""
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000, replace_margin=50)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    related = torch.cat([PREFIX[:280], torch.randint(5, 500, (30,), generator=torch.Generator().manual_seed(31))])
    assert warm(cache, related, stable_tokens=300) == cold(related)      # shares 280 tokens: reused, cut back
    assert cache.hits == 1 and cache.stored == 1                         # only remember(): the routing prefix stays
    routing = prompt(12, 32)
    assert warm(cache, routing, stable_tokens=300) == cold(routing)
    assert cache.hits == 2


def test_a_prompt_whose_stable_part_moved_on_replaces_the_store(tmp_path):
    """After a catalog change the shared part shrinks a lot: the newer stable prefix replaces the stored one."""
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000, replace_margin=50)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    changed = torch.cat([PREFIX[:150], torch.randint(5, 500, (200,), generator=torch.Generator().manual_seed(33))])
    assert warm(cache, changed, stable_tokens=340) == cold(changed)      # reuses 150, then keeps the new 340
    assert cache.hits == 1 and cache.stored == 2
    again = torch.cat([changed[:340], torch.tensor([9, 8, 7, 6])])
    assert warm(cache, again, stable_tokens=340) == cold(again)
    assert cache.hits == 2


def test_an_unrelated_long_prompt_replaces_the_store(tmp_path):
    cache = PrefixCache(tmp_path, min_tokens=100, max_bytes=50_000_000, replace_margin=50)
    cache.remember(MODEL, PREFIX, identity="hub-a")
    unrelated = torch.randint(5, 500, (330,), generator=torch.Generator().manual_seed(34))
    assert warm(cache, unrelated, stable_tokens=320) == cold(unrelated)
    assert cache.hits == 0 and cache.stored == 2
