"""Attention on a GPU without flash kernels (1 Dec 2026: DPO still ran a 15 GB T4 out of memory).

Proxmox run ``proxmox-20261201T003737Z`` (after the answer-only DPO fix) failed allocating 2.67 GiB, exactly
2 rows x 32 heads x 3,347^2 x 4 bytes: a full fp32 attention matrix. hub-main (Ministral 3) has 32 query heads
and 8 key/value heads. With no padding, transformers passes the 8 key/value heads to SDPA with
``enable_gqa=True``; PyTorch's memory-efficient kernel refuses unequal head counts, and a T4 (sm75) has no
flash kernel, so SDPA runs its math kernel, which builds the whole matrix in fp32. The worker's attention
repeats the key/value heads first, so the memory-efficient kernel always applies; the result is the same.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _gqa_model(attention: str | None = None):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=256)
    if attention is not None:
        config._attn_implementation = attention
    torch.manual_seed(0)
    return Qwen2ForCausalLM(config).eval()


def test_the_worker_attention_never_hands_sdpa_unequal_head_counts(monkeypatch):
    from learning.worker.attention import EQUAL_HEADS_SDPA, register_equal_heads_sdpa

    register_equal_heads_sdpa()
    model = _gqa_model(EQUAL_HEADS_SDPA)
    calls = []
    original = torch.nn.functional.scaled_dot_product_attention

    def recording(query, key, value, *args, **kwargs):
        calls.append((query.shape[1], key.shape[1], value.shape[1], bool(kwargs.get("enable_gqa"))))
        return original(query, key, value, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording)
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)   # no padding
        padded = torch.ones_like(ids)
        padded[1, -3:] = 0
        model(input_ids=ids, attention_mask=padded, use_cache=False)                 # padding
    assert calls, "the worker attention must still run PyTorch's SDPA"
    assert all(query == key == value and not gqa for query, key, value, gqa in calls), calls


def test_the_worker_attention_gives_the_same_logits_and_gradients_as_stock_sdpa():
    from learning.worker.attention import EQUAL_HEADS_SDPA, register_equal_heads_sdpa

    register_equal_heads_sdpa()
    stock, ours = _gqa_model("sdpa"), _gqa_model(EQUAL_HEADS_SDPA)
    ours.load_state_dict(stock.state_dict())
    ids = torch.randint(0, 64, (2, 16))
    for mask in (torch.ones_like(ids), torch.tensor([[1] * 16, [1] * 12 + [0] * 4])):
        results = []
        for model in (stock, ours):
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            (logits * mask.unsqueeze(-1)).sum().backward()
            results.append((logits.detach(), model.model.layers[0].self_attn.q_proj.weight.grad.clone()))
        assert torch.allclose(results[0][0], results[1][0], atol=1e-5)
        assert torch.allclose(results[0][1], results[1][1], atol=1e-4)


def test_the_worker_loads_models_with_the_equal_heads_attention(tmp_path, monkeypatch):
    from learning.worker import loading
    from learning.worker.attention import EQUAL_HEADS_SDPA

    seen = {}

    class Loaded:
        config = type("Config", (), {"use_cache": True})()

        def to(self, device):
            return self

    def from_pretrained(path, **options):
        seen.update(options)
        return Loaded()

    monkeypatch.setattr(loading, "model_type", lambda directory: "qwen2")
    monkeypatch.setattr(loading, "admitted_load", lambda job, key, load: load())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(from_pretrained))
    job = type("Job", (), {"model": type("Model", (), {"key": lambda self: "local:base"})()})()
    loading.load_base(job, tmp_path, None, device="cpu", dtype_name="fp32", quantize_4bit=False)
    assert seen["attn_implementation"] == EQUAL_HEADS_SDPA


def test_the_equal_heads_attention_keeps_sdpa_masks_for_every_model():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from learning.worker.attention import EQUAL_HEADS_SDPA, register_equal_heads_sdpa

    register_equal_heads_sdpa()
    assert EQUAL_HEADS_SDPA in ALL_ATTENTION_FUNCTIONS
    assert ALL_MASK_ATTENTION_FUNCTIONS[EQUAL_HEADS_SDPA] is sdpa_mask
