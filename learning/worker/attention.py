"""Attention the training worker uses: SDPA with the key/value heads repeated to the query heads.

PyTorch's memory-efficient SDPA kernel needs equal query and key/value head counts. With no padding mask,
transformers hands SDPA the grouped key/value heads with ``enable_gqa=True``; only the flash kernel accepts
that, and a T4 (Kaggle, sm75) has none. SDPA then runs its math kernel, which builds the whole attention
matrix in fp32: 2 rows x 32 heads x 3,347^2 x 4 bytes = 2.67 GiB for hub-main's DPO batch, the allocation
that ran the T4 out of memory on 1 Dec 2026 (``proxmox-20261201T003737Z``). Repeating the key/value heads
first keeps every call on the memory-efficient kernel, whose memory grows linearly with the length. The
result is the same function (tests pin logits and gradients against stock SDPA).
"""
from __future__ import annotations

EQUAL_HEADS_SDPA = "janus_equal_heads_sdpa"


class _OneGroup:
    """The attention module as SDPA sees it once its key/value heads are repeated: one group per head."""

    num_key_value_groups = 1

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)


def equal_heads_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None,
                     **kwargs):
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    # Stock SDPA would repeat the heads again (or ask for enable_gqa): it must see one group per head now.
    return sdpa_attention_forward(_OneGroup(module), query, key, value, attention_mask, dropout=dropout,
                                  scaling=scaling, is_causal=is_causal, **kwargs)


def register_equal_heads_sdpa() -> None:
    """Make the attention known to transformers, with SDPA's own masks; safe to call more than once."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register(EQUAL_HEADS_SDPA, equal_heads_sdpa)
    AttentionMaskInterface.register(EQUAL_HEADS_SDPA, sdpa_mask)
