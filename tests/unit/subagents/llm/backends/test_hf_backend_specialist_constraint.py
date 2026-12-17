"""Each HF specialist backend applies the specialist-call constraint only inside ``specialist_call`` (17 Dec 2026).

The constraint is a logits processor built from the tokenizer's byte pieces and the disclosed call rules. A backend
builds that table once (on the first constrained generation of its process), joins any processors a caller already
gave, logs the generation summary after model generation, and leaves every other generation untouched. A tokenizer
without ByteLevel pieces is logged and leaves generation free.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import LogitsProcessorList

from subagents.llm.backends.hf_causal_worker import HFCausalWorkerBackend
from subagents.llm.backends.qwen3_worker import Qwen3WorkerBackend
from subagents.llm.backends.qwen_coder_worker import QwenCoderWorkerBackend
from subagents.llm.backends.qwen_funcall import QwenFuncCallBackend
from subagents.llm.runtime.plan_constraint import (
    CallTokenTable,
    SpecialistCallConstraint,
    specialist_call,
)
from subagents.llm.runtime.token_bytes import bytes_to_unicode

BACKENDS = [HFCausalWorkerBackend, Qwen3WorkerBackend, QwenFuncCallBackend, QwenCoderWorkerBackend]
CATALOG = [{"name": "ping", "description": "No arguments."}]
PIECES = [b"", b"a", b"b", b"[", b"]", b'"']


class ByteLevel:
    """Stands in for tokenizers.decoders.ByteLevel (matched by class name)."""


class RawTokenizer:
    decoder = ByteLevel()

    def __init__(self):
        mapping = bytes_to_unicode()
        self._tokens = ["".join(mapping[byte] for byte in piece) for piece in PIECES]

    def get_added_tokens_decoder(self):
        return {}

    def id_to_token(self, token_id):
        return self._tokens[token_id]


class Batch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self):
        self.backend_tokenizer = RawTokenizer()

    def __len__(self):
        return len(PIECES)

    def __call__(self, prompt, return_tensors="pt"):
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        }

    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("tokenize") is False:
            return "prompt"
        if kwargs.get("return_dict"):
            return Batch(
                input_ids=torch.tensor([[1, 2, 3]]),
                attention_mask=torch.ones((1, 3), dtype=torch.long),
            )
        return torch.tensor([[1, 2, 3]])

    def decode(self, token_ids, **kwargs):
        return "ok"


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.seen = []
        self._embedding = SimpleNamespace(weight=SimpleNamespace(device=self.device))

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def get_input_embeddings(self):
        return self._embedding

    def generate(self, **kwargs):
        self.seen.append(kwargs)
        ids = kwargs["input_ids"]
        return torch.cat([ids, torch.zeros((ids.shape[0], 1), dtype=ids.dtype)], dim=1)


def _backend(cls):
    backend = cls.__new__(cls)
    backend.model_path = Path("fake-model")
    backend.tokenizer = FakeTokenizer()
    backend.model = FakeModel()
    backend._closed = False
    return backend


@pytest.mark.parametrize("cls", BACKENDS)
def test_a_specialist_generation_gets_the_constraint_and_logs_its_summary_once(cls, capsys):
    backend = _backend(cls)
    messages = [{"role": "user", "content": "ping"}]

    with specialist_call(CATALOG):
        assert backend.generate(messages, max_new_tokens=4) == "ok"

    processors = list(backend.model.seen[-1]["logits_processor"])
    assert len(processors) == 1 and isinstance(processors[0], SpecialistCallConstraint)
    assert isinstance(backend._call_token_table, CallTokenTable)
    assert backend._call_token_table is backend._call_tokens()
    assert getattr(backend, "_specialist_constraint_used", None) is None
    output = capsys.readouterr().out
    assert output.count(
        "[SPECIALIST_CONSTRAINT] tools=1 steps=0 changed=0 repeats=0 stopped=False"
    ) == 1

    assert backend.generate(messages, max_new_tokens=4) == "ok"
    assert not backend.model.seen[-1].get("logits_processor")
    assert "[SPECIALIST_CONSTRAINT]" not in capsys.readouterr().out


@pytest.mark.parametrize("cls", BACKENDS)
def test_each_backend_keeps_processors_a_caller_already_gave(cls):
    backend = _backend(cls)
    mine = object()
    original = {"max_new_tokens": 4, "logits_processor": LogitsProcessorList([mine])}

    assert backend._with_specialist_constraint(original) is original

    with specialist_call(CATALOG):
        kwargs = backend._with_specialist_constraint(original)

    processors = list(kwargs["logits_processor"])
    assert processors[0] is mine and isinstance(processors[1], SpecialistCallConstraint)
    assert list(original["logits_processor"]) == [mine]
    assert backend._specialist_constraint_used is processors[1]


@pytest.mark.parametrize("cls", BACKENDS)
def test_an_unsupported_tokenizer_is_logged_and_leaves_generation_free(cls, capsys):
    backend = _backend(cls)
    backend.tokenizer = object()
    kwargs = {"max_new_tokens": 4}

    with specialist_call(CATALOG):
        result = backend._with_specialist_constraint(kwargs)

    assert result is kwargs and "logits_processor" not in result
    assert "[SPECIALIST_CONSTRAINT] not used error_type=ValueError" in capsys.readouterr().out
    assert not hasattr(backend, "_call_token_table")
    assert not hasattr(backend, "_specialist_constraint_used")


def test_hf_causal_worker_close_drops_the_cached_call_table():
    backend = _backend(HFCausalWorkerBackend)
    table = backend._call_tokens()
    assert backend._call_token_table is table

    backend.close()

    assert backend._closed is True
    assert not hasattr(backend, "_call_token_table")
    assert not hasattr(backend, "tokenizer")
    assert not hasattr(backend, "model")
