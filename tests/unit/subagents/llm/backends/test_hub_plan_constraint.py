"""The hub backend applies the routing-plan constraint only to a routing plan generation (16 Dec 2026).

A routing plan generation runs inside ``plan_constraint.routing_plan(names)`` (the router opens it with the names it
disclosed). There the backend adds a :class:`RoutingPlanConstraint` built from its tokenizer's byte pieces to the
generation, on the cached-prefix path and the plain path alike, and logs ``[PLAN_CONSTRAINT]``. Every other generation
(answers, specialists, a tokenizer without byte pieces) gets no processor and runs exactly as before.
"""
import torch

from subagents.llm.backends import ministral_hub
from subagents.llm.runtime import plan_constraint
from subagents.llm.runtime.plan_constraint import (
    CallTokenTable,
    RoutingPlanConstraint,
    SpecialistCallConstraint,
    routing_plan,
    specialist_call,
)


class _Raw:
    """Stands in for the Tekken tokenizer: byte pieces per id (id 0 is special)."""

    n_words = 4

    def id_to_byte_piece(self, token_id):
        return [b"", b"{", b"}", b'"'][token_id]


def _backend(raw=_Raw()):
    backend = ministral_hub.MinistralHubBackend.__new__(ministral_hub.MinistralHubBackend)
    backend.tokenizer = type("Tok", (), {"tokenizer": type("Inner", (), {
        "instruct_tokenizer": type("Instr", (), {"tokenizer": raw})()})()})()
    return backend


def test_a_routing_plan_generation_gets_the_constraint():
    backend = _backend()
    with routing_plan(("proxmox_backups",)):
        kwargs = backend._with_plan_constraint({"max_new_tokens": 8})
    [processor] = list(kwargs["logits_processor"])
    assert isinstance(processor, RoutingPlanConstraint)
    assert kwargs["max_new_tokens"] == 8


def test_any_other_generation_is_left_as_it_was():
    backend = _backend()
    kwargs = {"max_new_tokens": 8}
    assert backend._with_plan_constraint(kwargs) is kwargs


def test_the_constraint_joins_processors_a_caller_already_gave():
    from transformers import LogitsProcessor, LogitsProcessorList

    class Mine(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return scores

    backend = _backend()
    mine = Mine()
    with routing_plan(("proxmox_backups",)):
        kwargs = backend._with_plan_constraint({"logits_processor": LogitsProcessorList([mine])})
    processors = list(kwargs["logits_processor"])
    assert processors[0] is mine and isinstance(processors[1], RoutingPlanConstraint)


def test_the_byte_table_is_built_once_per_backend():
    backend = _backend()
    with routing_plan(("proxmox_backups",)):
        backend._with_plan_constraint({})
        first = backend._plan_token_table
        backend._with_plan_constraint({})
    assert backend._plan_token_table is first and first.size == 4


def test_a_tokenizer_without_byte_pieces_leaves_the_plan_unconstrained(capsys):
    backend = ministral_hub.MinistralHubBackend.__new__(ministral_hub.MinistralHubBackend)
    backend.tokenizer = object()
    with routing_plan(("proxmox_backups",)):
        kwargs = backend._with_plan_constraint({"max_new_tokens": 8})
    assert "logits_processor" not in kwargs
    assert "[PLAN_CONSTRAINT] not used error_type=AttributeError" in capsys.readouterr().out


def test_the_constraint_reaches_both_generation_paths(tmp_path, monkeypatch):
    """The plain path and the cached-prefix path both pass the processor to model.generate."""
    seen = []

    class Model:
        device = torch.device("cpu")
        config = type("C", (), {})()

        def generate(self, **kwargs):
            seen.append(kwargs.get("logits_processor"))
            ids = kwargs["input_ids"]
            return torch.cat([ids, torch.tensor([[1, 2]])], dim=1)

    class Tok:
        tokenizer = _backend().tokenizer.tokenizer

        def apply_chat_template(self, messages, return_tensors="pt", return_dict=True):
            ids = [5 + index for index in range(40)]
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}

        def decode(self, tokens):
            return "{}"

    backend = ministral_hub.MinistralHubBackend.__new__(ministral_hub.MinistralHubBackend)
    backend.model, backend.tokenizer = Model(), Tok()
    backend.model_path = tmp_path / "hub"
    backend._active_profile_adapter, backend._hub_overlay_applied = None, False
    backend._clean_response = lambda text: text
    monkeypatch.delenv("HUB_PREFIX_CACHE_DIR", raising=False)
    backend._prefix_cache = None
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    with routing_plan(("proxmox_backups",)):
        backend._generate_output(messages, 4)
    backend._generate_output(messages, 4)
    assert isinstance(list(seen[0])[0], RoutingPlanConstraint)
    assert seen[1] is None
    assert plan_constraint.current_plan() is None


# ============================================================
# SPECIALIST CALL CONSTRAINT (17 Dec 2026)
# ============================================================

CATALOG = [{"name": "ping", "description": "No arguments."}]


def test_a_specialist_generation_gets_the_call_constraint():
    backend = _backend()
    with specialist_call(CATALOG):
        kwargs = backend._with_plan_constraint({"max_new_tokens": 8})
    [processor] = list(kwargs["logits_processor"])
    assert isinstance(processor, SpecialistCallConstraint)
    assert backend._specialist_constraint_used is processor
    assert getattr(backend, "_plan_constraint_used", None) is None
    assert kwargs["max_new_tokens"] == 8


def test_a_routing_plan_keeps_precedence_inside_both_scopes():
    backend = _backend()
    with specialist_call(CATALOG), routing_plan(("proxmox_backups",)):
        kwargs = backend._with_plan_constraint({"max_new_tokens": 8})
    [processor] = list(kwargs["logits_processor"])
    assert isinstance(processor, RoutingPlanConstraint)
    assert getattr(backend, "_specialist_constraint_used", None) is None


def test_the_specialist_constraint_joins_processors_a_caller_already_gave():
    from transformers import LogitsProcessor, LogitsProcessorList

    class Mine(LogitsProcessor):
        def __call__(self, input_ids, scores):
            return scores

    backend = _backend()
    mine = Mine()
    with specialist_call(CATALOG):
        kwargs = backend._with_plan_constraint({"logits_processor": LogitsProcessorList([mine])})
    processors = list(kwargs["logits_processor"])
    assert processors[0] is mine and isinstance(processors[1], SpecialistCallConstraint)


def test_the_call_table_is_built_once_per_backend_for_specialists():
    backend = _backend()
    with specialist_call(CATALOG):
        backend._with_plan_constraint({})
        first = backend._plan_token_table
        backend._with_plan_constraint({})
    assert backend._plan_token_table is first
    assert isinstance(first, CallTokenTable) and first.size == 4


def test_an_unavailable_specialist_tokenizer_logs_the_specialist_tag(capsys):
    backend = ministral_hub.MinistralHubBackend.__new__(ministral_hub.MinistralHubBackend)
    backend.tokenizer = object()
    with specialist_call(CATALOG):
        kwargs = backend._with_plan_constraint({"max_new_tokens": 8})
    assert "logits_processor" not in kwargs
    assert "[SPECIALIST_CONSTRAINT] not used error_type=AttributeError" in capsys.readouterr().out


def test_a_specialist_generation_logs_and_clears_its_summary(tmp_path, monkeypatch, capsys):
    seen = []

    class Model:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            seen.append(kwargs.get("logits_processor"))
            ids = kwargs["input_ids"]
            return torch.cat([ids, torch.tensor([[1, 2]])], dim=1)

    class Tok:
        tokenizer = _backend().tokenizer.tokenizer

        def apply_chat_template(self, messages, return_tensors="pt", return_dict=True):
            ids = [5 + index for index in range(40)]
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}

        def decode(self, tokens):
            return "{}"

    backend = ministral_hub.MinistralHubBackend.__new__(ministral_hub.MinistralHubBackend)
    backend.model, backend.tokenizer = Model(), Tok()
    backend.model_path = tmp_path / "hub"
    backend._active_profile_adapter, backend._hub_overlay_applied = None, False
    backend._clean_response = lambda text: text
    monkeypatch.delenv("HUB_PREFIX_CACHE_DIR", raising=False)
    backend._prefix_cache = None
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    with specialist_call(CATALOG):
        backend._generate_output(messages, 4)

    assert isinstance(list(seen[0])[0], SpecialistCallConstraint)
    assert "[SPECIALIST_CONSTRAINT] tools=1 steps=0 changed=0 repeats=0 stopped=False" in capsys.readouterr().out
    assert getattr(backend, "_specialist_constraint_used", None) is None

    backend._generate_output(messages, 4)

    assert seen[1] is None
    assert "[SPECIALIST_CONSTRAINT]" not in capsys.readouterr().out
