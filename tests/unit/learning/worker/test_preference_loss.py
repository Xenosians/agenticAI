"""DPO without logits for prompt positions (25 Nov 2026: DPO ran out of memory on Kaggle's 15 GB T4).

TRL 1.12's DPO computes the vocabulary logits for every position of prompt plus answer, for the chosen and
the rejected answer, in the policy and again in the reference forward. On a 150k-token vocabulary and a
3k-token specialist prompt that is gigabytes (the failed run asked for 3.13 GiB more with 12.84 GiB in
use), although only the answer positions are ever scored. The worker's SFT already asks the model for the
answer positions only (``answer_only_loss``); this does the same for DPO and must give TRL's exact loss
and gradients.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("trl")

from tests.unit.learning.worker.test_stages import _tiny_base  # noqa: E402

LONG_PROMPT = "check the host and answer with one tool call " * 4


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _tiny_base(tmp_path_factory.mktemp("tiny-dpo") / "base")


def _trainer(tiny, tmp_path, *, loss_type="sigmoid"):
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    from learning.worker.loss import answer_only_preference_trainer
    from learning.worker.stages import pretokenized

    tokenizer = AutoTokenizer.from_pretrained(tiny)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(tiny)
    rows = []
    for prompt, chosen, rejected in ((LONG_PROMPT, '[{"name":"ping"}]', "I cannot help."),
                                     (LONG_PROMPT + "for the router", '[{"name":"ping","arguments":{}}]', "no")):
        rows.append({"prompt_ids": tokenizer(prompt)["input_ids"],
                     "chosen_ids": tokenizer(chosen)["input_ids"] + [tokenizer.eos_token_id],
                     "rejected_ids": tokenizer(rejected)["input_ids"] + [tokenizer.eos_token_id]})
    from datasets import Dataset

    trainer = pretokenized(answer_only_preference_trainer(DPOTrainer))(
        model=model, ref_model=None,
        args=DPOConfig(output_dir=str(tmp_path / "dpo"), report_to=[], use_cpu=True, bf16=False, fp16=False,
                       per_device_train_batch_size=2, remove_unused_columns=False, max_length=512, beta=0.1,
                       loss_type=[loss_type], logging_steps=1, disable_tqdm=True),
        train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
        peft_config=LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", lora_dropout=0.0,
                               init_lora_weights=False, task_type="CAUSAL_LM"))
    batch = trainer.data_collator([trainer.train_dataset[0], trainer.train_dataset[1]])
    return trainer, batch


def _trl_loss(trainer, batch):
    from trl import DPOTrainer

    return DPOTrainer._compute_loss(trainer, trainer.model, batch, False)


@pytest.mark.parametrize("loss_type", ["sigmoid", "ipo", "hinge"])
def test_the_answer_only_loss_equals_trls_loss(tiny, tmp_path, loss_type):
    trainer, batch = _trainer(tiny, tmp_path, loss_type=loss_type)
    trainer.model.eval()
    with torch.no_grad():
        lean = trainer._compute_loss(trainer.model, batch, False)
        reference = _trl_loss(trainer, batch)
    assert torch.allclose(lean, reference, rtol=1e-5, atol=1e-6), (lean, reference)
    assert float(reference) != 0.0


def test_the_answer_only_loss_gives_trls_gradients(tiny, tmp_path):
    trainer, batch = _trainer(tiny, tmp_path)
    model = trainer.model
    model.train()
    gradients = []
    for compute in (lambda: _trl_loss(trainer, batch), lambda: trainer._compute_loss(model, batch, False)):
        model.zero_grad(set_to_none=True)
        compute().backward()
        gradients.append({name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()
                          if parameter.requires_grad and parameter.grad is not None})
    trl_gradients, lean_gradients = gradients
    assert trl_gradients and trl_gradients.keys() == lean_gradients.keys()
    # The two paths sum the same fp32 terms in a different order, so they agree to fp32 rounding of the
    # largest gradient, not of each element: on GitHub's AVX2 runner one near-zero element differed by
    # 6.6e-7 against gradients up to 0.93 (cosine 1.0), past an absolute 1e-7 that AVX-512 happened to meet.
    scale = max(float(value.abs().max()) for value in trl_gradients.values())
    for name, value in trl_gradients.items():
        assert torch.allclose(value, lean_gradients[name], rtol=1e-4, atol=1e-5 * scale), name


def test_no_forward_materialises_logits_for_prompt_positions(tiny, tmp_path):
    trainer, batch = _trainer(tiny, tmp_path)
    shapes = []
    head = trainer.model.get_base_model().lm_head
    handle = head.register_forward_hook(lambda module, inputs, output: shapes.append(tuple(output.shape)))
    try:
        with torch.no_grad():
            trainer._compute_loss(trainer.model, batch, False)
    finally:
        handle.remove()
    length = batch["input_ids"].shape[1]
    first = int(batch["completion_mask"].bool().float().argmax(dim=1).min())
    keep = length - first + 1
    # The policy and the reference forward each return logits only from the position before the first answer.
    assert [shape[1] for shape in shapes] == [keep, keep]
    assert keep < length // 2


def test_a_setting_the_answer_only_path_does_not_cover_uses_trls_own_loss(tiny, tmp_path, monkeypatch):
    from trl import DPOTrainer

    trainer, batch = _trainer(tiny, tmp_path)
    called = []
    monkeypatch.setattr(DPOTrainer, "_compute_loss",
                        lambda self, model, inputs, return_outputs: called.append(1) or torch.tensor(0.5))
    trainer.use_weighting = True        # WPO weighting needs the full logits: TRL's path, unchanged
    assert float(trainer._compute_loss(trainer.model, batch, False)) == 0.5 and called == [1]


def test_the_training_metrics_are_still_logged(tiny, tmp_path):
    trainer, batch = _trainer(tiny, tmp_path)
    trainer.model.train()
    trainer._compute_loss(trainer.model, batch, False)
    metrics = trainer._metrics["train"]
    for key in ("rewards/chosen", "rewards/rejected", "rewards/accuracies", "rewards/margins", "logps/chosen",
                "logps/rejected", "mean_token_accuracy", "num_tokens"):
        assert metrics[key], key


def test_the_dpo_stage_trains_with_the_answer_only_trainer(tmp_path, tiny, monkeypatch):
    from learning.worker import stages as stages_module
    from tests.unit.learning.worker.test_stages import ANSWER, TRAIN_TARGETS, _messages, _write_jsonl, make_job, run, stage

    built = []
    original = stages_module.answer_only_preference_trainer

    def recording(base):
        trainer = original(base)
        built.append(base.__name__)
        return trainer

    monkeypatch.setattr(stages_module, "answer_only_preference_trainer", recording)
    job = make_job(tmp_path, tiny, stages=["dpo"], dpo={"epochs": 1, "learning_rate": 0.001, "max_length": 256,
                                                         "gradient_accumulation": 1, "self_generated_pairs": False})
    _write_jsonl(job.parent / "data/preferences.jsonl", [
        {"prompt_messages": _messages(f"check {target}"), "chosen": ANSWER, "rejected": "I cannot help."}
        for target in TRAIN_TARGETS[:4]])
    result = run(job, tmp_path / "out")
    dpo = stage(result, "dpo")
    assert built == ["DPOTrainer"]
    # One of the four pairs is held out for the fit guard (owner, 1 Dec 2026), never trained on.
    assert dpo["ran"] and (dpo["pairs"], dpo["validation_pairs"]) == (3, 1) and dpo["first_loss"] is not None
