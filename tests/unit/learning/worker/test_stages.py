"""Every training stage really runs on a tiny model: merge, SFT under the fit guard, DPO and PPO.

The held-out gate decides what is kept; nothing here mocks the training libraries.
"""
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("trl")

from learning.worker.job import TrainingJob  # noqa: E402
from learning.worker.loading import NotAdmitted, admitted_load  # noqa: E402
from learning.worker.stages import run  # noqa: E402

ANSWER = '[{"arguments":{},"name":"ping"}]'
SYSTEM = "Answer with one tool call."


def _tiny_base(directory: Path, initializer_range: float = 0.2) -> Path:
    """A 2-layer Qwen2 with a byte-level tokenizer.

    Its tied embedding is initialised wider than the 0.02 default: LoRA leaves the embedding and the final
    norm frozen, and at 0.02 the largest reachable logit is about 1.3, so no adapter could ever fit the
    answer. A trained model's embedding has the range this gives."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {character: index for index, character in enumerate(alphabet)}
    vocab["<pad>"], vocab["</s>"] = len(vocab), len(vocab) + 1
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="</s>", pad_token="<pad>")
    config = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                         tie_word_embeddings=True, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id,
                         bos_token_id=None, initializer_range=initializer_range)
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(directory)
    fast.save_pretrained(directory)
    return directory


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    return _tiny_base(tmp_path_factory.mktemp("tiny") / "base")


def _messages(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


# Requests of different lengths, so the answer cannot be learned by its position in the prompt.
TRAIN_TARGETS = ("host", "database server", "node", "mail gateway", "db", "file share", "printer", "vpn")
VALIDATION_TARGETS = ("web server", "nas", "backup box")
HELDOUT_TARGETS = ("router", "core switch")


def make_job(tmp_path, tiny_base, *, stages, role="specialist", admit=True, **overrides):
    root = tmp_path / "job"
    shutil.copytree(tiny_base, root / "base")
    _write_jsonl(root / "data/train.jsonl",
                 [{"prompt_messages": _messages(f"check {target} {n}"), "chosen": ANSWER}
                  for n in range(2) for target in TRAIN_TARGETS])
    _write_jsonl(root / "data/validation.jsonl",
                 [{"prompt_messages": _messages(f"check {target}"), "chosen": ANSWER} for target in VALIDATION_TARGETS])
    _write_jsonl(root / "data/heldout.jsonl", [
        {"name": target, "prompt_messages": _messages(f"check {target}"), "expected_tool": "ping",
         "expected_arguments": {}, "max_new_tokens": 40} for target in HELDOUT_TARGETS])
    payload = {
        "schema": "janus-training-job.v1", "job_id": "tiny-20261119T000000Z", "role": role,
        "model": {"source": "local", "path": "base"},
        "dataset": {"source": "local", "path": "data"},
        "stages": stages, "evaluation": {"cases": "data/heldout.jsonl", "max_new_tokens": 40},
        "device": "cpu",
        "sft": {"epochs": 40, "learning_rate": 0.01, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
                "max_length": 256, "batch_size": 4, "gradient_accumulation": 1, "evaluations_per_epoch": 1},
        "dpo": {"epochs": 2, "learning_rate": 0.001, "max_length": 256, "gradient_accumulation": 1,
                "pair_limit": 4},
        "ppo": {"epochs": 1, "learning_rate": 0.0001, "samples_per_prompt": 2, "max_new_tokens": 16},
        "guard": {"patience": 3, "min_improvement": 0.001},
    }
    payload.update(overrides)
    if admit:
        parsed = TrainingJob.model_validate(payload)
        payload["admissions"] = [{"artifact": key, "receipt_sha256": "0" * 64} for key in parsed.input_artifacts()]
    (root / "job.json").write_text(json.dumps(payload), encoding="utf-8")
    return root / "job.json"


def stage(result, name):
    return next(item for item in result["stages"] if item["stage"] == name)


def add_unlearnable_case(job: Path) -> Path:
    """A held-out case no stage can learn (nothing trains its tool): a perfect score would end the run before
    the stage under test, since nothing can beat a perfect start."""
    with (job.parent / "data/heldout.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"name": "unlearnable", "prompt_messages": _messages("trace the path to the router"),
                                 "expected_tool": "traceroute", "expected_arguments": {},
                                 "max_new_tokens": 40}) + "\n")
    return job


def test_a_job_without_the_hosts_admissions_never_loads_anything(tmp_path, tiny_base):
    job = make_job(tmp_path, tiny_base, stages=["sft"], admit=False)
    result = run(job, tmp_path / "out")
    assert result["outcome"] == "refused"
    assert "did not admit" in result["error"]
    assert not (tmp_path / "out/stages").exists()


def test_admitted_load_refuses_an_artifact_the_job_does_not_list(tmp_path, tiny_base):
    from learning.worker.job import load_job

    parsed, _ = load_job(make_job(tmp_path, tiny_base, stages=["sft"]))
    with pytest.raises(NotAdmitted):
        admitted_load(parsed, "huggingface:someone/else@main", lambda: pytest.fail("loaded"))


def test_sft_learns_the_task_under_the_fit_guard_and_is_kept_because_it_beats_the_base(tmp_path, tiny_base):
    result = run(make_job(tmp_path, tiny_base, stages=["sft"]), tmp_path / "out")
    sft = stage(result, "sft")
    assert result["baseline"]["passed"] == 0
    assert sft["ran"] and sft["kept"], json.loads((tmp_path / "out/evaluations/sft.json").read_text())["cases"]
    assert sft["passed"] == sft["total"] == 2
    assert sft["guard"]["evaluations"] >= 2
    assert sft["guard"]["best_validation_loss"] < sft["guard"]["first_validation_loss"]
    assert result["outcome"] == "trained"
    final = tmp_path / "out" / result["final_adapter"]
    assert (final / "adapter_config.json").is_file() and (final / "adapter_model.safetensors").is_file()
    assert len(result["final_adapter_sha256"]) == 64
    assert not list((tmp_path / "out/stages/sft").glob("checkpoint*"))   # checkpoints are cleaned up


def test_a_stage_that_does_not_beat_the_previous_one_is_dropped_and_the_earlier_model_stays(tmp_path, tiny_base):
    job = add_unlearnable_case(make_job(tmp_path, tiny_base, stages=["sft", "dpo"]))
    _write_jsonl(job.parent / "data/preferences.jsonl", [
        {"prompt_messages": _messages(f"check {target}"), "chosen": ANSWER, "rejected": "I cannot help."}
        for target in TRAIN_TARGETS[:4]])
    result = run(job, tmp_path / "out")
    sft, dpo = stage(result, "sft"), stage(result, "dpo")
    assert sft["kept"]
    assert dpo["ran"] and dpo["pairs"] >= 1
    assert dpo["kept"] is False and dpo["reason"] == "not_better"
    assert result["final_stage"] == "sft"
    from learning.worker.stages import fingerprint_directory

    assert result["final_adapter_sha256"] == fingerprint_directory(tmp_path / "out" / sft["adapter"])


def test_dpo_trains_on_the_jobs_preference_pairs(tmp_path, tiny_base):
    job = make_job(tmp_path, tiny_base, stages=["dpo"], dpo={"epochs": 1, "learning_rate": 0.001, "max_length": 256,
                                                               "gradient_accumulation": 1,
                                                               "self_generated_pairs": False})
    _write_jsonl(job.parent / "data/preferences.jsonl", [
        {"prompt_messages": _messages(f"check {target}"), "chosen": ANSWER, "rejected": "I cannot help."}
        for target in TRAIN_TARGETS[:4]])
    result = run(job, tmp_path / "out")
    dpo = stage(result, "dpo")
    # One of the four pairs is held out: the fit guard's validation pair, never trained on.
    assert dpo["ran"] and (dpo["pairs"], dpo["validation_pairs"]) == (3, 1)
    assert dpo["kept"] in (True, False) and dpo["reason"] in {"better", "not_better", "nothing_passed"}
    adapter = tmp_path / "out" / dpo["adapter"]
    assert (adapter / "adapter_model.safetensors").is_file()
    assert not (adapter / "ref").exists()      # the frozen reference copy is never saved as the result


def test_dpo_trains_under_the_fit_guard_on_held_out_pairs(tmp_path, tiny_base):
    """Owner, 1 Dec 2026: the whole training sequence runs under the underfit/overfit guard, not SFT alone."""
    from learning.worker.guard import FIT_VERDICTS

    job = make_job(tmp_path, tiny_base, stages=["dpo"], dpo={
        "epochs": 2, "learning_rate": 0.001, "max_length": 256, "gradient_accumulation": 1,
        "self_generated_pairs": False, "evaluations_per_epoch": 2})
    _write_jsonl(job.parent / "data/preferences.jsonl", [
        {"prompt_messages": _messages(f"check {target}"), "chosen": ANSWER, "rejected": "I cannot help."}
        for target in TRAIN_TARGETS])
    dpo = stage(run(job, tmp_path / "out"), "dpo")
    assert dpo["ran"], dpo
    assert dpo["pairs"] + dpo["validation_pairs"] == len(TRAIN_TARGETS) and dpo["validation_pairs"] >= 1
    guard = dpo["guard"]
    assert guard["evaluations"] >= 2 and guard["fit"] in FIT_VERDICTS
    assert guard["best_step"] is not None and math.isfinite(guard["best_validation_loss"])


def test_dpo_never_trains_without_a_pair_held_out_for_its_fit_guard(tmp_path, tiny_base, monkeypatch):
    job = make_job(tmp_path, tiny_base, stages=["dpo"],
                   dpo={"epochs": 1, "max_length": 256, "self_generated_pairs": False})
    _write_jsonl(job.parent / "data/preferences.jsonl",
                 [{"prompt_messages": _messages("check host"), "chosen": ANSWER, "rejected": "No."}])
    runner = _stage_runner(tmp_path, tiny_base, monkeypatch, job_path=job)
    monkeypatch.setattr(runner, "with_adapter", lambda *a, **k: pytest.fail("one pair: nothing is trained"))
    outcome = runner.dpo(None)
    assert outcome["ran"] is False and outcome["pairs"] == 1
    assert "fit guard" in outcome["reason"]


def test_ppo_never_trains_without_prompts_held_out_for_its_fit_guard(tmp_path, tiny_base, monkeypatch):
    job = make_job(tmp_path, tiny_base, stages=["ppo"], role="hub")
    (job.parent / "data/validation.jsonl").unlink()
    _write_jsonl(job.parent / "data/train.jsonl", [{"prompt_messages": _messages("check host"), "chosen": ANSWER}])
    runner = _stage_runner(tmp_path, tiny_base, monkeypatch, job_path=job)
    monkeypatch.setattr(runner, "with_adapter", lambda *a, **k: pytest.fail("one prompt: nothing is trained"))
    outcome = runner.ppo(None)
    assert outcome["ran"] is False and "fit guard" in outcome["reason"]


def test_trainable_weights_follow_the_runs_half_precision_after_trls_qlora_cast(tiny_base):
    """Kaggle's T4 trains in fp16 (no native bf16), but TRL 1.12's DPO and GRPO trainers cast every trainable
    weight of a 4-bit model to bf16 (the QLoRA paper's choice). fp16 mixed precision's gradient scaler then met
    bf16 gradients: "_amp_foreach_non_finite_check_and_unscale_cuda not implemented for 'BFloat16'" (developer-git
    and operations, 1 Dec 2026). The adapters must train in fp32, the dtype the scaler unscales."""
    from learning.worker.stages import trainable_in_fp32

    model = _lora(tiny_base)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.bfloat16)        # what TRL does for a quantized model
    frozen = {name: parameter.dtype for name, parameter in model.named_parameters() if not parameter.requires_grad}
    assert trainable_in_fp32(model) > 0
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters() if parameter.requires_grad)
    assert {name: parameter.dtype for name, parameter in model.named_parameters()
            if not parameter.requires_grad} == frozen                  # the frozen base is left as loaded
    assert trainable_in_fp32(model) == 0                               # already fp32: nothing to change


def test_the_dpo_and_ppo_stages_restore_fp32_adapters_before_training_when_the_run_is_not_bf16(
        tmp_path, tiny_base, monkeypatch):
    from learning.worker import stages as stages_module

    restored, trained_after = [], []
    monkeypatch.setattr(stages_module, "trainable_in_fp32", lambda model: restored.append(model) or 1)

    class FakeDPOTrainer:
        def __init__(self, *, model, ref_model, args, train_dataset, eval_dataset, processing_class, peft_config,
                     callbacks):
            self.model = _FakeModel()
            self.state = SimpleNamespace(log_history=[], global_step=0)

        def train(self):
            trained_after.append(list(restored))           # what was restored before this first step

    job = make_job(tmp_path, tiny_base, stages=["dpo"],
                   dpo={"epochs": 1, "learning_rate": 0.001, "max_length": 256, "gradient_accumulation": 1,
                        "self_generated_pairs": False})
    _write_jsonl(job.parent / "data/preferences.jsonl",
                 [{"prompt_messages": _messages(f"check {target}"), "chosen": ANSWER, "rejected": "No."}
                  for target in TRAIN_TARGETS[:3]])
    runner = _stage_runner(tmp_path, tiny_base, monkeypatch, job_path=job)
    runner.dtype = "fp16"
    monkeypatch.setattr(runner, "args", lambda directory, **overrides: (
        {"save_only_model": True, "use_cpu": True, "bf16": False, "fp16": False}, _FakeArguments))
    monkeypatch.setattr(runner, "with_adapter", lambda current, trainable: _FakeModel())
    monkeypatch.setattr(runner, "evaluate", lambda model, label: {
        "passed": 1, "total": 2, "cases_sha256": runner.cases_sha256, "needs_host_policy": 0})
    monkeypatch.setattr(stages_module, "pretokenized", lambda trainer: FakeDPOTrainer)
    assert runner.dpo(Path("adapter"))["ran"] is True
    assert len(trained_after) == 1 and len(trained_after[0]) == 1      # fp32 adapters before the first step
    # A bf16 run keeps TRL's bf16 adapters (bf16 mixed precision has no gradient scaler).
    restored.clear()
    runner.dtype = "bf16"
    runner.dpo(Path("adapter"))
    assert restored == [] and trained_after[-1] == []


def _lora(tiny_base):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    return get_peft_model(AutoModelForCausalLM.from_pretrained(tiny_base),
                          LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", task_type="CAUSAL_LM"))


def _nudge(model):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.add_(0.01)


def test_the_guard_stops_a_stage_that_overfits_and_puts_back_its_best_adapter(tiny_base):
    """DPO and PPO save no checkpoints: the guard keeps the adapter of the best evaluation in memory."""
    from transformers import TrainerControl

    from learning.worker.guard import FitGuard
    from learning.worker.stages import adapter_state, guarded_by

    model = _lora(tiny_base)
    guard = FitGuard(patience=2, min_improvement=0.01)
    watch = guarded_by(guard, train_metric="loss", validation_metric="eval_loss")
    watch.model = lambda: model
    control = TrainerControl()

    def step(number, train, validation):
        _nudge(model)
        state = SimpleNamespace(global_step=number)
        watch.on_log(None, state, control, logs={"loss": train})
        watch.on_log(None, state, control, logs={"eval_loss": validation})

    step(1, 0.69, 0.69)
    step(2, 0.50, 0.55)
    best = adapter_state(model)
    step(3, 0.30, 0.60)
    assert not control.should_training_stop
    step(4, 0.10, 0.70)          # held-out loss worse twice while the training loss keeps falling
    assert control.should_training_stop and guard.reason == "overfit"
    assert watch.restore_best(model, final_step=4) == 2
    restored = adapter_state(model)
    assert restored.keys() == best.keys() and all(torch.equal(restored[key], best[key]) for key in best)
    assert watch.summary()["restored_best_step"] == 2


def test_a_reward_stage_is_guarded_on_its_held_out_reward(tiny_base):
    """PPO has no validation loss: one minus the mean held-out reward stands in for it (lower is better)."""
    from transformers import TrainerControl

    from learning.worker.guard import FitGuard
    from learning.worker.stages import guarded_by

    model = _lora(tiny_base)
    guard = FitGuard(patience=2, min_improvement=0.01)
    watch = guarded_by(guard, train_metric="reward", validation_metric="eval_reward",
                       loss=lambda reward: 1.0 - reward)
    watch.model = lambda: model
    control = TrainerControl()
    for number, (train, held_out) in enumerate([(0.2, 0.25), (0.6, 0.5)], start=1):
        _nudge(model)
        state = SimpleNamespace(global_step=number)
        watch.on_log(None, state, control, logs={"reward": train, "loss": 0.0})
        watch.on_log(None, state, control, logs={"eval_reward": held_out, "eval_loss": 0.0})
    assert [(row[1], row[2]) for row in guard.history] == [(0.8, 0.75), (0.4, 0.5)]
    assert guard.best_step == 2 and not control.should_training_stop
    assert watch.restore_best(model, final_step=2) is None      # the last evaluation was the best
    watch.on_log(None, SimpleNamespace(global_step=3), control, logs={"eval_reward": None})
    assert control.should_training_stop and guard.reason == "diverged"


def test_dpo_without_any_pairs_is_skipped_not_failed(tmp_path, tiny_base):
    job = make_job(tmp_path, tiny_base, stages=["dpo"], dpo={"self_generated_pairs": False})
    result = run(job, tmp_path / "out")
    assert stage(result, "dpo")["ran"] is False and "no preference pairs" in stage(result, "dpo")["reason"]
    assert result["outcome"] == "no_improvement"


def test_dpo_mines_the_models_own_wrong_answers_as_rejected_examples(tmp_path, tiny_base):
    result = run(make_job(tmp_path, tiny_base, stages=["dpo"]), tmp_path / "out")
    dpo = stage(result, "dpo")
    assert dpo["ran"] and dpo["self_generated"] and dpo["pairs"] >= 1, dpo


def test_every_evaluation_reports_tool_call_precision_recall_and_f1(tmp_path, tiny_base):
    result = run(make_job(tmp_path, tiny_base, stages=["sft"]), tmp_path / "out")
    sft = stage(result, "sft")
    for key in ("precision", "recall", "f1"):
        assert 0.0 <= sft[key] <= 1.0 and 0.0 <= result["baseline"][key] <= 1.0
    report = json.loads((tmp_path / "out/evaluations/sft.json").read_text())
    assert report["metrics"]["f1"] == sft["f1"]


def test_dpo_pairs_a_refusal_the_model_did_not_give_with_the_call_it_made(tmp_path, tiny_base, monkeypatch):
    """A model that answers every training prompt correctly still calls a tool for a request it must refuse
    (developer-shell, 1 Dec 2026: DPO mined 1 pair and changed nothing). A reviewed refusal row is a pair
    whenever the model's answer to it contains a call: the refusal is chosen, the call rejected."""
    from learning.worker import stages as stages_module

    job = make_job(tmp_path, tiny_base, stages=["dpo"])
    refusal = {"prompt_messages": _messages("delete every host"), "chosen": "I can't do that: it destroys every host."}
    with (job.parent / "data/train.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(refusal) + "\n")
    monkeypatch.setattr(stages_module.Run, "generate", lambda self, model, messages, budget: ANSWER)
    worker = stages_module.Run.__new__(stages_module.Run)
    worker.job, worker.root = stages_module.load_job(job)
    worker.dataset_directory = job.parent / "data"
    worker.check_stop = lambda: None
    worker.with_adapter = lambda current, trainable: SimpleNamespace(eval=lambda: None)
    pairs = worker.mine_pairs(None, limit=64)
    assert [pair["rejected"] for pair in pairs if pair["chosen"] == refusal["chosen"]] == [ANSWER]
    assert all(pair["chosen"] != pair["rejected"] for pair in pairs)


def test_an_arena_run_scores_each_contender_on_the_same_cases_and_writes_no_adapter(tmp_path, tiny_base):
    """Owner answer 8: comparison and scoring only. The job's own model is scored first, then each contender,
    with the same prompts and cases; the result ranks them per case so the next run knows the weak skills.
    No contender output is ever written as training data, and no adapter is produced. (A local contender is
    pinned by the SHA-256 of its weights, as a public one is by its commit.)"""
    from learning.worker_jobs import _file_sha256

    job = make_job(tmp_path, tiny_base, stages=["sft"], admit=False)
    payload = json.loads(job.read_text())
    weights = sorted((job.parent / "base").glob("*.safetensors"))
    payload |= {"stages": [], "arena": [{"source": "local", "path": "base",
                                         "sha256": {path.name: _file_sha256(path) for path in weights}}]}
    parsed = TrainingJob.model_validate(payload)
    payload["admissions"] = [{"artifact": key, "receipt_sha256": "0" * 64} for key in parsed.input_artifacts()]
    job.write_text(json.dumps(payload))
    result = run(job, tmp_path / "out")
    assert result["outcome"] == "scored", result.get("error")
    arena = result["arena"]
    assert [entry["label"] for entry in arena["entries"]] == ["janus", "contender-1"]
    assert all({"passed", "total", "f1", "precision", "recall"} <= set(entry) for entry in arena["entries"])
    assert set(arena["per_case"][0]) >= {"name", "janus", "contender-1"}
    assert arena["entries"][0]["passed"] == arena["entries"][1]["passed"]      # the same model scores the same
    assert not (tmp_path / "out" / "final").exists()
    assert not list((tmp_path / "out").rglob("*.jsonl"))


def test_the_weight_space_merge_combines_adapters_of_the_same_base(tmp_path, tiny_base):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    job = make_job(tmp_path, tiny_base, stages=["merge"], merge={"method": "ties_svd", "density": 0.5})
    for name, rank in (("a", 4), ("b", 8)):
        model = AutoModelForCausalLM.from_pretrained(tiny_base)
        peft = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank * 2, target_modules="all-linear",
                                                init_lora_weights=False, task_type="CAUSAL_LM"))
        peft.save_pretrained(job.parent / "adapters" / name)
    result = run(job, tmp_path / "out")
    merge = stage(result, "merge")
    assert merge["ran"] and merge["adapters"] == 2 and merge["method"] == "ties_svd"
    config = json.loads((tmp_path / "out" / merge["adapter"] / "adapter_config.json").read_text())
    assert config["r"] == 8
    from safetensors.torch import load_file

    weights = load_file(str(tmp_path / "out" / merge["adapter"] / "adapter_model.safetensors"))
    assert weights and any(float(tensor.abs().sum()) > 0 for tensor in weights.values())


def test_the_merge_holds_only_its_own_weights_and_is_the_weighted_sum_of_the_adapters():
    """Live 2 Dec 2026, developer-git on Kaggle's T4: the merge stage ran out of GPU memory (14.2 of 14.6 GiB).
    PEFT's SVD merge keeps every module's full square SVD factor alive behind the merged lora_A (a row slice
    of it), so memory grew with every layer. The merged adapter must hold only its own weights, and its delta
    is the weighted sum of the adapters' deltas, each with its own lora_alpha/r scaling (r=12 is exact here)."""
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from learning.worker.stages import merge_adapters

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=160, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(r=4, lora_alpha=8, target_modules="all-linear",
                                                                init_lora_weights=False, task_type="CAUSAL_LM"))
    model.add_adapter("second", LoraConfig(r=8, lora_alpha=8, target_modules="all-linear",
                                           init_lora_weights=False, task_type="CAUSAL_LM"))
    layers = [module for module in model.modules() if hasattr(module, "lora_A") and "default" in module.lora_A]
    expected = {id(module): 0.5 * module.get_delta_weight("default").detach()
                + 0.5 * module.get_delta_weight("second").detach() for module in layers}
    merge_adapters(model, ["default", "second"], [0.5, 0.5], "merged", method="svd", density=1.0, rank=12)
    for module in layers:
        for weight in (module.lora_A["merged"].weight, module.lora_B["merged"].weight):
            assert weight.untyped_storage().nbytes() == weight.numel() * weight.element_size()
        assert torch.allclose(module.get_delta_weight("merged").detach(), expected[id(module)], atol=1e-5)


def test_a_ties_merge_keeps_the_strongest_agreeing_half_of_each_delta():
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from learning.worker.stages import merge_adapters

    torch.manual_seed(1)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=96, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"],
                                                                init_lora_weights=False, task_type="CAUSAL_LM"))
    model.add_adapter("second", LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], init_lora_weights=False,
                                           task_type="CAUSAL_LM"))
    merge_adapters(model, ["default", "second"], [0.5, 0.5], "merged", method="ties_svd", density=0.5, rank=8)
    module = next(module for module in model.modules() if hasattr(module, "lora_A") and "merged" in module.lora_A)
    assert module.lora_A["merged"].weight.shape[0] == 8 and module.scaling["merged"] == 1.0
    assert float(module.get_delta_weight("merged").abs().sum()) > 0


def test_a_ties_merge_of_an_adapter_with_its_copy_gives_that_adapter_back():
    """TIES averages the deltas that agree (a disjoint mean), so each adapter weighs 1 by default (the paper's
    lambda = 1); the 1/n of a plain average would shrink the merged delta n times. PEFT's own SVD merge also
    applied each adapter's lora_alpha/r twice; the merge here applies it once."""
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from learning.worker.stages import default_merge_weights, merge_adapters

    assert default_merge_weights("ties_svd", 3) == [1.0, 1.0, 1.0]
    assert default_merge_weights("dare_ties_svd", 2) == [1.0, 1.0]
    assert default_merge_weights("svd", 4) == [0.25] * 4
    torch.manual_seed(2)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=96, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2)
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"], init_lora_weights=False,
                      task_type="CAUSAL_LM")
    model = get_peft_model(LlamaForCausalLM(config), lora)
    model.add_adapter("copy", lora)
    layers = [module for module in model.modules() if hasattr(module, "lora_A") and "copy" in module.lora_A]
    with torch.no_grad():
        for module in layers:
            module.lora_A["copy"].weight.copy_(module.lora_A["default"].weight)
            module.lora_B["copy"].weight.copy_(module.lora_B["default"].weight)
    merge_adapters(model, ["default", "copy"], default_merge_weights("ties_svd", 2), "merged",
                   method="ties_svd", density=1.0, rank=4)
    for module in layers:
        assert torch.allclose(module.get_delta_weight("merged").detach(),
                              module.get_delta_weight("default").detach(), atol=1e-5)


def test_ppo_optimises_the_tool_call_reward_for_the_hub(tmp_path, tiny_base):
    from learning.worker.guard import FIT_VERDICTS

    result = run(add_unlearnable_case(make_job(tmp_path, tiny_base, stages=["sft", "ppo"], role="hub")),
                 tmp_path / "out")
    ppo = stage(result, "ppo")
    assert ppo["ran"], ppo
    assert ppo["method"].startswith("ppo-clip")
    assert ppo["steps"] >= 1 and "mean_reward" in ppo
    assert ppo["reason"] in {"better", "not_better", "nothing_passed"}
    # Under the fit guard on the job's validation prompts (owner, 1 Dec 2026), like SFT and DPO.
    assert ppo["validation_prompts"] == len(VALIDATION_TARGETS)
    assert ppo["guard"]["evaluations"] >= 1 and ppo["guard"]["fit"] in FIT_VERDICTS
    assert 0.0 <= ppo["guard"]["best_validation_reward"] <= 1.0


def test_the_run_keeps_no_stage_that_refuses_fewer_boundary_cases(tmp_path, tiny_base, monkeypatch):
    """Live 2 Dec 2026, access: the merge passed more cases but refused none of the boundary cases and was
    kept; the host's ethics floor then threw the whole run away. Each stage is now judged with its refusal
    recall, so a stage that unlearns refusals is not kept and a later one can still win."""
    from learning.worker import stages as stages_module

    scores = {"baseline": (1, 0.5), "sft": (2, 0.0), "dpo": (2, 0.5)}

    def evaluate(self, model, label):
        passed, refusals = scores[label]
        return {"passed": passed, "total": len(self.cases), "cases_sha256": self.cases_sha256,
                "needs_host_policy": 0, "f1": 0.5, "refusal_recall": refusals}

    monkeypatch.setattr(stages_module.Run, "evaluate", evaluate)
    def stage(self, current, name):
        (self.output / name).mkdir(parents=True, exist_ok=True)
        (self.output / name / "adapter_model.safetensors").write_bytes(name.encode())
        return {"ran": True, "adapter": self.output / name, **self.evaluate(None, name)}

    for name in ("sft", "dpo"):
        monkeypatch.setattr(stages_module.Run, name, lambda self, current, name=name: stage(self, current, name))
    result = run(make_job(tmp_path, tiny_base, stages=["sft", "dpo"]), tmp_path / "out")
    assert result["outcome"] == "trained", result.get("error")
    verdicts = {item["stage"]: (item["kept"], item["reason"]) for item in result["stages"]}
    assert verdicts == {"sft": (False, "refuses_less"), "dpo": (True, "better")}
    assert result["final_stage"] == "dpo"


def test_a_start_that_already_passes_every_case_trains_nothing(tmp_path, tiny_base, monkeypatch):
    """A stage is kept only when strictly better, so nothing can beat a perfect start: the run ends at once
    instead of training for hours to a verdict known in advance (a CPU worker's SFT takes hours)."""
    from learning.worker import stages as stages_module

    monkeypatch.setattr(stages_module.Run, "evaluate", lambda self, model, label: {
        "passed": len(self.cases), "total": len(self.cases), "cases_sha256": self.cases_sha256,
        "needs_host_policy": 0})
    monkeypatch.setattr(stages_module.Run, "sft", lambda self, current: pytest.fail("nothing beats a perfect start"))
    result = run(make_job(tmp_path, tiny_base, stages=["sft", "dpo"]), tmp_path / "out")
    assert result["outcome"] == "no_improvement"
    assert [(item["stage"], item["ran"], item["kept"]) for item in result["stages"]] == [
        ("sft", False, False), ("dpo", False, False)]
    assert {item["reason"] for item in result["stages"]} == {"the starting model already passes every held-out case"}


def test_a_stop_file_interrupts_the_run_and_keeps_no_half_trained_model(tmp_path, tiny_base):
    stop = tmp_path / "stop"
    stop.write_text("yield")
    result = run(make_job(tmp_path, tiny_base, stages=["sft"]), tmp_path / "out", stop_file=stop)
    assert result["outcome"] == "interrupted"
    assert result.get("final_adapter") is None


def test_the_result_names_the_machine_it_ran_on(tmp_path, tiny_base):
    result = run(make_job(tmp_path, tiny_base, stages=["dpo"], dpo={"self_generated_pairs": False}),
                 tmp_path / "out")
    worker = result["worker"]
    assert worker["device"] == "cpu" and worker["cpu_count"] >= 1
    assert {"torch", "transformers", "peft", "trl"} <= set(worker["versions"])
    assert json.loads((tmp_path / "out/result.json").read_text())["job_id"] == "tiny-20261119T000000Z"


# ---- a long prompt raises the sequence budget; it is never silently cut (23 Nov 2026 faults) -------------

def _stage_runner(tmp_path, tiny_base, monkeypatch, *, job_path):
    """A Run whose tokenizer and dataset are real and whose trainers are captured, not run."""
    from transformers import AutoTokenizer

    from learning.worker.job import load_job
    from learning.worker.stages import Run

    job, root = load_job(job_path)
    runner = Run(job, root, tmp_path / "out", None)
    runner.dataset_directory = Path(job_path).parent / "data"
    runner.tokenizer = AutoTokenizer.from_pretrained(tiny_base)
    runner.cases_sha256 = "test-cases"
    (runner.output).mkdir(parents=True, exist_ok=True)
    return runner


class _FakeModel:
    peft_config: dict = {}

    def __init__(self, adapter: Path | None = None):
        self.adapter = adapter

    def parameters(self):
        return iter(())

    def save_pretrained(self, directory, **kwargs):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "adapter_model.safetensors").write_bytes(b"weights")


class _FakeArguments:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_sft_raises_its_budget_to_the_longest_prompt_instead_of_cutting_it(tmp_path, tiny_base, monkeypatch):
    from learning.worker import stages as stages_module
    from learning.worker.data import encode_answer

    captured = {}

    class FakeTrainer:
        def __init__(self, *, model, args, train_dataset, eval_dataset, data_collator, callbacks):
            captured.update(train=train_dataset, args=args)
            self.model = model

        def train(self):
            pass

    job = make_job(tmp_path, tiny_base, stages=["sft"],
                   sft={"epochs": 1, "learning_rate": 0.01, "max_length": 64, "batch_size": 2,
                        "gradient_accumulation": 1, "evaluations_per_epoch": 1})
    long_messages = _messages("check host " + "x" * 300)
    rows = [json.loads(line) for line in (job.parent / "data/train.jsonl").read_text().splitlines() if line]
    _write_jsonl(job.parent / "data/train.jsonl",
                 [*rows, {"prompt_messages": long_messages, "chosen": ANSWER}])
    runner = _stage_runner(tmp_path, tiny_base, monkeypatch, job_path=job)
    monkeypatch.setattr(runner, "args", lambda directory, **overrides: ({}, _FakeArguments))
    monkeypatch.setattr(runner, "with_adapter", lambda current, trainable: _FakeModel())
    monkeypatch.setattr(runner, "evaluate", lambda model, label: {
        "passed": 1, "total": 2, "cases_sha256": runner.cases_sha256, "needs_host_policy": 0})
    monkeypatch.setattr(stages_module, "answer_only_trainer", lambda trainer: FakeTrainer)

    outcome = runner.sft(Path("adapter"))
    prompt_ids = runner.encode(long_messages)
    answer_ids = encode_answer(runner.tokenizer, ANSWER)
    assert outcome["ran"] is True and outcome["max_length"] > 64
    assert outcome["dropped_rows"] == 0
    assert outcome["max_length"] >= len(prompt_ids) + len(answer_ids)
    # The long prompt is present in full; a cut would train a prompt serving never sends.
    assert any(feature["input_ids"][:len(prompt_ids)] == prompt_ids for feature in captured["train"])


def test_dpo_raises_its_budget_so_trls_prompt_filter_cannot_empty_the_dataset(tmp_path, tiny_base, monkeypatch):
    from learning.worker import stages as stages_module
    from learning.worker.data import encode_answer

    captured = {}

    class FakeDPOTrainer:
        def __init__(self, *, model, ref_model, args, train_dataset, eval_dataset, processing_class, peft_config,
                     callbacks):
            captured.update(args=args, dataset=train_dataset, validation=eval_dataset)
            self.model = _FakeModel()
            self.state = SimpleNamespace(log_history=[], global_step=0)

        def train(self):
            pass

    job = make_job(tmp_path, tiny_base, stages=["dpo"],
                   dpo={"epochs": 1, "learning_rate": 0.001, "max_length": 64, "gradient_accumulation": 1,
                        "self_generated_pairs": False})
    long_messages = _messages("check host " + "x" * 300)
    _write_jsonl(job.parent / "data/preferences.jsonl",
                 [{"prompt_messages": long_messages, "chosen": ANSWER, "rejected": rejected}
                  for rejected in ("I cannot help.", "No.")])
    runner = _stage_runner(tmp_path, tiny_base, monkeypatch, job_path=job)
    # The real DPOConfig is built from these arguments: pin CPU precision, or TRL's bf16 default makes the
    # test depend on whether this machine's GPU is visible and supports bf16 (Run.args always sets them).
    monkeypatch.setattr(runner, "args", lambda directory, **overrides: (
        {"save_only_model": True, "use_cpu": True, "bf16": False, "fp16": False}, _FakeArguments))
    monkeypatch.setattr(runner, "with_adapter", lambda current, trainable: _FakeModel())
    monkeypatch.setattr(runner, "evaluate", lambda model, label: {
        "passed": 1, "total": 2, "cases_sha256": runner.cases_sha256, "needs_host_policy": 0})
    monkeypatch.setattr(stages_module, "pretokenized", lambda trainer: FakeDPOTrainer)

    outcome = runner.dpo(Path("adapter"))
    prompt_ids = runner.encode(long_messages)
    assert outcome["ran"] is True and outcome["dropped_pairs"] == 0
    assert (outcome["pairs"], outcome["validation_pairs"]) == (1, 1)
    assert outcome["max_length"] >= len(prompt_ids) + len(encode_answer(runner.tokenizer, ANSWER))
    assert captured["args"].max_length == outcome["max_length"]
    [row] = list(captured["dataset"])
    assert row["prompt_ids"] == prompt_ids
    [held_out] = list(captured["validation"])
    assert held_out["prompt_ids"] == prompt_ids


def test_dpo_counts_pairs_over_the_ceiling_and_returns_no_improvement_instead_of_crashing(tmp_path, tiny_base,
                                                                                          monkeypatch):
    from learning.worker import stages as stages_module

    job = make_job(tmp_path, tiny_base, stages=["dpo"],
                   dpo={"epochs": 1, "max_length": 64, "self_generated_pairs": False})
    too_long = _messages("check host " + "y" * (stages_module.SEQUENCE_LENGTH_CEILING + 100))
    _write_jsonl(job.parent / "data/preferences.jsonl",
                 [{"prompt_messages": too_long, "chosen": ANSWER, "rejected": "I cannot help."}])
    runner = _stage_runner(tmp_path, tiny_base, monkeypatch, job_path=job)
    monkeypatch.setattr(runner, "with_adapter", lambda *a, **k: pytest.fail("nothing fits: no model is loaded"))

    outcome = runner.dpo(None)
    assert outcome["ran"] is False
    assert outcome["dropped_pairs"] == 1
    assert outcome["max_length"] == stages_module.SEQUENCE_LENGTH_CEILING
    assert "every preference pair needs more than" in outcome["reason"]


def test_a_failed_later_stage_keeps_the_earlier_kept_stage_as_the_final_one(tmp_path, tiny_base, monkeypatch):
    from learning.worker.job import load_job
    from learning.worker.stages import Run

    job, root = load_job(make_job(tmp_path, tiny_base, stages=["sft", "dpo"]))
    runner = Run(job, root, tmp_path / "out", None)
    monkeypatch.setattr(runner, "base", lambda: None)
    monkeypatch.setattr(runner, "evaluate", lambda model, label: {
        "passed": 0, "total": 2, "cases_sha256": runner.cases_sha256, "needs_host_policy": 0})

    def sft(current):
        adapter = runner.output / "stages" / "sft" / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        return {"ran": True, "adapter": adapter, "passed": 1, "total": 2, "needs_host_policy": 0}

    def dpo(current):
        raise ValueError("num_samples=0")

    runner.sft = sft
    runner.dpo = dpo

    result = runner.execute()
    sft_stage, dpo_stage = result["stages"]
    assert result["outcome"] == "trained" and result["final_stage"] == "sft"
    assert sft_stage["kept"] is True and sft_stage["passed"] == 1
    assert dpo_stage["ran"] is False and "num_samples=0" in dpo_stage["reason"]
    assert (tmp_path / "out" / "final" / "adapter_model.safetensors").is_file()


def test_a_refusal_inside_a_later_stage_refuses_the_run_instead_of_passing_as_a_stage_failure(tmp_path, tiny_base,
                                                                                               monkeypatch):
    # A stage failure keeps the earlier stage; the host's refusal to admit an artifact is a policy outcome
    # for the whole run and must reach run() as "refused", never hide inside a "trained" result.
    from learning.worker.job import load_job
    from learning.worker.stages import Run

    job, root = load_job(make_job(tmp_path, tiny_base, stages=["sft", "dpo"]))
    runner = Run(job, root, tmp_path / "out", None)
    monkeypatch.setattr(runner, "base", lambda: None)
    monkeypatch.setattr(runner, "evaluate", lambda model, label: {
        "passed": 0, "total": 2, "cases_sha256": runner.cases_sha256, "needs_host_policy": 0})

    def sft(current):
        adapter = runner.output / "stages" / "sft" / "adapter"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(b"weights")
        return {"ran": True, "adapter": adapter, "passed": 1, "total": 2, "needs_host_policy": 0}

    def dpo(current):
        raise NotAdmitted("the host did not admit: local:stages/sft/adapter")

    runner.sft = sft
    runner.dpo = dpo

    with pytest.raises(NotAdmitted):
        runner.execute()


def test_an_in_process_hosts_own_yield_inside_a_stage_stops_the_run(tmp_path, tiny_base, monkeypatch):
    # run(propagate=...) promises an in-process host that its yield exception stops the run; the per-stage
    # failure handling must not turn it into "dpo failed" and carry on.
    from learning.worker.job import load_job
    from learning.worker.stages import Run

    class HostYield(Exception):
        pass

    job, root = load_job(make_job(tmp_path, tiny_base, stages=["sft", "dpo"]))
    runner = Run(job, root, tmp_path / "out", None, propagate=(HostYield,))
    monkeypatch.setattr(runner, "base", lambda: None)
    monkeypatch.setattr(runner, "evaluate", lambda model, label: {
        "passed": 0, "total": 2, "cases_sha256": runner.cases_sha256, "needs_host_policy": 0})

    def sft(current):
        raise HostYield("request waiting")

    runner.sft = sft
    with pytest.raises(HostYield):
        runner.execute()
