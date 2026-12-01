"""Answer-only causal loss that never materialises logits for prompt positions.

The same idea as Janus's ``learning.training.causal_loss`` (the worker cannot import it), extended to
padded batches: only the positions from the earliest answer start in the batch to the end are scored.
On a 150k-token vocabulary this is the difference between gigabytes of logits for a long system prompt
and a few hundred megabytes, which is what lets a 6 GB laptop GPU or a CPU worker train specialists.
"""
from __future__ import annotations


def answer_only_loss(model, inputs, *, num_items_in_batch=None):
    import torch
    import torch.nn.functional as functional

    model_inputs = dict(inputs)
    labels = model_inputs.pop("labels")
    supervised = labels.ne(-100)
    if not bool(supervised.any(dim=1).all()):
        raise ValueError("every row needs at least one answer token")
    first = int(supervised.float().argmax(dim=1).min().item())
    if first == 0:
        raise ValueError("an answer cannot start at the first position; the prompt must come first")
    keep = labels.shape[1] - first + 1          # the position before the first answer token predicts it
    outputs = model(**model_inputs, logits_to_keep=keep)
    logits = outputs.logits[:, :-1, :].float()
    targets = labels[:, first:].to(logits.device)
    denominator = int(supervised.sum().item()) if num_items_in_batch is None else num_items_in_batch
    if torch.is_tensor(denominator):
        # Under DataParallel transformers repeats the count once per GPU; every entry is the same count.
        denominator = denominator.reshape(-1)[0].item()
    loss = functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100,
                                    reduction="sum") / denominator
    return loss, outputs


def answer_only_trainer(base):
    class AnswerOnlyTrainer(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True     # the window's answer-token count reaches compute_loss
            self._loss_shifts_labels = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = answer_only_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            return (loss, outputs) if return_outputs else loss

    return AnswerOnlyTrainer


# The DPO losses this computes exactly as TRL 1.12 does (``DPOTrainer._compute_loss``); any other setting
# (WPO weighting, LD-DPO, another f-divergence, Liger, a mixture-of-experts aux loss, a vision model, or a
# model without ``logits_to_keep``) keeps TRL's own path unchanged.
ANSWER_ONLY_DPO_LOSSES = frozenset({"sigmoid", "ipo", "hinge"})


def answer_only_preference_trainer(base):
    """A DPO trainer whose policy and reference forwards return logits only for the answer positions.

    TRL 1.12's DPO asks the model for the vocabulary logits of every position, prompt included, for the
    chosen and the rejected answer, twice (policy and reference). Only answer positions are ever scored, so
    with a long specialist prompt almost all of that memory is wasted: on Kaggle's 15 GB T4 the proxmox
    specialist's DPO ran out of memory (25 Nov 2026). Here the forwards keep the logits from the position
    before the earliest answer token in the batch, which gives TRL's loss, gradients and logged metrics
    exactly (pinned by tests) at a fraction of the memory.
    """
    import inspect

    class AnswerOnlyPreferenceTrainer(base):
        def _answer_only_applies(self, model) -> bool:
            if self.use_weighting or self.ld_alpha is not None or self.f_divergence_type != "reverse_kl":
                return False
            if self.use_liger_kernel or self.aux_loss_enabled or getattr(self, "_is_vision_dataset", False):
                return False
            if not set(self.loss_types) <= ANSWER_ONLY_DPO_LOSSES:
                return False
            target = self.accelerator.unwrap_model(model)
            forward = getattr(target, "get_base_model", lambda: target)().forward
            return "logits_to_keep" in inspect.signature(forward).parameters

        def _compute_loss(self, model, inputs, return_outputs):
            if not self._answer_only_applies(model):
                return super()._compute_loss(model, inputs, return_outputs)
            return self._answer_only_loss(model, inputs, return_outputs)

        def _answer_only_loss(self, model, inputs, return_outputs):
            import torch
            import torch.nn.functional as functional
            from trl.trainer.utils import selective_log_softmax, use_adapter

            from accelerate.utils import is_peft_model
            from trl.models.utils import disable_gradient_checkpointing

            mode = "train" if self.model.training else "eval"
            excluded = {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
            model_kwargs = {key: value for key, value in inputs.items() if key not in excluded}
            model_kwargs["use_cache"] = False
            input_ids, completion_mask = inputs["input_ids"], inputs["completion_mask"]
            answer = completion_mask.bool()
            if not bool(answer.any(dim=1).all()):
                raise ValueError("every preference row needs at least one answer token")
            first = int(answer.float().argmax(dim=1).min().item())
            if first == 0:
                raise ValueError("an answer cannot start at the first position; the prompt must come first")
            # Logits from position first-1 (it predicts the first answer token) to the end; the last one
            # predicts nothing and is dropped, as TRL drops it.
            keep = input_ids.shape[1] - first + 1
            model_kwargs["logits_to_keep"] = keep
            outputs = model(**model_kwargs)
            shift_logits = outputs.logits[..., :-1, :]
            shift_labels = input_ids[..., first:]
            shift_completion_mask = completion_mask[..., first:]
            per_token_logps = selective_log_softmax(shift_logits, shift_labels)
            per_token_logps[shift_completion_mask == 0] = 0.0
            logps = per_token_logps.sum(dim=1)
            chosen_logps, rejected_logps = logps.chunk(2, dim=0)

            if self.precompute_ref_logps:
                ref_chosen_logps, ref_rejected_logps = inputs["ref_chosen_logps"], inputs["ref_rejected_logps"]
            else:
                with torch.no_grad(), disable_gradient_checkpointing(self.model,
                                                                     self.args.gradient_checkpointing_kwargs):
                    if is_peft_model(model) and self.ref_model is None:
                        unwrapped = self.accelerator.unwrap_model(model)
                        with use_adapter(unwrapped, adapter_name="ref" if "ref" in unwrapped.peft_config else None):
                            ref_outputs = self.model(**model_kwargs)
                    else:
                        ref_outputs = self.ref_model(**model_kwargs)
                ref_per_token_logps = selective_log_softmax(ref_outputs.logits[..., :-1, :], shift_labels)
                ref_per_token_logps[shift_completion_mask == 0] = 0.0
                ref_chosen_logps, ref_rejected_logps = ref_per_token_logps.sum(dim=1).chunk(2, dim=0)

            chosen_logratios = chosen_logps - ref_chosen_logps
            rejected_logratios = rejected_logps - ref_rejected_logps
            delta_score = chosen_logratios - rejected_logratios
            loss = 0.0
            for loss_type, loss_weight in zip(self.loss_types, self.loss_weights, strict=True):
                if loss_type == "sigmoid":
                    per_sequence_loss = -functional.logsigmoid(self.beta * delta_score)
                elif loss_type == "hinge":
                    per_sequence_loss = torch.relu(1 - self.beta * delta_score)
                else:  # ipo: per-token averages, as TRL normalises it
                    chosen_mask, rejected_mask = completion_mask.chunk(2, dim=0)
                    chosen_average = chosen_logratios / chosen_mask.sum(dim=1).clamp(min=1.0)
                    rejected_average = rejected_logratios / rejected_mask.sum(dim=1).clamp(min=1.0)
                    per_sequence_loss = (chosen_average - rejected_average - 1 / (2 * self.beta)) ** 2
                loss += per_sequence_loss.mean() * loss_weight

            self._log_answer_only_metrics(mode, inputs, shift_logits, shift_labels, shift_completion_mask,
                                          chosen_logps, rejected_logps, chosen_logratios, rejected_logratios)
            return (loss, outputs) if return_outputs else loss

        def _log_answer_only_metrics(self, mode, inputs, shift_logits, shift_labels, shift_completion_mask,
                                     chosen_logps, rejected_logps, chosen_logratios, rejected_logratios):
            """The metrics TRL logs, from the answer positions (the prompt positions it masks out anyway)."""
            from trl.trainer.utils import entropy_from_logits

            gather = self.accelerator.gather_for_metrics
            metrics = self._metrics[mode]
            entropy_sum = (entropy_from_logits(shift_logits.detach()) * shift_completion_mask).sum()
            total_tokens = gather(shift_completion_mask.sum()).sum()
            entropy_sum = gather(entropy_sum).sum()
            metrics["entropy"].append((entropy_sum / total_tokens).item() if total_tokens > 0 else 0.0)
            if mode == "train":
                self._total_train_tokens += gather(inputs["attention_mask"].sum()).sum().item()
            metrics["num_tokens"] = [self._total_train_tokens]
            chosen_logits, rejected_logits = shift_logits.detach().chunk(2, dim=0)
            chosen_mask, rejected_mask = shift_completion_mask.chunk(2, dim=0)
            for name, logits, mask in (("chosen", chosen_logits, chosen_mask),
                                       ("rejected", rejected_logits, rejected_mask)):
                total = gather(logits[mask.bool()].mean(-1).sum()).sum().item()
                count = gather(mask.sum()).sum().item()
                metrics[f"logits/{name}"].append(total / count if count > 0 else 0.0)
            chosen_labels = shift_labels[: len(shift_labels) // 2]
            correct = gather(((chosen_logits.argmax(dim=-1) == chosen_labels) & chosen_mask.bool()).sum())
            counted = gather(chosen_mask.bool().sum())
            metrics["mean_token_accuracy"].append(
                (correct.sum() / counted.sum()).item() if counted.sum() > 0 else 0.0)
            chosen_rewards = self.beta * chosen_logratios.detach()
            rejected_rewards = self.beta * rejected_logratios.detach()
            metrics["rewards/chosen"].append(self.accelerator.gather(chosen_rewards).mean().item())
            metrics["rewards/rejected"].append(self.accelerator.gather(rejected_rewards).mean().item())
            metrics["rewards/accuracies"].append(
                self.accelerator.gather((chosen_rewards > rejected_rewards).float()).mean().item())
            metrics["rewards/margins"].append(self.accelerator.gather(chosen_rewards - rejected_rewards).mean().item())
            metrics["logps/chosen"].append(self.accelerator.gather(chosen_logps).mean().item())
            metrics["logps/rejected"].append(self.accelerator.gather(rejected_logps).mean().item())

    return AnswerOnlyPreferenceTrainer
