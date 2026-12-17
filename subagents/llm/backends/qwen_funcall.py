from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from services.lua_adapters.model_loading import from_pretrained as lua_from_pretrained

from subagents.llm.runtime.base import LLMBackend
from subagents.llm.runtime.background import check_not_yielded, with_stop_criteria
from subagents.llm.runtime.plan_constraint import CallTokenTable, hf_call_table, specialist_constraint


class QwenFuncCallBackend(LLMBackend):
    """
    Backend for the Qwen2.5 0.5B function-calling worker.
    """

    def __init__(
        self,
        model_path: str | Path,
        model_load_kwargs: dict[str, Any],
    ) -> None:
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        self.tokenizer = lua_from_pretrained(AutoTokenizer.from_pretrained,
            self.model_path,
            local_files_only=True,
            fix_mistral_regex=True,
        )

        self.model = lua_from_pretrained(AutoModelForCausalLM.from_pretrained,
            self.model_path,
            **model_load_kwargs,
        )

        self.model.eval()

    def _call_tokens(self) -> CallTokenTable | None:
        table = getattr(self, "_call_token_table", None)
        if table is None:
            try:
                table = hf_call_table(self.tokenizer)
            except Exception as exc:  # noqa: BLE001 - an unsupported tokenizer leaves the generation unconstrained
                print(f"[SPECIALIST_CONSTRAINT] not used error_type={type(exc).__name__}", flush=True)
                return None
            self._call_token_table = table
        return table

    def _with_specialist_constraint(self, generate_kwargs: dict) -> dict:
        constraint = specialist_constraint(self._call_tokens)
        if constraint is None:
            return generate_kwargs
        from transformers import LogitsProcessorList

        self._specialist_constraint_used = constraint
        existing = generate_kwargs.get("logits_processor")
        return {**generate_kwargs, "logits_processor": LogitsProcessorList([*(existing or []), constraint])}

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 128,
    ) -> str:
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(**self._with_specialist_constraint(with_stop_criteria({
                **inputs,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": self.tokenizer.eos_token_id,
            })))

        # A background generation stopped for a user is not an answer.
        check_not_yielded()

        used = getattr(self, "_specialist_constraint_used", None)
        if used is not None:
            self._specialist_constraint_used = None
            print(f"[SPECIALIST_CONSTRAINT] {used.summary()}", flush=True)

        generated_tokens = output[
            0,
            inputs["input_ids"].shape[1]:,
        ]

        return self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()
