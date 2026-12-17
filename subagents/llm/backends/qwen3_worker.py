import re
from pathlib import Path
from typing import Any

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from services.lua_adapters.model_loading import from_pretrained as lua_from_pretrained

from subagents.llm.runtime.base import LLMBackend
from subagents.llm.runtime.background import check_not_yielded, with_stop_criteria
from subagents.llm.runtime.plan_constraint import CallTokenTable, hf_call_table, specialist_constraint


class Qwen3WorkerBackend(LLMBackend):
    """
    Qwen3 specialist-worker backend.

    Current role:
        Access Specialist

    Responsibilities:
    - local Qwen3 inference
    - disable Qwen3 thinking mode
    - deterministic generation
    - normalize harmless Markdown JSON fences

    This backend is NOT a security boundary.
    ToolGateway remains responsible for deterministic policy.
    """

    def __init__(
        self,
        model_path: str | Path,
        model_load_kwargs: dict[str, Any],
    ) -> None:
        self.model_path = (
            Path(model_path)
            .expanduser()
            .resolve()
        )

        self.tokenizer = (
            lua_from_pretrained(AutoTokenizer.from_pretrained,
                str(self.model_path),
                local_files_only=True,
                trust_remote_code=True,
            )
        )

        self.model = (
            lua_from_pretrained(AutoModelForCausalLM.from_pretrained,
                str(self.model_path),
                trust_remote_code=True,
                **model_load_kwargs,
            )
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

    @staticmethod
    def _clean_response(
        response: str,
    ) -> str:
        """
        Normalize JSON wrapped in Markdown fences.

        Examples:

        ```json
        [...]
        ```

        becomes:

        [...]

        Also handles an opening fence without a closing one.
        """

        response = response.strip()

        fenced_match = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```",
            response,
            flags=(
                re.DOTALL
                | re.IGNORECASE
            ),
        )

        if fenced_match:
            return (
                fenced_match
                .group(1)
                .strip()
            )

        if response.startswith("```"):
            newline_index = response.find("\n")

            if newline_index != -1:
                response = response[
                    newline_index + 1:
                ].strip()

        if response.endswith("```"):
            response = response[:-3].strip()

        return response

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
    ) -> str:
        """
        Generate one deterministic worker response.
        """

        prompt = (
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

        model_inputs = self.tokenizer(
            [prompt],
            return_tensors="pt",
        )

        model_inputs = {
            key: value.to(self.model.device)
            for key, value
            in model_inputs.items()
        }

        input_length = (
            model_inputs["input_ids"]
            .shape[-1]
        )

        generated = self.model.generate(**self._with_specialist_constraint(with_stop_criteria({
            **model_inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        })))
        # A background generation stopped for a user is not an answer.
        check_not_yielded()

        used = getattr(self, "_specialist_constraint_used", None)
        if used is not None:
            self._specialist_constraint_used = None
            print(f"[SPECIALIST_CONSTRAINT] {used.summary()}", flush=True)

        generated_tokens = generated[
            0,
            input_length:
        ]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        return self._clean_response(
            response
        )
