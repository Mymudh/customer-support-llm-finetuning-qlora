
"""Model backends for ticket triage inference.

Supported backends:
- TransformersBackend: Hugging Face models with optional PEFT adapters.
- OllamaBackend: Local GGUF model inference.
- GeminiBackend: Google Gemini API inference.
- EchoBackend: Deterministic outputs for testing.

All backends implement generate() and triage().
"""

from __future__ import annotations

import os
import time

from .prompts import (
    SYSTEM_PROMPT,
    classify_prompt,
    parse_intent_output,
    parse_priority_output,
    priority_prompt,
    reply_prompt,
)

from .schema import TriageResult


class Backend:
    name = "backend"

    def generate(self, user_prompt: str, max_new_tokens: int = 400) -> str:
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources."""

    def triage(self, ticket: str) -> TriageResult:
        start = time.perf_counter()

        intent_raw = self.generate(
            classify_prompt(ticket),
            max_new_tokens=20
        )

        priority_raw = self.generate(
            priority_prompt(ticket),
            max_new_tokens=80
        )

        reply = self.generate(
            reply_prompt(ticket),
            max_new_tokens=400
        )

        latency = time.perf_counter() - start

        priority, reason = parse_priority_output(priority_raw)

        return TriageResult(
            intent=parse_intent_output(intent_raw),
            priority=priority,
            priority_reason=reason,
            draft_reply=reply.strip(),
            model=self.name,
            latency_s=round(latency, 3),
        )


class EchoBackend(Backend):
    """Deterministic fake backend for tests."""

    name = "echo"

    def generate(self, user_prompt: str, max_new_tokens: int = 400) -> str:
        if "Classify the customer ticket" in user_prompt:
            return "track_order"

        if "Assign a priority" in user_prompt:
            return (
                "priority: medium\n"
                "reason: Standard order tracking request."
            )

        return "Hello! I can help you track your order {{Order Number}}."


class GeminiBackend(Backend):
    """Google Gemini API backend."""

    def __init__(self, model: str | None = None):
        from dotenv import load_dotenv
        from google import genai

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file."
            )

        self.model = (
            model
            or os.getenv("GEMINI_MODEL")
            or "gemini-3.5-flash-lite"
        )

        self.client = genai.Client(api_key=api_key)
        self.name = f"gemini:{self.model}"

    def generate(self, user_prompt: str, max_new_tokens: int = 400) -> str:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                max_output_tokens=max_new_tokens,
                temperature=0.2,
            ),
        )

        result = response.text

        if not result:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return result.strip()

    def close(self) -> None:
        if hasattr(self.client, "close"):
            self.client.close()


class OllamaBackend(Backend):
    """Local Ollama server backend."""

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434"
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.name = f"ollama:{model}"

    def generate(self, user_prompt: str, max_new_tokens: int = 400) -> str:
        import httpx

        response = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    },
                ],
                "stream": False,
                "options": {
                    "num_predict": max_new_tokens,
                    "temperature": 0.2,
                },
            },
            timeout=300,
        )

        response.raise_for_status()

        return response.json()["message"]["content"]


class TransformersBackend(Backend):
    """Hugging Face backend with optional LoRA adapter."""

    def __init__(
        self,
        base_model: str,
        adapter_path: str | None = None,
        device_map=None
    ):
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        if device_map is None:
            device_map = (
                {"": 0}
                if torch.cuda.is_available()
                else "auto"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb,
            device_map=device_map,
        )

        self.name = base_model.split("/")[-1]

        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path
            )

            self.name += "+lora"

        self.model.eval()

    def generate(self, user_prompt: str, max_new_tokens: int = 400) -> str:
        import torch

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            },
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_length = inputs["input_ids"].shape[1]

        return self.tokenizer.decode(
            output[0][prompt_length:],
            skip_special_tokens=True
        )

    def close(self) -> None:
        import gc
        import torch

        if hasattr(self, "model"):
            del self.model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def make_backend(spec: str) -> Backend:
    """Create a backend from a specification string.

    Supported specifications:

    echo
    gemini
    gemini:model_name
    ollama:model_name
    hf:base_model
    hf:base_model@adapter_path
    """

    if spec == "echo":
        return EchoBackend()

    if spec == "gemini":
        return GeminiBackend()

    if spec.startswith("gemini:"):
        model = spec.split(":", 1)[1]
        return GeminiBackend(model)

    if spec.startswith("ollama:"):
        model = spec.split(":", 1)[1]
        return OllamaBackend(model)

    if spec.startswith("hf:"):
        rest = spec[3:]

        if "@" in rest:
            base, adapter = rest.split("@", 1)
            return TransformersBackend(base, adapter)

        return TransformersBackend(rest)

    raise ValueError(f"Unknown backend spec: {spec!r}")
