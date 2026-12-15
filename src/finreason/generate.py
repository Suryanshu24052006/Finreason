"""Model backends. Every backend turns a batch of chat-message lists into output strings."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol


class Generator(Protocol):
    name: str
    batch_size: int

    def generate(self, batch: list[list[dict]]) -> list[str]: ...


class MissingKeyError(RuntimeError):
    """The hosted baseline needs an API key the user sets in their environment."""


class FakeGenerator:
    """Test backend: answers by looking up the question in the last user message."""

    name = "fake"
    batch_size = 8

    def __init__(self, outputs: dict[str, str]):
        self.outputs = outputs

    def generate(self, batch: list[list[dict]]) -> list[str]:
        results = []
        for messages in batch:
            user = messages[-1]["content"]
            results.append(next((v for k, v in self.outputs.items() if k in user), ""))
        self.last_completion_tokens = [len(r.split()) for r in results]
        return results


class HFGenerator:
    """Greedy decoding with Hugging Face transformers, optionally 4-bit and with a LoRA adapter."""

    def __init__(
        self,
        model_id: str,
        adapter: str | None = None,
        load_4bit: bool = False,
        batch_size: int = 8,
        max_new_tokens: int = 256,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.name = model_id if adapter is None else f"{model_id}+{adapter}"
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs: dict = {"dtype": torch.bfloat16, "device_map": "auto", "use_kernels": False}
        if load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def generate(self, batch: list[list[dict]]) -> list[str]:
        import torch

        prompts = [
            self.tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for m in batch
        ]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        pad = self.tokenizer.pad_token_id
        self.last_completion_tokens = [int((row != pad).sum()) for row in new_tokens]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


class GroqGenerator:
    """Hosted baseline over Groq's OpenAI-compatible API. Reads GROQ_API_KEY from the environment."""

    URL = "https://api.groq.com/openai/v1/chat/completions"
    batch_size = 1

    def __init__(self, model: str = "llama-3.3-70b-versatile", max_tokens: int = 256):
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise MissingKeyError("Set GROQ_API_KEY to run the hosted baseline.")
        self.name = f"groq:{model}"
        self.model = model
        self.max_tokens = max_tokens

    def _call(self, messages: list[dict]) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": self.max_tokens,
            }
        ).encode()
        request = urllib.request.Request(
            self.URL,
            data=body,
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "User-Agent": "finreason-eval",
            },
        )
        delay = 2.0
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return json.loads(response.read())["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as err:
                if err.code not in (429, 500, 502, 503) or attempt == 5:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")

    def generate(self, batch: list[list[dict]]) -> list[str]:
        self.last_completion_tokens = None
        return [self._call(messages) for messages in batch]
