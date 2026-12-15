"""Inference cost and speed: GGUF backend, latency percentiles, cost per 1,000 questions."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np


def cost_per_1k(hourly_usd: float, questions_per_hour: float) -> float:
    """Self-hosted cost of 1,000 questions on hardware rented at `hourly_usd`."""
    if questions_per_hour <= 0:
        raise ValueError("questions_per_hour must be positive")
    return hourly_usd / questions_per_hour * 1000


def hosted_cost_per_1k(
    in_tokens: float, out_tokens: float, usd_per_m_in: float, usd_per_m_out: float
) -> float:
    """API cost of 1,000 questions given mean input/output tokens per question and prices per 1M."""
    return (in_tokens * usd_per_m_in + out_tokens * usd_per_m_out) / 1e6 * 1000


def latency_percentiles(latencies_ms: list[float]) -> tuple[float, float]:
    p50, p95 = np.percentile(np.asarray(latencies_ms, dtype=float), [50, 95])
    return float(p50), float(p95)


def tokens_per_second(rows: list[dict]) -> float:
    """Generated tokens per second of wall time, from rows with latency_ms and completion_tokens."""
    seconds = sum(r["latency_ms"] for r in rows) / 1000
    return sum(r["completion_tokens"] for r in rows) / seconds


class LlamaCppGenerator:
    """GGUF model through llama-cpp-python; one question at a time, greedy.

    A Llama object is not thread-safe, so calls are serialized with a lock (the API serves
    requests from a thread pool).
    """

    batch_size = 1

    def __init__(self, gguf: Path, n_threads: int | None = None, n_gpu_layers: int = 0,
                 max_new_tokens: int = 256, n_ctx: int = 2304):
        from llama_cpp import Llama

        self.name = f"gguf:{Path(gguf).name}"
        self.max_new_tokens = max_new_tokens
        self.llm = Llama(
            model_path=str(gguf), n_ctx=n_ctx, n_threads=n_threads,
            n_gpu_layers=n_gpu_layers, verbose=False,
        )
        self.completion_tokens: list[int] = []
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        with self._lock:
            return len(self.llm.tokenize(text.encode(), add_bos=False))

    def generate(self, batch: list[list[dict]]) -> list[str]:
        outputs, tokens = [], []
        with self._lock:
            for messages in batch:
                result = self.llm.create_chat_completion(
                    messages=messages, temperature=0.0, max_tokens=self.max_new_tokens
                )
                tokens.append(result["usage"]["completion_tokens"])
                outputs.append(result["choices"][0]["message"]["content"])
            self.completion_tokens.extend(tokens)
            self.last_completion_tokens = tokens
        return outputs
