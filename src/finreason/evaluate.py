"""Running a generator over a split and saving one scored JSON line per question."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from finreason.data import Example
from finreason.generate import Generator
from finreason.metrics import Scored, score_output
from finreason.prompts import SYSTEM_PROMPT, build_context, build_messages, target_text

PROMPT_BUDGET = 1792
MIN_USER_BUDGET = 512


def user_budget(
    count_tokens: Callable[[str], int], few_shot: list[Example], budget: int = PROMPT_BUDGET
) -> int:
    """Tokens left for the question's own context once the system prompt and examples are in."""
    used = count_tokens(SYSTEM_PROMPT)
    for shot in few_shot:
        used += count_tokens(build_context(shot, count_tokens, budget).text)
        used += count_tokens(target_text(shot))
    return max(budget - used, MIN_USER_BUDGET)


def select_few_shot(
    train: list[Example], count_tokens: Callable[[str], int], k: int = 3
) -> list[Example]:
    """The k shortest training examples (ties broken by id), in id order. Fixed for all runs."""
    ranked = sorted(train, key=lambda e: (count_tokens(build_context(e, count_tokens, 10**9).text), e.id))
    return sorted(ranked[:k], key=lambda e: e.id)


def _load_done(out_path: Path) -> dict[str, Scored]:
    done: dict[str, Scored] = {}
    if out_path.exists():
        fields = Scored.__dataclass_fields__
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = Scored(**{k: row[k] for k in fields})
    return done


def run_eval(
    examples: list[Example],
    generator: Generator,
    count_tokens: Callable[[str], int],
    few_shot: list[Example],
    out_path: Path,
) -> list[Scored]:
    """Score every example, appending to `out_path`; ids already there are not run again."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_path)
    todo = [ex for ex in examples if ex.id not in done]
    budget = user_budget(count_tokens, few_shot)
    batch_size = max(1, getattr(generator, "batch_size", 1))
    with out_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            contexts = [build_context(ex, count_tokens, budget) for ex in batch]
            messages = [build_messages(ex, count_tokens, few_shot, budget) for ex in batch]
            began = time.perf_counter()
            outputs = generator.generate(messages)
            latency_ms = (time.perf_counter() - began) * 1000 / len(batch)
            for ex, ctx, output in zip(batch, contexts, outputs):
                scored = score_output(ex, output, ctx.trimmed)
                done[ex.id] = scored
                row = {**asdict(scored), "output": output, "latency_ms": round(latency_ms, 1)}
                fh.write(json.dumps(row) + "\n")
            fh.flush()
    return [done[ex.id] for ex in examples]
