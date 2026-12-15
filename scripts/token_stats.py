"""Measure FinQA prompt lengths with a model's tokenizer and write results/token_stats.md."""

import argparse
from pathlib import Path

import numpy as np

from finreason.data import load_split
from finreason.prompts import SYSTEM_PROMPT, build_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", type=Path, default=Path("data/finqa"))
    parser.add_argument("--budget", type=int, default=1792)
    parser.add_argument("--out", type=Path, default=Path("results/token_stats.md"))
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    system = len(tok(SYSTEM_PROMPT)["input_ids"])

    def count(text: str) -> int:
        return len(tok(text)["input_ids"]) + system

    lines = [
        f"# Prompt length ({args.model})",
        "",
        f"System prompt: {system} tokens. Budget for prompt: {args.budget} tokens.",
        "",
        "| split | n | p50 | p90 | p99 | max | over budget (trimmed) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for split in ("train", "dev", "test"):
        examples = load_split(args.data / f"{split}.json")
        lengths = np.array([count(build_context(e, count, 10**9).text) for e in examples])
        over = int((lengths > args.budget).sum())
        p50, p90, p99 = (int(np.percentile(lengths, q)) for q in (50, 90, 99))
        lines.append(
            f"| {split} | {len(examples)} | {p50} | {p90} | {p99} | {lengths.max()} | "
            f"{over} ({over / len(examples):.1%}) |"
        )
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
