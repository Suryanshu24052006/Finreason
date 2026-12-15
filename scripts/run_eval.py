"""Score one system on one split: results/<split>/<name>.jsonl (resumable)."""

import argparse
import json
import sys
from pathlib import Path

from finreason.data import load_split, train_val_split
from finreason.evaluate import run_eval, select_few_shot
from finreason.metrics import summarize


def load_examples(data: Path, split: str):
    train, val = train_val_split(load_split(data / "train.json"))
    if split == "val":
        return train, val
    return train, load_split(data / f"{split}.json")


def _on_gpu(generator) -> bool:
    model = getattr(generator, "model", None)
    return model is not None and str(getattr(model, "device", "cpu")).startswith("cuda")


def _peak_memory_gb() -> float:
    """Peak GPU memory if CUDA was used, else this process's peak resident memory."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.max_memory_allocated() > 0:
            return torch.cuda.max_memory_allocated() / 1e9
    except ImportError:
        pass
    import psutil

    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1e9


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--system", required=True, choices=["base-zero", "base-few", "sft", "grpo", "hosted"])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter")
    p.add_argument("--gguf", type=Path, help="score a GGUF file with llama.cpp instead")
    p.add_argument("--split", default="val", choices=["val", "dev", "test"])
    p.add_argument("--limit", type=int)
    p.add_argument("--name", help="output file name (default: the system)")
    p.add_argument("--load-4bit", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--data", type=Path, default=Path("data/finqa"))
    p.add_argument("--yes", action="store_true", help="skip the test-split confirmation")
    args = p.parse_args()

    if args.split == "test" and not args.yes:
        answer = input("Test split: each final system is scored once. Continue? [y/N] ")
        if answer.strip().lower() != "y":
            sys.exit("Stopped.")

    if args.system in ("sft", "grpo") and not (args.adapter or args.gguf or Path(args.model).exists()):
        sys.exit(f"--system {args.system} needs --adapter, --gguf, or a merged model folder as --model.")

    train, examples = load_examples(args.data, args.split)
    if args.limit:
        examples = examples[: args.limit]

    if args.system == "hosted":
        from transformers import AutoTokenizer

        from finreason.generate import GroqGenerator

        generator = GroqGenerator()
        tok = AutoTokenizer.from_pretrained(args.model)

        def count(text: str) -> int:
            return len(tok(text, add_special_tokens=False)["input_ids"])
    elif args.gguf:
        from finreason.bench import LlamaCppGenerator

        generator = LlamaCppGenerator(args.gguf)
        count = generator.count_tokens
    else:
        from finreason.generate import HFGenerator

        generator = HFGenerator(args.model, args.adapter, args.load_4bit, args.batch_size)
        count = generator.count_tokens

    few_shot = select_few_shot(train, count) if args.system == "base-few" else []
    out = Path("results") / args.split / f"{args.name or args.system}.jsonl"
    rows = run_eval(examples, generator, count, few_shot, out)
    perf = {"peak_memory_gb": _peak_memory_gb(), "device": "gpu" if _on_gpu(generator) else "cpu"}
    out.with_suffix(".perf.json").write_text(json.dumps(perf), encoding="utf-8")
    s = summarize(rows)
    print(f"{out}: accuracy {s['accuracy']:.3f}, valid programs {s['valid_program_rate']:.3f}, n={s['n']}")


if __name__ == "__main__":
    main()
