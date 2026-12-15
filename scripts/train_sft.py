"""Train the SFT adapter, then score it on the validation split.

    python scripts/train_sft.py --config configs/sft.yaml [--model ID] [--name NAME]
"""

import argparse
import json
from pathlib import Path

import yaml

from finreason.data import load_split, train_val_split
from finreason.evaluate import run_eval
from finreason.generate import HFGenerator
from finreason.metrics import summarize
from finreason.sft import train_sft


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    p.add_argument("--model")
    p.add_argument("--name")
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=float)
    p.add_argument("--val-limit", type=int)
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    for key in ("model", "name", "lr", "epochs"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    adapter = train_sft(cfg)
    print(f"adapter: {adapter}")
    if args.no_eval:
        return
    _, val = train_val_split(load_split(Path("data/finqa/train.json")))
    if args.val_limit:
        val = val[: args.val_limit]
    gen = HFGenerator(cfg["model"], str(adapter), load_4bit=cfg["load_4bit"])
    rows = run_eval(val, gen, gen.count_tokens, [], Path("results/val") / f"{cfg['name']}.jsonl")
    summary = summarize(rows)
    (adapter.parent / "val_accuracy.json").write_text(json.dumps(summary, indent=2))
    print(f"val accuracy {summary['accuracy']:.3f}  valid {summary['valid_program_rate']:.3f}")


if __name__ == "__main__":
    main()
