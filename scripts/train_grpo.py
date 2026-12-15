"""GRPO from the SFT adapter.

    python scripts/train_grpo.py --config configs/grpo.yaml --sft-adapter runs/sft-r16/adapter
"""

import argparse
from pathlib import Path

import yaml

from finreason.grpo import train_grpo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/grpo.yaml"))
    p.add_argument("--sft-adapter", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--max-steps", type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.model:
        cfg["model"] = args.model
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    print(f"adapter: {train_grpo(cfg, args.sft_adapter)}")


if __name__ == "__main__":
    main()
