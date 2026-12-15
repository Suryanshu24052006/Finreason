"""Merge an adapter into its base model: models/<name>-merged (then see docs/quantize.md)."""

import argparse
from pathlib import Path

from finreason.export import merge_adapter


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("models/finreason-merged"))
    args = p.parse_args()
    print(merge_adapter(args.base, args.adapter, args.out))


if __name__ == "__main__":
    main()
