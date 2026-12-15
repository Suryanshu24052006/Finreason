"""Write results/summary.md (or summary_<split>.md) from results/<split>/*.jsonl."""

import argparse
from pathlib import Path

from finreason.report import render_summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="test", choices=["val", "dev", "test"])
    args = p.parse_args()
    text = render_summary(Path("results") / args.split)
    name = "summary.md" if args.split == "test" else f"summary_{args.split}.md"
    Path("results", name).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
