"""Download FinQA into data/finqa and print the size of each split."""

import argparse
from pathlib import Path

from finreason.data import download_finqa, load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/finqa"))
    args = parser.parse_args()
    for split, path in download_finqa(args.dest).items():
        print(f"{split}: {path} ({len(load_split(path))} examples)")


if __name__ == "__main__":
    main()
