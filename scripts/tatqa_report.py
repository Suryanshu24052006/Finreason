"""Write results/tatqa.md: base (3-shot) vs fine-tuned on TAT-QA, with and without thousands commas."""

import json
from pathlib import Path

from finreason.stats import mcnemar_exact, paired_bootstrap_diff

RUNS = (
    ("1,571.7 (as published)", Path("results/tatqa-with-commas")),
    ("1571.7 (as in FinQA)", Path("results/tatqa")),
)


def correct(path: Path) -> dict[str, bool]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["id"]: r["correct"] for r in map(json.loads, lines)}


def main() -> None:
    out = [
        "# Out-of-domain test: TAT-QA arithmetic questions",
        "",
        "| numbers written as | base, 3-shot | fine-tuned (SFT) | difference (95% CI) | McNemar p | n |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, folder in RUNS:
        base, sft = correct(folder / "base-few.jsonl"), correct(folder / "sft.jsonl")
        if base.keys() != sft.keys():
            raise SystemExit(f"{folder}: the two systems were not scored on the same questions")
        ids = sorted(base)
        a, b = [sft[i] for i in ids], [base[i] for i in ids]
        diff, lo, hi = paired_bootstrap_diff(a, b)
        out.append(
            f"| {label} | {sum(b) / len(b):.1%} | {sum(a) / len(a):.1%} | {100 * diff:+.1f} points "
            f"({100 * lo:+.1f} to {100 * hi:+.1f}) | {mcnemar_exact(a, b):.2g} | {len(ids)} |"
        )
    text = "\n".join(out) + "\n"
    Path("results/tatqa.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
