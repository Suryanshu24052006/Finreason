"""Write results/robustness.md: SFT accuracy over seeds, and an audit of possibly lucky matches.

A "lucky match" candidate is a test answer scored correct whose operations differ from the gold
program's (for example divide where gold uses subtract then divide): the number matched, the
reasoning may not have.
"""

import json
import re
import statistics
from pathlib import Path

from finreason.data import load_split

OPS = re.compile(r"([a-z_]+)\(")
RESULTS = Path("results/test")


def rows(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def main() -> None:
    gold = {ex.id: OPS.findall(ex.program) for ex in load_split(Path("data/finqa/test.json"))}
    out = ["# Robustness checks (test split)", ""]

    seeds = [
        p for p in (RESULTS / "sft.jsonl", *sorted(RESULTS.glob("sft-seed*.jsonl"))) if p.exists()
    ]
    accs = []
    for p in seeds:
        r = rows(p)
        accs.append(100 * sum(x["correct"] for x in r) / len(r))
    if len(accs) > 1:
        out += [
            "## SFT across seeds",
            "",
            "Same data, config and steps; only the random seed changes (LoRA init, data order).",
            "",
            "| run | accuracy |",
            "| --- | --- |",
            *[f"| {p.stem} | {a:.1f}% |" for p, a in zip(seeds, accs, strict=True)],
            "",
            f"Mean {statistics.mean(accs):.1f}% ± {statistics.stdev(accs):.1f} (sample std over {len(accs)} seeds).",
            "",
        ]

    out += [
        "## Possibly lucky matches",
        "",
        "Correct answers whose operation sequence differs from the gold program's.",
        "",
        "| system | correct | same operations as gold | different operations |",
        "| --- | --- | --- | --- |",
    ]
    for name in ("base-zero", "base-few", "sft", "grpo"):
        p = RESULTS / f"{name}.jsonl"
        if not p.exists():
            continue
        correct = [x for x in rows(p) if x["correct"]]
        same = sum(OPS.findall(x["program"] or "") == gold.get(x["id"]) for x in correct)
        n = len(correct)
        if n:
            out.append(
                f"| {name} | {n} | {same} ({100 * same / n:.0f}%) | {n - same} ({100 * (n - same) / n:.0f}%) |"
            )
    Path("results/robustness.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
