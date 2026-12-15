"""Write results/reward_hacking.md from a GRPO run's rollouts.jsonl."""

import argparse
import json
from pathlib import Path

from finreason.rollouts import analyze_rollouts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/grpo"))
    p.add_argument("--out", type=Path, default=Path("results/reward_hacking.md"))
    args = p.parse_args()

    records = [json.loads(line) for line in (args.run / "rollouts.jsonl").read_text().splitlines() if line]
    if not records:
        raise SystemExit(f"No rollout records in {args.run / 'rollouts.jsonl'}.")
    samples = [s for r in records for s in r.get("samples", [])]
    stats = analyze_rollouts(samples)
    first = records[: max(1, len(records) // 10)]
    last = records[-max(1, len(records) // 10):]

    def mean(rows, key):
        return sum(r[key] for r in rows) / len(rows)

    g = stats["greater"]
    lines = [
        "# Reward-hacking check (GRPO samples)",
        "",
        f"Reward calls: {len(records)}; sampled completions inspected: {stats['n']}.",
        "",
        (f"- Mean reward, first 10% of calls -> last 10%: {mean(first, 'mean_reward'):.3f} -> "
        f"{mean(last, 'mean_reward'):.3f}"),
        (f"- Invalid-program rate, first -> last: {mean(first, 'invalid_rate'):.3f} -> "
        f"{mean(last, 'invalid_rate'):.3f}"),
        (f"- Correct answers that are a one-step program copying a number from the question: "
        f"{stats['copy_shortcut_share']:.1%}"),
        (f"- `greater` questions: {g['n']} sampled, model said yes {g['pred_yes']} times, "
        f"gold yes {g['gold_yes']} times"),
        (f"- Questions whose samples all got the same reward (no learning signal), first -> last: "
         f"{mean(first, 'zero_variance_groups'):.3f} -> {mean(last, 'zero_variance_groups'):.3f}"),
        "- Mean completion length (characters) by reward call: "
        + ", ".join(f"{c}: {v:.0f}" for c, v in stats["mean_length_by_call"].items()),
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
