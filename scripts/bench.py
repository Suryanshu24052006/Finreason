"""Inference table: accuracy, size, latency, tokens/s and cost per 1,000 questions.

Score each variant on the test split first, one question at a time so latency is what a user
waits (run_eval.py --split test --name <variant> --batch-size 1 ...), then:
    python scripts/bench.py --variant bf16-gpu=models/finreason-merged \
        --variant q8-cpu=models/finreason-q8_0.gguf --variant q4-cpu=models/finreason-q4_k_m.gguf
Each variant name must match results/test/<name>.jsonl. `device` (gpu/cpu) is read from the name.
"""

import argparse
import json
from pathlib import Path

import yaml

from finreason.bench import cost_per_1k, hosted_cost_per_1k, latency_percentiles, tokens_per_second
from finreason.report import load_rows


def _size_gb(path: Path) -> float:
    files = [path] if path.is_file() else list(path.rglob("*.safetensors"))
    return sum(f.stat().st_size for f in files) / 1e9


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", action="append", required=True, help="name=path")
    p.add_argument("--prices", type=Path, default=Path("configs/prices.yaml"))
    p.add_argument("--out", type=Path, default=Path("results/inference.md"))
    args = p.parse_args()
    prices = yaml.safe_load(args.prices.read_text())

    lines = [
        "# Inference: accuracy, speed and cost (test split)",
        "",
        ("| variant | accuracy | size (GB) | peak memory (GB) | p50 / p95 latency (s) | tokens/s | "
        "questions/hour | cost per 1k questions |"),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in args.variant:
        name, path = item.split("=", 1)
        jsonl = Path("results/test") / f"{name}.jsonl"
        rows = load_rows(jsonl)
        raw = [json.loads(line) for line in jsonl.read_text().splitlines() if line]
        if any(r.get("batch_size", 1) > 1 for r in raw):
            raise SystemExit(f"{jsonl} was scored in batches; re-run it with --batch-size 1 for latency.")
        latencies = [r["latency_ms"] for r in raw]
        p50, p95 = latency_percentiles(latencies)
        per_hour = 3_600_000 / (sum(latencies) / len(latencies))
        with_tokens = [r for r in raw if r.get("completion_tokens") is not None]
        tps = f"{tokens_per_second(with_tokens):.1f}" if with_tokens else "n/a"
        perf_path = jsonl.with_suffix(".perf.json")
        memory = json.loads(perf_path.read_text())["peak_memory_gb"] if perf_path.exists() else None
        mem = f"{memory:.2f}" if memory is not None else "n/a"
        hourly = prices["self_hosted"]["gpu_hourly_usd" if "gpu" in name else "cpu_hourly_usd"]
        cost = f"${cost_per_1k(hourly, per_hour):.3f}" if hourly else "price not set"
        acc = sum(r.correct for r in rows.values()) / len(rows)
        lines.append(
            f"| {name} | {acc:.1%} | {_size_gb(Path(path)):.2f} | {mem} | {p50 / 1000:.2f} / {p95 / 1000:.2f} | "
            f"{tps} | {per_hour:,.0f} | {cost} |"
        )
    hosted = prices["hosted"]
    if hosted.get("usd_per_m_input") and Path("results/test/hosted.jsonl").exists():
        # Token counts: mean prompt length from results/token_stats.md (about 1,400 incl. system
        # prompt) and about 40 output tokens; an estimate, marked as such.
        cost = hosted_cost_per_1k(1400, 40, hosted["usd_per_m_input"], hosted["usd_per_m_output"])
        lines.append(f"| hosted ({hosted['model']}) | see summary.md | n/a | n/a | n/a | n/a | n/a | "
                     f"~${cost:.3f} (estimate) |")
    lines += ["", f"Prices: {prices.get('date')}; sources in configs/prices.yaml."]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
