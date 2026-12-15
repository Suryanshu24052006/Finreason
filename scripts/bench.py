"""Inference table: accuracy, size, latency, tokens/s and cost per 1,000 questions.

Score each variant on the test split first (run_eval.py --split test --name <variant> ...),
then:
    python scripts/bench.py --variant bf16-gpu=models/finreason-merged \
        --variant q8-cpu=models/finreason-q8_0.gguf --variant q4-cpu=models/finreason-q4_k_m.gguf
Each variant name must match results/test/<name>.jsonl. `device` (gpu/cpu) is read from the name.
"""

import argparse
import json
from pathlib import Path

import yaml

from finreason.bench import cost_per_1k, hosted_cost_per_1k, latency_percentiles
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
        "| variant | accuracy | size (GB) | p50 / p95 latency (s) | questions/hour | cost per 1k questions |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in args.variant:
        name, path = item.split("=", 1)
        jsonl = Path("results/test") / f"{name}.jsonl"
        rows = load_rows(jsonl)
        latencies = [json.loads(line)["latency_ms"] for line in jsonl.read_text().splitlines() if line]
        p50, p95 = latency_percentiles(latencies)
        per_hour = 3_600_000 / (sum(latencies) / len(latencies))
        hourly = prices["self_hosted"]["gpu_hourly_usd" if "gpu" in name else "cpu_hourly_usd"]
        cost = f"${cost_per_1k(hourly, per_hour):.3f}" if hourly else "price not set"
        acc = sum(r.correct for r in rows.values()) / len(rows)
        lines.append(
            f"| {name} | {acc:.1%} | {_size_gb(Path(path)):.2f} | {p50 / 1000:.2f} / {p95 / 1000:.2f} | "
            f"{per_hour:,.0f} | {cost} |"
        )
    hosted = prices["hosted"]
    if hosted.get("usd_per_m_input") and Path("results/test/hosted.jsonl").exists():
        cost = hosted_cost_per_1k(1400, 40, hosted["usd_per_m_input"], hosted["usd_per_m_output"])
        lines.append(f"| hosted ({hosted['model']}) | see summary.md | n/a | n/a | n/a | ${cost:.3f} |")
    lines += ["", f"Prices: {prices.get('date')}; sources in configs/prices.yaml."]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
