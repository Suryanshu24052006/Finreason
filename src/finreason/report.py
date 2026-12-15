"""Building results/summary.md from the per-system JSONL files of one split."""

from __future__ import annotations

import json
from pathlib import Path

from finreason.metrics import Scored, summarize
from finreason.stats import mcnemar_exact, paired_bootstrap_diff

SYSTEMS = ("base-zero", "base-few", "sft", "grpo", "hosted")
COMPARISONS = (("sft", "base-zero"), ("sft", "base-few"), ("grpo", "sft"), ("hosted", "grpo"))


def load_rows(path: Path) -> dict[str, Scored]:
    fields = Scored.__dataclass_fields__
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = Scored(**{k: row[k] for k in fields})
    return rows


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _cell(group: dict) -> str:
    return _pct(group["accuracy"]) if group["n"] else "n/a"


def render_summary(split_dir: Path) -> str:
    results = {}
    for system in SYSTEMS:
        path = split_dir / f"{system}.jsonl"
        if path.exists():
            rows = load_rows(path)
            if rows:  # an empty file (e.g. a run that failed on its first call) counts as not run
                results[system] = rows
    lines = [
        f"# Results: {split_dir.name} split",
        "",
        "| system | accuracy (95% CI) | lenient | valid program | table / text / both | 1 / 2 / 3+ steps | n |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for system in SYSTEMS:
        if system not in results:
            lines.append(f"| {system} | not run | | | | | |")
            continue
        rows = list(results[system].values())
        s = summarize(rows)
        correct = [r.correct for r in rows]
        _, lo, hi = paired_bootstrap_diff(correct, [False] * len(correct))
        src = " / ".join(_cell(s["by_source"][k]) for k in ("table", "text", "both"))
        steps = " / ".join(_cell(s["by_steps"][k]) for k in ("1", "2", "3+"))
        lines.append(
            f"| {system} | {_pct(s['accuracy'])} ({_pct(lo)}–{_pct(hi)}) | "
            f"{_pct(s['accuracy_lenient'])} | {_pct(s['valid_program_rate'])} | {src} | {steps} | {s['n']} |"
        )
    lines += ["", "Accuracy on trimmed pages (context over the token budget) vs the rest:", ""]
    for system, rows in results.items():
        s = summarize(list(rows.values()))
        t, u = s["trimmed"], s["untrimmed"]
        trimmed = f"{_pct(t['accuracy'])} of {t['n']}" if t["n"] else "none"
        lines.append(f"- {system}: trimmed pages {trimmed}; other pages {_pct(u['accuracy'])} of {u['n']}")
    lines += ["", "Paired comparisons (same questions):", ""]
    for a, b in COMPARISONS:
        if a not in results or b not in results:
            continue
        ids = sorted(set(results[a]) & set(results[b]))
        if not ids:
            continue
        xa = [results[a][i].correct for i in ids]
        xb = [results[b][i].correct for i in ids]
        diff, lo, hi = paired_bootstrap_diff(xa, xb)
        p = mcnemar_exact(xa, xb)
        lines.append(
            f"- {a} vs {b}: {100 * diff:+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}), "
            f"McNemar p = {p:.3g}, n = {len(ids)}"
        )
    return "\n".join(lines) + "\n"


def fill_markers(text: str, name: str, content: str) -> str:
    """Replace what sits between <!-- name:start --> and <!-- name:end --> with `content`."""
    start, end = f"<!-- {name}:start -->\n", f"<!-- {name}:end -->"
    i, j = text.find(start), text.find(end)
    if i < 0 or j < i:
        raise ValueError(f"README has no {name} markers")
    body = content if content.endswith("\n") else content + "\n"
    return text[: i + len(start)] + body + text[j:]
