"""Build showcase/index.html: a static page of real test questions with each system's actual output.

Nothing on the page is generated at view time: every program and answer comes from results/test/*.jsonl,
and every step is re-executed with the project's interpreter. Hosted for free as a static HF Space.
"""

import html
import json
from pathlib import Path

from finreason.data import load_split
from finreason.program import trace

RESULTS = Path("results/test")
SYSTEMS = [("base-few", "Base model, 3-shot"), ("sft", "Fine-tuned (SFT)"), ("grpo", "SFT + GRPO")]


def load(name: str) -> dict[str, dict]:
    p = RESULTS / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}


def fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:,.4f}".rstrip("0").rstrip(".")
    return html.escape(str(x))


def steps_html(program: str | None, table) -> str:
    if not program:
        return "<p class='bad'>No valid program.</p>"
    try:
        rows = trace(program, table)
    except Exception as exc:  # noqa: BLE001 - show the interpreter's refusal as is
        return f"<code>{html.escape(program)}</code><p class='bad'>Interpreter error: {html.escape(str(exc))}</p>"
    items = "".join(
        f"<li><code>#{i} {html.escape(str(s))}</code> = {fmt(v)}</li>"
        for i, (s, v) in enumerate(rows)
    )
    return f"<ol class='steps'>{items}</ol>"


def table_html(table) -> str:
    head, *body = table
    th = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    trs = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in body)
    return f"<div class='tw'><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>"


def pick(examples, runs) -> list:
    """Deterministic, varied picks: SFT wins by source and depth, plus two SFT failures (honesty)."""
    base, sft = runs["base-few"], runs["sft"]
    chosen, seen = [], set()

    def take(pred, k):
        for ex in examples:
            if len([c for c in chosen if pred(c)]) >= k:
                return
            if ex.id in seen or ex.id not in sft or ex.id not in base:
                continue
            if pred(ex) and len(ex.table) <= 12:
                chosen.append(ex)
                seen.add(ex.id)

    def src(ex):
        return sft[ex.id]["source"]

    def won(ex):
        return sft[ex.id]["correct"] and not base[ex.id]["correct"]

    take(lambda e: won(e) and src(e) == "table" and sft[e.id]["steps"] == 1, 2)
    take(lambda e: won(e) and src(e) == "table" and sft[e.id]["steps"] == 2, 2)
    take(lambda e: won(e) and sft[e.id]["steps"] >= 3, 2)
    take(lambda e: won(e) and src(e) == "text", 1)
    take(lambda e: won(e) and src(e) == "both", 1)
    take(lambda e: not sft[e.id]["correct"] and sft[e.id]["error"] == "wrong_answer", 2)
    return chosen


def accuracy(rows: dict) -> str:
    return f"{100 * sum(r['correct'] for r in rows.values()) / len(rows):.1f}%" if rows else "n/a"


def main() -> None:
    examples = load_split(Path("data/finqa/test.json"))
    runs = {name: load(name) for name, _ in SYSTEMS}
    systems = [(n, label) for n, label in SYSTEMS if runs[n]]
    cards = []
    for ex in pick(examples, runs):
        cols = []
        for name, label in systems:
            r = runs[name].get(ex.id)
            if not r:
                continue
            mark = (
                "<span class='ok'>correct</span>"
                if r["correct"]
                else "<span class='bad'>wrong</span>"
            )
            cols.append(
                f"<div class='sys'><h4>{label} {mark}</h4>{steps_html(r['program'], ex.table)}"
                f"<p>Answer: <b>{fmt(r['pred']) if r['pred'] is not None else '-'}</b></p></div>"
            )
        evidence = "".join(f"<li>{html.escape(v)}</li>" for v in ex.gold_inds.values())
        cards.append(
            f"<article><p class='meta'>{html.escape(ex.id)} · answer in "
            f"{html.escape(runs['sft'][ex.id]['source'])} · {runs['sft'][ex.id]['steps']} gold step(s)</p>"
            f"<h3>{html.escape(ex.question)}</h3>"
            f"<details><summary>Evidence the annotators marked</summary><ul>{evidence}</ul></details>"
            f"<details><summary>Full table the model saw</summary>{table_html(ex.table)}</details>"
            f"<p>Gold answer: <b>{fmt(ex.answer)}</b> · gold program <code>{html.escape(ex.program)}</code></p>"
            f"<div class='cols'>{''.join(cols)}</div></article>"
        )
    acc = "".join(f"<tr><td>{label}</td><td>{accuracy(runs[n])}</td></tr>" for n, label in systems)
    page = TEMPLATE.replace("{{ACC}}", acc).replace("{{CARDS}}", "".join(cards))
    out = Path("showcase/index.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} with {len(cards)} examples")


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>FinReason examples</title>
<style>
:root{--bg:#fbfbf9;--fg:#1d1d1b;--muted:#66665f;--card:#fff;--line:#e3e2dc;--ok:#1f7a3a;--bad:#b3261e;--code:#f2f1ec}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--muted:#a3a29b;--card:#1f1f1d;--line:#33332f;
--ok:#6fcf8e;--bad:#f28b82;--code:#2a2a27}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 16px 64px}h1{font-size:1.7rem;margin:0 0 4px}
.lede{color:var(--muted);margin:0 0 20px}a{color:inherit}
article{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin:18px 0}
h3{font-size:1.08rem;margin:4px 0 10px}.meta{color:var(--muted);font-size:.85rem;margin:0}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:12px}
.sys{border:1px solid var(--line);border-radius:8px;padding:10px 12px}.sys h4{margin:0 0 6px;font-size:.95rem}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:.86em;word-break:break-word}
.steps{padding-left:18px;margin:6px 0}.tw{overflow-x:auto}
table{border-collapse:collapse;font-size:.85rem;margin:8px 0}td,th{border:1px solid var(--line);padding:4px 8px;text-align:left}
details{margin:6px 0}summary{cursor:pointer;color:var(--muted)}.acc td{font-variant-numeric:tabular-nums}
</style></head><body><main>
<h1>FinReason: worked examples</h1>
<p class="lede">Real FinQA test questions with each system's actual program, re-executed step by step.
Nothing here is generated live. Code and full results:
<a href="https://github.com/Suryanshu24052006/Finreason">GitHub</a> ·
model: <a href="https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf">finreason-1.7b-gguf</a>.</p>
<table class="acc"><thead><tr><th>System (all 1,147 test questions)</th><th>Accuracy</th></tr></thead>
<tbody>{{ACC}}</tbody></table>
<p class="lede">Picked by a fixed rule, not by hand: questions the fine-tuned model gets right and the base
model gets wrong, across answer sources and step counts, plus two it still gets wrong.</p>
{{CARDS}}
</main></body></html>"""


if __name__ == "__main__":
    main()
