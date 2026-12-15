"""Build showcase/index.html: a static page of real test questions with each system's actual output.

Nothing on the page is generated at view time: every program and answer comes from results/test/*.jsonl,
and every step is re-executed with the project's interpreter. Hosted for free as a static HF Space.
"""

import html
import json
import re
from pathlib import Path

from finreason.data import load_split
from finreason.program import trace

RESULTS = Path("results/test")
SYSTEMS = [
    ("base-zero", "Base model, no examples"),
    ("base-few", "Base model, 3 examples"),
    ("sft", "Fine-tuned (SFT)"),
    ("grpo", "SFT + GRPO"),
]
SHOWN = ["base-few", "sft", "grpo"]
PERCENT = re.compile(r"percent|percentage|%|rate|ratio|margin|growth", re.IGNORECASE)


def load(name: str) -> dict[str, dict]:
    p = RESULTS / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}


def num(x) -> str:
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        x = float(x)
        if abs(x) >= 1000:
            return f"{x:,.0f}" if x == int(x) else f"{x:,.2f}"
        return f"{x:.4f}".rstrip("0").rstrip(".") or "0"
    return html.escape(str(x))


def answer(x, question: str) -> str:
    text = num(x)
    if (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and abs(x) <= 2
        and PERCENT.search(question)
    ):
        text += f" <span class='soft'>({100 * float(x):.1f}%)</span>"
    return text


def arg_text(a: str, results: list) -> str:
    a = a.strip()
    if a.startswith("#") and a[1:].isdigit():
        i = int(a[1:])
        val = num(results[i]) if i < len(results) else "?"
        return f"<span class='ref'>step {i + 1} ({val})</span>"
    if a.startswith("const_"):
        return html.escape(a.removeprefix("const_").replace("m1", "-1"))
    return f"<b>{html.escape(a)}</b>"


WORDS = {
    "add": "{a} + {b}",
    "subtract": "{a} − {b}",
    "multiply": "{a} × {b}",
    "divide": "{a} ÷ {b}",
    "exp": "{a} to the power {b}",
    "greater": "is {a} bigger than {b}?",
    "table_max": "largest value in the row “{a}”",
    "table_min": "smallest value in the row “{a}”",
    "table_sum": "total of the row “{a}”",
    "table_average": "average of the row “{a}”",
}


def steps_html(program: str | None, table) -> str:
    if not program:
        return "<p class='note bad'>No usable calculation was written.</p>"
    try:
        rows = trace(program, table)
    except Exception as exc:  # noqa: BLE001 - show the interpreter's refusal as is
        return (
            f"<p class='note bad'>The calculation could not run: {html.escape(str(exc))}</p>"
            f"<code>{html.escape(program)}</code>"
        )
    results = [v for _, v in rows]
    items = []
    for i, (s, v) in enumerate(rows):
        a = s.args[0].strip()
        args = {"a": arg_text(a, results) if not s.op.startswith("table_") else html.escape(a)}
        args["b"] = arg_text(s.args[1], results)
        items.append(
            f"<li>{WORDS.get(s.op, s.op + '({a}, {b})').format(**args)} <span class='eq'>= {num(v)}</span></li>"
        )
    return f"<ol class='steps'>{''.join(items)}</ol>"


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


def pct(rows: dict) -> float:
    return 100 * sum(r["correct"] for r in rows.values()) / len(rows)


WHERE = {"table": "the table", "text": "the text", "both": "the table and the text"}


def card(ex, runs, systems) -> str:
    sft = runs["sft"][ex.id]
    company, year = (ex.id.split("/") + ["", ""])[:2]
    kinds = ["right" if sft["correct"] else "wrong"]
    if sft["steps"] >= 2:
        kinds.append("multi")
    cols = []
    for name, label in systems:
        r = runs[name].get(ex.id)
        if not r:
            continue
        verdict = (
            "<span class='pill ok'>✓ Correct</span>"
            if r["correct"]
            else "<span class='pill bad'>✗ Wrong</span>"
        )
        got = answer(r["pred"], ex.question) if r["pred"] is not None else "—"
        cols.append(
            f"<div class='sys {'win' if r['correct'] else ''}'><div class='syshead'><span>{label}</span>{verdict}</div>"
            f"{steps_html(r['program'], ex.table)}<p class='got'>Answer: <b>{got}</b></p></div>"
        )
    evidence = "".join(f"<li>{html.escape(v)}</li>" for v in ex.gold_inds.values())
    steps = sft["steps"]
    return (
        f"<article class='card' data-kind='{' '.join(kinds)}'>"
        f"<div class='tags'><span class='tag'>{html.escape(company)} · {html.escape(year)} annual report</span>"
        f"<span class='tag'>answer is in {WHERE.get(sft['source'], sft['source'])}</span>"
        f"<span class='tag'>{steps} calculation step{'s' if steps != 1 else ''}</span></div>"
        f"<h3>“{html.escape(ex.question[:1].upper() + ex.question[1:])}”</h3>"
        f"<p class='gold'>Correct answer: <b>{answer(ex.answer, ex.question)}</b></p>"
        f"<div class='cols'>{''.join(cols)}</div>"
        f"<details><summary>What the report says (the facts the annotators marked)</summary><ul>{evidence}</ul></details>"
        f"<details><summary>See the full table the model was given</summary>{table_html(ex.table)}</details>"
        "</article>"
    )


def main() -> None:
    examples = load_split(Path("data/finqa/test.json"))
    runs = {name: load(name) for name, _ in SYSTEMS}
    shown = [(n, label) for n, label in SYSTEMS if n in SHOWN and runs[n]]
    cards = "".join(card(ex, runs, shown) for ex in pick(examples, runs))
    best = max((n for n in ("sft", "grpo") if runs[n]), key=lambda n: pct(runs[n]))
    bars = "".join(
        f"<div class='bar'><span class='bl'>{label}</span><span class='track'>"
        f"<span class='fill {'hi' if n in ('sft', 'grpo') else ''}' style='width:{pct(runs[n]):.1f}%'></span></span>"
        f"<span class='bv'>{pct(runs[n]):.1f}%</span></div>"
        for n, label in SYSTEMS
        if runs[n]
    )
    page = (
        TEMPLATE.replace("{{BARS}}", bars)
        .replace("{{CARDS}}", cards)
        .replace("{{BEFORE}}", f"{pct(runs['base-few']):.0f}%")
        .replace("{{AFTER}}", f"{pct(runs[best]):.0f}%")
        .replace(
            "{{VALID}}",
            f"{100 * sum(r['error'] != 'invalid_program' for r in runs[best].values()) / len(runs[best]):.1f}%",
        )
    )
    out = Path("showcase/index.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} with {cards.count('<article')} examples")


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinReason – a small AI that does the maths in financial reports</title>
<meta name="description" content="A 1.7B model fine-tuned on a laptop to answer numeric questions about company reports, with every step shown.">
<style>
:root{--bg:#f7f6f2;--fg:#1c1b18;--muted:#6b6960;--card:#fff;--line:#e6e3da;--accent:#0f766e;--accent2:#14b8a6;
--accent-soft:#e6f4f1;--ok:#15803d;--ok-soft:#e8f6ec;--bad:#b42318;--bad-soft:#fdecea;--code:#f1efe8;--shadow:0 1px 2px #0000000d,0 6px 24px #0000000a}
@media (prefers-color-scheme:dark){:root{--bg:#121211;--fg:#ecebe6;--muted:#a19f96;--card:#1b1b19;--line:#2e2d29;--accent:#2dd4bf;
--accent2:#5eead4;--accent-soft:#12302c;--ok:#4ade80;--ok-soft:#13291b;--bad:#f87171;--bad-soft:#301615;--code:#262522;--shadow:none}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
a{color:var(--accent)}main{max-width:1040px;margin:0 auto;padding:0 16px 72px}
.hero{padding:56px 0 28px}.kicker{color:var(--accent);font-weight:600;letter-spacing:.04em;text-transform:uppercase;font-size:.8rem}
h1{font-size:clamp(1.9rem,4.5vw,3rem);line-height:1.12;margin:.3em 0 .4em;letter-spacing:-.02em}
.lead{font-size:1.15rem;color:var(--muted);max-width:720px;margin:0}
.cta{display:flex;gap:10px;flex-wrap:wrap;margin-top:22px}
.btn{display:inline-flex;align-items:center;gap:6px;padding:10px 16px;border-radius:999px;text-decoration:none;font-weight:600;font-size:.95rem;border:1px solid var(--line);color:var(--fg);background:var(--card)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}
@media (prefers-color-scheme:dark){.btn.primary{color:#062a26}}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:30px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px;box-shadow:var(--shadow)}
.big{font-size:2.2rem;font-weight:750;letter-spacing:-.02em;line-height:1.1}.big .arrow{color:var(--muted);font-weight:400;margin:0 .15em}
.big .to{color:var(--accent)}.stat p{margin:6px 0 0;color:var(--muted);font-size:.95rem}
section{margin-top:44px}h2{font-size:1.5rem;margin:0 0 6px;letter-spacing:-.01em}.sub{color:var(--muted);margin:0 0 18px}
.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}
.how div{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:var(--shadow)}
.how .n{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50%;background:var(--accent-soft);color:var(--accent);font-weight:700;margin-bottom:8px}
.how h3{margin:0 0 4px;font-size:1.05rem}.how p{margin:0;color:var(--muted);font-size:.95rem}
.chart{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;box-shadow:var(--shadow)}
.bar{display:grid;grid-template-columns:minmax(150px,210px) 1fr 64px;gap:12px;align-items:center;margin:10px 0}
.bl{font-size:.95rem}.bv{font-weight:700;text-align:right;font-variant-numeric:tabular-nums}
.track{height:14px;background:var(--code);border-radius:999px;overflow:hidden}
.fill{display:block;height:100%;background:#a8a59a;border-radius:999px}.fill.hi{background:linear-gradient(90deg,var(--accent),var(--accent2))}
.chartnote{color:var(--muted);font-size:.88rem;margin:12px 0 0}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 6px}
.chip{border:1px solid var(--line);background:var(--card);color:var(--fg);padding:7px 14px;border-radius:999px;font:inherit;font-size:.9rem;cursor:pointer}
.chip[aria-pressed=true]{background:var(--fg);color:var(--bg);border-color:var(--fg)}
.card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:22px;margin:16px 0;box-shadow:var(--shadow)}
.tags{display:flex;gap:6px;flex-wrap:wrap}.tag{font-size:.78rem;color:var(--muted);background:var(--code);padding:3px 10px;border-radius:999px}
.card h3{font-size:1.25rem;margin:12px 0 4px;line-height:1.35}.gold{margin:0 0 14px;color:var(--muted)}.gold b{color:var(--fg)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}
.sys{border:1px solid var(--line);border-radius:14px;padding:12px 14px}.sys.win{border-color:color-mix(in srgb,var(--ok) 45%,var(--line));background:color-mix(in srgb,var(--ok-soft) 55%,transparent)}
.syshead{display:flex;justify-content:space-between;align-items:center;gap:8px;font-weight:600;font-size:.92rem}
.pill{font-size:.78rem;padding:2px 9px;border-radius:999px;font-weight:600;white-space:nowrap}.pill.ok{background:var(--ok-soft);color:var(--ok)}.pill.bad{background:var(--bad-soft);color:var(--bad)}
.steps{margin:10px 0 6px;padding-left:20px;font-size:.93rem}.steps li{margin:3px 0}.eq{color:var(--muted)}
.ref{color:var(--accent);font-weight:500}.got{margin:6px 0 0;font-size:.95rem}.soft{color:var(--muted);font-weight:400}
.note{font-size:.92rem}.note.bad{color:var(--bad)}
code{background:var(--code);padding:1px 6px;border-radius:5px;font-size:.85em;word-break:break-word}
details{margin-top:12px;border-top:1px dashed var(--line);padding-top:10px}summary{cursor:pointer;color:var(--muted);font-size:.92rem}
details ul{margin:8px 0 0;padding-left:20px;font-size:.92rem;color:var(--muted)}
.tw{overflow-x:auto;margin-top:8px}table{border-collapse:collapse;font-size:.82rem}td,th{border:1px solid var(--line);padding:5px 9px;text-align:left;white-space:nowrap}th{background:var(--code)}
.honest{background:var(--accent-soft);border-radius:16px;padding:18px 20px}.honest ul{margin:6px 0 0;padding-left:20px}
footer{margin-top:48px;color:var(--muted);font-size:.9rem;border-top:1px solid var(--line);padding-top:18px}
@media (max-width:560px){.bar{grid-template-columns:1fr 56px}.bl{grid-column:1/-1;margin-bottom:-6px}.card{padding:16px}}
</style></head><body><main>
<header class="hero">
<div class="kicker">FinReason · open-source project</div>
<h1>Can a small AI read a company's financial report and get the maths right?</h1>
<p class="lead">I fine-tuned a small open model (Qwen3, 1.7 billion parameters) on a regular 6 GB laptop GPU to answer
numeric questions about real annual reports. It doesn't guess the number: it writes out each calculation step,
and plain Python does the arithmetic, so you can check every answer yourself.</p>
<div class="cta"><a class="btn primary" href="#examples">See real examples ↓</a>
<a class="btn" href="https://github.com/Suryanshu24052006/Finreason">Code &amp; full results on GitHub</a>
<a class="btn" href="https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf">Download the model</a></div>
</header>
<div class="stats">
<div class="stat"><div class="big">{{BEFORE}}<span class="arrow">→</span><span class="to">{{AFTER}}</span></div>
<p>questions answered correctly, before vs after training (1,147 unseen test questions)</p></div>
<div class="stat"><div class="big">{{VALID}}</div><p>of answers are valid, runnable calculations, so the working is always visible</p></div>
<div class="stat"><div class="big">~2 h</div><p>of training on one 6 GB laptop GPU (RTX 4050). Runs on an ordinary CPU afterwards.</p></div>
</div>
<section><h2>How it works</h2><p class="sub">Three simple ideas, no magic.</p>
<div class="how">
<div><span class="n">1</span><h3>Read the page</h3><p>The model gets the text and table from one page of an S&amp;P 500 company's annual report, plus a question.</p></div>
<div><span class="n">2</span><h3>Write the plan</h3><p>Instead of blurting out a number, it writes a short recipe like “subtract these two, then divide by that”.</p></div>
<div><span class="n">3</span><h3>Let Python count</h3><p>A small, safe calculator runs the recipe. Language models are bad at arithmetic; calculators aren't.</p></div>
</div></section>
<section><h2>The results</h2><p class="sub">Same model, same questions, before and after training. Higher is better.</p>
<div class="chart">{{BARS}}
<p class="chartnote">Fine-tuning more than doubled accuracy, and the jump is far beyond chance (McNemar test, p &lt; 10⁻⁹⁰).
A short reinforcement-learning stage (GRPO) on top added a little, but not enough to be statistically meaningful.</p></div></section>
<section id="examples"><h2>Real questions, real answers</h2>
<p class="sub">Picked by a fixed rule, not cherry-picked by hand: questions the trained model gets right and the base
model gets wrong, across different kinds of question, plus two it still gets wrong.</p>
<div class="filters" role="group" aria-label="Filter examples">
<button class="chip" data-f="all" aria-pressed="true">All</button>
<button class="chip" data-f="right" aria-pressed="false">Trained model got it right</button>
<button class="chip" data-f="wrong" aria-pressed="false">Still gets it wrong</button>
<button class="chip" data-f="multi" aria-pressed="false">Multi-step maths</button></div>
{{CARDS}}</section>
<section class="honest"><h2>Honest notes</h2><ul>
<li>Accuracy is around 65%: good for a model this small, but it still gets about one question in three wrong, mostly long multi-step ones.</li>
<li>FinQA has been public since 2021, so bigger models may have seen it before; this project compares the same model with itself.</li>
<li>Everything on this page is pre-computed from the test results. Nothing here is generated live.</li>
</ul></section>
<footer>Built by Suryanshu Gautam Chandel · Data: <a href="https://github.com/czyssrs/FinQA">FinQA</a> (Chen et al., 2021) ·
Base model: Qwen3-1.7B · <a href="https://github.com/Suryanshu24052006/Finreason">Source code (MIT)</a></footer>
</main>
<script>
document.querySelectorAll('.chip').forEach(function(b){b.addEventListener('click',function(){
var f=b.dataset.f;document.querySelectorAll('.chip').forEach(function(c){c.setAttribute('aria-pressed',c===b)});
document.querySelectorAll('.card').forEach(function(c){c.style.display=(f==='all'||c.dataset.kind.split(' ').indexOf(f)>=0)?'':'none'});});});
</script></body></html>"""


if __name__ == "__main__":
    main()
