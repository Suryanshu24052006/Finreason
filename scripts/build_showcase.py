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
            f"<div class='plain'>{steps_html(r['program'], ex.table)}</div>"
            f"<div class='devv'><div class='ml'>program</div><pre>{html.escape(r['program'] or 'None')}</pre>"
            f"<div class='ml'>raw model output · {r.get('completion_tokens', '?')} tokens</div>"
            f"<pre class='raw'>{html.escape((r.get('output') or '')[-500:])}</pre></div>"
            f"<p class='got'>Answer: <b>{got}</b></p></div>"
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
        f"<pre class='devv json'>{html.escape(json.dumps({'id': ex.id, 'gold_program': ex.program, 'gold_answer': ex.answer, 'source': sft['source'], 'steps': steps, 'trimmed': sft['trimmed']}))}</pre>"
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
    summary = Path("results/summary.md").read_text(encoding="utf-8")
    m = re.search(r"- sft vs base-few: (\+[\d.]+) points.*?p = ([\de.+-]+)", summary)
    term = "".join(
        f"<div><span class='ps'>$</span> python scripts/run_eval.py --system {n} --split test</div>"
        f"<div class='out'>results/test/{n}.jsonl: accuracy {pct(runs[n]) / 100:.3f}, n={len(runs[n])}</div>"
        for n in ("base-few", "sft", "grpo")
        if runs[n]
    )
    if m:
        term += (
            "<div><span class='ps'>$</span> python scripts/summarize_results.py --split test</div>"
            f"<div class='out hl'>sft vs base-few: {m.group(1)} points, McNemar p = {m.group(2)}</div>"
        )
    term += "<div><span class='ps'>$</span> <span class='cursor'></span></div>"
    page = (
        TEMPLATE.replace("{{TERM}}", term)
        .replace("{{BARS}}", bars)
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
:root{--paper:#fff7ef;--paper2:#f6e9dc;--ink:#1a1817;--muted:#5f5850;--rule:#e2d3c4;--navy:#0b1f3a;--navy2:#13305a;
--claret:#990f3d;--teal:#0d7680;--teal-bg:#e3f1f1;--red:#b3261e;--red-bg:#fbe9e7;--gold:#f2b134;--card:#fffdfa;--code:#f3e6d8}
@media (prefers-color-scheme:dark){:root{--paper:#14181f;--paper2:#1b2029;--ink:#efe9e1;--muted:#a59d93;--rule:#2c333e;--navy:#0a1628;
--navy2:#12223b;--claret:#e0517d;--teal:#3cb4bd;--teal-bg:#12302f;--red:#f27a6f;--red-bg:#33191a;--card:#1a1f27;--code:#232a35}}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--paper);color:var(--ink);font:16.5px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-variant-numeric:tabular-nums}
.serif,h1,h2,.card h3,.big{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,"Times New Roman",serif}
a{color:var(--claret)}.wrap{max-width:1060px;margin:0 auto;padding:0 18px}
/* hero: solid navy band */
.hero{background:var(--navy);color:#f4efe8;padding:22px 0 64px;border-bottom:6px solid var(--claret)}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;font-size:.88rem;color:#c9d3e3}
.brand{font-weight:700;letter-spacing:.06em;text-transform:uppercase;color:#fff}.brand i{color:var(--gold);font-style:normal}
.top nav a{color:#c9d3e3;text-decoration:none;margin-left:16px}.top nav a:hover{color:#fff}
.eyebrow{display:inline-block;margin-top:52px;background:var(--claret);color:#fff;font-size:.78rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:4px 10px}
h1{font-size:clamp(2rem,5vw,3.4rem);line-height:1.08;margin:.35em 0 .35em;letter-spacing:-.015em;max-width:860px;font-weight:600}
.lead{font-size:1.15rem;color:#d6deea;max-width:700px;margin:0}
.cta{display:flex;gap:10px;flex-wrap:wrap;margin-top:26px}
.btn{display:inline-block;padding:11px 18px;text-decoration:none;font-weight:700;font-size:.95rem;border:2px solid #f4efe8;color:#f4efe8}
.btn.primary{background:var(--gold);border-color:var(--gold);color:#1a1817}.btn:hover{transform:translateY(-1px)}
/* stat strip overlapping the hero */
.stats{display:grid;grid-template-columns:repeat(3,1fr);margin-top:-38px;background:var(--card);border:1px solid var(--rule);box-shadow:0 10px 30px #0b1f3a1f}
.stat{padding:22px 24px;border-left:1px solid var(--rule)}.stat:first-child{border-left:0}
.big{font-size:2.6rem;font-weight:600;line-height:1}.big .to{color:var(--claret)}.big .arrow{color:var(--muted);font-size:.7em;margin:0 .2em}
.stat p{margin:8px 0 0;color:var(--muted);font-size:.93rem}
section{margin-top:64px}.label{font-size:.78rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--claret);border-top:3px solid var(--ink);padding-top:10px;display:block}
h2{font-size:clamp(1.6rem,3vw,2.1rem);margin:6px 0 6px;font-weight:600;letter-spacing:-.01em}.sub{color:var(--muted);margin:0 0 22px;max-width:720px}
/* how it works: colour-blocked tiles */
.how{display:grid;grid-template-columns:repeat(3,1fr);gap:0;border:1px solid var(--rule)}
.how div{padding:22px;background:var(--card);border-left:1px solid var(--rule)}.how div:first-child{border-left:0}
.how div:nth-child(2){background:var(--paper2)}
.how .n{font-family:Georgia,serif;font-size:2.4rem;line-height:1;color:var(--teal);font-weight:600}
.how h3{margin:8px 0 6px;font-size:1.08rem}.how p{margin:0;color:var(--muted);font-size:.95rem}
.how code{font-size:.8rem}
/* figure */
figure{margin:0;background:var(--card);border:1px solid var(--rule);padding:22px 24px}
.bar{display:grid;grid-template-columns:minmax(160px,220px) 1fr 70px;gap:14px;align-items:center;margin:12px 0}
.bl{font-size:.97rem}.bv{font-weight:700;text-align:right;font-size:1.05rem}
.track{height:22px;background:var(--paper2)}.fill{display:block;height:100%;background:#b9ada0}.fill.hi{background:var(--teal)}
.bar:nth-last-of-type(1) .fill.hi{background:var(--claret)}
figcaption{color:var(--muted);font-size:.9rem;margin-top:14px;border-top:1px solid var(--rule);padding-top:10px}
figcaption b{color:var(--ink)}
/* examples */
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 8px}
.chip{border:2px solid var(--ink);background:transparent;color:var(--ink);padding:7px 14px;font:inherit;font-size:.9rem;font-weight:600;cursor:pointer}
.chip[aria-pressed=true]{background:var(--ink);color:var(--paper)}
.card{background:var(--card);border:1px solid var(--rule);border-left:6px solid var(--teal);padding:24px;margin:18px 0}
.card[data-kind~=wrong]{border-left-color:var(--red)}
.tags{display:flex;gap:6px;flex-wrap:wrap}.tag{font-size:.76rem;font-weight:600;color:var(--muted);background:var(--paper2);padding:3px 9px;letter-spacing:.02em}
.tag:first-child{background:var(--navy);color:#fff}
.card h3{font-size:1.4rem;margin:14px 0 6px;line-height:1.3;font-weight:600}
.gold{margin:0 0 16px;color:var(--muted)}.gold b{color:var(--ink);background:var(--gold);padding:1px 6px}
.gold b .soft{color:#5f5850}
@media (prefers-color-scheme:dark){.gold b{color:#1a1817}}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}
.sys{border:1px solid var(--rule);padding:14px;background:var(--paper)}.sys.win{background:var(--teal-bg);border-color:var(--teal)}
.syshead{display:flex;justify-content:space-between;align-items:center;gap:8px;font-weight:700;font-size:.9rem}
.pill{font-size:.76rem;padding:3px 9px;font-weight:700;white-space:nowrap;color:#fff}.pill.ok{background:var(--teal)}.pill.bad{background:var(--red)}
.steps{margin:10px 0 6px;padding-left:20px;font-size:.94rem}.steps li{margin:4px 0}.eq{color:var(--muted)}
.ref{color:var(--claret);font-weight:600}.got{margin:6px 0 0;font-size:.97rem}.soft{color:var(--muted);font-weight:400}
.note{font-size:.92rem}.note.bad{color:var(--red)}
code{background:var(--code);padding:1px 6px;font-size:.85em;word-break:break-word}
details{margin-top:14px;border-top:1px dashed var(--rule);padding-top:10px}summary{cursor:pointer;color:var(--muted);font-size:.92rem;font-weight:600}
details ul{margin:8px 0 0;padding-left:20px;font-size:.92rem;color:var(--muted)}
.tw{overflow-x:auto;margin-top:8px}table{border-collapse:collapse;font-size:.82rem}td,th{border:1px solid var(--rule);padding:5px 9px;text-align:left;white-space:nowrap}th{background:var(--paper2)}
/* honest notes band */
.honest{background:var(--navy);color:#e6ecf5;padding:30px 0;margin-top:64px}.honest h2{color:#fff}.honest ul{margin:10px 0 0;padding-left:20px;max-width:820px}
.honest .label{color:var(--gold);border-top-color:#fff}
footer{color:var(--muted);font-size:.9rem;padding:22px 0 40px}
@media (max-width:760px){.stats,.how{grid-template-columns:1fr}.stat,.how div{border-left:0;border-top:1px solid var(--rule)}.stat:first-child,.how div:first-child{border-top:0}
.bar{grid-template-columns:1fr 60px}.bl{grid-column:1/-1;margin-bottom:-8px}.card{padding:18px}.top nav{display:none}.eyebrow{margin-top:32px}}

/* developer touches */
.mono,pre,code,.ml,.term,.devbtn,.eyebrow,.tag,.label{font-family:ui-monospace,"Cascadia Code","JetBrains Mono",Consolas,monospace}
.herogrid{display:grid;grid-template-columns:1.25fr 1fr;gap:34px;align-items:end}
.term{background:#050d1a;border:1px solid #24406b;font-size:.8rem;line-height:1.7;color:#c9d3e3;box-shadow:8px 8px 0 var(--claret)}
.term .bar3{display:flex;gap:6px;align-items:center;padding:8px 12px;border-bottom:1px solid #24406b;color:#7f93b3;font-size:.72rem}
.term .bar3 i{width:10px;height:10px;border-radius:50%;background:#e0517d;display:inline-block}.term .bar3 i:nth-child(2){background:var(--gold)}.term .bar3 i:nth-child(3){background:#3cb4bd}
.term .tb{padding:12px 14px;overflow-x:auto;white-space:nowrap}.ps{color:var(--gold)}.out{color:#8fa3c2}.out.hl{color:#5ee0c0}
.cursor{display:inline-block;width:8px;height:15px;background:#5ee0c0;vertical-align:-2px;animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.devbtn{background:transparent;border:1px solid #5a6f92;color:#c9d3e3;padding:5px 10px;font-size:.8rem;cursor:pointer;margin-left:16px}
.devbtn b{color:var(--gold)}body.dev .devbtn{background:var(--gold);color:#1a1817;border-color:var(--gold)}body.dev .devbtn b{color:#1a1817}
.devv{display:none}body.dev .devv{display:block}body.dev .plain{display:none}
.ml{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;margin-top:8px}
pre{background:var(--code);padding:8px 10px;margin:4px 0 0;font-size:.8rem;white-space:pre-wrap;word-break:break-word;max-height:220px;overflow:auto}
pre.json{background:#050d1a;color:#5ee0c0;margin-top:12px}
body.dev .card{border-left-style:dashed}body.dev .card h3::before{content:"> ";color:var(--claret)}
@media (max-width:860px){.herogrid{grid-template-columns:1fr}.term{box-shadow:5px 5px 0 var(--claret)}}
</style></head><body>
<header class="hero"><div class="wrap">
<div class="top"><span class="brand">Fin<i>Reason</i></span><nav><a href="#results">Results</a><a href="#examples">Examples</a>
<a href="https://github.com/Suryanshu24052006/Finreason">GitHub</a><a href="https://huggingface.co/Suryanshu1000/finreason-1.7b-gguf">Model</a></nav>
<button class="devbtn" id="dev" aria-pressed="false" title="Show raw programs, model output and JSON">&lt;/&gt; dev mode: <b>off</b></button></div>
<div class="herogrid"><div>
<span class="eyebrow">Open-source ML project</span>
<h1>Can a small AI read a company's annual report and get the maths right?</h1>
<p class="lead">I fine-tuned a small open model (Qwen3, 1.7 billion parameters) on an ordinary 6 GB laptop GPU to answer
numeric questions about real S&amp;P 500 reports. It doesn't guess the number: it writes each calculation step, and
plain Python does the arithmetic, so every answer can be checked.</p>
<div class="cta"><a class="btn primary" href="#examples">See real examples</a>
<a class="btn" href="https://github.com/Suryanshu24052006/Finreason">Code &amp; full results</a></div></div>
<div class="term" aria-label="Terminal output from the evaluation"><div class="bar3"><i></i><i></i><i></i><span>finreason — eval on 1,147 test questions</span></div>
<div class="tb">{{TERM}}</div></div></div>
</div></header>
<main class="wrap">
<div class="stats">
<div class="stat"><div class="big">{{BEFORE}}<span class="arrow">→</span><span class="to">{{AFTER}}</span></div>
<p>questions answered correctly, before vs after training, on 1,147 questions it never saw</p></div>
<div class="stat"><div class="big">{{VALID}}</div><p>of answers are valid, runnable calculations, so the working is always visible</p></div>
<div class="stat"><div class="big">~2 h</div><p>of training on one laptop GPU (RTX 4050). Afterwards it runs on a normal CPU.</p></div>
</div>
<section><span class="label">How it works</span><h2>Three simple ideas, no magic</h2>
<p class="sub">Language models are good at reading and bad at arithmetic, so the work is split between the two.</p>
<div class="how">
<div><div class="n">01</div><h3>Read the page</h3><p>The model gets the text and table from one page of a company's annual report, plus a question.</p></div>
<div><div class="n">02</div><h3>Write the plan</h3><p>Instead of blurting out a number, it writes a short recipe: <code>subtract(5829, 5735), divide(#0, 5735)</code>.</p></div>
<div><div class="n">03</div><h3>Let Python count</h3><p>A small, safe calculator runs the recipe. Every step and every number is shown.</p></div>
</div></section>
<section id="results"><span class="label">Results</span><h2>Training more than doubled accuracy</h2>
<p class="sub">Same model, same 1,147 test questions, before and after training. Higher is better.</p>
<figure>{{BARS}}
<figcaption><b>Figure 1.</b> Share of FinQA test questions answered correctly. The jump from 3-shot to fine-tuned is far
beyond chance (McNemar test, p &lt; 10⁻⁹⁰). A short reinforcement-learning stage (GRPO) on top added a little, but not
enough to be statistically meaningful.</figcaption></figure></section>
<section id="examples"><span class="label">Examples</span><h2>Real questions, real answers</h2>
<p class="sub">Picked by a fixed rule, not by hand: questions the trained model gets right and the base model gets wrong,
across different kinds of question, plus two it still gets wrong.</p>
<div class="filters" role="group" aria-label="Filter examples">
<button class="chip" data-f="all" aria-pressed="true">All</button>
<button class="chip" data-f="right" aria-pressed="false">Trained model right</button>
<button class="chip" data-f="wrong" aria-pressed="false">Still wrong</button>
<button class="chip" data-f="multi" aria-pressed="false">Multi-step maths</button></div>
{{CARDS}}</section>
</main>
<section class="honest"><div class="wrap"><span class="label">Honest notes</span><h2>What this does not show</h2><ul>
<li>About 65% accuracy is strong for a model this small, but it still gets roughly one question in three wrong, mostly long multi-step ones.</li>
<li>FinQA has been public since 2021, so bigger models may have seen it; this project compares the same model with itself.</li>
<li>Everything on this page is pre-computed from the test results. Nothing here is generated live.</li>
</ul></div></section>
<footer class="wrap">Built by Suryanshu Gautam Chandel · Data: <a href="https://github.com/czyssrs/FinQA">FinQA</a> (Chen et al., 2021) ·
Base model: Qwen3-1.7B · <a href="https://github.com/Suryanshu24052006/Finreason">Source code (MIT)</a></footer>
<script>
(function(){var b=document.getElementById('dev');function set(on){document.body.classList.toggle('dev',on);b.setAttribute('aria-pressed',on);
b.innerHTML='&lt;/&gt; dev mode: <b>'+(on?'on':'off')+'</b>';try{localStorage.setItem('dev',on?'1':'0')}catch(e){}}
var start=false;try{start=localStorage.getItem('dev')==='1'||location.hash==='#dev'}catch(e){}set(start);
b.addEventListener('click',function(){set(!document.body.classList.contains('dev'))});})();
document.querySelectorAll('.chip').forEach(function(b){b.addEventListener('click',function(){
var f=b.dataset.f;document.querySelectorAll('.chip').forEach(function(c){c.setAttribute('aria-pressed',c===b)});
document.querySelectorAll('.card').forEach(function(c){c.style.display=(f==='all'||c.dataset.kind.split(' ').indexOf(f)>=0)?'':'none'});});});
</script></body></html>"""


if __name__ == "__main__":
    main()
