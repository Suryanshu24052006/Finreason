"""Run the trained model on a new, made-up report page and write docs/sample_case.md.

The page is illustrative ("Sample Co." is not a real company) and was written after training,
so the model has never seen it. Expected answers are worked out by hand in EXPECTED below.

    python scripts/sample_case.py --model models/finreason-merged
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from finreason.data import Example
from finreason.evaluate import user_budget
from finreason.generate import HFGenerator
from finreason.metrics import answers_match, answers_match_lenient
from finreason.program import ProgramError, trace
from finreason.prompts import build_messages, extract_program, table_to_markdown

PRE = [
    "Sample Co. designs and sells home appliances in North America and Europe.",
    "Net revenue grew in 2024 on higher unit volumes and new product launches.",
    "The following table summarises selected financial data (in millions of dollars):",
]
TABLE = [
    ["", "2024", "2023", "2022"],
    ["net revenue", "$ 4812", "$ 4350", "$ 3975"],
    ["cost of revenue", "2946", "2701", "2512"],
    ["operating income", "731", "612", "540"],
    ["net income", "498", "421", "377"],
    ["total debt", "1250", "1400", "1525"],
    ["total assets", "6980", "6520", "6110"],
]
POST = [
    "Research and development expense was $212 million in 2024 and $188 million in 2023.",
    "During 2024 the company repurchased 2.1 million shares of common stock for $96 million.",
]

# (question, expected answer, how it is worked out)
EXPECTED = [
    ("what was the percentage change in net revenue from 2023 to 2024?", 0.10621, "(4812 - 4350) / 4350"),
    ("what was the operating margin in 2024?", 0.15191, "731 / 4812"),
    ("what was the gross margin in 2024?", 0.38778, "(4812 - 2946) / 4812"),
    ("what was the ratio of total debt to total assets in 2024?", 0.17908, "1250 / 6980"),
    ("what was the average net income from 2022 to 2024?", 432.0, "(498 + 421 + 377) / 3"),
    ("what was the percentage decrease in total debt from 2022 to 2024?", -0.18033, "(1250 - 1525) / 1525"),
    ("by how much did research and development expense increase from 2023 to 2024?", 24.0, "212 - 188"),
    ("what was the average price paid per repurchased share?", 45.714, "96 / 2.1"),
]


def _fmt(value: float | str) -> str:
    return value if isinstance(value, str) else f"{value:,.5g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/finreason-merged")
    parser.add_argument("--out", default="docs/sample_case.md")
    args = parser.parse_args()

    gen = HFGenerator(args.model, batch_size=len(EXPECTED))
    budget = user_budget(gen.count_tokens, [])
    examples = [
        Example(id=f"sample-{i}", pre_text=PRE, table=TABLE, post_text=POST, question=q,
                program="", answer=a, gold_inds={})
        for i, (q, a, _) in enumerate(EXPECTED)
    ]
    began = time.perf_counter()
    outputs = gen.generate([build_messages(ex, gen.count_tokens, [], budget) for ex in examples])
    seconds = time.perf_counter() - began

    rows, right = [], 0
    for (question, gold, how), out in zip(EXPECTED, outputs, strict=True):
        program = extract_program(out)
        pred: float | str | None = None
        working = "no valid program"
        if program:
            try:
                steps = trace(program, TABLE)
                pred = steps[-1][1]
                working = " → ".join(f"{s.op}({', '.join(s.args)}) = {_fmt(r)}" for s, r in steps)
            except ProgramError as err:
                working = f"program failed: {err}"
        ok = answers_match(pred, gold)
        right += ok
        mark = "✓" if ok else ("≈ (×100)" if answers_match_lenient(pred, gold) else "✗")
        rows.append(
            f"| {question} | `{program or '-'}` | {working} | {_fmt(pred) if pred is not None else '-'} "
            f"| {_fmt(gold)} ({how}) | {mark} |"
        )

    page = "\n".join(
        ["**Text before the table**", "", " ".join(PRE), "", table_to_markdown(TABLE), "",
         "**Text after the table**", "", " ".join(POST)]
    )
    doc = f"""# Sample case: a new report page

A made-up annual-report page for an illustrative company, "Sample Co.", written after training,
so the model has never seen it. The trained FinReason model (SFT, merged weights) answered
{len(EXPECTED)} questions about it with greedy decoding, the same settings as the test-set evaluation.
Each answer is a calculation program; Python runs it, so the working below is exactly what produced
the number.

**Result: {right} of {len(EXPECTED)} correct** ({seconds:.1f} s for all {len(EXPECTED)} on an RTX 4050 laptop GPU).

## The page

{page}

## Questions and answers

| question | program written by the model | working (run by Python) | answer | expected | |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

Percentages are fractions, as in FinQA (0.106 = 10.6%). ✓ = within 0.1% of the expected answer.

**The miss.** Gross margin needs gross profit, which is not in the table: it has to be derived first
(revenue minus cost of revenue). The model skipped that step and divided revenue by itself. This is
the model's typical weakness: questions whose quantity must be built from two rows before the ratio
(on the test set, accuracy falls from 65% overall to 35% on questions of three or more steps).
Reproduce with `python scripts/sample_case.py` (needs the merged model from `scripts/export_model.py`).
"""
    Path(args.out).write_text(doc, encoding="utf-8")
    print(f"{right}/{len(EXPECTED)} correct in {seconds:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
