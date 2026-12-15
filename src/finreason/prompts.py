"""Turning a FinQA example into model input, and model output back into a program."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from finreason.data import Example
from finreason.program import ProgramError, parse_program

SYSTEM_PROMPT = """You answer numeric questions about a company's financial report.
You get text from the report, a table, and a question. Answer with a calculation program on the
last line, in exactly this form:
Program: <program>

A program is a comma-separated list of steps. Each step is op(a, b). Operations:
add, subtract, multiply, divide, exp (a to the power b), greater (yes if a > b, else no),
table_max, table_min, table_sum, table_average (a = a table row name, b = none).
Arguments are numbers copied from the report (write 6% for six percent), #n for the result of
step n (counting from 0), or constants const_1 ... const_10, const_100, const_1000, const_1000000,
const_m1 (-1).
Example: Program: subtract(5829, 5735), divide(#0, 5735)"""

_PROGRAM_LINE = re.compile(r"program\s*:", re.IGNORECASE)


def table_to_markdown(table: list[list[str]]) -> str:
    if not table:
        return ""

    def row_text(row: list[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|").strip() for cell in row) + " |"

    width = max(len(row) for row in table)
    lines = [row_text(table[0]), "|" + "---|" * width]
    lines += [row_text(row) for row in table[1:]]
    return "\n".join(lines)


@dataclass(frozen=True)
class Context:
    text: str
    trimmed: bool


def _render(pre: list[str], table: list[list[str]], post: list[str], question: str) -> str:
    parts = [" ".join(pre), table_to_markdown(table), " ".join(post), f"Question: {question}"]
    return "\n\n".join(part for part in parts if part)


def build_context(ex: Example, count_tokens: Callable[[str], int], budget: int = 1792) -> Context:
    """Render the example, trimming to `budget` tokens if needed.

    Trim order: drop text sentences, alternately from the start of the text before the table and
    the end of the text after it; then drop table body rows from the bottom. The table header and
    the question are always kept.
    """
    pre, post, table = list(ex.pre_text), list(ex.post_text), [list(r) for r in ex.table]
    text = _render(pre, table, post, ex.question)
    if count_tokens(text) <= budget:
        return Context(text, False)

    take_pre = True
    while pre or post:
        if (take_pre and pre) or not post:
            pre.pop(0)
        else:
            post.pop()
        take_pre = not take_pre
        text = _render(pre, table, post, ex.question)
        if count_tokens(text) <= budget:
            return Context(text, True)

    # Still too long: keep the header plus as many body rows as fit (binary search).
    header, body = table[:1], table[1:]
    lo, hi = 0, len(body)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(_render([], header + body[:mid], [], ex.question)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return Context(_render([], header + body[:lo], [], ex.question), True)


def target_text(ex: Example) -> str:
    return f"Program: {ex.program}"


def build_messages(
    ex: Example,
    count_tokens: Callable[[str], int],
    few_shot: list[Example] | None = None,
    budget: int = 1792,
) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in few_shot or []:
        messages.append({"role": "user", "content": build_context(shot, count_tokens, budget).text})
        messages.append({"role": "assistant", "content": target_text(shot)})
    messages.append({"role": "user", "content": build_context(ex, count_tokens, budget).text})
    return messages


def extract_program(output: str) -> str | None:
    """Return the program on the last ``Program:`` line, or None if there is no valid one."""
    for line in reversed(output.splitlines()):
        match = _PROGRAM_LINE.search(line)
        if not match:
            continue
        candidate = line[match.end():].strip().strip("*`").strip().rstrip(".").strip()
        try:
            parse_program(candidate)
        except ProgramError:
            return None
        return candidate
    return None
