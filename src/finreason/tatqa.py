"""TAT-QA (Zhu et al., 2021) arithmetic questions in FinQA's file format, for an out-of-domain test.

TAT-QA comes from different annual reports and annotators than FinQA and the model never trains on it.
Only questions with ``answer_type == "arithmetic"`` are kept: those are the ones a FinQA program can answer.
The gold value is recomputed from the annotated derivation (TAT-QA's ``answer`` is rounded to 2 decimals),
and percentages are stored as fractions, as in FinQA (17.7% -> 0.177). Numbers are written without thousands
commas (1,571.7 -> 1571.7), as FinQA writes them; the questions and gold answers are unchanged.
"""

from __future__ import annotations

import ast
import math
import operator

from finreason.tables import strip_thousands

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def eval_derivation(expr: str) -> float | None:
    """Evaluate a TAT-QA derivation such as ``(1,568.6-1,571.7)/1,571.7 * 100``; None if it is not plain arithmetic."""
    text = strip_thousands(expr.strip().replace("$", "")).replace("%", "")
    if not text:
        return None
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = ev(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError("not plain arithmetic")

    try:
        value = ev(tree)
    except (ValueError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) else None


def gold_value(question: dict) -> float | None:
    """FinQA-style gold for one TAT-QA arithmetic question, or None if the derivation and answer disagree."""
    value = eval_derivation(question.get("derivation") or "")
    try:
        stated = float(question["answer"])
    except (TypeError, ValueError):
        return None
    if value is None or not math.isclose(value, stated, rel_tol=0.01, abs_tol=0.006):
        return None
    return value / 100 if question.get("scale") == "percent" else value


def _gold_inds(answer_from: str) -> dict[str, str]:
    inds = {}
    if "table" in answer_from:
        inds["table_0"] = ""
    if "text" in answer_from:
        inds["text_0"] = ""
    return inds


def to_finqa_records(docs: list[dict]) -> tuple[list[dict], int]:
    """Convert TAT-QA documents to FinQA records (one per arithmetic question); also return how many were dropped."""
    records, dropped = [], 0
    for doc in docs:
        table = [[strip_thousands(str(cell)) for cell in row] for row in doc["table"]["table"]]
        paragraphs = [strip_thousands(p["text"]) for p in sorted(doc["paragraphs"], key=lambda p: p["order"])]
        for q in doc["questions"]:
            if q["answer_type"] != "arithmetic":
                continue
            gold = gold_value(q)
            if gold is None:
                dropped += 1
                continue
            records.append({
                "id": f"tatqa-{q['uid']}",
                "pre_text": paragraphs,
                "table": table,
                "post_text": [],
                "qa": {"question": q["question"], "program": "", "exe_ans": gold,
                       "gold_inds": _gold_inds(q.get("answer_from", ""))},
            })
    return records, dropped
