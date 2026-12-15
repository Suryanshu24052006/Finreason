"""Scoring model outputs: answer matching, error types, and summaries."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from finreason.data import Example
from finreason.program import ProgramError, execute, parse_program
from finreason.prompts import extract_program

ErrorType = Literal["ok", "invalid_program", "runtime_error", "wrong_answer"]
Source = Literal["table", "text", "both"]
ERROR_TYPES: tuple[str, ...] = ("ok", "wrong_answer", "invalid_program", "runtime_error")


def answers_match(pred: float | str | None, gold: float | str) -> bool:
    """Strict match: numbers within rel 1e-3 / abs 1e-4; yes/no answers exactly."""
    if pred is None:
        return False
    if isinstance(pred, str) or isinstance(gold, str):
        return pred == gold
    return math.isclose(pred, gold, rel_tol=1e-3, abs_tol=1e-4)


def answers_match_lenient(pred: float | str | None, gold: float | str) -> bool:
    """Also accepts a percent/scale slip (pred x100 or /100). Reported separately, never headline."""
    if answers_match(pred, gold):
        return True
    if pred is None or isinstance(pred, str) or isinstance(gold, str):
        return False
    return answers_match(pred * 100, gold) or answers_match(pred / 100, gold)


@dataclass(frozen=True)
class Scored:
    id: str
    program: str | None
    pred: float | str | None
    correct: bool
    correct_lenient: bool
    error: ErrorType
    source: Source
    steps: int
    trimmed: bool


def _source(gold_inds: dict[str, str]) -> Source:
    has_table = any(k.startswith("table") for k in gold_inds)
    has_text = any(k.startswith("text") for k in gold_inds)
    if has_table and has_text:
        return "both"
    return "table" if has_table else "text"


def _steps(program: str) -> int:
    try:
        return len(parse_program(program))
    except ProgramError:
        return 0


def score_output(ex: Example, output: str, trimmed: bool) -> Scored:
    program = extract_program(output)
    pred: float | str | None = None
    if program is None:
        error: ErrorType = "invalid_program"
    else:
        try:
            pred = execute(program, ex.table)
            error = "ok" if answers_match(pred, ex.answer) else "wrong_answer"
        except ProgramError:
            error = "runtime_error"
    return Scored(
        id=ex.id,
        program=program,
        pred=pred,
        correct=error == "ok",
        correct_lenient=answers_match_lenient(pred, ex.answer),
        error=error,
        source=_source(ex.gold_inds),
        steps=_steps(ex.program),
        trimmed=trimmed,
    )


def _accuracy(rows: list[Scored]) -> dict:
    return {"n": len(rows), "accuracy": sum(r.correct for r in rows) / len(rows) if rows else 0.0}


def summarize(rows: list[Scored]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    by_source = {s: _accuracy([r for r in rows if r.source == s]) for s in ("table", "text", "both")}
    bucket = {1: "1", 2: "2"}
    by_steps = {
        key: _accuracy([r for r in rows if bucket.get(r.steps, "3+") == key])
        for key in ("1", "2", "3+")
    }
    counts = Counter(r.error for r in rows)
    return {
        "n": n,
        "accuracy": sum(r.correct for r in rows) / n,
        "accuracy_lenient": sum(r.correct_lenient for r in rows) / n,
        "valid_program_rate": sum(r.error != "invalid_program" for r in rows) / n,
        "trimmed_rate": sum(r.trimmed for r in rows) / n,
        "trimmed": _accuracy([r for r in rows if r.trimmed]),
        "untrimmed": _accuracy([r for r in rows if not r.trimmed]),
        "by_source": by_source,
        "by_steps": by_steps,
        "errors": {e: counts.get(e, 0) for e in ERROR_TYPES},
    }
