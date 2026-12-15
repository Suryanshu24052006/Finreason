"""A safe interpreter for FinQA's calculation language.

A program is a comma-separated list of steps such as
``subtract(5829, 5735), divide(#0, 5735)``. ``#n`` is the result of step n. Only the operations
below exist; nothing is ever passed to ``eval``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

OPS = {
    "add",
    "subtract",
    "multiply",
    "divide",
    "exp",
    "greater",
    "table_max",
    "table_min",
    "table_sum",
    "table_average",
}

CONSTANTS: dict[str, float] = {
    "const_m1": -1.0,
    **{f"const_{n}": float(n) for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 100)},
    **{f"const_{10**k}": float(10**k) for k in (3, 4, 5, 6, 7, 9)},
}

_STEP = re.compile(r"\s*([a-z_]+)\(([^(),]*),([^(),]*)\)\s*(,|$)")
_MAX_ABS = 1e300
_NUMBER = re.compile(r"-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$|-?\.\d+$", re.ASCII)
_DOUBLED = re.compile(r"^\s*([^()]*\d[^()]*?)\s*\(.*\)\s*$")


class ProgramError(Exception):
    """The program cannot be parsed or run."""


@dataclass(frozen=True)
class Step:
    op: str
    args: tuple[str, str]


def parse_number(text: str) -> float | None:
    """Read a number as written in a report: ``$1,234.5``, ``12.5%``, ``(1,234)`` for negatives.

    Returns None for cells with no number (``-``, ``n/a``, empty). A percent sign is dropped and
    the value kept as written (``12.5%`` -> 12.5). FinQA often writes a cell twice, as in
    ``22% ( 22 % )`` or ``-170.6 ( 170.6 )``; the first form is used.
    """
    doubled = _DOUBLED.match(text)
    if doubled:
        first = parse_number(doubled.group(1))
        if first is not None:
            return first
    cleaned = text.strip().replace("$", "").replace("%", "").replace(" ", "")
    negative = cleaned.startswith("(") and cleaned.endswith(")")
    if negative:
        cleaned = cleaned[1:-1]
        if cleaned.startswith("-"):
            return None
    if not _NUMBER.match(cleaned):
        return None
    value = float(cleaned.replace(",", ""))
    if not math.isfinite(value):
        return None
    return -value if negative else value


def parse_program(text: str) -> list[Step]:
    text = text.strip()
    if not text:
        raise ProgramError("empty program")
    steps: list[Step] = []
    pos = 0
    while pos < len(text):
        match = _STEP.match(text, pos)
        if not match:
            raise ProgramError(f"cannot parse program at: {text[pos:pos + 30]!r}")
        op, a, b, sep = match.groups()
        if op not in OPS:
            raise ProgramError(f"unknown operation {op!r}")
        steps.append(Step(op, (a.strip(), b.strip())))
        pos = match.end()
        if sep == "" and pos < len(text):
            raise ProgramError("trailing text after program")
    if text.rstrip().endswith(","):
        raise ProgramError("program ends with a comma")
    return steps


def _executor_number(text: str) -> float | None:
    """A number as FinQA's executor reads it: percentages become fractions (``6%`` -> 0.06)."""
    number = parse_number(text)
    if number is None:
        return None
    doubled = _DOUBLED.match(text)
    first_form = doubled.group(1) if doubled else text
    return number / 100 if "%" in first_form else number


def _value(arg: str, results: list[float | str]) -> float:
    if arg.startswith("#"):
        try:
            index = int(arg[1:])
        except ValueError as err:
            raise ProgramError(f"bad reference {arg!r}") from err
        if not 0 <= index < len(results):
            raise ProgramError(f"reference {arg!r} to a step that has not run")
        value = results[index]
        if isinstance(value, str):
            raise ProgramError(f"reference {arg!r} is a yes/no answer, not a number")
        return value
    if arg in CONSTANTS:
        return CONSTANTS[arg]
    number = _executor_number(arg)
    if number is None:
        raise ProgramError(f"not a number: {arg!r}")
    return number


def _normalize(name: str) -> str:
    return " ".join(name.lower().split())


def _row_values(name: str, table: list[list[str]]) -> list[float]:
    wanted = _normalize(name)
    for row in reversed(table):  # FinQA's executor uses the last row with this name
        if row and _normalize(row[0]) == wanted:
            values = [v for v in (_executor_number(cell) for cell in row[1:]) if v is not None]
            if not values:
                raise ProgramError(f"row {name!r} has no numbers")
            return values
    raise ProgramError(f"row {name!r} not found in table")


def _check(value: float) -> float:
    if not math.isfinite(value) or abs(value) > _MAX_ABS:
        raise ProgramError("result is too large or not a number")
    return value


def execute(text: str, table: list[list[str]]) -> float | str:
    """Run a FinQA program and return its final result (a float, or "yes"/"no")."""
    return trace(text, table)[-1][1]


def trace(text: str, table: list[list[str]]) -> list[tuple[Step, float | str]]:
    """Run a FinQA program and return every step with its result."""
    steps = parse_program(text)
    results: list[float | str] = []
    for step in steps:
        a, b = step.args
        if step.op.startswith("table_"):
            values = _row_values(a, table)
            result: float | str = {
                "table_max": max,
                "table_min": min,
                "table_sum": sum,
                "table_average": lambda v: sum(v) / len(v),
            }[step.op](values)
        else:
            x, y = _value(a, results), _value(b, results)
            if step.op == "add":
                result = x + y
            elif step.op == "subtract":
                result = x - y
            elif step.op == "multiply":
                result = x * y
            elif step.op == "divide":
                if y == 0:
                    raise ProgramError("division by zero")
                result = x / y
            elif step.op == "exp":
                try:
                    result = math.pow(x, y)
                except (OverflowError, ValueError) as err:
                    raise ProgramError(f"exp({x}, {y}) failed") from err
            else:  # greater
                result = "yes" if x > y else "no"
        results.append(result if isinstance(result, str) else _check(result))
    return list(zip(steps, results))
