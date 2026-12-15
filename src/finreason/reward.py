"""The verifiable reward used for GRPO: run the model's program and compare with the gold answer."""

from __future__ import annotations

from finreason.data import Example
from finreason.metrics import answers_match
from finreason.program import ProgramError, execute
from finreason.prompts import extract_program

CORRECT = 1.0
VALID_BUT_WRONG = 0.1
INVALID = 0.0


def reward(output: str, ex: Example) -> float:
    """1.0 correct; 0.1 a valid program that runs but gives the wrong answer; 0.0 otherwise."""
    program = extract_program(output)
    if program is None:
        return INVALID
    try:
        pred = execute(program, ex.table)
    except ProgramError:
        return INVALID
    return CORRECT if answers_match(pred, ex.answer) else VALID_BUT_WRONG
