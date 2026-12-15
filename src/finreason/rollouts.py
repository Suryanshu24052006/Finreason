"""Looking for reward hacking in GRPO samples."""

from __future__ import annotations

import re
from collections import defaultdict

from finreason.program import ProgramError, execute, parse_program
from finreason.prompts import extract_program

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _is_copy_shortcut(program: str, question: str) -> bool:
    """A one-step program whose numbers are all copied from the question text."""
    try:
        steps = parse_program(program)
    except ProgramError:
        return False
    if len(steps) != 1:
        return False
    numbers = [a for a in steps[0].args if _NUMBER.fullmatch(a)]
    question_numbers = set(_NUMBER.findall(question))
    return bool(numbers) and any(n in question_numbers for n in numbers)


def analyze_rollouts(samples: list[dict]) -> dict:
    """Samples carry call, question, output, reward and gold_program."""
    n = len(samples)
    correct = [s for s in samples if s["reward"] == 1.0]
    shortcuts = [
        s for s in correct
        if (p := extract_program(s["output"])) and _is_copy_shortcut(p, s["question"])
    ]
    greater = {"n": 0, "pred_yes": 0, "gold_yes": 0}
    for s in samples:
        if not s["gold_program"].startswith("greater("):
            continue
        greater["n"] += 1
        greater["gold_yes"] += execute(s["gold_program"], []) == "yes"
        program = extract_program(s["output"])
        try:
            greater["pred_yes"] += program is not None and execute(program, []) == "yes"
        except ProgramError:
            pass
    lengths: dict[int, list[int]] = defaultdict(list)
    for s in samples:
        lengths[s["call"]].append(len(s["output"]))
    return {
        "n": n,
        "copy_shortcut_share": len(shortcuts) / len(correct) if correct else 0.0,
        "greater": greater,
        "invalid_share": sum(extract_program(s["output"]) is None for s in samples) / n if n else 0.0,
        "mean_length_by_call": {c: sum(v) / len(v) for c, v in sorted(lengths.items())},
    }
