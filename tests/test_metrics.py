import pytest

from finreason.data import Example
from finreason.metrics import Scored, answers_match, answers_match_lenient, score_output, summarize


@pytest.mark.parametrize(
    ("pred", "gold", "strict", "lenient"),
    [
        (0.016391, 0.01639, True, True),
        (1.0, 1.01, False, False),
        ("yes", "yes", True, True),
        ("yes", 1.0, False, False),
        (1.0, "yes", False, False),
        (1.639, 0.01639, False, True),
        (0.0001639, 0.01639, False, True),
        (0.0, 0.0, True, True),
        (0.00005, 0.0, True, True),
    ],
)
def test_answers_match(pred, gold, strict, lenient):
    assert answers_match(pred, gold) is strict
    assert answers_match_lenient(pred, gold) is lenient


def _example(program="subtract(5829, 5735), divide(#0, 5735)", answer=0.01639, gold_inds=None):
    return Example(
        id="E/1",
        pre_text=[],
        table=[],
        post_text=[],
        question="q",
        program=program,
        answer=answer,
        gold_inds=gold_inds if gold_inds is not None else {"table_1": "x", "text_2": "y"},
    )


def test_score_output_categories():
    ex = _example()
    invalid = score_output(ex, "I think the answer is 2%", trimmed=False)
    assert (invalid.error, invalid.correct, invalid.program) == ("invalid_program", False, None)

    runtime = score_output(ex, "Program: divide(1, 0)", trimmed=False)
    assert (runtime.error, runtime.correct) == ("runtime_error", False)

    wrong = score_output(ex, "Program: add(1, 2)", trimmed=True)
    assert (wrong.error, wrong.pred, wrong.trimmed) == ("wrong_answer", 3.0, True)

    right = score_output(ex, "Program: subtract(5829, 5735), divide(#0, 5735)", trimmed=False)
    assert (right.error, right.correct, right.correct_lenient) == ("ok", True, True)


def test_score_output_source_and_steps():
    assert score_output(_example(), "", False).source == "both"
    assert score_output(_example(gold_inds={"table_0": "x"}), "", False).source == "table"
    assert score_output(_example(gold_inds={"text_3": "x"}), "", False).source == "text"
    assert score_output(_example(), "", False).steps == 2


def _row(correct: bool, source: str, steps: int, error: str) -> Scored:
    return Scored(
        id="r", program=None, pred=None, correct=correct, correct_lenient=correct,
        error=error, source=source, steps=steps, trimmed=False,
    )


def test_summarize():
    rows = [
        _row(True, "table", 1, "ok"),
        _row(False, "table", 2, "wrong_answer"),
        _row(True, "text", 3, "ok"),
        _row(False, "both", 4, "invalid_program"),
    ]
    summary = summarize(rows)
    assert summary["n"] == 4
    assert summary["accuracy"] == 0.5
    assert summary["valid_program_rate"] == 0.75
    assert summary["by_source"]["table"] == {"n": 2, "accuracy": 0.5}
    assert summary["by_steps"]["3+"] == {"n": 2, "accuracy": 0.5}
    assert summary["errors"] == {"ok": 2, "wrong_answer": 1, "invalid_program": 1, "runtime_error": 0}


def test_summarize_empty():
    assert summarize([])["n"] == 0
