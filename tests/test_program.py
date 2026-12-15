from pathlib import Path

import pytest

from finreason.data import load_split
from finreason.metrics import answers_match
from finreason.program import ProgramError, Step, execute, parse_number, parse_program

TABLE = [["", "2019", "2018"], ["net sales", "$100", "$50"], ["Operating  Income", "(10)", "20"]]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,234", 1234.0),
        ("$1,234.5", 1234.5),
        ("$ 1,234.5", 1234.5),
        ("12.5%", 12.5),
        ("(1,234)", -1234.0),
        ("-3.5", -3.5),
        ("22% ( 22 % )", 22.0),
        ("-170.6 ( 170.6 )", -170.6),
        ("$ -96.1 ( 96.1 )", -96.1),
        ("(-5)", None),
        ("1_000", None),
        ("1,2,3", None),
        ("1e3", None),
        ("\u0661\u0662", None),
        ("-", None),
        ("n/a", None),
        ("", None),
    ],
)
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_parse_program_steps():
    assert parse_program("subtract(5829, 5735), divide(#0, 5735)") == [
        Step("subtract", ("5829", "5735")),
        Step("divide", ("#0", "5735")),
    ]


def test_two_step_program():
    assert execute("subtract(5829, 5735), divide(#0, 5735)", []) == pytest.approx(94 / 5735)


def test_constants():
    assert execute("multiply(0.25, const_100)", []) == 25
    assert execute("multiply(2, const_m1)", []) == -2


def test_percent_argument_is_a_fraction():
    # FinQA's own executor reads "6%" inside a program as 0.06.
    assert execute("multiply(200, 6%)", []) == pytest.approx(12.0)


def test_exp_is_power():
    assert execute("exp(2, 3)", []) == 8


def test_table_average():
    assert execute("table_average(net sales, none)", TABLE) == 75


def test_table_row_match_ignores_case_and_spacing():
    assert execute("table_min(operating income, none)", TABLE) == -10


def test_table_percent_cells_are_fractions():
    # FinQA's executor reads "22% ( 22 % )" in a table row as 0.22, as it does for arguments.
    table = [["", "2016", "2015"], ["tax rate", "22% ( 22 % )", "26% ( 26 % )"]]
    assert execute("table_average(tax rate, none)", table) == pytest.approx(0.24)


def test_duplicate_row_names_use_the_last_match():
    # FinQA's executor takes the last row with a matching name.
    table = [["", "q"], ["first quarter", "10"], ["first quarter", "20"]]
    assert execute("table_max(first quarter, none)", table) == 20


def test_greater_yes_no():
    assert execute("greater(3, 2)", []) == "yes"
    assert execute("greater(2, 3)", []) == "no"


@pytest.mark.parametrize(
    "program",
    [
        "divide(1, 0)",
        "add(#1, 2)",
        "foo(1, 2)",
        "add(1, 2",
        "",
        "add(1, 2) garbage",
        "table_sum(missing row, none)",
        "add(abc, 2)",
        "add(greater(1, 2), 1)",
    ],
)
def test_errors(program):
    with pytest.raises(ProgramError):
        execute(program, TABLE)


def test_huge_power_is_an_error():
    with pytest.raises(ProgramError):
        execute("exp(10, 400)", [])


@pytest.mark.data
def test_gold_programs_reproduce_answers(train_path):
    examples = load_split(train_path)
    failures = []
    for ex in examples:
        try:
            pred = execute(ex.program, ex.table)
        except ProgramError as err:
            failures.append(f"{ex.id}\terror\t{err}")
            continue
        if not answers_match(pred, ex.answer):
            failures.append(f"{ex.id}\twrong\t{pred} vs {ex.answer}")
    out = Path("results/interpreter_mismatches.txt")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(failures) + "\n", encoding="utf-8")
    rate = 1 - len(failures) / len(examples)
    print(f"gold reproduction rate: {rate:.4f} ({len(failures)} mismatches)")
    assert rate >= 0.99


def test_trace_returns_each_step_result():
    from finreason.program import trace

    steps = trace("subtract(5829, 5735), divide(#0, 5735)", [])
    assert [s.op for s, _ in steps] == ["subtract", "divide"]
    assert steps[0][1] == 94
    assert steps[1][1] == pytest.approx(94 / 5735)
