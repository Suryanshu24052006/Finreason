import pytest

from finreason.tatqa import eval_derivation, gold_value, to_finqa_records


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("(16.6/93.8 ) * 100", 16.6 / 93.8 * 100),
        ("((1,568.6-1,571.7)/1,571.7 ) * 100", (1568.6 - 1571.7) / 1571.7 * 100),
        ("(831.7+1,571.7+93.8)/691.6", (831.7 + 1571.7 + 93.8) / 691.6),
        ("-5 + 2", -3.0),
        ("(($1,271-$276)/$276) * 100", (1271 - 276) / 276 * 100),
    ],
)
def test_eval_derivation_plain_arithmetic(expr, expected):
    assert eval_derivation(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", ["", "2019 - 2018 and more", "__import__('os')", "1/0", "abs(-3)"])
def test_eval_derivation_rejects_anything_else(expr):
    assert eval_derivation(expr) is None


def test_gold_value_stores_percent_as_fraction():
    q = {"derivation": "(16.6/93.8 ) * 100", "answer": "17.7", "scale": "percent"}
    assert gold_value(q) == pytest.approx(16.6 / 93.8)


def test_gold_value_drops_derivation_that_disagrees_with_answer():
    assert gold_value({"derivation": "2 + 2", "answer": "5", "scale": ""}) is None


def test_to_finqa_records_keeps_only_arithmetic():
    doc = {
        "table": {"uid": "t", "table": [["", "2019"], ["revenue", "10"]]},
        "paragraphs": [{"uid": "p2", "order": 2, "text": "Second."}, {"uid": "p1", "order": 1, "text": "First."}],
        "questions": [
            {"uid": "a", "question": "q1", "answer": "20", "derivation": "10*2", "answer_type": "arithmetic",
             "answer_from": "table", "scale": ""},
            {"uid": "b", "question": "q2", "answer": ["x"], "derivation": "", "answer_type": "span",
             "answer_from": "text", "scale": ""},
            {"uid": "c", "question": "q3", "answer": "9", "derivation": "1+1", "answer_type": "arithmetic",
             "answer_from": "table-text", "scale": ""},
        ],
    }
    records, dropped = to_finqa_records([doc])
    assert [r["id"] for r in records] == ["tatqa-a"] and dropped == 1
    assert records[0]["pre_text"] == ["First.", "Second."]
    assert records[0]["qa"]["exe_ans"] == 20.0 and records[0]["qa"]["gold_inds"] == {"table_0": ""}


def test_to_finqa_records_writes_numbers_without_thousands_commas_like_finqa():
    doc = {
        "table": {"uid": "t", "table": [["", "2019"], ["inventories", "$1,571.7"], ["years", "2019, 2018"]]},
        "paragraphs": [{"uid": "p", "order": 1, "text": "Revenue was 1,234,567 in 2019, up from 980."}],
        "questions": [{"uid": "a", "question": "q", "answer": "2", "derivation": "1+1",
                       "answer_type": "arithmetic", "answer_from": "table", "scale": ""}],
    }
    rec = to_finqa_records([doc])[0][0]
    assert rec["table"][1] == ["inventories", "$1571.7"] and rec["table"][2] == ["years", "2019, 2018"]
    assert rec["pre_text"] == ["Revenue was 1234567 in 2019, up from 980."]
