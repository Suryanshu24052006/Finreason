from finreason.tables import parse_table_text, strip_thousands


def test_markdown_table():
    text = "|  | 2019 |\n|---|---|\n| net sales | $ 5,829 |"
    assert parse_table_text(text) == [["", "2019"], ["net sales", "$ 5,829"]]


def test_csv_keeps_quoted_thousands():
    text = 'item,2019,2018\nnet sales,"$ 5,829","$ 5,735"'
    assert parse_table_text(text) == [["item", "2019", "2018"], ["net sales", "$ 5,829", "$ 5,735"]]


def test_tab_separated():
    assert parse_table_text("a\t1,234\nb\t5") == [["a", "1,234"], ["b", "5"]]


def test_strip_thousands_leaves_dates_and_lists_alone():
    assert strip_thousands("$ 1,234,567.8 and (1,571)") == "$ 1234567.8 and (1571)"
    assert strip_thousands("december 31, 2019, 2018") == "december 31, 2019, 2018"
