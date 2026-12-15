from finreason.data import Example
from finreason.prompts import (
    SYSTEM_PROMPT,
    build_context,
    build_messages,
    extract_program,
    table_to_markdown,
    target_text,
)


def words(text: str) -> int:
    return len(text.split())


def make_example(pre=None, table=None, post=None) -> Example:
    return Example(
        id="T/1",
        pre_text=pre if pre is not None else ["first pre sentence here .", "second pre sentence ."],
        table=table if table is not None else [["", "2019"], ["net sales", "100"]],
        post_text=post if post is not None else ["first post sentence .", "last post sentence ."],
        question="what is net sales?",
        program="add(100, 0)",
        answer=100.0,
        gold_inds={},
    )


def test_table_to_markdown():
    md = table_to_markdown([["", "2019"], ["a|b", "1"]])
    lines = md.splitlines()
    assert lines[0] == "|  | 2019 |"
    assert lines[1] == "|---|---|"
    assert lines[2] == "| a\\|b | 1 |"


def test_context_fits_untrimmed():
    ctx = build_context(make_example(), words, budget=1000)
    assert ctx.trimmed is False
    text = ctx.text
    assert text.index("first pre") < text.index("net sales") < text.index("last post")
    assert text.index("last post") < text.index("Question: what is net sales?")


def test_context_trims_text_first():
    ex = make_example(pre=["word " * 50], post=["word " * 50])
    full = words(build_context(ex, words, budget=10_000).text)
    budget = full - 60
    ctx = build_context(ex, words, budget=budget)
    assert ctx.trimmed is True
    assert words(ctx.text) <= budget
    assert table_to_markdown(ex.table) in ctx.text
    assert "Question: what is net sales?" in ctx.text


def test_context_huge_table():
    table = [["", "2019"]] + [[f"row {i}", str(i)] for i in range(500)]
    ex = make_example(table=table)
    ctx = build_context(ex, words, budget=200)
    assert ctx.trimmed is True
    assert words(ctx.text) <= 200
    assert "|  | 2019 |" in ctx.text
    assert "Question: what is net sales?" in ctx.text
    assert "row 0" in ctx.text and "row 499" not in ctx.text


def test_build_messages_with_few_shot():
    ex = make_example()
    shot = make_example()
    messages = build_messages(ex, words, few_shot=[shot])
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["role"] for m in messages[1:]] == ["user", "assistant", "user"]
    assert messages[2]["content"] == target_text(shot) == "Program: add(100, 0)"


def test_extract_program():
    assert extract_program("blah\nProgram: add(1, 2)") == "add(1, 2)"
    assert extract_program("Program: add(1, 2)\nProgram: subtract(5, 1)") == "subtract(5, 1)"
    assert extract_program("no program here") is None
    assert extract_program("Program: add(1, 2") is None
    assert extract_program("") is None
    assert extract_program("**Program:** divide(#0, 5) ") == "divide(#0, 5)"
    assert extract_program("Program: add(1, 2).") == "add(1, 2)"
