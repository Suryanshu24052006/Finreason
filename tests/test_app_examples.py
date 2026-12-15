import json
from pathlib import Path

from finreason.metrics import answers_match
from finreason.program import execute

EXAMPLES = Path(__file__).resolve().parents[1] / "app" / "examples.json"


def test_examples_valid():
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    assert len(examples) == 8
    for ex in examples:
        assert {"id", "pre_text", "table", "post_text", "question", "program", "answer"} <= set(ex)
        assert ex["question"].strip()
        assert answers_match(execute(ex["program"], ex["table"]), ex["answer"])
