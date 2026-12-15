import json

import pytest

from finreason.evaluate import run_eval, select_few_shot
from finreason.generate import FakeGenerator, GroqGenerator, MissingKeyError
from finreason.report import render_summary


def words(text: str) -> int:
    return len(text.split())


def _outputs(examples):
    right, invalid, runtime = examples
    return {
        right.question: f"Program: {right.program}",
        invalid.question: "the answer is 60",
        runtime.question: "Program: divide(1, 0)",
    }


def test_run_eval_with_fake(sample_examples, tmp_path):
    out = tmp_path / "val" / "base-zero.jsonl"
    rows = run_eval(sample_examples, FakeGenerator(_outputs(sample_examples)), words, [], out)
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(lines) == 3
    assert [r.error for r in rows] == ["ok", "invalid_program", "runtime_error"]
    assert {"id", "output", "latency_ms", "correct", "error"} <= set(lines[0])


def test_run_eval_resumes(sample_examples, tmp_path):
    out = tmp_path / "base-zero.jsonl"
    run_eval(sample_examples, FakeGenerator(_outputs(sample_examples)), words, [], out)

    class Exploding(FakeGenerator):
        def generate(self, batch):
            raise AssertionError("should not be called")

    rows = run_eval(sample_examples, Exploding({}), words, [], out)
    assert len(out.read_text().splitlines()) == 3
    assert [r.correct for r in rows] == [True, False, False]


def test_select_few_shot_picks_shortest(sample_examples):
    from finreason.prompts import build_context

    shots = select_few_shot(sample_examples, words, k=2)
    by_length = sorted(sample_examples, key=lambda e: words(build_context(e, words, 10**9).text))
    assert [s.id for s in shots] == sorted(e.id for e in by_length[:2])


def test_groq_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingKeyError):
        GroqGenerator()


def test_summary_marks_not_run(sample_examples, tmp_path):
    split_dir = tmp_path / "test"
    run_eval(
        sample_examples, FakeGenerator(_outputs(sample_examples)), words, [],
        split_dir / "base-zero.jsonl",
    )
    good = {ex.question: f"Program: {ex.program}" for ex in sample_examples}
    run_eval(sample_examples, FakeGenerator(good), words, [], split_dir / "sft.jsonl")
    text = render_summary(split_dir)
    assert "hosted" not in text and "not run" not in text
    assert "| base-zero | 33.3%" in text
    assert "| sft | 100.0%" in text
    assert "sft vs base-zero: +66.7 points" in text


def test_resume_refuses_a_different_model(sample_examples, tmp_path):
    out = tmp_path / "sft.jsonl"
    run_eval(sample_examples, FakeGenerator(_outputs(sample_examples)), words, [], out)
    other = FakeGenerator({})
    other.name = "another-model"
    with pytest.raises(ValueError, match="another-model"):
        run_eval(sample_examples, other, words, [], out)


def test_resume_drops_a_partial_last_line(sample_examples, tmp_path):
    out = tmp_path / "base-zero.jsonl"
    run_eval(sample_examples[:2], FakeGenerator(_outputs(sample_examples)), words, [], out)
    with out.open("a", encoding="utf-8") as fh:
        fh.write('{"id": "SAMPLE/2019/page_31.pdf-3", "prog')  # killed mid-write
    rows = run_eval(sample_examples, FakeGenerator(_outputs(sample_examples)), words, [], out)
    assert len(rows) == 3
    assert all(json.loads(line) for line in out.read_text().splitlines())
    assert len(out.read_text().splitlines()) == 3


def test_summary_treats_empty_file_as_not_run(sample_examples, tmp_path):
    split_dir = tmp_path / "test"
    run_eval(sample_examples, FakeGenerator(_outputs(sample_examples)), words, [], split_dir / "sft.jsonl")
    (split_dir / "hosted.jsonl").write_text("")
    text = render_summary(split_dir)
    assert "hosted" not in text and "not run" not in text


def test_summary_reports_trimmed_accuracy(sample_examples, tmp_path):
    split_dir = tmp_path / "test"
    run_eval(sample_examples, FakeGenerator(_outputs(sample_examples)), words, [], split_dir / "sft.jsonl")
    assert "trimmed pages" in render_summary(split_dir)


def test_run_eval_records_completion_tokens(sample_examples, tmp_path):
    out = tmp_path / "x.jsonl"
    gen = FakeGenerator(_outputs(sample_examples))
    run_eval(sample_examples, gen, words, [], out)
    first = json.loads(out.read_text().splitlines()[0])
    assert first["completion_tokens"] == len(first["output"].split())
    assert first["batch_size"] == 3  # all three fixture questions ran in one batch


def test_summary_empty_category_is_na(sample_examples, tmp_path):
    split_dir = tmp_path / "test"
    run_eval(sample_examples[:1], FakeGenerator(_outputs(sample_examples)), words, [], split_dir / "sft.jsonl")
    assert "n/a" in render_summary(split_dir)


def test_fill_markers_replaces_only_the_block():
    from finreason.report import fill_markers

    text = "intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n"
    out = fill_markers(text, "results", "| a | b |\n")
    assert out == "intro\n<!-- results:start -->\n| a | b |\n<!-- results:end -->\noutro\n"


def test_fill_markers_missing_block_raises():
    from finreason.report import fill_markers

    with pytest.raises(ValueError):
        fill_markers("no markers", "results", "x")
