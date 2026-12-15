import pytest

from finreason.reward import reward


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Program: subtract(5829, 5735), divide(#0, 5735)", 1.0),
        ("some working\nProgram: add(1, 2)", 0.1),
        ("Program: divide(1, 0)", 0.0),
        ("the answer is 1.6%", 0.0),
        ("", 0.0),
    ],
)
def test_reward(sample_examples, output, expected):
    assert reward(output, sample_examples[0]) == expected


def test_reward_yes_no(sample_examples):
    ex = sample_examples[2]
    assert reward("Program: greater(300, 250)", ex) == 1.0
    assert reward("Program: greater(250, 300)", ex) == 0.1


def test_reward_fn_logs_zero_variance_groups(sample_examples, tmp_path):
    import json

    from finreason.grpo import make_reward_fn

    ex = sample_examples[0]
    log = tmp_path / "rollouts.jsonl"
    fn = make_reward_fn({ex.id: ex}, log, num_generations=2)
    right = [{"role": "assistant", "content": f"Program: {ex.program}"}]
    wrong = [{"role": "assistant", "content": "nothing"}]
    fn(prompts=[None] * 4, completions=[right, right, right, wrong], example_id=[ex.id] * 4)
    record = json.loads(log.read_text().splitlines()[0])
    assert record["zero_variance_groups"] == 0.5
