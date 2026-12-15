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
