from finreason.rollouts import analyze_rollouts


def test_analyze_rollouts():
    samples = [
        # correct, one step, copies 40 from the question: counted as a possible shortcut
        {"call": 1, "question": "price was 40, what is it?", "output": "Program: add(40, 0)",
         "reward": 1.0, "gold_program": "add(40, 0)"},
        # correct, two steps
        {"call": 1, "question": "q", "output": "Program: add(1, 2), add(#0, 1)",
         "reward": 1.0, "gold_program": "add(1, 2), add(#0, 1)"},
        # greater question answered yes, gold no
        {"call": 2, "question": "was a greater?", "output": "Program: greater(3, 2)",
         "reward": 0.1, "gold_program": "greater(2, 3)"},
        {"call": 2, "question": "q", "output": "nothing", "reward": 0.0, "gold_program": "add(1, 1)"},
    ]
    stats = analyze_rollouts(samples)
    assert stats["n"] == 4
    assert stats["copy_shortcut_share"] == 0.5
    assert stats["greater"] == {"n": 1, "pred_yes": 1, "gold_yes": 0}
    assert stats["invalid_share"] == 0.25
    assert stats["mean_length_by_call"] == {1: 24.5, 2: 14.5}


def test_analyze_rollouts_empty():
    assert analyze_rollouts([])["n"] == 0
