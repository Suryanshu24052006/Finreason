from finreason.stats import mcnemar_exact, paired_bootstrap_diff


def test_mcnemar_identical_is_one():
    a = [True, False, True, True]
    assert mcnemar_exact(a, a) == 1.0


def test_mcnemar_all_discordant_is_tiny():
    assert mcnemar_exact([True] * 20, [False] * 20) < 1e-5


def test_mcnemar_known_value():
    # 6 discordant pairs, 5 favour a: two-sided binomial p = 2 * P(X >= 5 | n=6, p=0.5) = 0.21875
    a = [True] * 5 + [False] + [True] * 10
    b = [False] * 5 + [True] + [True] * 10
    assert abs(mcnemar_exact(a, b) - 0.21875) < 1e-9


def test_bootstrap_extreme():
    diff, lo, hi = paired_bootstrap_diff([True] * 30, [False] * 30)
    assert (diff, lo, hi) == (1.0, 1.0, 1.0)


def test_bootstrap_is_seeded_and_brackets_diff():
    a = [i % 3 != 0 for i in range(200)]
    b = [i % 2 == 0 for i in range(200)]
    first = paired_bootstrap_diff(a, b)
    assert first == paired_bootstrap_diff(a, b)
    diff, lo, hi = first
    assert lo <= diff <= hi
