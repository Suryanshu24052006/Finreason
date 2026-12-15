import pytest

from finreason.bench import cost_per_1k, hosted_cost_per_1k, latency_percentiles


def test_cost_per_1k():
    assert cost_per_1k(hourly_usd=0.35, questions_per_hour=3500) == pytest.approx(0.1)


def test_hosted_cost():
    cost = hosted_cost_per_1k(in_tokens=1000, out_tokens=100, usd_per_m_in=0.59, usd_per_m_out=0.79)
    assert cost == pytest.approx(0.669)


def test_cost_rejects_zero_throughput():
    with pytest.raises(ValueError):
        cost_per_1k(0.35, 0)


def test_latency_percentiles():
    p50, p95 = latency_percentiles([float(x) for x in range(1, 101)])
    assert p50 == pytest.approx(50.5)
    assert p95 == pytest.approx(95.05)
