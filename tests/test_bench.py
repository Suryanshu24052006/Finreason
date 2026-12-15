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


def test_llamacpp_generate_is_serialized():
    import threading
    import time

    from finreason.bench import LlamaCppGenerator

    class FakeLlama:
        active = 0
        overlap = False

        def create_chat_completion(self, messages, temperature, max_tokens):
            FakeLlama.active += 1
            if FakeLlama.active > 1:
                FakeLlama.overlap = True
            time.sleep(0.05)
            FakeLlama.active -= 1
            return {"usage": {"completion_tokens": 3}, "choices": [{"message": {"content": "x"}}]}

    gen = LlamaCppGenerator.__new__(LlamaCppGenerator)
    gen.llm, gen.max_new_tokens, gen.completion_tokens = FakeLlama(), 8, []
    gen._lock = threading.Lock()
    threads = [threading.Thread(target=gen.generate, args=([[{"role": "user", "content": "q"}]],)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not FakeLlama.overlap


def test_tokens_per_second():
    from finreason.bench import tokens_per_second

    rows = [{"latency_ms": 1000.0, "completion_tokens": 20}, {"latency_ms": 3000.0, "completion_tokens": 20}]
    assert tokens_per_second(rows) == pytest.approx(10.0)
