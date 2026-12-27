import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from api.main import create_app
from finreason.generate import FakeGenerator

TABLE = [["", "2019", "2018"], ["net sales", "$ 5829", "$ 5735"]]


def words(text: str) -> int:
    return len(text.split())


def make_client(outputs: dict[str, str], tmp_path, budget: int = 1792, count=words) -> TestClient:
    app = create_app(FakeGenerator(outputs), count, log_path=tmp_path / "requests.jsonl", budget=budget)
    return TestClient(app)


def body(question: str = "what was the change in net sales?", **extra) -> dict:
    return {"pre_text": "Sales are in millions.", "table": TABLE, "post_text": "", "question": question, **extra}


def test_answer_ok(tmp_path):
    client = make_client({"change in net sales": "Program: subtract(5829, 5735), divide(#0, 5735)"}, tmp_path)
    r = client.post("/answer", json=body())
    assert r.status_code == 200
    data = r.json()
    assert data["program"] == "subtract(5829, 5735), divide(#0, 5735)"
    assert data["answer"] == pytest.approx(94 / 5735)
    assert data["steps"][0] == {"op": "subtract", "args": ["5829", "5735"], "result": 94.0}
    assert data["error"] is None
    assert data["trimmed"] is False
    log = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert log[0]["error"] is None and "question" not in log[0]


def test_empty_question_is_422(tmp_path):
    r = make_client({}, tmp_path).post("/answer", json=body(question="   "))
    assert r.status_code == 422


def test_missing_table_is_422(tmp_path):
    r = make_client({}, tmp_path).post("/answer", json={"question": "q"})
    assert r.status_code == 422


def test_over_budget_is_413(tmp_path):
    # Counting characters: the question alone (1,200 chars) exceeds the 512-token floor.
    long_question = "why " * 300
    client = make_client({}, tmp_path, budget=1000, count=len)
    r = client.post("/answer", json=body(question=long_question))
    assert r.status_code == 413


def test_garbage_output_reports_invalid_program(tmp_path):
    r = make_client({"net sales": "I am not sure."}, tmp_path).post("/answer", json=body())
    assert r.status_code == 200
    assert r.json()["error"] == "invalid_program"
    assert r.json()["answer"] is None


def test_runtime_error_reported(tmp_path):
    r = make_client({"net sales": "Program: divide(1, 0)"}, tmp_path).post("/answer", json=body())
    assert r.json()["error"] == "runtime_error"


def test_metrics_counts_calls(tmp_path):
    client = make_client({"change": "Program: add(1, 2)", "other": "nope"}, tmp_path)
    client.post("/answer", json=body("what was the change?"))
    client.post("/answer", json=body("other thing?"))
    m = client.get("/metrics").json()
    assert m["requests"] == 2
    assert m["invalid_program_rate"] == 0.5
    assert m["p50_latency_ms"] >= 0
    assert client.get("/health").json()["status"] == "ok"
    assert "Requests" in client.get("/monitor").text


def test_oversized_cell_is_422(tmp_path):
    table = [["", "2019"], ["net sales", "9" * 5000]]
    r = make_client({}, tmp_path).post("/answer", json=body(table=table))
    assert r.status_code == 422


def test_model_sees_numbers_without_thousands_commas(tmp_path):
    seen = []

    class Recorder(FakeGenerator):
        def generate(self, messages):
            seen.extend(messages)
            return super().generate(messages)

    app = create_app(Recorder({"net sales": "Program: add(5829, 1234)"}), words, log_path=tmp_path / "r.jsonl")
    table = [["", "2019"], ["net sales", "$ 5,829"]]
    r = TestClient(app).post("/answer", json=body(pre_text="Costs were 1,234 in total.", table=table))
    prompt = str(seen)
    assert "5829" in prompt and "1234" in prompt and "5,829" not in prompt and "1,234" not in prompt
    assert r.json()["answer"] == 7063.0
