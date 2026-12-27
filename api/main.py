"""FinReason inference API.

Run with a GGUF model:
    FINREASON_GGUF=models/finreason-q4_k_m.gguf uvicorn api.main:create_app_from_env --factory
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from api.monitor import Monitor
from api.schemas import AnswerRequest, AnswerResponse, StepOut
from finreason.data import Example
from finreason.evaluate import PROMPT_BUDGET, user_budget
from finreason.generate import Generator
from finreason.program import ProgramError, trace
from finreason.prompts import build_context, build_messages, extract_program
from finreason.tables import strip_thousands

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE.split(text.strip()) if s]


def create_app(
    generator: Generator,
    count_tokens: Callable[[str], int],
    log_path: Path = Path("logs/requests.jsonl"),
    budget: int = PROMPT_BUDGET,
) -> FastAPI:
    app = FastAPI(title="FinReason", version="0.1.0")
    monitor = Monitor(log_path)
    question_budget = user_budget(count_tokens, [], budget)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": generator.name}

    @app.get("/metrics")
    def metrics() -> dict:
        return monitor.metrics()

    @app.get("/monitor", response_class=HTMLResponse)
    def monitor_page() -> str:
        return monitor.html()

    @app.post("/answer", response_model=AnswerResponse)
    def answer(req: AnswerRequest) -> AnswerResponse:
        table = [[strip_thousands(cell) for cell in row] for row in req.table]
        ex = Example(
            id="api", pre_text=_sentences(strip_thousands(req.pre_text)), table=table,
            post_text=_sentences(strip_thousands(req.post_text)), question=strip_thousands(req.question), program="", answer=0.0,
            gold_inds={},
        )
        ctx = build_context(ex, count_tokens, question_budget)
        if count_tokens(ctx.text) > question_budget:
            raise HTTPException(413, "Question and table header alone exceed the model's context.")
        began = time.perf_counter()
        output = generator.generate([build_messages(ex, count_tokens, [], question_budget)])[0]
        latency_ms = (time.perf_counter() - began) * 1000
        program = extract_program(output)
        steps: list[StepOut] = []
        result: float | str | None = None
        error: str | None = None
        if program is None:
            error = "invalid_program"
        else:
            try:
                traced = trace(program, table)
                steps = [StepOut(op=s.op, args=list(s.args), result=r) for s, r in traced]
                result = traced[-1][1]
            except ProgramError:
                error = "runtime_error"
        monitor.record(req.question, len(ctx.text), latency_ms, error, ctx.trimmed)
        return AnswerResponse(program=program, steps=steps, answer=result, error=error,
                              latency_ms=round(latency_ms, 1), trimmed=ctx.trimmed)

    return app


def create_app_from_env() -> FastAPI:
    from finreason.bench import LlamaCppGenerator

    gguf = Path(os.environ["FINREASON_GGUF"])
    generator = LlamaCppGenerator(gguf, n_threads=int(os.environ.get("FINREASON_THREADS", "0")) or None)
    return create_app(generator, generator.count_tokens)
