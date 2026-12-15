"""In-memory request metrics over the last 1,000 requests, plus a JSONL request log."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np


class Monitor:
    def __init__(self, log_path: Path, window: int = 1000):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.recent: deque[tuple[float, str | None]] = deque(maxlen=window)
        self.total = 0
        self.lock = threading.Lock()

    def record(self, question: str, context_chars: int, latency_ms: float, error: str | None,
               trimmed: bool) -> None:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "question_sha": hashlib.sha256(question.encode()).hexdigest()[:16],
            "question_chars": len(question),
            "context_chars": context_chars,
            "latency_ms": round(latency_ms, 1),
            "error": error,
            "trimmed": trimmed,
        }
        with self.lock:
            self.total += 1
            self.recent.append((latency_ms, error))
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")

    def metrics(self) -> dict:
        with self.lock:
            rows = list(self.recent)
            total = self.total
        if not rows:
            return {"requests": total, "window": 0}
        latencies = np.array([r[0] for r in rows])
        n = len(rows)
        return {
            "requests": total,
            "window": n,
            "p50_latency_ms": float(np.percentile(latencies, 50)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
            "invalid_program_rate": sum(r[1] == "invalid_program" for r in rows) / n,
            "runtime_error_rate": sum(r[1] == "runtime_error" for r in rows) / n,
        }

    def html(self) -> str:
        m = self.metrics()
        rows = "".join(f"<tr><th>{k}</th><td>{v:.3f}</td></tr>" if isinstance(v, float)
                       else f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in m.items())
        return (
            "<!doctype html><html><head><meta charset='utf-8'><title>FinReason monitor</title>"
            "<style>body{font-family:system-ui;margin:2rem}td,th{padding:.3rem .8rem;text-align:left}"
            "</style></head><body><h1>FinReason monitor</h1><h2>Requests</h2><p>Requests and errors over the last "
            f"{m.get('window', 0)} requests.</p><table>{rows}</table></body></html>"
        )
