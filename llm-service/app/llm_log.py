"""Minimal JSONL logging for analyze pipeline debugging."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class AnalyzeLogger:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self) -> Path:
        day = time.strftime("%Y%m%d")
        return self.log_dir / f"analyze_{day}.jsonl"

    def write(
        self,
        *,
        event: str,
        candidate_id: str | None = None,
        duration_ms: float | None = None,
        input_ctx: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
        error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event": event,
        }
        if candidate_id:
            row["candidate_id"] = candidate_id
        if duration_ms is not None:
            row["duration_ms"] = round(float(duration_ms), 1)
        if input_ctx is not None:
            row["input"] = input_ctx
        if output is not None:
            row["output"] = output
        if error:
            row["error"] = error
        if extra:
            row.update(extra)
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            with self._path().open("a", encoding="utf-8") as f:
                f.write(line)
