"""Disk cache for analyze-candidate: key = candidate_id + updated_at."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from app.schemas import AnalyzeCandidateResponseV1


def cache_key(candidate_id: str, updated_at: str) -> str:
    return f"{candidate_id}|{updated_at}"


class AnalyzeCache:
    def __init__(self, path: Path, *, ttl_s: float | None = None) -> None:
        self.path = path
        self.ttl_s = float(ttl_s if ttl_s is not None else os.environ.get("LLM_CACHE_TTL_S") or 0) or None
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            self._data = {}

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get(self, candidate_id: str, updated_at: str) -> AnalyzeCandidateResponseV1 | None:
        key = cache_key(candidate_id, updated_at)
        with self._lock:
            entry = self._data.get(key)
        if not entry:
            return None
        if self.ttl_s is not None:
            saved_at = float(entry.get("_saved_at") or 0)
            if saved_at and time.time() - saved_at > self.ttl_s:
                return None
        try:
            payload = dict(entry.get("response") or entry)
            payload["from_cache"] = True
            payload["fallback"] = bool(payload.get("fallback"))
            return AnalyzeCandidateResponseV1.model_validate(payload)
        except Exception:
            return None

    def set(self, result: AnalyzeCandidateResponseV1) -> None:
        key = cache_key(result.candidate_id, result.updated_at)
        with self._lock:
            self._data[key] = {
                "_saved_at": time.time(),
                "response": result.model_copy(update={"from_cache": False}).model_dump(),
            }
            self._save_locked()

    def invalidate_candidate(self, candidate_id: str) -> None:
        cid = str(candidate_id or "").strip()
        if not cid:
            return
        with self._lock:
            keys = [k for k in self._data if k.startswith(f"{cid}|")]
            for k in keys:
                self._data.pop(k, None)
            if keys:
                self._save_locked()
