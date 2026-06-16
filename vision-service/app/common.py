"""Shared constants and small stateless helpers used by both the app module
and the extracted router modules.

Kept deliberately dependency-light (stdlib + schemas only) so any module can
import it without pulling in heavy CV/ML code or creating import cycles.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def iso_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def parse_tags(raw: str) -> list[str]:
    s = str(raw or "").strip()
    if not s:
        return []
    if s.startswith("["):
        v = json.loads(s)
        if not isinstance(v, list):
            raise ValueError("tags must be a JSON list or comma-separated string")
        out: list[str] = []
        for x in v:
            t = str(x or "").strip()
            if t:
                out.append(t)
        return out
    return [t.strip() for t in s.split(",") if t.strip()]
