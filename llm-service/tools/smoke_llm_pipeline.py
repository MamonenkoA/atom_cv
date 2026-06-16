#!/usr/bin/env python3
"""Smoke test: vision-service candidates → llm-service analyze → JSON schema."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas import AnalyzeCandidateResponseV1  # noqa: E402

VISION_URL = os.environ.get("VISION_SERVICE_URL", "http://127.0.0.1:8002").rstrip("/")
LLM_URL = os.environ.get("LLM_SERVICE_URL", "http://127.0.0.1:8010").rstrip("/")
SAMPLE_COUNT = int(os.environ.get("SMOKE_SAMPLE_COUNT", "3") or 3)


def main() -> int:
    print(f"vision-service: {VISION_URL}")
    print(f"llm-service:    {LLM_URL}")

    with httpx.Client(timeout=60.0) as client:
        hr = client.get(f"{LLM_URL}/health")
        hr.raise_for_status()
        health = hr.json()
        print("health:", json.dumps(health, ensure_ascii=False))
        if not health.get("vision_service_reachable"):
            print("WARN: vision-service not reachable from llm-service")
        if not health.get("ollama_reachable"):
            print("WARN: ollama not reachable — analyze will use fallback heuristics")

        cr = client.get(f"{VISION_URL}/v1/candidates", params={"limit": 50, "preview": 1})
        cr.raise_for_status()
        candidates = cr.json().get("candidates") or []
        if not candidates:
            print("No candidates in vision-service — run Collect on camera first.")
            return 1

        ids = [str(c["candidate_id"]) for c in candidates[:SAMPLE_COUNT] if c.get("candidate_id")]
        print(f"Analyzing {len(ids)} candidates: {ids}")

        ok = 0
        for cid in ids:
            ar = client.post(
                f"{LLM_URL}/analyze-candidate",
                json={"candidate_id": cid, "force_refresh": True},
            )
            if ar.status_code >= 400:
                print(f"FAIL {cid}: HTTP {ar.status_code}\n{ar.text[:500]}")
                continue
            data = ar.json()
            try:
                parsed = AnalyzeCandidateResponseV1.model_validate(data)
            except Exception as e:
                print(f"FAIL {cid}: schema validation: {e}\n{json.dumps(data, ensure_ascii=False)}")
                continue
            flag = " (fallback)" if parsed.fallback else ""
            cache = " (cache)" if parsed.from_cache else ""
            print(
                f"OK {cid}{flag}{cache}: priority={parsed.priority} "
                f"quality={parsed.quality} action={parsed.suggested_action} "
                f"conf={parsed.confidence:.2f} dups={parsed.possible_duplicates}"
            )
            print(f"   reason: {parsed.reason}")
            ok += 1

        print(f"\nResult: {ok}/{len(ids)} passed schema check")
        return 0 if ok == len(ids) else 2


if __name__ == "__main__":
    raise SystemExit(main())
