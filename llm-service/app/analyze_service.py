"""Orchestration: cache → LLM (retry) → post-process → fallback."""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel

from app.analyze_fallback import heuristic_analyze
from app.analyze_post import finalize_analysis
from app.cache import AnalyzeCache
from app.cv_context import VisionContext, build_analyze_context
from app.llm_log import AnalyzeLogger
from app.ollama_client import OllamaClient, OllamaError
from app.prompts import SYSTEM_ANALYZE_CANDIDATE, analyze_candidate_user
from app.schemas import (
    AnalyzeBatchItemErrorV1,
    AnalyzeCandidateResponseV1,
    AnalyzeUnlabeledResponseV1,
)


# Internal schema for Ollama (no server-only fields)
class _LlmAnalyzePayload(BaseModel):
    priority: str
    quality: str
    suggested_action: str
    possible_duplicates: list[str] = []
    confidence: float
    reason: str


_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


class AnalyzeService:
    def __init__(
        self,
        vision: VisionContext,
        ollama: OllamaClient,
        cache: AnalyzeCache,
        logger: AnalyzeLogger,
        *,
        max_retries: int = 2,
    ) -> None:
        self.vision = vision
        self.ollama = ollama
        self.cache = cache
        self.logger = logger
        self.max_retries = max(0, min(3, int(max_retries)))

    async def analyze_one(
        self,
        candidate_id: str,
        *,
        force_refresh: bool = False,
        peers: list[dict[str, Any]] | None = None,
    ) -> AnalyzeCandidateResponseV1:
        cid = str(candidate_id).strip()
        detail = await self.vision.candidate_detail(cid)
        cand = detail.get("candidate") if isinstance(detail.get("candidate"), dict) else None
        if not cand or str(cand.get("candidate_id") or "") != cid:
            raise ValueError(f"candidate_not_found:{cid}")

        updated_at = str(cand.get("updated_at") or "").strip() or "unknown"

        if not force_refresh:
            cached = self.cache.get(cid, updated_at)
            if cached is not None:
                self.logger.write(
                    event="cache_hit",
                    candidate_id=cid,
                    output=cached.model_dump(),
                )
                return cached

        if peers is None:
            all_cands = await self.vision.list_candidates(limit=200, include_merged=False)
            peers = [c for c in all_cands if str(c.get("candidate_id") or "") != cid]
        valid_peer_ids = {str(c.get("candidate_id")) for c in peers if c.get("candidate_id")}

        ctx = build_analyze_context(detail, peer_candidates=peers)
        ctx_log = {
            "candidate_id": cid,
            "updated_at": updated_at,
            "samples_count": cand.get("samples_count"),
            "status": cand.get("status"),
            "peers_count": len(peers),
        }

        t0 = time.perf_counter()
        result: AnalyzeCandidateResponseV1 | None = None
        last_err: str | None = None

        try:
            raw = await self._call_llm(ctx)
            result = finalize_analysis(
                raw.model_dump(),
                candidate_id=cid,
                updated_at=updated_at,
                valid_peer_ids=valid_peer_ids,
                fallback=False,
            )
        except OllamaError as e:
            last_err = str(e)
            self.logger.write(
                event="llm_failed",
                candidate_id=cid,
                duration_ms=(time.perf_counter() - t0) * 1000,
                input_ctx=ctx_log,
                error=last_err,
            )

        if result is None:
            fb = heuristic_analyze(
                candidate_id=cid,
                updated_at=updated_at,
                ctx=ctx,
                valid_peer_ids=valid_peer_ids,
            )
            result = finalize_analysis(
                fb.model_dump(),
                candidate_id=cid,
                updated_at=updated_at,
                valid_peer_ids=valid_peer_ids,
                fallback=True,
            )
            self.logger.write(
                event="fallback",
                candidate_id=cid,
                duration_ms=(time.perf_counter() - t0) * 1000,
                input_ctx=ctx_log,
                output=result.model_dump(),
                error=last_err,
            )
        else:
            self.logger.write(
                event="llm_ok",
                candidate_id=cid,
                duration_ms=(time.perf_counter() - t0) * 1000,
                input_ctx=ctx_log,
                output=result.model_dump(),
            )

        self.cache.set(result)
        return result

    async def _call_llm(self, ctx: dict[str, Any]) -> _LlmAnalyzePayload:
        ctx_json = json.dumps(ctx, ensure_ascii=False)
        return await self.ollama.generate_json(
            system=SYSTEM_ANALYZE_CANDIDATE,
            user=analyze_candidate_user(ctx_json),
            schema_model=_LlmAnalyzePayload,
            temperature=0.0,
            max_retries=self.max_retries,
        )

    async def analyze_unlabeled(
        self,
        *,
        force_refresh: bool = False,
        limit: int = 80,
    ) -> AnalyzeUnlabeledResponseV1:
        all_cands = await self.vision.list_candidates(limit=200, include_merged=False)
        unlabeled = [
            c
            for c in all_cands
            if str(c.get("status") or "") == "unlabeled" and c.get("candidate_id")
        ][: int(limit)]

        results: list[AnalyzeCandidateResponseV1] = []
        errors: list[AnalyzeBatchItemErrorV1] = []
        from_cache = 0
        analyzed = 0

        for c in unlabeled:
            cid = str(c["candidate_id"])
            try:
                out = await self.analyze_one(
                    cid,
                    force_refresh=force_refresh,
                    peers=[x for x in all_cands if str(x.get("candidate_id")) != cid],
                )
                analyzed += 1
                if out.from_cache:
                    from_cache += 1
                results.append(out)
            except Exception as e:
                errors.append(AnalyzeBatchItemErrorV1(candidate_id=cid, error=str(e)))

        results.sort(key=lambda r: (_PRIORITY_ORDER.get(r.priority, 9), -r.confidence))

        return AnalyzeUnlabeledResponseV1(
            results=results,
            total_unlabeled=len(unlabeled),
            analyzed=analyzed,
            from_cache=from_cache,
            failed=len(errors),
            errors=errors,
        )
