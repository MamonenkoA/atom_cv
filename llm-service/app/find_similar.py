"""Похожие кандидаты для одной карточки — через CV embeddings."""

from __future__ import annotations

import time

from app.cv_context import VisionContext
from app.llm_log import AnalyzeLogger
from app.schemas import FindSimilarRequest, FindSimilarResponseV1, SimilarMatchV1


class FindSimilarService:
    def __init__(self, vision: VisionContext, logger: AnalyzeLogger) -> None:
        self.vision = vision
        self.logger = logger

    async def find(self, body: FindSimilarRequest) -> FindSimilarResponseV1:
        cid = str(body.candidate_id).strip()
        ms = float(body.min_similarity)
        t0 = time.perf_counter()
        raw = await self.vision.similar_to(
            cid,
            min_similarity=ms,
            limit=int(body.limit),
            status=body.status or "",
        )
        matches: list[SimilarMatchV1] = []
        for item in raw.get("similar") or []:
            if not isinstance(item, dict):
                continue
            oid = str(item.get("candidate_id") or "")
            if not oid:
                continue
            sim = float(item.get("similarity") or 0)
            matches.append(
                SimilarMatchV1(
                    candidate_id=oid,
                    similarity=sim,
                    preview_url=item.get("preview_url"),
                    samples_count=int(item.get("samples_count") or 0),
                    status=str(item.get("status") or "unlabeled"),
                )
            )
        hint = (
            "Сравните лица вручную. Слияние имеет смысл при сходстве ≥88% и одном человеке в кадре."
            if matches
            else "Похожих по эмбеддингам не найдено — возможно, это новый человек."
        )
        out = FindSimilarResponseV1(
            candidate_id=cid,
            min_similarity=ms,
            matches=matches,
            operator_hint=hint,
        )
        self.logger.write(
            event="find_similar",
            candidate_id=cid,
            duration_ms=(time.perf_counter() - t0) * 1000,
            output=out.model_dump(),
        )
        return out
