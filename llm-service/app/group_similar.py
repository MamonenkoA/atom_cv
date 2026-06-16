"""Группы похожих кандидатов — только пары по эмбеддингам CV (без фантазий LLM)."""

from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

from app.cv_context import VisionContext
from app.llm_log import AnalyzeLogger
from app.schemas import GroupSimilarResponseV1, SimilarGroupV1


class _UnionFind:
    def __init__(self, ids: set[str]) -> None:
        self.parent = {i: i for i in ids}

    def find(self, x: str) -> str:
        p = self.parent.get(x, x)
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _clusters_from_pairs(
    pairs: list[tuple[str, str, float]],
    *,
    candidates_by_id: dict[str, dict[str, Any]],
    max_group_size: int = 4,
    min_pair_sim: float = 0.86,
) -> list[SimilarGroupV1]:
    valid: set[str] = set(candidates_by_id.keys())
    uf = _UnionFind(valid)
    strong: list[tuple[str, str, float]] = []
    for a, b, sim in pairs:
        if a not in valid or b not in valid or a == b:
            continue
        if float(sim) < float(min_pair_sim):
            continue
        strong.append((a, b, float(sim)))
        uf.union(a, b)

    buckets: dict[str, list[str]] = {}
    for cid in valid:
        buckets.setdefault(uf.find(cid), []).append(cid)

    groups: list[SimilarGroupV1] = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        members.sort(
            key=lambda x: (
                -int(candidates_by_id.get(x, {}).get("samples_count") or 0),
                str(candidates_by_id.get(x, {}).get("updated_at") or ""),
            ),
        )
        # Только связные пары с sim — не раздуваем цепочки без доказательств
        if len(members) > max_group_size:
            continue
        pair_sims = [
            sim
            for a, b, sim in strong
            if a in members and b in members
        ]
        conf = float(sum(pair_sims) / len(pair_sims)) if pair_sims else 0.86
        primary = members[0]
        short_ids = ", ".join(m[:12] + "…" for m in members[:3])
        groups.append(
            SimilarGroupV1(
                group_id=f"grp_{uuid4().hex[:8]}",
                candidate_ids=members,
                confidence=min(0.99, conf),
                reason=f"Сходство лиц {conf:.0%}+ (эмбеддинги): {short_ids}",
                primary_candidate_id=primary,
            )
        )
    groups.sort(key=lambda g: (-g.confidence, -len(g.candidate_ids)))
    return groups


class GroupSimilarService:
    def __init__(self, vision: VisionContext, logger: AnalyzeLogger) -> None:
        self.vision = vision
        self.logger = logger

    async def group(
        self,
        *,
        status: str = "unlabeled",
        limit: int = 80,
        min_similarity: float = 0.86,
        use_analyze_cache: bool = False,
    ) -> GroupSimilarResponseV1:
        _ = use_analyze_cache  # deprecated: только CV-пары
        st = "unlabeled" if status == "unlabeled" else ""
        t0 = time.perf_counter()
        pairs_raw = await self.vision.similar_pairs(
            min_similarity=min_similarity,
            status=st or "unlabeled",
            max_candidates=int(limit),
            max_pairs=35,
        )
        all_cands = await self.vision.list_candidates(limit=200, include_merged=False)
        if status == "unlabeled":
            pool = [c for c in all_cands if str(c.get("status") or "") == "unlabeled"]
        else:
            pool = [c for c in all_cands if str(c.get("status") or "") not in {"merged", "rejected"}]
        by_id = {str(c["candidate_id"]): c for c in pool if c.get("candidate_id")}
        valid = set(by_id.keys())

        pairs: list[tuple[str, str, float]] = []
        for p in pairs_raw:
            a = str(p.get("candidate_id_a") or "")
            b = str(p.get("candidate_id_b") or "")
            sim = float(p.get("similarity") or 0)
            if a in valid and b in valid:
                pairs.append((a, b, sim))

        groups = _clusters_from_pairs(
            pairs,
            candidates_by_id=by_id,
            max_group_size=4,
            min_pair_sim=min_similarity,
        )
        in_group: set[str] = set()
        for g in groups:
            in_group.update(g.candidate_ids)
        ungrouped = sorted(valid - in_group)

        hint = (
            f"Найдено {len(pairs)} пар с сходством ≥{min_similarity:.0%} (по эмбеддингам). "
            "Группы только 2–4 человека с подтверждённой связью. Слияние — после визуальной проверки."
        )
        out = GroupSimilarResponseV1(
            groups=groups,
            ungrouped=ungrouped,
            operator_hint=hint,
            pairs_found=len(pairs),
            fallback=False,
        )
        self.logger.write(
            event="group_cv_pairs",
            duration_ms=(time.perf_counter() - t0) * 1000,
            output=out.model_dump(),
        )
        return out
